# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The processor cache in pinned host memory, on a GPU.

These run on the GPU CI step: the module carries no `cpu_test` marker.
"""

from types import SimpleNamespace
from typing import cast

import pytest
import torch

from vllm.config.multimodal import MultiModalConfig
from vllm.multimodal.cache import PinnedHostProcessorCache
from vllm.multimodal.gpu_ipc_memory import (
    MultiModalGPUMemoryPool,
    copy_tensors_to_pinned,
    device_bytes,
    lease_inflight_mm_kwargs,
    set_mm_gpu_ipc_pool,
)
from vllm.multimodal.inputs import (
    MultiModalFieldElem,
    MultiModalKwargsItem,
    MultiModalKwargsItems,
    MultiModalSharedField,
)
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA")

NBYTES = 4096


def _cuda_item(nbytes: int = NBYTES) -> MultiModalKwargsItem:
    return MultiModalKwargsItem(
        {
            "pixel_values": MultiModalFieldElem(
                data=torch.arange(nbytes, dtype=torch.uint8, device="cuda"),
                field=MultiModalSharedField(batch_size=1),
            )
        }
    )


def _cache(capacity: float = 1) -> PinnedHostProcessorCache:
    model_config = SimpleNamespace(
        get_multimodal_config=lambda: MultiModalConfig(mm_processor_cache_gb=capacity)
    )
    return PinnedHostProcessorCache(model_config)


def _data(kwargs, key: str = "pixel_values") -> torch.Tensor:
    """The tensor of the first image item of `kwargs`."""
    item = kwargs["image"][0]
    assert item is not None
    return cast(torch.Tensor, item[key].data)


@pytest.fixture
def resident_pool():
    pool = MultiModalGPUMemoryPool(total_bytes=8 * NBYTES)
    set_mm_gpu_ipc_pool(pool)
    try:
        yield pool
    finally:
        set_mm_gpu_ipc_pool(None)


def _cached_host_item() -> tuple[MultiModalKwargsItem, MultiModalKwargsItem]:
    """Insert a processed item into the cache and return it with the entry a
    later request is served from it."""
    cache = _cache()
    item = _cuda_item()
    cache.get_and_update_item((item, []), "image")
    served = cache.get_cached_item("image")
    assert served is not None
    cached_item, _ = served
    return item, cached_item


def test_copy_to_pinned_does_not_wait_and_ends_up_equal():
    device_tensor = torch.arange(NBYTES, dtype=torch.uint8, device="cuda")
    host_tensor = torch.arange(4, dtype=torch.uint8)

    host, copy_done = copy_tensors_to_pinned([device_tensor, host_tensor])

    assert copy_done is not None
    assert host[0].is_cpu and host[0].is_pinned()
    assert host[1] is host_tensor
    copy_done.synchronize()
    assert torch.equal(host[0], device_tensor.cpu())


def test_copy_to_pinned_has_nothing_to_wait_for_without_device_tensors():
    host_tensor = torch.arange(4, dtype=torch.uint8)

    host, copy_done = copy_tensors_to_pinned([host_tensor])

    assert copy_done is None
    assert host == [host_tensor]


def test_cache_entry_lives_in_pinned_host_memory():
    """Nothing in the cache occupies GPU memory, while the request keeps the
    item it produced on the device."""
    item, cached_item = _cached_host_item()

    cached_data = _data({"image": [cached_item]})
    request_data = _data({"image": [item]})
    assert cached_data.is_cpu and cached_data.is_pinned()
    assert torch.equal(cached_data, request_data.cpu())
    assert device_bytes(cached_item.get_data()) == 0
    assert request_data.is_cuda


def test_cache_hit_is_uploaded_within_budget(resident_pool):
    """A request served from the cache gets the item back on the device and
    is charged for it; the cache entry itself stays on the host."""
    item, cached_item = _cached_host_item()
    kwargs = MultiModalKwargsItems({"image": [cached_item]})

    lease, gpu_kwargs = lease_inflight_mm_kwargs(kwargs, promote=True)

    assert lease is not None
    assert resident_pool.available_bytes == 7 * NBYTES
    served = _data(gpu_kwargs)
    assert served.is_cuda
    assert torch.equal(served, _data({"image": [item]}))
    assert _data({"image": [cached_item]}) is not served
    assert _data({"image": [cached_item]}).is_cpu


def test_cache_hit_is_copied_not_handed_over_when_budget_is_short(resident_pool):
    """The hand-over of host tensors moves their storage into shared memory,
    so a cache entry must reach the engine through a private copy."""
    item, cached_item = _cached_host_item()
    cached_data = _data({"image": [cached_item]})
    kwargs = MultiModalKwargsItems({"image": [cached_item]})
    resident_pool._available = NBYTES - 1

    lease, host_kwargs = lease_inflight_mm_kwargs(kwargs, promote=True)

    assert lease is None
    served = _data(host_kwargs)
    assert served.is_cpu and served.data_ptr() != cached_data.data_ptr()
    assert torch.equal(served, _data({"image": [item]}).cpu())
    assert cached_data.is_pinned() and not cached_data.is_shared()


def test_host_tensors_stay_on_host_without_promotion(resident_pool):
    _, cached_item = _cached_host_item()
    kwargs = MultiModalKwargsItems({"image": [cached_item]})

    assert lease_inflight_mm_kwargs(kwargs) == (None, kwargs)
    assert resident_pool.available_bytes == 8 * NBYTES


def test_fields_kept_on_cpu_are_not_uploaded(resident_pool):
    kwargs = MultiModalKwargsItems(
        {
            "image": [
                MultiModalKwargsItem(
                    {
                        "pixel_values": MultiModalFieldElem(
                            data=torch.arange(
                                NBYTES, dtype=torch.uint8, pin_memory=True
                            ),
                            field=MultiModalSharedField(batch_size=1),
                        ),
                        "grid": MultiModalFieldElem(
                            data=torch.arange(16, dtype=torch.int64, pin_memory=True),
                            field=MultiModalSharedField(batch_size=1, keep_on_cpu=True),
                        ),
                    }
                )
            ]
        }
    )

    lease, gpu_kwargs = lease_inflight_mm_kwargs(kwargs, promote=True)

    assert lease is not None
    assert _data(gpu_kwargs).is_cuda
    assert _data(gpu_kwargs, "grid").is_cpu
    assert resident_pool.available_bytes == 7 * NBYTES
