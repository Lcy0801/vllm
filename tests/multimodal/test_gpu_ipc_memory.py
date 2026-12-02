# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import gc
import threading
import time
from functools import partial
from unittest.mock import patch

import pytest
import torch

from vllm.config.multimodal import MultiModalConfig
from vllm.multimodal import gpu_ipc_memory
from vllm.multimodal.gpu_ipc_memory import (
    MultiModalGPUMemoryPool,
    get_mm_gpu_ipc_pool,
    get_mm_gpu_work_pool,
    lease_inflight_mm_kwargs,
    maybe_init_mm_gpu_ipc_pool,
    register_inflight_lease,
    release_all_inflight_leases,
    release_inflight_leases,
    reserve_mm_ipc_gpu_memory,
    set_mm_gpu_ipc_pool,
)
from vllm.multimodal.inputs import (
    MultiModalBatchedField,
    MultiModalFieldElem,
    MultiModalKwargsItem,
    MultiModalKwargsItems,
    MultiModalSharedField,
)
from vllm.multimodal.video_decoders import PYNVVIDEOCODEC_VIDEO_BACKEND
from vllm.multimodal.video_decoders.pynvvideocodec import (
    PYNVVIDEOCODEC_CUDA_CONTEXT_BYTES,
    PYNVVIDEOCODEC_DECODER_GPU_MEMORY_BYTES,
    get_pynvvideocodec_decoder_gpu_memory_bytes,
)
from vllm.utils.mem_constants import GiB_bytes


def _mm_config(
    *,
    mm_ipc_gpu_memory_gb: float = 0,
    video_backend: str | None = None,
    hw_decoders: int | None = None,
    max_width: int | None = None,
    max_height: int | None = None,
) -> MultiModalConfig:
    video_kwargs: dict[str, object] = (
        {} if video_backend is None else {"video_backend": video_backend}
    )
    if hw_decoders is not None:
        video_kwargs["hw_decoders"] = hw_decoders
    if max_width is not None:
        video_kwargs["max_width"] = max_width
    if max_height is not None:
        video_kwargs["max_height"] = max_height

    return MultiModalConfig(
        mm_ipc_gpu_memory_gb=mm_ipc_gpu_memory_gb,
        media_io_kwargs={"video": video_kwargs} if video_kwargs else {},
    )


def _pynvvideocodec_decoder_budget(
    api_process_count: int = 1,
    hw_decoders: int = 2,
    max_width: int | None = None,
    max_height: int | None = None,
) -> int:
    return api_process_count * (
        get_pynvvideocodec_decoder_gpu_memory_bytes(max_width, max_height) * hw_decoders
        + PYNVVIDEOCODEC_CUDA_CONTEXT_BYTES
    )


def test_acquire_release_accounting():
    pool = MultiModalGPUMemoryPool(total_bytes=100)
    assert pool.available_bytes == 100

    lease = pool.acquire(40)
    assert pool.available_bytes == 60

    lease.release()
    assert pool.available_bytes == 100


def test_acquire_too_large_raises():
    pool = MultiModalGPUMemoryPool(total_bytes=100)
    with pytest.raises(ValueError):
        pool.acquire(101)
    # Nothing should have been reserved.
    assert pool.available_bytes == 100


def test_negative_acquire_raises():
    pool = MultiModalGPUMemoryPool(total_bytes=100)
    with pytest.raises(ValueError):
        pool.acquire(-1)


def test_double_release_is_noop():
    pool = MultiModalGPUMemoryPool(total_bytes=100)
    lease = pool.acquire(50)
    lease.release()
    assert pool.available_bytes == 100
    # Releasing again must not inflate the pool past its capacity.
    lease.release()
    assert pool.available_bytes == 100


def test_context_manager_releases_on_exception():
    pool = MultiModalGPUMemoryPool(total_bytes=100)
    with pytest.raises(RuntimeError), pool.acquire(50):
        assert pool.available_bytes == 50
        raise RuntimeError("boom")
    assert pool.available_bytes == 100


def test_acquire_blocks_until_release():
    pool = MultiModalGPUMemoryPool(total_bytes=100)
    first = pool.acquire(80)

    acquired = threading.Event()

    def waiter():
        # Needs 50 bytes but only 20 are free; must block until `first`
        # is released.
        with pool.acquire(50):
            acquired.set()

    t = threading.Thread(target=waiter)
    t.start()

    # The waiter cannot proceed yet.
    assert not acquired.wait(timeout=0.2)

    # Releasing the first lease frees enough budget to unblock the waiter.
    first.release()
    assert acquired.wait(timeout=2.0)
    t.join(timeout=2.0)
    assert not t.is_alive()
    assert pool.available_bytes == 100


def test_concurrent_acquires_serialize():
    pool = MultiModalGPUMemoryPool(total_bytes=100)
    # Each task needs 60 bytes, so only one can hold the budget at a time.
    in_section = []
    max_concurrent = 0
    lock = threading.Lock()

    def task():
        nonlocal max_concurrent
        with pool.acquire(60):
            with lock:
                in_section.append(1)
                max_concurrent = max(max_concurrent, len(in_section))
            time.sleep(0.05)
            with lock:
                in_section.pop()

    threads = [threading.Thread(target=task) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)
        assert not t.is_alive()

    assert max_concurrent == 1
    assert pool.available_bytes == 100


def test_zero_total_bytes_rejected():
    with pytest.raises(ValueError):
        MultiModalGPUMemoryPool(total_bytes=0)


def test_global_pool_accessor():
    try:
        assert maybe_init_mm_gpu_ipc_pool(0) is None
        assert get_mm_gpu_ipc_pool() is None

        pool = maybe_init_mm_gpu_ipc_pool(2)
        assert pool is not None
        assert get_mm_gpu_ipc_pool() is pool
        assert pool.total_bytes == 2 * GiB_bytes
    finally:
        set_mm_gpu_ipc_pool(None)


def test_global_pool_splits_budget_across_api_processes():
    try:
        pool = maybe_init_mm_gpu_ipc_pool(2, api_process_count=4)
        assert pool is not None
        assert get_mm_gpu_ipc_pool() is pool
        assert pool.total_bytes == GiB_bytes // 2
    finally:
        set_mm_gpu_ipc_pool(None)


def test_global_pool_rejects_invalid_api_process_count():
    with pytest.raises(ValueError):
        maybe_init_mm_gpu_ipc_pool(2, api_process_count=0)


@pytest.mark.parametrize("video_backend", [None, "opencv"])
def test_reserve_mm_ipc_gpu_memory_raw_frame_budget_only(
    monkeypatch: pytest.MonkeyPatch,
    video_backend: str | None,
):
    monkeypatch.setenv("VLLM_VIDEO_LOADER_BACKEND", "opencv")
    mm_config = _mm_config(
        mm_ipc_gpu_memory_gb=0.25,
        video_backend=video_backend,
    )

    assert reserve_mm_ipc_gpu_memory(GiB_bytes, mm_config) == int(0.75 * GiB_bytes)


def test_reserve_mm_ipc_gpu_memory_includes_pynvvideocodec_decoder_budget(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("VLLM_VIDEO_LOADER_BACKEND", "opencv")
    mm_config = _mm_config(
        mm_ipc_gpu_memory_gb=0.25,
        video_backend=PYNVVIDEOCODEC_VIDEO_BACKEND,
    )
    available_bytes = 4 * GiB_bytes

    assert reserve_mm_ipc_gpu_memory(available_bytes, mm_config) == (
        available_bytes - int(0.25 * GiB_bytes) - _pynvvideocodec_decoder_budget()
    )


def test_reserve_mm_ipc_gpu_memory_uses_env_video_backend(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("VLLM_VIDEO_LOADER_BACKEND", PYNVVIDEOCODEC_VIDEO_BACKEND)
    available_bytes = 4 * GiB_bytes

    assert reserve_mm_ipc_gpu_memory(available_bytes, _mm_config()) == (
        available_bytes - _pynvvideocodec_decoder_budget()
    )


def test_reserve_mm_ipc_gpu_memory_scales_decoder_budget_by_api_servers(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("VLLM_VIDEO_LOADER_BACKEND", PYNVVIDEOCODEC_VIDEO_BACKEND)
    available_bytes = 8 * GiB_bytes

    assert reserve_mm_ipc_gpu_memory(
        available_bytes,
        _mm_config(),
        api_process_count=3,
    ) == available_bytes - _pynvvideocodec_decoder_budget(api_process_count=3)


def test_reserve_mm_ipc_gpu_memory_uses_configured_hw_decoders(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("VLLM_VIDEO_LOADER_BACKEND", "opencv")
    available_bytes = 4 * GiB_bytes
    mm_config = _mm_config(
        video_backend=PYNVVIDEOCODEC_VIDEO_BACKEND,
        hw_decoders=3,
    )

    assert reserve_mm_ipc_gpu_memory(available_bytes, mm_config) == (
        available_bytes - _pynvvideocodec_decoder_budget(hw_decoders=3)
    )


def test_reserve_mm_ipc_gpu_memory_scales_for_configured_decoder_dimensions(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("VLLM_VIDEO_LOADER_BACKEND", "opencv")
    available_bytes = 8 * GiB_bytes
    max_width = 7680
    max_height = 4320
    mm_config = _mm_config(
        video_backend=PYNVVIDEOCODEC_VIDEO_BACKEND,
        max_width=max_width,
        max_height=max_height,
    )

    assert reserve_mm_ipc_gpu_memory(available_bytes, mm_config) == (
        available_bytes
        - _pynvvideocodec_decoder_budget(
            max_width=max_width,
            max_height=max_height,
        )
    )
    assert (
        get_pynvvideocodec_decoder_gpu_memory_bytes(max_width, max_height)
        > PYNVVIDEOCODEC_DECODER_GPU_MEMORY_BYTES
    )


def test_try_acquire_returns_none_instead_of_waiting_or_raising():
    """A request that does not fit takes the CPU path right away rather than
    stalling behind others or failing."""
    pool = MultiModalGPUMemoryPool(total_bytes=100)

    held = pool.try_acquire(80)
    assert held is not None
    assert pool.try_acquire(30) is None  # not enough free
    assert pool.try_acquire(101) is None  # exceeds the whole pool
    assert pool.available_bytes == 20

    rest = pool.try_acquire(20)
    assert rest is not None
    assert pool.available_bytes == 0


def test_dropped_lease_returns_its_bytes():
    """A release missed on an error path must not drain the pool."""
    pool = MultiModalGPUMemoryPool(total_bytes=100)

    lease = pool.try_acquire(40)
    assert pool.available_bytes == 60
    del lease

    gc.collect()
    assert pool.available_bytes == 100


def test_work_pool_is_only_split_off_when_the_processor_needs_it():
    """With a processor on the accelerator, half the budget backs its transient
    peak; otherwise decode paths keep the whole budget, as before."""
    try:
        pool = maybe_init_mm_gpu_ipc_pool(2, needs_work_pool=True)
        assert pool is not None
        assert pool.total_bytes == GiB_bytes
        work_pool = get_mm_gpu_work_pool()
        assert work_pool is not None
        assert work_pool.total_bytes == GiB_bytes

        set_mm_gpu_ipc_pool(None)
        pool = maybe_init_mm_gpu_ipc_pool(2)
        assert pool is not None
        assert pool.total_bytes == 2 * GiB_bytes
        assert get_mm_gpu_work_pool() is None
    finally:
        set_mm_gpu_ipc_pool(None)


class _FakeLease:
    def __init__(self) -> None:
        self.releases = 0

    def release(self) -> None:
        self.releases += 1


def test_inflight_leases_are_released_with_their_request():
    first, second, other = _FakeLease(), _FakeLease(), _FakeLease()
    # Streaming-input requests hold one lease per chunk.
    register_inflight_lease("req", first)
    register_inflight_lease("req", second)
    register_inflight_lease("other", other)

    release_inflight_leases("req")
    assert (first.releases, second.releases, other.releases) == (1, 1, 0)

    release_inflight_leases("req")
    assert (first.releases, second.releases) == (1, 1)

    release_all_inflight_leases()
    assert other.releases == 1


def test_inflight_leases_survive_engine_death_until_released():
    lease = _FakeLease()
    register_inflight_lease("req", lease)

    release_inflight_leases("unrelated")

    assert lease.releases == 0


def _image_kwargs(value: torch.Tensor) -> MultiModalKwargsItems[MultiModalKwargsItem]:
    return MultiModalKwargsItems(
        {
            "image": [
                MultiModalKwargsItem(
                    {
                        "pixel_values": MultiModalFieldElem(
                            data=value, field=MultiModalSharedField(batch_size=1)
                        )
                    }
                )
            ]
        }
    )


def test_inflight_tensors_are_charged_to_the_resident_pool(monkeypatch):
    """The engine holds on to processed device tensors until the request
    finishes, so they wait for budget like anything else that stays resident."""
    pool = MultiModalGPUMemoryPool(total_bytes=100)
    set_mm_gpu_ipc_pool(pool)
    # Stands in for a device tensor, which needs a GPU.
    monkeypatch.setattr(gpu_ipc_memory, "device_bytes", lambda nested: 50)
    kwargs = _image_kwargs(torch.zeros(4, dtype=torch.uint8))

    lease, charged = lease_inflight_mm_kwargs(kwargs)

    assert lease is not None
    assert charged is kwargs
    assert pool.available_bytes == 50
    lease.release()
    assert pool.available_bytes == 100
    set_mm_gpu_ipc_pool(None)


def test_inflight_tensors_move_to_host_when_the_budget_is_short(monkeypatch):
    """A short budget costs the zero-copy hand-over, not the request."""
    pool = MultiModalGPUMemoryPool(total_bytes=30)
    set_mm_gpu_ipc_pool(pool)
    monkeypatch.setattr(gpu_ipc_memory, "device_bytes", lambda nested: 50)
    kwargs = _image_kwargs(torch.arange(4, dtype=torch.uint8))

    lease, host_kwargs = lease_inflight_mm_kwargs(kwargs)

    assert lease is None
    assert pool.available_bytes == 30
    # New items: the processor cache may still hold on to the originals.
    assert host_kwargs is not kwargs
    (host_item,) = host_kwargs["image"]
    assert host_item is not None
    assert host_item is not kwargs["image"][0]
    assert torch.equal(
        host_item["pixel_values"].data,
        kwargs["image"][0]["pixel_values"].data,
    )
    set_mm_gpu_ipc_pool(None)


def test_host_only_output_needs_no_inflight_budget():
    kwargs = _image_kwargs(torch.zeros(4, dtype=torch.uint8))

    assert lease_inflight_mm_kwargs(kwargs) == (None, kwargs)


@pytest.mark.parametrize(
    ("media_io_kwargs", "processor_device"),
    [
        ({"video": {"backend": "torchcodec", "device": "cuda"}}, None),
        ({"image": {"image_backend": "torchcodec", "device": "cuda"}}, None),
        ({}, "cuda"),
    ],
)
def test_reserve_mm_ipc_gpu_memory_covers_every_gpu_frontend_work(
    monkeypatch: pytest.MonkeyPatch,
    media_io_kwargs: dict,
    processor_device: str | None,
):
    """Each of these creates a CUDA context in every API-server process."""
    monkeypatch.setenv("VLLM_VIDEO_LOADER_BACKEND", "opencv")
    mm_config = MultiModalConfig(
        media_io_kwargs=media_io_kwargs,
        mm_processor_kwargs=(
            {} if processor_device is None else {"device": processor_device}
        ),
    )
    context_bytes = (
        PYNVVIDEOCODEC_DECODER_GPU_MEMORY_BYTES + PYNVVIDEOCODEC_CUDA_CONTEXT_BYTES
    )

    available_bytes = 4 * GiB_bytes

    with patch("vllm.platforms.current_platform.device_type", "cuda"):
        assert reserve_mm_ipc_gpu_memory(available_bytes, mm_config) == (
            available_bytes - context_bytes
        )


def test_reserve_mm_ipc_gpu_memory_ignores_host_frontend(monkeypatch):
    monkeypatch.setenv("VLLM_VIDEO_LOADER_BACKEND", "opencv")
    mm_config = MultiModalConfig(
        media_io_kwargs={
            "video": {"backend": "torchcodec", "device": "cpu"},
            "image": {"image_backend": "torchcodec"},
        },
        mm_processor_kwargs={"device": "cpu"},
    )

    assert reserve_mm_ipc_gpu_memory(GiB_bytes, mm_config) == GiB_bytes


def test_encoder_batch_combines_items_straddling_host_and_device():
    """A processor that fell back to the host for want of GPU budget hands
    over host tensors while the other items of the encoder batch are on the
    device; the batch must still be combined."""
    field = MultiModalBatchedField()
    elem = partial(MultiModalFieldElem, field=field)

    host = elem(torch.arange(4, dtype=torch.float32))
    device = elem(torch.arange(4, dtype=torch.float32, device="cuda") + 4)

    out = field.reduce_data([host, device], device="cuda")

    assert isinstance(out, torch.Tensor)
    assert out.is_cuda
    torch.testing.assert_close(
        out.flatten().cpu(), torch.arange(8, dtype=torch.float32)
    )
