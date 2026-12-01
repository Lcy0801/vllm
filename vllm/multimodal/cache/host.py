# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Processor cache in pinned host memory, for a processor on the accelerator."""

from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

import torch
from typing_extensions import override

from vllm.config import ModelConfig
from vllm.multimodal.gpu_ipc_memory import (
    copy_tensors_to_pinned,
    iter_tensors,
    map_tensors,
)
from vllm.utils.cache import CacheInfo

from ..inputs import MultiModalKwargsItem
from .base import (
    BaseMultiModalProcessorCache,
    MultiModalCache,
    MultiModalProcessorCacheInItem,
    MultiModalProcessorCacheItem,
    MultiModalProcessorCacheOutItem,
)

if TYPE_CHECKING:
    from ..inputs import MultiModalFieldElem
    from ..processing.processor import ResolvedPromptUpdate

HostCopier = Callable[
    [Sequence[torch.Tensor]], tuple[list[torch.Tensor], torch.Event | None]
]
"""Copies tensors to host memory; returns their host counterparts and an event
that fires once every copy has completed, or `None`."""


class _HostItem(MultiModalProcessorCacheItem):
    """A cache entry whose tensors live in host memory.

    Args:
        copy_done: The event that fires once the copy from the device has
            completed, or `None` when nothing was, or remains, to wait for.

    """

    def __init__(
        self,
        item: MultiModalKwargsItem,
        prompt_updates: Sequence["ResolvedPromptUpdate"],
        copy_done: torch.Event | None,
    ) -> None:
        super().__init__(item, prompt_updates)
        self.copy_done = copy_done


class PinnedHostProcessorCache(BaseMultiModalProcessorCache):
    """The processor cache of the API server when the multi-modal processor
    runs on the accelerator of an instance that also runs the language model.

    Like `MultiModalProcessorOnlyCache`, it keeps the processed items in the
    API server only, so the engine receives the data of every request. The
    items live in pinned host memory, which keeps the cache out of GPU memory:
    a copy of each newly processed item is made on a CUDA stream of its own, so
    the request that produced the item goes on without waiting. Before an item
    from this cache is handed to the engine, it is uploaded to the device
    again (see `lease_inflight_mm_kwargs`).
    """

    def __init__(
        self,
        model_config: ModelConfig,
        *,
        to_host: HostCopier = copy_tensors_to_pinned,
    ) -> None:
        super().__init__()
        mm_config = model_config.get_multimodal_config()
        self._cache = MultiModalCache.get_lru_cache(
            mm_config.mm_processor_cache_gb, _HostItem
        )
        self._to_host = to_host

    @override
    def is_cached_item(self, mm_hash: str) -> bool:
        return mm_hash in self._cache

    @override
    def get_cached_item(self, mm_hash: str) -> MultiModalProcessorCacheInItem:
        cached_item = self._cache.peek(mm_hash)
        if cached_item is None:
            return None
        return self._settled(cached_item)

    @override
    def get_and_update_item(
        self,
        mm_item: MultiModalProcessorCacheInItem,
        mm_hash: str,
    ) -> MultiModalProcessorCacheOutItem:
        if (cached_item := self._cache.get(mm_hash)) is not None:
            return self._settled(cached_item)

        assert mm_item is not None, f"Expected a cached item for {mm_hash=}"
        item, prompt_updates = mm_item
        host_item, copy_done = self._to_host_item(item)
        self.cache_if_fits(
            self._cache, mm_hash, _HostItem(host_item, prompt_updates, copy_done)
        )
        return mm_item

    @override
    def touch_sender_cache_item(self, mm_hash: str) -> None:
        self._cache.touch(mm_hash)

    @override
    def clear_cache(self) -> None:
        self._cache.clear()

    @override
    def invalidate(self, mm_hash: str) -> None:
        self._cache.pop(mm_hash, None)

    @override
    def make_stats(self, *, delta: bool = False) -> CacheInfo:
        return self._cache.stat(delta=delta)

    def _to_host_item(
        self, item: MultiModalKwargsItem
    ) -> tuple[MultiModalKwargsItem, torch.Event | None]:
        """A copy of `item` in host memory, and the event of its copy."""
        leaves = [
            tensor for elem in item.values() for tensor in iter_tensors(elem.data)
        ]
        host_leaves, copy_done = self._to_host(leaves)
        host_leaves_iter = iter(host_leaves)
        return (
            MultiModalKwargsItem(
                {
                    key: _with_data(
                        elem, map_tensors(lambda _: next(host_leaves_iter), elem.data)
                    )
                    for key, elem in item.items()
                }
            ),
            copy_done,
        )

    @staticmethod
    def _settled(
        cached_item: _HostItem,
    ) -> tuple[MultiModalKwargsItem, Sequence["ResolvedPromptUpdate"]]:
        if cached_item.copy_done is not None:
            # A request for the same item can follow the one that cached it
            # before its copy is done.
            if not cached_item.copy_done.query():
                cached_item.copy_done.synchronize()
            cached_item.copy_done = None
        return cached_item.item, cached_item.prompt_updates


def _with_data(elem: "MultiModalFieldElem", data: object) -> "MultiModalFieldElem":
    """A copy of `elem` holding `data`."""
    return replace(elem, data=data)
