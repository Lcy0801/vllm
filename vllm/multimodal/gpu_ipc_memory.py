# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Admission control for frontend GPU-side multimodal work.

When multimodal media is decoded or processed on the GPU in the API-server
(frontend) process, its buffers compete for the same device memory that the
engine reserves for weights, activations, and the KV cache. To keep the
frontend's GPU usage within a sequestered budget (see
`MultiModalConfig.mm_ipc_gpu_memory_gb`), GPU-side paths acquire the number of
bytes they need from process-global `MultiModalGPUMemoryPool`s before
allocating on the device and release them once the device memory is freed.

The budget is split into two pools when the processor runs on the accelerator:

* The resident pool backs buffers that outlive a single stage: decoded media
  waiting for its turn to be processed, and processor output that the engine
  holds until the request finishes. Every in-flight request shares it.
* The work pool backs the transient peak of one HF processor call. Processor
  calls are serialized on a single thread, so they never overlap.

Each pool is a simple byte-counting semaphore: `acquire` blocks until enough
budget is free, so concurrent requests serialize rather than oversubscribe
the GPU. Paths that serve a request use `try_acquire` instead and take the CPU
path when it returns `None`, so one large request can neither stall the others
nor fail. The pools live only in the frontend process; the engine carves the
matching amount out of its KV-cache budget so the headroom physically exists.
"""

import contextlib
import threading
import weakref
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, TypeVar, cast

import torch

from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.mem_constants import GiB_bytes
from vllm.utils.mem_utils import format_gib

if TYPE_CHECKING:
    from vllm.config.multimodal import MultiModalConfig
    from vllm.multimodal.inputs import MultiModalFieldElem, MultiModalKwargsItem

logger = init_logger(__name__)

RESIDENT_POOL_FRACTION = 0.5
"""Share of the frontend budget given to the resident pool when the processor
runs on the accelerator; the work pool gets the rest."""

MM_PROCESSOR_WORK_MULTIPLIER = 25
"""Upper bound on the peak device memory of one processor call, as a multiple
of the decoded bytes it is given. Measured on an H200 with the Qwen2.5-VL and
Qwen3-VL processors: 14x for a single image, 23x for a request with several
images, whose float intermediates are all alive at once."""

_MMKwargs = TypeVar(
    "_MMKwargs", bound=Mapping[str, Sequence["MultiModalKwargsItem | None"]]
)


class MultiModalGPUMemoryLease:
    """A handle for bytes acquired from a `MultiModalGPUMemoryPool`.

    Releasing is idempotent and the lease doubles as a context manager so the
    budget is returned even if the decode raises. A lease that is simply
    dropped also returns its bytes when it is garbage-collected, so a release
    missed on an error path cannot drain the pool; to keep bytes reserved,
    hold on to the lease.
    """

    def __init__(self, pool: "MultiModalGPUMemoryPool", lease_id: int, nbytes: int):
        self.lease_id = lease_id
        self.nbytes = nbytes
        self._pool = pool

    def release(self) -> None:
        self._pool._release(self)

    def __del__(self) -> None:
        # The pool may already be torn down at interpreter exit.
        with contextlib.suppress(Exception):
            self.release()

    def __enter__(self) -> "MultiModalGPUMemoryLease":
        return self

    def __exit__(self, *exc_info) -> None:
        self.release()


class MultiModalGPUMemoryPool:
    """Byte-counting semaphore for frontend GPU multimodal memory.

    Thread-safe in both directions: `acquire` (blocking) and `release` are
    typically called from the renderer's multimodal executor threads.
    """

    def __init__(self, total_bytes: int):
        if total_bytes <= 0:
            raise ValueError(f"total_bytes must be positive, got {total_bytes}")
        self._total_bytes = total_bytes
        self._available = total_bytes
        self._cond = threading.Condition()
        self._next_lease_id = 0
        # Outstanding lease ids, so a double release is a no-op.
        self._outstanding: set[int] = set()

    @property
    def total_bytes(self) -> int:
        return self._total_bytes

    @property
    def available_bytes(self) -> int:
        with self._cond:
            return self._available

    def acquire(self, nbytes: int) -> MultiModalGPUMemoryLease:
        """Reserve `nbytes`, blocking until that much budget is free.

        Raises `ValueError` if `nbytes` exceeds the pool's total capacity,
        since such a request could never be satisfied.
        """
        if nbytes < 0:
            raise ValueError(f"Cannot acquire negative bytes: {nbytes}")
        if nbytes > self._total_bytes:
            raise ValueError(
                f"Multimodal GPU decode requested {nbytes} bytes, which exceeds "
                f"the total pool size of {self._total_bytes} bytes. Increase "
                f"--mm-ipc-gpu-memory-gb or reduce the multimodal input size."
            )
        with self._cond:
            while self._available < nbytes:
                self._cond.wait()
            return self._take(nbytes)

    def try_acquire(self, nbytes: int) -> MultiModalGPUMemoryLease | None:
        """Reserve `nbytes` without blocking, or return `None` if it is not free.

        A request for more than the pool's total capacity also returns `None`,
        so the caller can take the CPU path rather than fail.
        """
        if nbytes < 0:
            raise ValueError(f"Cannot acquire negative bytes: {nbytes}")
        with self._cond:
            if nbytes > self._available:
                return None
            return self._take(nbytes)

    def _take(self, nbytes: int) -> MultiModalGPUMemoryLease:
        # Caller holds `_cond` and has checked that `nbytes` is available.
        self._available -= nbytes
        lease_id = self._next_lease_id
        self._next_lease_id += 1
        self._outstanding.add(lease_id)
        return MultiModalGPUMemoryLease(self, lease_id, nbytes)

    def _release(self, lease: MultiModalGPUMemoryLease) -> None:
        with self._cond:
            if lease.lease_id not in self._outstanding:
                # Already released — idempotent.
                return
            self._outstanding.discard(lease.lease_id)
            self._available += lease.nbytes
            self._cond.notify_all()


_GLOBAL_POOL: MultiModalGPUMemoryPool | None = None
_WORK_POOL: MultiModalGPUMemoryPool | None = None

_inflight_leases: dict[str, list[MultiModalGPUMemoryLease]] = {}
_inflight_lock = threading.Lock()


def set_mm_gpu_ipc_pool(
    pool: MultiModalGPUMemoryPool | None,
    work_pool: MultiModalGPUMemoryPool | None = None,
) -> None:
    """Install the process-global pools (frontend process only)."""
    global _GLOBAL_POOL, _WORK_POOL
    _GLOBAL_POOL = pool
    _WORK_POOL = work_pool


def get_mm_gpu_ipc_pool() -> MultiModalGPUMemoryPool | None:
    """Return the process-global resident pool, or `None` when disabled."""
    return _GLOBAL_POOL


def get_mm_gpu_work_pool() -> MultiModalGPUMemoryPool | None:
    """Return the process-global work pool, or `None` when there is no
    processor running on the accelerator."""
    return _WORK_POOL


def maybe_init_mm_gpu_ipc_pool(
    mm_ipc_gpu_memory_gb: float,
    api_process_count: int = 1,
    *,
    needs_work_pool: bool = False,
) -> MultiModalGPUMemoryPool | None:
    """Create and install the global pools from the configured GiB budget.

    Returns the resident pool (the one decode paths acquire from), or `None`
    when the budget is 0 (which leaves gating disabled). When multiple
    API-server processes share one engine, each process gets an equal slice of
    the user-provided frontend budget.

    Args:
        mm_ipc_gpu_memory_gb: Total frontend budget shared by all API-server
            processes.
        api_process_count: Number of API-server processes sharing the budget.
        needs_work_pool: Whether the processor runs on the accelerator, in
            which case `RESIDENT_POOL_FRACTION` of the slice is kept for
            resident buffers and the rest backs the processor's transient peak.
            Otherwise the whole slice is the resident pool.

    Raises:
        ValueError: If `api_process_count` is not positive.

    """
    if mm_ipc_gpu_memory_gb <= 0:
        set_mm_gpu_ipc_pool(None)
        return None
    if api_process_count <= 0:
        raise ValueError(f"api_process_count must be positive, got {api_process_count}")
    total_bytes = int(mm_ipc_gpu_memory_gb * GiB_bytes) // api_process_count
    if needs_work_pool:
        resident_bytes = max(1, int(total_bytes * RESIDENT_POOL_FRACTION))
    else:
        resident_bytes = total_bytes
    work_bytes = max(1, total_bytes - resident_bytes)

    pool = MultiModalGPUMemoryPool(resident_bytes)
    work_pool = MultiModalGPUMemoryPool(work_bytes) if needs_work_pool else None
    set_mm_gpu_ipc_pool(pool, work_pool)
    logger.info(
        "Initialized multimodal GPU IPC memory pool with %d bytes of resident "
        "budget and %d bytes of processor work budget for this API process "
        "(%.2f GiB total budget across %d API process(es)).",
        resident_bytes,
        work_bytes if needs_work_pool else 0,
        mm_ipc_gpu_memory_gb,
        api_process_count,
    )
    return pool


def bind_lease_to_tensor(
    lease: MultiModalGPUMemoryLease, tensor: "torch.Tensor"
) -> None:
    """Release `lease` once `tensor` is garbage-collected."""
    weakref.finalize(tensor, lease.release)


def device_bytes(nested: object) -> int:
    """Size in bytes of the device memory held by the tensors under `nested`,
    counting each storage once even when several tensors view it."""
    storages: dict[int, int] = {}
    _collect_device_storages(nested, storages)
    return sum(storages.values())


def _collect_device_storages(nested: object, storages: dict[int, int]) -> None:
    if isinstance(nested, torch.Tensor):
        if not nested.is_cpu:
            storage = nested.untyped_storage()
            storages[storage.data_ptr()] = storage.nbytes()
    elif isinstance(nested, Mapping):
        for value in nested.values():
            _collect_device_storages(value, storages)
    elif isinstance(nested, (list, tuple)):
        for item in nested:
            _collect_device_storages(item, storages)


def iter_tensors(nested: object) -> Iterator[torch.Tensor]:
    """Yield the tensors under `nested`, across any nesting of mappings,
    lists and tuples."""
    if isinstance(nested, torch.Tensor):
        yield nested
    elif isinstance(nested, Mapping):
        for value in nested.values():
            yield from iter_tensors(value)
    elif isinstance(nested, (list, tuple)):
        for item in nested:
            yield from iter_tensors(item)


def map_tensors(fn: Callable[[torch.Tensor], torch.Tensor], nested: object) -> object:
    """Apply `fn` to every tensor under `nested`, preserving the nesting of
    mappings, lists and tuples."""
    if isinstance(nested, torch.Tensor):
        return fn(nested)
    if isinstance(nested, Mapping):
        return {key: map_tensors(fn, value) for key, value in nested.items()}
    if isinstance(nested, list):
        return [map_tensors(fn, item) for item in nested]
    if isinstance(nested, tuple):
        return tuple(map_tensors(fn, item) for item in nested)
    return nested


def move_tensors_to_host(nested: object) -> object:
    """Copy the device tensors under `nested` to host memory."""
    return map_tensors(lambda t: t if t.is_cpu else t.cpu(), nested)


_COPY_STREAM: torch.cuda.Stream | None = None


def copy_tensors_to_pinned(
    tensors: Sequence[torch.Tensor],
) -> tuple[list[torch.Tensor], torch.cuda.Event | None]:
    """Copy the device tensors among `tensors` into pinned host memory without
    waiting for the copy.

    The copy runs on a stream of its own, so the calling thread returns at
    once and the compute streams are not held up. The source tensors are
    registered with that stream, which keeps their memory from being reused
    before the copy has read it.

    Returns:
        The host counterparts of `tensors`, in order: a pinned copy for each
        device tensor and the tensor itself for each host tensor, and the
        event that fires once every copy has completed, or `None` when there
        was nothing to copy.

    """
    sources = [t for t in tensors if not t.is_cpu]
    if not sources:
        return list(tensors), None
    if not current_platform.is_cuda():
        return [t if t.is_cpu else t.cpu() for t in tensors], None

    stream = _get_copy_stream()
    stream.wait_stream(torch.cuda.current_stream(sources[0].device))
    with torch.cuda.stream(stream):

        def to_pinned(tensor: torch.Tensor) -> torch.Tensor:
            if tensor.is_cpu:
                return tensor
            host = torch.empty_like(tensor, device="cpu", pin_memory=True)
            return host.copy_(tensor, non_blocking=True)

        host = [to_pinned(t) for t in tensors]
        for source in sources:
            source.record_stream(stream)
        done = stream.record_event()
    return host, done


def _get_copy_stream() -> torch.cuda.Stream:
    """The stream carrying the cache's device-to-host copies, created on
    first use."""
    global _COPY_STREAM
    if _COPY_STREAM is None:
        _COPY_STREAM = torch.cuda.Stream()
    return _COPY_STREAM


def _elems(mm_kwargs: Mapping[str, Sequence["MultiModalKwargsItem | None"]]):
    return [
        elem
        for items in mm_kwargs.values()
        if items
        for item in items
        if item is not None
        for elem in item.values()
    ]


def _map_elems(
    mm_kwargs: _MMKwargs,
    fn: Callable[["MultiModalFieldElem"], "MultiModalFieldElem"],
) -> _MMKwargs:
    """New kwargs whose items hold `fn(elem)` for every element. The original
    items, which an entry of the processor cache may share, are left alone."""
    from vllm.multimodal.inputs import MultiModalKwargsItem

    return cast(
        _MMKwargs,
        {
            modality: [
                None
                if item is None
                else MultiModalKwargsItem({key: fn(elem) for key, elem in item.items()})
                for item in items
            ]
            for modality, items in mm_kwargs.items()
        },
    )


def lease_inflight_mm_kwargs(
    mm_kwargs: _MMKwargs,
    *,
    promote: bool = False,
) -> tuple[MultiModalGPUMemoryLease | None, _MMKwargs]:
    """Charge the device tensors in processed multimodal data to the resident
    pool, for as long as the engine holds on to them.

    When the budget is short, the tensors are copied to host memory instead so
    the engine uploads them. That keeps the GPU preprocessing but gives up the
    zero-copy hand-over. The copy is made in new items so that entries of the
    processor cache, which may share these items, are left untouched.

    Args:
        mm_kwargs: The processed multimodal data handed to the engine.
        promote: Whether host tensors that the model reads on the device, such
            as entries served from a processor cache in host memory, should be
            uploaded here and charged like any other device tensor. Doing it
            here keeps the zero-copy hand-over to the engine, which would
            otherwise copy the tensors into shared memory on its own. The
            upload waits for the copy, since the engine, in another process,
            reads the tensor without being able to wait for this process.

    Returns:
        The lease to hold until the request finishes, and the kwargs to hand to
        the engine. The lease is `None` when there is nothing to hold: no
        device tensors, no resident pool, or the tensors were moved to host.

    """
    pool = get_mm_gpu_ipc_pool()
    if pool is None:
        return None, mm_kwargs

    elems = _elems(mm_kwargs)
    nbytes = sum(device_bytes(elem.data) for elem in elems)
    uploads = [
        elem
        for elem in elems
        if promote
        and not elem.field.keep_on_cpu
        and any(t.is_cpu for t in iter_tensors(elem.data))
    ]
    nbytes += sum(
        t.nbytes for elem in uploads for t in iter_tensors(elem.data) if t.is_cpu
    )
    if nbytes == 0:
        return None, mm_kwargs

    lease = pool.try_acquire(nbytes)
    if lease is not None:
        if uploads:
            mm_kwargs = _map_elems(mm_kwargs, _upload_elem)
        return lease, mm_kwargs

    note_mm_gpu_fallback(
        "in-flight",
        f"needs {nbytes} bytes to keep the processed media on the GPU, "
        f"{pool.available_bytes} of {pool.total_bytes} free",
    )
    # Host tensors are copied too: a processor cache entry that reached the
    # engine would have its storage moved into shared memory on the way.
    return None, _map_elems(mm_kwargs, _private_host_elem)


def _upload_elem(elem: "MultiModalFieldElem") -> "MultiModalFieldElem":
    # The copy waits for the upload: the engine reads the tensor in another
    # process, which cannot wait for this one's stream.
    if elem.field.keep_on_cpu:
        return elem
    return replace(
        elem, data=map_tensors(lambda t: t if not t.is_cpu else t.to("cuda"), elem.data)
    )


def _private_host_elem(elem: "MultiModalFieldElem") -> "MultiModalFieldElem":
    return replace(
        elem,
        data=map_tensors(lambda t: t.cpu() if not t.is_cpu else t.clone(), elem.data),
    )


def register_inflight_lease(request_id: str, lease: MultiModalGPUMemoryLease) -> None:
    """Hold `lease` until the engine finishes `request_id`.

    Streaming-input requests register one lease per chunk.
    """
    with _inflight_lock:
        _inflight_leases.setdefault(request_id, []).append(lease)


def release_inflight_leases(request_id: str) -> None:
    """Release every lease held for `request_id`; a no-op if there is none."""
    if not _inflight_leases:
        return
    with _inflight_lock:
        leases = _inflight_leases.pop(request_id, None)
    for lease in leases or ():
        lease.release()


def release_all_inflight_leases() -> None:
    """Release every held lease, for when the engine can no longer finish them."""
    with _inflight_lock:
        pending = [lease for leases in _inflight_leases.values() for lease in leases]
        _inflight_leases.clear()
    for lease in pending:
        lease.release()


def note_mm_gpu_fallback(stage: str, detail: str) -> None:
    """Report that `stage` of a request took the CPU path because the frontend
    GPU budget was short. This only affects performance."""
    logger.debug("Multimodal %s used the CPU path: %s", stage, detail)
    logger.warning_once(
        "Multimodal %s used the CPU path because the frontend GPU budget "
        "(--mm-ipc-gpu-memory-gb) could not cover it. This only affects "
        "performance; raise the budget if it happens often.",
        stage,
    )


def reserve_mm_ipc_gpu_memory(
    available_kv_cache_memory_bytes: int,
    mm_config: "MultiModalConfig | None",
    api_process_count: int = 1,
) -> int:
    """Return KV-cache memory remaining after frontend multimodal reservations.

    The reservation covers:

    * The total `mm_ipc_gpu_memory_gb` budget for transient decoded-frame
      buffers. This budget is divided among API processes, so it is not
      multiplied by `api_process_count`.
    * For GPU frontend work (decoding or the processor on the GPU), a fixed
      upper bound for each API process's CUDA context and retained decoder
      surfaces. The PyNvVideoCodec surface reservation scales with its
      configured `hw_decoders` value, and the entire decoder reservation scales
      with `api_process_count` because these resources are not shared between
      processes.

    Args:
        available_kv_cache_memory_bytes: KV-cache capacity before reserving
            memory for frontend multimodal processing.
        mm_config: Multimodal configuration, or `None` when multimodal
            processing is disabled.
        api_process_count: Number of frontend API processes sharing the GPU.
            Values below one are treated as one.

    Returns:
        KV-cache capacity after subtracting the frontend reservation.

    Raises:
        ValueError: If the reservation leaves no memory for the KV cache.

    """
    if mm_config is None:
        return available_kv_cache_memory_bytes

    from vllm import envs
    from vllm.multimodal.video_decoders import (
        PYNVVIDEOCODEC_DEFAULT_HW_DECODERS,
        PYNVVIDEOCODEC_VIDEO_BACKEND,
    )
    from vllm.multimodal.video_decoders.pynvvideocodec import (
        PYNVVIDEOCODEC_CUDA_CONTEXT_BYTES,
        PYNVVIDEOCODEC_DECODER_GPU_MEMORY_BYTES,
        get_pynvvideocodec_decoder_gpu_memory_bytes,
        validate_pynvvideocodec_hw_decoders,
    )

    raw_frame_reserved_bytes = int(mm_config.mm_ipc_gpu_memory_gb * GiB_bytes)
    # Each API server process runs its own decoder surfaces and NVDEC/CUVID CUDA
    # context on the GPU, outside the worker memory pool. Reserve that footprint
    # per process so gpu_memory_utilization bounds total GPU usage across them.
    num_api_servers = max(1, api_process_count)
    video_kwargs = mm_config.media_io_kwargs.get("video", {})
    video_loader_backend = (
        video_kwargs.get("video_backend") or envs.VLLM_VIDEO_LOADER_BACKEND
    )
    codec_backend = video_kwargs.get("backend")
    uses_pynvvideocodec = (
        video_loader_backend == PYNVVIDEOCODEC_VIDEO_BACKEND
        or codec_backend == PYNVVIDEOCODEC_VIDEO_BACKEND
    )
    hw_decoders = (
        validate_pynvvideocodec_hw_decoders(
            video_kwargs.get("hw_decoders", PYNVVIDEOCODEC_DEFAULT_HW_DECODERS)
        )
        if uses_pynvvideocodec
        else 1
    )
    decoder_bytes = (
        get_pynvvideocodec_decoder_gpu_memory_bytes(
            video_kwargs.get("max_width"), video_kwargs.get("max_height")
        )
        if uses_pynvvideocodec
        else PYNVVIDEOCODEC_DECODER_GPU_MEMORY_BYTES
    )
    per_server_decoder_bytes = (
        decoder_bytes * hw_decoders + PYNVVIDEOCODEC_CUDA_CONTEXT_BYTES
    )
    decoder_reserved_bytes = (
        num_api_servers * per_server_decoder_bytes
        if mm_config.use_gpu_frontend()
        else 0
    )
    reserved_bytes = raw_frame_reserved_bytes + decoder_reserved_bytes
    if reserved_bytes <= 0:
        return available_kv_cache_memory_bytes

    remaining = available_kv_cache_memory_bytes - reserved_bytes
    if remaining <= 0:
        raise ValueError(
            f"frontend multimodal GPU decoding reserves "
            f"{format_gib(reserved_bytes)} GiB "
            f"({format_gib(raw_frame_reserved_bytes)} GiB raw-frame budget, "
            f"{format_gib(decoder_reserved_bytes)} GiB decoder cache budget), "
            f"but only {format_gib(available_kv_cache_memory_bytes)} GiB is "
            "available for the KV cache. Reduce mm_ipc_gpu_memory_gb or "
            "hw_decoders, use a different video backend, or increase "
            "gpu_memory_utilization."
        )
    logger.info_once(
        "Reserving %s GiB of GPU memory for frontend multimodal decoding "
        "(%s GiB raw-frame semaphore budget, %s GiB decoder+CUDA-context "
        "across %d API server(s) @ %s GiB/server); "
        "KV cache memory reduced to %s GiB.",
        format_gib(reserved_bytes),
        format_gib(raw_frame_reserved_bytes),
        format_gib(decoder_reserved_bytes),
        num_api_servers,
        format_gib(per_server_decoder_bytes),
        format_gib(remaining),
    )
    return remaining
