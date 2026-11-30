# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Image and video decoding on the GPU, admitted against the frontend budget.

These run on the GPU CI step: the module carries no `cpu_test` marker.
"""

import gc
import io

import cv2
import numpy as np
import pytest
import torch
from PIL import Image

from vllm.multimodal.gpu_ipc_memory import (
    MultiModalGPUMemoryPool,
    set_mm_gpu_ipc_pool,
)
from vllm.multimodal.image import decode_image_torchcodec, gpu_image_decoding_available
from vllm.multimodal.media import ImageMediaIO
from vllm.multimodal.video import VIDEO_LOADER_REGISTRY
from vllm.platforms import current_platform

pytestmark = [
    pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA"),
    pytest.mark.skipif(
        not gpu_image_decoding_available(), reason="Requires nvJPEG hardware decoding"
    ),
]

JPEG_WIDTH, JPEG_HEIGHT = 256, 192
JPEG_BYTES = JPEG_WIDTH * JPEG_HEIGHT * 3


def _jpeg() -> bytes:
    """A smooth gradient: unlike noise or hard edges, which the two JPEG
    decoders round differently, both decode it to within a few levels."""
    yy, xx = np.mgrid[0:JPEG_HEIGHT, 0:JPEG_WIDTH].astype(float)
    wave = 8 * np.sin(xx / 40.0) * np.cos(yy / 30.0)
    pixels = np.stack(
        [
            (xx / JPEG_WIDTH) * 255 + wave,
            (yy / JPEG_HEIGHT) * 255 - wave,
            ((xx + yy) / (JPEG_WIDTH + JPEG_HEIGHT)) * 255,
        ],
        -1,
    ).clip(0, 255)
    buffer = io.BytesIO()
    Image.fromarray(pixels.astype(np.uint8)).save(buffer, format="JPEG", quality=95)
    return buffer.getvalue()


@pytest.fixture
def resident_pool():
    """A resident pool of 1 MiB, restored to no gating afterwards."""
    pool = MultiModalGPUMemoryPool(total_bytes=1 << 20)
    set_mm_gpu_ipc_pool(pool)
    try:
        yield pool
    finally:
        set_mm_gpu_ipc_pool(None)


def test_nvjpeg_decode_is_close_to_libjpeg():
    """NvJPEG and libjpeg (CPU) round individual pixels differently, but a
    smooth image comes out the same: CHW uint8, same orientation, channels
    and pixel values within a few levels."""
    data = _jpeg()

    tensor = decode_image_torchcodec(data, device="cuda")
    assert tensor is not None

    assert tensor.is_cuda
    assert tensor.dtype == torch.uint8
    assert tuple(tensor.shape) == (3, JPEG_HEIGHT, JPEG_WIDTH)
    expected = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
    diff = np.abs(tensor.permute(1, 2, 0).cpu().numpy().astype(int) - expected)
    assert diff.mean() < 1.0
    assert diff.max() <= 16


def test_image_media_io_decodes_jpeg_on_gpu_within_budget(resident_pool):
    """A GPU-decoded image is charged to the resident pool for as long as it
    is alive."""
    result = ImageMediaIO(image_backend="torchcodec", device="cuda").load_bytes(_jpeg())

    assert result.media.is_cuda
    assert resident_pool.available_bytes == (1 << 20) - JPEG_BYTES

    del result
    gc.collect()
    assert resident_pool.available_bytes == 1 << 20


def test_image_media_io_decodes_on_host_when_budget_is_short(resident_pool):
    """The decoded image does not fit, so it is decoded on the CPU instead of
    taking GPU memory nobody reserved for it."""
    resident_pool._available = JPEG_BYTES - 1

    result = ImageMediaIO(image_backend="torchcodec", device="cuda").load_bytes(_jpeg())

    assert result.media.is_cpu
    assert resident_pool.available_bytes == JPEG_BYTES - 1


@pytest.fixture
def sample_video(tmp_path) -> bytes:
    path = tmp_path / "video.mp4"
    rng = np.random.default_rng(0)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 48))
    for _ in range(30):
        writer.write(rng.integers(0, 256, (48, 64, 3), dtype=np.uint8))
    writer.release()
    return path.read_bytes()


def test_torchcodec_video_stays_on_gpu_within_budget(resident_pool, sample_video):
    loader = VIDEO_LOADER_REGISTRY.load("opencv")

    frames, _ = loader.load_bytes(
        sample_video, num_frames=8, backend="torchcodec", device="cuda"
    )

    assert torch.is_tensor(frames) and frames.is_cuda
    assert resident_pool.available_bytes == (1 << 20) - frames.numel()

    del frames
    gc.collect()
    assert resident_pool.available_bytes == 1 << 20


def test_torchcodec_video_decodes_on_host_when_budget_is_short(
    resident_pool, sample_video
):
    resident_pool._available = 1024
    loader = VIDEO_LOADER_REGISTRY.load("opencv")

    frames, _ = loader.load_bytes(
        sample_video, num_frames=8, backend="torchcodec", device="cuda"
    )

    assert not torch.is_tensor(frames) or frames.is_cpu
    assert resident_pool.available_bytes == 1024
