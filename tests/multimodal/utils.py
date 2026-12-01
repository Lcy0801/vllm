# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import io
from types import SimpleNamespace

import cv2
import numpy as np
import numpy.typing as npt
import torch
from PIL import Image

from vllm.config.multimodal import MultiModalConfig
from vllm.multimodal.cache import MultiModalProcessorOnlyCache
from vllm.multimodal.inputs import (
    MultiModalFieldElem,
    MultiModalKwargsItem,
    MultiModalSharedField,
)
from vllm.multimodal.parse import MultiModalDataParser
from vllm.multimodal.processing import PreDecodeCacheLookup, ProcessorInputs


def random_image(rng: np.random.RandomState, min_wh: int, max_wh: int):
    w, h = rng.randint(min_wh, max_wh, size=(2,))
    arr = rng.randint(0, 255, size=(w, h, 3), dtype=np.uint8)
    return Image.fromarray(arr)


def random_video(
    rng: np.random.RandomState,
    min_frames: int,
    max_frames: int,
    min_wh: int,
    max_wh: int,
):
    num_frames = rng.randint(min_frames, max_frames)
    w, h = rng.randint(min_wh, max_wh, size=(2,))
    return rng.randint(0, 255, size=(num_frames, w, h, 3), dtype=np.uint8)


def random_audio(
    rng: np.random.RandomState,
    min_len: int,
    max_len: int,
    sr: int,
):
    audio_len = rng.randint(min_len, max_len)
    return rng.rand(audio_len), sr


def create_video_from_image(
    image_path: str,
    video_path: str,
    num_frames: int = 10,
    fps: float = 1.0,
    is_color: bool = True,
    fourcc: str = "mp4v",
):
    image = cv2.imread(image_path)
    if not is_color:
        # Convert to grayscale if is_color is False
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        height, width = image.shape
    else:
        height, width, _ = image.shape

    video_writer = cv2.VideoWriter(
        video_path,
        cv2.VideoWriter_fourcc(*fourcc),
        fps,
        (width, height),
        isColor=is_color,
    )

    for _ in range(num_frames):
        video_writer.write(image)

    video_writer.release()
    return video_path


def create_long_gop_video(
    num_frames: int = 50,
    fps: int = 30,
    width: int = 64,
    height: int = 64,
    gop_size: int | None = None,
) -> bytes:
    """Encode an H.264 clip with one keyframe and green-channel = frame index.

    The marker lets a test recover which frame the decoder actually returned,
    independent of any metadata label.
    """
    import av

    gop_size = gop_size or num_frames
    buf = io.BytesIO()
    with av.open(buf, mode="w", format="mp4") as container:
        stream = container.add_stream("h264", rate=fps)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        stream.codec_context.gop_size = gop_size
        stream.codec_context.max_b_frames = 0
        stream.codec_context.options = {
            "x264-params": (f"scenecut=0:keyint={gop_size}:min-keyint={gop_size}")
        }
        for i in range(num_frames):
            img = np.zeros((height, width, 3), dtype=np.uint8)
            img[:, :, 1] = i % 256
            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return buf.getvalue()


def create_live_webm_video(
    num_frames: int = 20,
    fps: int = 10,
    width: int = 64,
    height: int = 64,
) -> bytes:
    """Encode a WebM stream without container duration or frame-count metadata.

    The `live` muxing option mimics writing to a pipe: the Segment size is
    unknown and no Duration or Cues elements are written, so decoder backends
    cannot learn the frame count from the header.
    """
    import av

    buf = io.BytesIO()
    with av.open(buf, mode="w", format="webm", options={"live": "1"}) as container:
        stream = container.add_stream("libvpx", rate=fps)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        for i in range(num_frames):
            img = np.zeros((height, width, 3), dtype=np.uint8)
            img[:, :, 1] = i % 256
            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return buf.getvalue()


def create_raw_h264_video(
    num_frames: int = 20,
    fps: int = 25,
    width: int = 64,
    height: int = 64,
) -> bytes:
    """Encode a raw H.264 Annex B elementary stream (no container metadata)."""
    import av

    buf = io.BytesIO()
    with av.open(buf, mode="w", format="h264") as container:
        stream = container.add_stream("h264", rate=fps)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        for i in range(num_frames):
            img = np.zeros((height, width, 3), dtype=np.uint8)
            img[:, :, 1] = i % 256
            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return buf.getvalue()


def create_edit_list_trimmed_video(
    num_frames: int = 90,
    trim_start_frame: int = 60,
    fps: int = 30,
) -> tuple[bytes, int]:
    """Stream-copy-cut a long-GOP clip so an mp4 edit list hides the lead-in.

    Remuxes the tail of a single-keyframe clip without re-encoding, rebasing
    timestamps at `trim_start_frame`: the lead-in packets are still needed
    to decode, so they stay in the file at negative pts and the muxer records
    an edit list. The header sample count stays `num_frames` while only the
    trailing frames are presentable — the shape produced by lossless trims
    (e.g. `ffmpeg -ss ... -c copy`). Returns (video_bytes, visible_frames).
    """
    import av

    src = create_long_gop_video(num_frames=num_frames, fps=fps)
    buf = io.BytesIO()
    with (
        av.open(io.BytesIO(src)) as source,
        av.open(buf, mode="w", format="mp4") as out,
    ):
        in_stream = source.streams.video[0]
        out_stream = out.add_stream_from_template(in_stream)
        start_pts = round(trim_start_frame / fps / in_stream.time_base)
        for packet in source.demux(in_stream):
            if packet.pts is None or packet.dts is None:
                continue
            packet.pts -= start_pts
            packet.dts -= start_pts
            packet.stream = out_stream
            out.mux(packet)
    return buf.getvalue(), num_frames - trim_start_frame


def cosine_similarity(A: npt.NDArray, B: npt.NDArray, axis: int = -1) -> npt.NDArray:
    """Compute cosine similarity between two vectors."""
    return np.sum(A * B, axis=axis) / (
        np.linalg.norm(A, axis=axis) * np.linalg.norm(B, axis=axis)
    )


def normalize_image(image: npt.NDArray) -> npt.NDArray:
    """Normalize image to [0, 1] range."""
    return image.astype(np.float32) / 255.0


MODEL_ID = "test-model"


def processor_cache_key(modality: str, item: object, **hash_factors) -> str:
    """The key the processor derives for `item` of `modality`."""
    inputs = ProcessorInputs(
        [],
        MultiModalDataParser().parse_mm_data({modality: [item]}),
        hf_processor_mm_kwargs=hash_factors.get("mm_processor_kwargs") or {},
        media_io_kwargs=hash_factors.get("media_io_kwargs") or {},
    )
    return inputs.get_mm_hashes(MODEL_ID, "blake3")[modality][0]


def lookup_caching(
    modality: str,
    item: object,
    **hash_factors,
) -> tuple[PreDecodeCacheLookup, MultiModalProcessorOnlyCache]:
    """A processor cache that holds `item`, and a lookup of it by encoded
    bytes."""
    cache = MultiModalProcessorOnlyCache(
        SimpleNamespace(
            get_multimodal_config=lambda: MultiModalConfig(mm_processor_cache_gb=1)
        )
    )
    processed = MultiModalKwargsItem(
        {
            "pixel_values": MultiModalFieldElem(
                data=torch.zeros(16, dtype=torch.int8),
                field=MultiModalSharedField(batch_size=1),
            )
        }
    )
    cache.get_and_update_item(
        (processed, []), processor_cache_key(modality, item, **hash_factors)
    )
    return (
        PreDecodeCacheLookup(
            cache=cache,
            model_id=MODEL_ID,
            hash_algorithm="blake3",
            media_io_kwargs=hash_factors.get("media_io_kwargs") or {},
            mm_processor_kwargs=hash_factors.get("mm_processor_kwargs") or {},
        ),
        cache,
    )
