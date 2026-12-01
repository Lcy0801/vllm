# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from pathlib import Path

import pytest

from vllm.assets.image import ImageAsset
from vllm.assets.video import VideoAsset
from vllm.config import ModelConfig, VllmConfig
from vllm.multimodal.media import ImageMediaIO, VideoMediaIO
from vllm.multimodal.utils import encode_image_url, encode_video_url
from vllm.renderers.chat_utils import ChatCompletionMessageParam
from vllm.renderers.hf import HfRenderer
from vllm.renderers.params import ChatParams
from vllm.tokenizers.registry import cached_tokenizer_from_config

pytestmark = pytest.mark.cpu_test

video_data_url = encode_video_url(VideoAsset("baby_reading").np_ndarrays)

DEFAULT_MEDIA_IO_KWARGS = {"video": {"num_frames": 32}}
DEFAULT_MM_PROCESSOR_KWARGS = {"videos_kwargs": {"do_resize": True}}


def _build_video_renderer() -> HfRenderer:
    model_config = ModelConfig(
        model="llava-hf/llava-onevision-qwen2-0.5b-ov-hf",
        max_model_len=4096,
        mm_processor_cache_gb=4.0,
    )

    return HfRenderer(
        VllmConfig(model_config=model_config),
        cached_tokenizer_from_config(model_config),
    )


def _get_message_hash(
    renderer: HfRenderer,
    messages: list[ChatCompletionMessageParam],
    media_io_kwargs: dict | None = None,
    mm_processor_kwargs: dict | None = None,
) -> str:
    media_io_kwargs = media_io_kwargs or DEFAULT_MEDIA_IO_KWARGS
    mm_processor_kwargs = mm_processor_kwargs or DEFAULT_MM_PROCESSOR_KWARGS
    _, inputs = renderer.render_chat(
        [messages],
        ChatParams(
            media_io_kwargs=media_io_kwargs,
            mm_processor_kwargs=mm_processor_kwargs,
        ),
        prompt_extras={"mm_processor_kwargs": mm_processor_kwargs},
    )

    return inputs[0]["mm_hashes"]["video"][0]


def _video_chat_messages(client_uuid: str) -> list[ChatCompletionMessageParam]:
    return [
        {
            "role": "user",
            "content": [
                {
                    "type": "video_url",
                    "video_url": {"url": video_data_url},
                    "uuid": client_uuid,
                },
                {"type": "text", "text": "Describe the video."},
            ],
        }
    ]


def test_mm_hash_includes_uuid_and_processing_kwargs():
    renderer = _build_video_renderer()
    messages = _video_chat_messages(video_data_url)

    base_hash = _get_message_hash(renderer, messages)
    media_io_hash = _get_message_hash(
        renderer,
        messages,
        media_io_kwargs={"video": {"num_frames": 4}},
    )
    uuid_hash = _get_message_hash(
        renderer,
        _video_chat_messages("different-video-uuid"),
    )
    mm_processor_hash = _get_message_hash(
        renderer,
        messages,
        mm_processor_kwargs={"videos_kwargs": {"do_resize": False}},
    )

    assert base_hash != media_io_hash
    assert base_hash != uuid_hash
    assert base_hash != mm_processor_hash


def test_render_chat_skips_decoding_a_cached_image(monkeypatch):
    """The second request for an image finds it in the processor cache before
    decoding, and is served with the hash of the first."""
    renderer = _build_video_renderer()
    image_url = encode_image_url(ImageAsset("cherry_blossom").pil_image)
    messages: list[ChatCompletionMessageParam] = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": image_url}},
                {"type": "text", "text": "What is in this image?"},
            ],
        }
    ]
    decodes = []
    decode = ImageMediaIO._decode

    def counting_decode(self, image, data):
        decodes.append(data)
        return decode(self, image, data)

    monkeypatch.setattr(ImageMediaIO, "_decode", counting_decode)

    _, first = renderer.render_chat([messages], ChatParams())
    assert len(decodes) == 1

    _, second = renderer.render_chat([messages], ChatParams())

    assert len(decodes) == 1
    assert second[0]["mm_hashes"] == first[0]["mm_hashes"]
    assert renderer.mm_processor_cache is not None
    assert renderer.mm_processor_cache.make_stats().hits == 1


@pytest.mark.parametrize(
    "model",
    ["llava-hf/llava-onevision-qwen2-0.5b-ov-hf", "Qwen/Qwen2.5-VL-3B-Instruct"],
)
def test_render_chat_skips_decoding_a_cached_video(monkeypatch, model):
    """The second request for a video finds it in the processor cache before
    decoding, whether or not the model needs the metadata of the video."""
    video_path = Path(VideoAsset("baby_reading").video_path)
    model_config = ModelConfig(
        model=model,
        max_model_len=8192,
        mm_processor_cache_gb=4.0,
        # The asset is a symlink into the blob store of the HF cache.
        allowed_local_media_path=str(video_path.resolve().parent),
    )
    renderer = HfRenderer(
        VllmConfig(model_config=model_config),
        cached_tokenizer_from_config(model_config),
    )
    messages: list[ChatCompletionMessageParam] = [
        {
            "role": "user",
            "content": [
                {"type": "video_url", "video_url": {"url": video_path.as_uri()}},
                {"type": "text", "text": "Describe the video."},
            ],
        }
    ]
    params = ChatParams(media_io_kwargs={"video": {"num_frames": 4}})
    decodes = []
    decode = VideoMediaIO._decode_bytes

    def counting_decode(self, data):
        decodes.append(data)
        return decode(self, data)

    monkeypatch.setattr(VideoMediaIO, "_decode_bytes", counting_decode)

    _, first = renderer.render_chat([messages], params)
    assert len(decodes) == 1

    _, second = renderer.render_chat([messages], params)

    assert len(decodes) == 1
    assert second[0]["mm_hashes"] == first[0]["mm_hashes"]
    assert second[0]["prompt_token_ids"] == first[0]["prompt_token_ids"]
    assert renderer.mm_processor_cache is not None
    assert renderer.mm_processor_cache.make_stats().hits == 1
