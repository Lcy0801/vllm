# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import logging

import pytest
import regex as re

from tests.entrypoints.multimodal.conftest import TEST_IMAGE_ASSETS
from vllm import LLM, SamplingParams
from vllm.multimodal.cache import PinnedHostProcessorCache
from vllm.multimodal.gpu_ipc_memory import iter_tensors
from vllm.multimodal.media import ImageMediaIO
from vllm.platforms import current_platform
from vllm.renderers.chat_utils import ChatCompletionMessageParam
from vllm.v1.metrics import loggers as stat_loggers
from vllm.v1.metrics.reader import Counter, Metric


def _make_messages(image_url: str) -> list[ChatCompletionMessageParam]:
    return [
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": image_url},
                },
            ],
        }
    ]


def _get_counter_value(metrics: list[Metric], name: str):
    metric = next(m for m in metrics if m.name == name)
    assert isinstance(metric, Counter)
    return metric.value


def _get_mm_cache_stats(metrics: list[Metric]):
    mm_cache_queries = _get_counter_value(metrics, "vllm:mm_cache_queries")
    mm_cache_hits = _get_counter_value(metrics, "vllm:mm_cache_hits")

    return mm_cache_queries, mm_cache_hits


def _get_mm_cache_log(llm: LLM, caplog_vllm: pytest.LogCaptureFixture) -> float:
    caplog_vllm.clear()
    with caplog_vllm.at_level(logging.INFO, logger=stat_loggers.__name__):
        llm.llm_engine.do_log_stats()

    assert len(caplog_vllm.records) == 1
    msg = caplog_vllm.records[0].getMessage()

    assert "MM cache hit rate" in msg
    match = re.search(r"MM cache hit rate: ([0-9.]+)%", msg)
    assert match is not None
    return float(match.group(1))


@pytest.fixture
def image_decodes(monkeypatch) -> list[bytes]:
    """The bytes of every image whose pixels the frontend decodes."""
    decodes = []
    decode = ImageMediaIO._decode

    def counting_decode(self, image, data):
        decodes.append(data)
        return decode(self, image, data)

    monkeypatch.setattr(ImageMediaIO, "_decode", counting_decode)
    return decodes


@pytest.mark.parametrize("image_urls", [TEST_IMAGE_ASSETS[:2]], indirect=True)
@pytest.mark.parametrize("mm_processor_cache_type", ["lru", "shm"])
def test_mm_cache_stats(
    num_gpus_available,
    image_urls,
    mm_processor_cache_type,
    caplog_vllm,
    image_decodes,
    vllm_runner,
):
    with vllm_runner(
        "llava-hf/llava-1.5-7b-hf",
        max_model_len=4096,
        max_num_seqs=5,
        enforce_eager=True,
        mm_processor_cache_type=mm_processor_cache_type,
        disable_log_stats=False,
        limit_mm_per_prompt={"image": 2},
    ) as runner:
        decodes_before = len(image_decodes)

        runner.llm.chat(_make_messages(image_urls[0]))
        assert _get_mm_cache_stats(runner.llm.get_metrics()) == (1, 0)
        assert _get_mm_cache_log(runner.llm, caplog_vllm) == pytest.approx(0.0)

        runner.llm.chat(_make_messages(image_urls[1]))
        assert _get_mm_cache_stats(runner.llm.get_metrics()) == (2, 0)
        assert _get_mm_cache_log(runner.llm, caplog_vllm) == pytest.approx(0.0)
        assert len(image_decodes) == decodes_before + 2

        # A cached image is not decoded again.
        runner.llm.chat(_make_messages(image_urls[0]))
        assert _get_mm_cache_stats(runner.llm.get_metrics()) == (3, 1)
        assert _get_mm_cache_log(runner.llm, caplog_vllm) == pytest.approx(33.3)
        assert len(image_decodes) == decodes_before + 2

        # NOTE: This only resets hit rate stats in CachingMetrics
        # The raw queries and hits counts remain unaffected
        runner.llm.reset_mm_cache()

        runner.llm.chat(_make_messages(image_urls[0]))
        assert _get_mm_cache_stats(runner.llm.get_metrics()) == (4, 1)
        assert _get_mm_cache_log(runner.llm, caplog_vllm) == pytest.approx(0.0)
        assert len(image_decodes) == decodes_before + 3

        runner.llm.chat(_make_messages(image_urls[1]))
        assert _get_mm_cache_stats(runner.llm.get_metrics()) == (5, 1)
        assert _get_mm_cache_log(runner.llm, caplog_vllm) == pytest.approx(0.0)
        assert len(image_decodes) == decodes_before + 4


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA")
@pytest.mark.parametrize("image_urls", [TEST_IMAGE_ASSETS[:2]], indirect=True)
def test_mm_cache_stats_with_processor_on_accelerator(
    monkeypatch,
    num_gpus_available,
    image_urls,
    caplog_vllm,
    image_decodes,
    vllm_runner,
):
    """With the processor on the accelerator, the cache keeps processed items
    in host memory, and a repeated image is served from it without decoding."""
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    sampling_params = SamplingParams(temperature=0, max_tokens=32, logprobs=5)

    with vllm_runner(
        "Qwen/Qwen2.5-VL-3B-Instruct",
        max_model_len=8192,
        max_num_seqs=5,
        enforce_eager=True,
        mm_processor_kwargs={"device": "cuda"},
        mm_tensor_ipc="torch_shm",
        mm_ipc_gpu_memory_gb=8,
        disable_log_stats=False,
        limit_mm_per_prompt={"image": 1},
        # A request that reuses cached prompt KV differs numerically from
        # one that prefills it in full, which at a near tie flips a token.
        enable_prefix_caching=False,
    ) as runner:
        decodes_before = len(image_decodes)

        first = runner.llm.chat(_make_messages(image_urls[0]), sampling_params)
        assert _get_mm_cache_stats(runner.llm.get_metrics()) == (1, 0)

        runner.llm.chat(_make_messages(image_urls[1]), sampling_params)
        assert _get_mm_cache_stats(runner.llm.get_metrics()) == (2, 0)
        assert len(image_decodes) == decodes_before + 2

        # A cached image is not decoded again.
        third = runner.llm.chat(_make_messages(image_urls[0]), sampling_params)
        assert _get_mm_cache_stats(runner.llm.get_metrics()) == (3, 1)
        assert _get_mm_cache_log(runner.llm, caplog_vllm) == pytest.approx(33.3)
        assert len(image_decodes) == decodes_before + 2

        assert third[0].outputs[0].token_ids == first[0].outputs[0].token_ids

        cache = runner.llm.llm_engine.renderer.mm_processor_cache
        assert isinstance(cache, PinnedHostProcessorCache)
        tensors = [
            tensor
            for entry in cache._cache.values()
            for elem in entry.item.values()
            for tensor in iter_tensors(elem.data)
        ]
        assert tensors
        # Nothing in the cache occupies GPU memory; what was copied from the
        # GPU is pinned, and the small tensors the processor made on the host
        # stay as they are.
        assert all(tensor.is_cpu for tensor in tensors)
        assert any(tensor.is_pinned() for tensor in tensors)
