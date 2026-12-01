# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

from vllm.config.multimodal import MMHasherAlgorithm
from vllm.inputs import MultiModalHashes

from ..cache import BaseMultiModalProcessorCache
from ..hasher import MultiModalHasher
from ..media import EncodedMedia, MediaWithBytes
from ..parse import MultiModalDataItems, MultiModalUUIDItems

_HF_MODALITY_PROCESSOR_KWARGS = {
    "image": "images_kwargs",
    "video": "videos_kwargs",
    "audio": "audio_kwargs",
}

# Domain tags for multimodal cache keys. Content-addressed digests and
# caller-chosen UUIDs share one string keyspace downstream
# (MultiModalProcessorCache, EncoderCacheManager, prefix-cache block keys),
# so every hash is prefixed with its source domain. Without the tags, a
# caller could set `uuid` to the content digest of a target media item and
# poison the cache for later callers that omit `uuid` (see #66422).
_MM_HASH_TAG_CONTENT = "content:"
_MM_HASH_TAG_UUID = "uuid:"


def _get_hash_factors(
    modality: str,
    media_io_kwargs: Mapping[str, Mapping[str, object]],
    mm_processor_kwargs: Mapping[str, object],
) -> dict[str, object]:
    """The options that shape an item of `modality`, and so its cache key.

    Each cache entry represents one item from one modality. Keep
    modality-scoped options out of unrelated entries, while retaining flat
    processor kwargs because they are shared by HF.
    """
    if modality in _HF_MODALITY_PROCESSOR_KWARGS:
        modality_media_io_kwargs = media_io_kwargs.get(modality, {})
        scoped_key = _HF_MODALITY_PROCESSOR_KWARGS[modality]
        hash_factors = {
            "media_io_kwargs": (
                {modality: modality_media_io_kwargs} if modality_media_io_kwargs else {}
            ),
            "mm_processor_kwargs": {
                key: value
                for key, value in mm_processor_kwargs.items()
                if key not in _HF_MODALITY_PROCESSOR_KWARGS.values()
                or key == scoped_key
            },
        }
    else:
        # Unified modalities such as ``vision_chunk`` can contain items
        # originating from multiple media modalities. There is no per-item
        # origin metadata here, so preserve all factors.
        hash_factors = {
            "media_io_kwargs": dict(media_io_kwargs),
            "mm_processor_kwargs": dict(mm_processor_kwargs),
        }

    return {key: value for key, value in hash_factors.items() if value}


def _hash_mm_item(
    hash_algorithm: MMHasherAlgorithm,
    model_id: str,
    modality: str,
    item: object,
    hash_factors: Mapping[str, object],
) -> str:
    return MultiModalHasher.hash_kwargs(
        hash_algorithm,
        model_id=model_id,
        **{modality: item},
        **hash_factors,
    )


@dataclass(slots=True)
class ProcessorInputs:
    """Represents the keyword arguments to
    [`vllm.multimodal.processing.BaseMultiModalProcessor.apply`][].
    """

    prompt: list[int]
    mm_data_items: MultiModalDataItems
    mm_uuid_items: MultiModalUUIDItems | None = None
    hf_processor_mm_kwargs: Mapping[str, object] = field(default_factory=dict)
    media_io_kwargs: Mapping[str, Mapping[str, object]] = field(default_factory=dict)

    cache: BaseMultiModalProcessorCache | None = None

    def get_mm_hashes(
        self,
        model_id: str,
        hash_algorithm: MMHasherAlgorithm,
    ) -> MultiModalHashes:
        mm_data_items = self.mm_data_items
        mm_uuid_items = self.mm_uuid_items or {}

        mm_hashes = dict[str, list[str]]()

        for modality, data_items in mm_data_items.items():
            hash_factors = _get_hash_factors(
                modality, self.media_io_kwargs, self.hf_processor_mm_kwargs
            )
            has_hash_factors = bool(hash_factors)

            uuid_items = (
                mm_uuid_items[modality]
                if modality in mm_uuid_items
                else ([None] * len(data_items))
            )

            # For None entries, compute a hash; otherwise, use provided ID.
            hashes: list[str] = []
            for i, item in enumerate(data_items.get_all_items_for_hash()):
                uuid_item = uuid_items[i]

                # NOTE: Even if a uuid_item is provided, model output depends
                # on the current modality's hash factors, so they are taken
                # into account.
                if uuid_item is None or has_hash_factors:
                    # NOTE: use provided hash string to hash with kwargs
                    # if available for better performance.
                    item = uuid_item if uuid_item is not None else item
                    hashes.append(
                        _MM_HASH_TAG_CONTENT
                        + _hash_mm_item(
                            hash_algorithm, model_id, modality, item, hash_factors
                        )
                    )
                else:
                    # If there are no extra kwargs, use the client-provided UUID.
                    hashes.append(_MM_HASH_TAG_UUID + uuid_item)

            mm_hashes[modality] = hashes

        return mm_hashes


@dataclass(frozen=True)
class PreDecodeCacheLookup:
    """Looks up the processor cache by the encoded bytes of a media item,
    before the item is decoded.

    The key comes from the same factors as
    [`ProcessorInputs.get_mm_hashes`][vllm.multimodal.processing.inputs.ProcessorInputs.get_mm_hashes],
    so an item found here is found again when its request is processed, with
    the decoding skipped.

    Args:
        cache: The processor cache of the renderer.
        model_id: Passed to the hasher, as in `get_mm_hashes`.
        hash_algorithm: The hasher algorithm of the multimodal config.
        media_io_kwargs: The merged `media_io_kwargs` of the request.
        mm_processor_kwargs: The `mm_processor_kwargs` of the request.

    """

    cache: BaseMultiModalProcessorCache
    model_id: str
    hash_algorithm: MMHasherAlgorithm
    media_io_kwargs: Mapping[str, Mapping[str, object]]
    mm_processor_kwargs: Mapping[str, object]

    def lookup(
        self,
        encoded: EncodedMedia,
        decoder: Callable[[], MediaWithBytes],
    ) -> EncodedMedia | None:
        """Check whether the processor output of an encoded item is cached.

        Args:
            encoded: The item, by its encoded bytes.
            decoder: Decodes the item, for the request to fall back to.

        Returns:
            `encoded` with `decoder` set, if the item is cached, otherwise
            `None`. The check neither counts in the cache stats nor changes
            the eviction order.

        """
        modality = encoded.modality
        mm_hash = _MM_HASH_TAG_CONTENT + _hash_mm_item(
            self.hash_algorithm,
            self.model_id,
            modality,
            encoded,
            _get_hash_factors(modality, self.media_io_kwargs, self.mm_processor_kwargs),
        )
        if not self.cache.is_cached_item(mm_hash):
            return None

        return EncodedMedia(modality, encoded.data, encoded.io_config, decoder=decoder)
