# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from functools import partial
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pybase64
import torch
from PIL import Image

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.utils.import_utils import has_torchcodec_image_decoding
from vllm.utils.serial_utils import numpy2tensor, tensor2base64
from vllm.utils.sparse_utils import (
    check_sparse_tensor_invariants_threadsafe,
    load_torch_payload,
    safe_to_dense,
)

from ..gpu_ipc_memory import (
    bind_lease_to_tensor,
    get_mm_gpu_ipc_pool,
    note_mm_gpu_fallback,
)
from ..image import (
    can_decode_with_torchcodec,
    convert_image_mode,
    decode_image_torchcodec,
    gpu_image_decoding_available,
    image_needs_mode_conversion,
    normalize_image,
    open_image,
)
from .base import EncodedMedia, MediaDecodedBudget, MediaIO, MediaWithBytes

if TYPE_CHECKING:
    from vllm.multimodal.processing import PreDecodeCacheLookup

logger = init_logger(__name__)

MAGIC_NUMPY_PREFIX = b"\x93NUMPY"  # https://numpy.org/devdocs/reference/generated/numpy.lib.format.html#format-version-1-0

# Image decoding backends selectable via
# `--media-io-kwargs '{"image": {"image_backend": ...}}'`.
IMAGE_BACKENDS = ("pil", "torchcodec")

# An image as loaded: decoded, or left encoded because its processed form
# is cached.
_LoadedImage = (
    MediaWithBytes[Image.Image | torch.Tensor]
    | EncodedMedia["Image.Image | torch.Tensor"]
)

# Pillow raises SyntaxError (not OSError) for broken PNG chunks and
# RuntimeError for undecodable data, e.g. from the AVIF decoder.
# RuntimeError also covers NotImplementedError (e.g. BLPFormatError)
# and RecursionError, which here are caused by the input image too.
_LOAD_ERRORS = (
    OSError,
    Image.UnidentifiedImageError,
    SyntaxError,
    RuntimeError,
    Image.DecompressionBombError,
)


class ImageMediaIO(MediaIO[Image.Image | torch.Tensor]):
    """Configuration values can be user-provided either by --media-io-kwargs or
    by the runtime API field "media_io_kwargs". Ensure proper validation and
    error handling.

    Use --media-io-kwargs '{"image": {"image_backend": "torchcodec",
    "device": "cuda"}}' to decode JPEGs with nvJPEG and keep the pixels on the
    GPU, which pairs with a device-side multi-modal processor
    (--mm-processor-device).
    """

    @classmethod
    def merge_kwargs(
        cls,
        default_kwargs: dict[str, Any] | None,
        runtime_kwargs: dict[str, Any] | None,
    ) -> dict[str, Any]:
        if runtime_kwargs and "device" in runtime_kwargs:
            # The decode device decides where the decoded pixels (and thus the
            # processor pipeline) live, and GPU memory is reserved at startup;
            # startup-only.
            logger.warning_once(
                "Ignoring request-level image device; set it in --media-io-kwargs."
            )
            runtime_kwargs = {k: v for k, v in runtime_kwargs.items() if k != "device"}
        return super().merge_kwargs(default_kwargs, runtime_kwargs)

    def __init__(
        self,
        image_mode: str | None = "RGB",
        *,
        decoded_budget: MediaDecodedBudget | None = None,
        pre_decode_lookup: "PreDecodeCacheLookup | None" = None,
        **kwargs,
    ) -> None:
        super().__init__()

        # Target mode for loaded images; `None` keeps the original mode
        # (i.e. no conversion, alpha channel is preserved as-is).
        self.image_mode = image_mode
        self.decoded_budget = decoded_budget
        self.pre_decode_lookup = pre_decode_lookup

        # The torchcodec backend returns CHW uint8 tensors instead of PIL
        # images, for the images it supports.
        backend = kwargs.pop("image_backend", "pil")
        if backend not in IMAGE_BACKENDS:
            raise ValueError(
                f"Unknown image_backend {backend!r}. "
                f"Available backends: {list(IMAGE_BACKENDS)}"
            )
        if backend == "torchcodec" and not has_torchcodec_image_decoding():
            logger.warning_once(
                "image_backend='torchcodec' requires torchcodec >= 0.16; "
                "falling back to Pillow."
            )
            backend = "pil"
        self.image_backend = backend

        # CUDA device to decode JPEGs on with nvJPEG; only meaningful for the
        # torchcodec backend. Other backends and formats decode on the host.
        device = kwargs.pop("device", None)
        self.device = (
            device
            if device is not None
            and backend == "torchcodec"
            and torch.device(device).type == "cuda"
            else None
        )

        # `kwargs` contains custom arguments from
        # --media-io-kwargs for this modality, merged with
        # per-request runtime media_io_kwargs via merge_kwargs().
        # They can be passed to the underlying
        # media loaders (e.g. custom implementations)
        # for flexible control.
        self.kwargs = kwargs

        # Extract RGBA background color from kwargs if provided
        # Default to white background for backward compatibility
        rgba_bg = kwargs.get("rgba_background_color", (255, 255, 255))
        # Convert list to tuple for consistency
        if isinstance(rgba_bg, list):
            rgba_bg = tuple(rgba_bg)

        # Validate rgba_background_color format
        if not (
            isinstance(rgba_bg, tuple)
            and len(rgba_bg) == 3
            and all(isinstance(c, int) and 0 <= c <= 255 for c in rgba_bg)
        ):
            raise ValueError(
                "rgba_background_color must be a list or tuple of 3 integers "
                "in the range [0, 255]."
            )
        self.rgba_background_color = rgba_bg

    def _convert_image_mode(
        self, image: Image.Image | MediaWithBytes[Image.Image]
    ) -> Image.Image:
        """Convert image mode with custom background color."""
        if isinstance(image, MediaWithBytes):
            image = image.media
        if self.image_mode is None:
            return image
        return convert_image_mode(image, self.image_mode, self.rgba_background_color)

    def _io_config(self, mode_converted: bool) -> dict[str, Any] | None:
        if not mode_converted:
            return None
        return {
            "image_mode": self.image_mode,
            "rgba_background_color": self.rgba_background_color,
        }

    def _io_config_for(self, image: Image.Image) -> dict[str, Any] | None:
        return self._io_config(image_needs_mode_conversion(image, self.image_mode))

    def _load_on_device(self, image: Image.Image, data: bytes) -> torch.Tensor | None:
        """Decode a JPEG on the GPU, or return None to decode on the host:
        the hardware decoder is unavailable, or the GPU budget is short."""
        if self.device is None or image.format != "JPEG":
            return None
        if not gpu_image_decoding_available():
            return None

        decoded_bytes = image.width * image.height * 3
        pool = get_mm_gpu_ipc_pool()
        lease = None if pool is None else pool.try_acquire(decoded_bytes)
        if pool is not None and lease is None:
            note_mm_gpu_fallback(
                "image decoding",
                f"needs {decoded_bytes} bytes for the decoded image, "
                f"{pool.available_bytes} of {pool.total_bytes} free",
            )
            return None
        tensor = decode_image_torchcodec(data, device=self.device)
        if lease is None:
            return tensor
        if tensor is None:
            lease.release()
            return None
        bind_lease_to_tensor(lease, tensor)
        return tensor

    def load_bytes(self, data: bytes) -> _LoadedImage:
        image = self._open(data)

        if (lookup := self.pre_decode_lookup) is not None and (
            cached := lookup.lookup(
                EncodedMedia("image", data, self._io_config_for(image)),
                partial(self._decode, image, data),
            )
        ) is not None:
            return cached

        return self._decode(image, data)

    def _open(self, data: bytes) -> Image.Image:
        """Open `data` and check its size against the limits, parsing the
        header only."""
        try:
            image = open_image(BytesIO(data))
            w, h = image.size
            max_pixels = envs.VLLM_MAX_IMAGE_PIXELS
            if max_pixels > 0 and w * h > max_pixels:
                raise ValueError(
                    f"Image dimensions {w}x{h} ({w * h} pixels) exceed "
                    f"the maximum of {max_pixels} pixels. Set "
                    f"VLLM_MAX_IMAGE_PIXELS to increase this limit."
                )
        except _LOAD_ERRORS as e:
            raise ValueError(f"Failed to load image: {e}") from e

        return image

    def _decode(
        self, image: Image.Image, data: bytes
    ) -> MediaWithBytes[Image.Image | torch.Tensor]:
        """Decode the pixels of `data`, which `_open` returned as `image`."""
        w, h = image.size
        try:
            io_config = self._io_config_for(image)
            use_torchcodec = (
                self.image_backend == "torchcodec"
                and self.image_mode == "RGB"
                and can_decode_with_torchcodec(image, data)
            )
            if (
                use_torchcodec
                and (tensor := self._load_on_device(image, data)) is not None
            ):
                return MediaWithBytes(tensor, data, io_config)
            # Only images decoded on the host occupy host memory.
            if self.decoded_budget is not None:
                self.decoded_budget.charge(w * h * 4)
            if use_torchcodec and (tensor := decode_image_torchcodec(data)) is not None:
                return MediaWithBytes(tensor, data, io_config)
            image = normalize_image(image)
            image.load()
            converted = self._convert_image_mode(image)
        except _LOAD_ERRORS as e:
            raise ValueError(f"Failed to load image: {e}") from e

        return MediaWithBytes(converted, data, io_config)

    def load_base64(self, media_type: str, data: str) -> _LoadedImage:
        return self.load_bytes(pybase64.b64decode(data, validate=True))

    def decode_base64(
        self, media_type: str, data: str
    ) -> MediaWithBytes[Image.Image | torch.Tensor]:
        """Decode base64-encoded media whether or not its processed form is
        cached, for callers that use the pixels themselves."""
        data_bytes = pybase64.b64decode(data, validate=True)
        return self._decode(self._open(data_bytes), data_bytes)

    def load_file(self, filepath: Path) -> _LoadedImage:
        return self.load_bytes(filepath.read_bytes())

    def encode_base64(
        self,
        media: Image.Image,
        *,
        image_format: str = "PNG",
    ) -> str:
        image = media

        with BytesIO() as buffer:
            image = self._convert_image_mode(image)
            image.save(buffer, image_format)
            data = buffer.getvalue()

        return pybase64.b64encode(data).decode("utf-8")


class ImageEmbeddingMediaIO(MediaIO[torch.Tensor]):
    """Image embedding MediaIO implementation.

    Configuration values can be user-provided either by --media-io-kwargs or
    by the runtime API field "media_io_kwargs". Ensure proper validation and
    error handling.
    """

    def __init__(self) -> None:
        super().__init__()

    def _load_pickled_torch(self, data: bytes) -> torch.Tensor:
        return load_torch_payload(data, parameter="image_embeds")

    def _load_numpy(self, data: bytes) -> torch.Tensor:
        with BytesIO(data) as buffer:
            return numpy2tensor(np.load(buffer))

    def load_bytes(self, data: bytes) -> torch.Tensor:
        if data[:6] == MAGIC_NUMPY_PREFIX:
            return self._load_numpy(data)

        return self._load_pickled_torch(data)

    def load_base64(self, media_type: str, data: str) -> torch.Tensor:
        return self.load_bytes(pybase64.b64decode(data, validate=True))

    def load_file(self, filepath: Path) -> torch.Tensor:
        if filepath.suffix == ".npy":
            return numpy2tensor(np.load(filepath))

        with check_sparse_tensor_invariants_threadsafe():
            tensor = torch.load(filepath, weights_only=True)
            return safe_to_dense(tensor, parameter="image_embeds")

    def encode_base64(self, media: torch.Tensor) -> str:
        return tensor2base64(media)
