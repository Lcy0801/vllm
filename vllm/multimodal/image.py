# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import contextlib
import io
import struct
import threading
from functools import lru_cache
from typing import Any

import torch
from PIL import Image, ImageOps

from vllm.logger import init_logger
from vllm.utils.import_utils import PlaceholderModule, has_torchcodec_image_decoding
from vllm.utils.system_utils import can_load_library

if has_torchcodec_image_decoding():
    from torchcodec.decoders import decode_image as torchcodec_decode_image
    from torchcodec.decoders import decode_jpeg as torchcodec_decode_jpeg
else:
    torchcodec_decode_image = PlaceholderModule("torchcodec").placeholder_attr(  # type: ignore[assignment]
        "decoders.decode_image"
    )
    torchcodec_decode_jpeg = PlaceholderModule("torchcodec").placeholder_attr(  # type: ignore[assignment]
        "decoders.decode_jpeg"
    )

logger = init_logger(__name__)

_NVJPEG_LOCK = threading.Lock()
"""nvJPEG decodes on one hardware decoder. Concurrent calls for images of
different sizes keep rebuilding its state, which makes them up to 30x slower
than CPU decoding; one at a time, even in mixed sizes, each takes a few ms."""

# Formats accepted by Image.open for untrusted multimodal media.
#
# Audited against Pillow's registered open plugins (python -m PIL / Image.OPEN):
# Allowed: native still-image / raster readers that decode in-process.
# Denied:
#   EPS — may invoke Ghostscript on untrusted PostScript
#   ICNS — the decoder does not expose reliable dimensions before loading
#   WMF — Windows GDI / stub-handler path
#   BUFR / GRIB / HDF5 — stub drivers requiring external handlers
#   MPEG — identify-only; not a decodable still image
ALLOWED_IMAGE_FORMATS: tuple[str, ...] = (
    "AVIF",
    "BLP",
    "BMP",
    "CUR",
    "DCX",
    "DDS",
    "DIB",
    "FITS",
    "FLI",
    "FTEX",
    "GBR",
    "GIF",
    "ICO",
    "IM",
    "IMT",
    "IPTC",
    "JPEG",
    "JPEG2000",
    "MCIDAS",
    "MSP",
    "PCD",
    "PCX",
    "PIXAR",
    "PNG",
    "PPM",
    "PSD",
    "QOI",
    "SGI",
    "SPIDER",
    "SUN",
    "TGA",
    "TIFF",
    "WEBP",
    "XBM",
    "XPM",
    "XVTHUMB",
)


def open_image(fp: Any) -> Image.Image:
    """Open image bytes/files with the serving format allowlist."""
    return Image.open(fp, formats=ALLOWED_IMAGE_FORMATS)


def rescale_image_size(
    image: Image.Image, size_factor: float, transpose: int = -1
) -> Image.Image:
    """Rescale the dimensions of an image by a constant factor."""
    new_width = int(image.width * size_factor)
    new_height = int(image.height * size_factor)
    image = image.resize((new_width, new_height))
    if transpose >= 0:
        image = image.transpose(Image.Transpose(transpose))
    return image


def normalize_image(image: Image.Image) -> Image.Image:
    """Normalize EXIF orientation so the pixel data matches visual display."""
    with contextlib.suppress(Exception):
        image = ImageOps.exif_transpose(image)
    return image


def rgba_to_rgb(
    image: Image.Image,
    background_color: tuple[int, int, int] | list[int] = (255, 255, 255),
) -> Image.Image:
    """Convert an RGBA image to RGB with filled background color."""
    assert image.mode == "RGBA"
    converted = Image.new("RGB", image.size, background_color)
    converted.paste(image, mask=image.split()[3])  # 3 is the alpha channel
    return converted


def _has_transparency(image: Image.Image) -> bool:
    """Detect whether an image carries transparency data (RGBA, LA, PA,
    or tRNS chunk in P/L/RGB PNGs)."""
    if image.mode in ("RGBA", "LA", "PA"):
        return True
    return "transparency" in getattr(image, "info", {})


def convert_image_mode(
    image: Image.Image,
    to_mode: str,
    background_color: tuple[int, int, int] | list[int] = (255, 255, 255),
) -> Image.Image:
    if to_mode == "RGB" and _has_transparency(image):
        if image.mode != "RGBA":
            image = image.convert("RGBA")
        return rgba_to_rgb(image, background_color)

    if image.mode == to_mode:
        return image

    return image.convert(to_mode)


def image_needs_mode_conversion(image: Image.Image, to_mode: str | None) -> bool:
    """Whether `convert_image_mode` returns a new image for `image`, which the
    header of `image` is enough to tell."""
    if to_mode is None:
        return False
    return image.mode != to_mode or (to_mode == "RGB" and _has_transparency(image))


# The images torchcodec decodes to the same pixels as Pillow. It differs on
# alpha (dropped rather than composited onto the background color), CMYK,
# 16-bit samples and animated images, so those are left to Pillow.
_TORCHCODEC_FORMATS = frozenset({"JPEG", "PNG", "WEBP", "AVIF"})
_TORCHCODEC_MODES = frozenset({"RGB", "L"})


def _is_16_bit_png(image: Image.Image, data: bytes) -> bool:
    # Pillow reports 16-bit RGB PNGs as "RGB" but reduces them to 8 bits
    # differently from torchcodec. The bit depth is byte 24 of the file, in the
    # IHDR chunk which the PNG spec requires to come first.
    return image.format == "PNG" and data[24] == 16


def _orientation_visible_to_torchcodec(image: Image.Image, data: bytes) -> bool:
    # torchcodec only reads the EXIF orientation from the first APP1 segment of
    # JPEGs and from eXIf chunks before the pixel data of PNGs. Pillow also
    # finds it in a later APP1 segment (e.g. after XMP), in XMP
    # tiff:Orientation, in "Raw profile type exif" PNG text chunks and in
    # chunks after the pixel data.
    if image.format == "JPEG":
        app1 = next((s for m, s in image.applist if m == "APP1"), None)
        if app1 is not None and not app1.startswith(b"Exif\0\0"):
            return False
    if b"tiff:Orientation" in image.info.get("xmp", b""):
        return False
    if image.format == "PNG":
        if "tiff:Orientation" in image.info.get("XML:com.adobe.xmp", ""):
            return False
        if "Raw profile type exif" in image.info:
            return False
        # Pillow only parses the chunks after IDAT when loading the image, so
        # they are not in `image.info` yet. Text chunks may hold XMP or EXIF.
        pos, seen_idat = 8, False
        while pos + 8 <= len(data):
            length, kind = struct.unpack_from(">I4s", data, pos)
            if kind == b"IDAT":
                seen_idat = True
            elif seen_idat and kind in (b"eXIf", b"tEXt", b"zTXt", b"iTXt"):
                return False
            pos += length + 12
    return True


def can_decode_with_torchcodec(image: Image.Image, data: bytes) -> bool:
    """Whether torchcodec decodes `data`, opened by Pillow as `image`, to the
    same pixels as `convert_image_mode(normalize_image(image), "RGB")`."""
    return (
        image.format in _TORCHCODEC_FORMATS
        and image.mode in _TORCHCODEC_MODES
        and not _has_transparency(image)
        and not getattr(image, "is_animated", False)
        and not _is_16_bit_png(image, data)
        and _orientation_visible_to_torchcodec(image, data)
    )


def decode_image_torchcodec(data: bytes, device: str = "cpu") -> torch.Tensor | None:
    """Decode `data` to a CHW uint8 RGB tensor, applying the EXIF orientation
    like `normalize_image`. A CUDA `device` decodes JPEGs with nvJPEG.

    Returns None if torchcodec fails, so the caller can fall back to Pillow:
    it either decodes the image (e.g. a codec left out of a source build of
    torchcodec) or raises the usual client error.
    """
    try:
        if torch.device(device).type == "cpu":
            return torchcodec_decode_image(data, mode="RGB")
        # nvJPEG fails intermittently on valid input; a second attempt usually
        # succeeds.
        for attempt in range(2):
            try:
                with _NVJPEG_LOCK:
                    return torchcodec_decode_jpeg(data, mode="RGB", device=device)
            except Exception:
                if attempt:
                    raise
                logger.debug(
                    "torchcodec failed to decode an image on the GPU; retrying.",
                    exc_info=True,
                )
    except Exception as e:
        logger.warning_once(
            "torchcodec failed to decode an image (%s); falling back to Pillow.",
            type(e).__name__,
        )
    return None


@lru_cache(maxsize=1)
def gpu_image_decoding_available() -> bool:
    """Whether JPEGs can be decoded by the nvJPEG hardware backend.

    Without `libnvcuvid`, or on a torchcodec build without CUDA decoding,
    torchcodec either raises or decodes on the CPU and uploads the result.
    Neither is faster than the CPU path, so image GPU decoding is disabled.
    """
    if not can_load_library("libnvcuvid.so.1"):
        logger.warning_once(
            "Cannot load libnvcuvid.so.1: the nvJPEG hardware backend is "
            "unavailable, so images are decoded on the CPU. Mount the NVIDIA "
            "video driver library into the container to decode JPEGs on the GPU."
        )
        return False
    try:
        buffer = io.BytesIO()
        Image.new("RGB", (8, 8)).save(buffer, format="JPEG")
        with _NVJPEG_LOCK:
            torchcodec_decode_jpeg(buffer.getvalue(), mode="RGB", device="cuda")
    except Exception as e:
        logger.warning_once(
            "torchcodec cannot decode images on the GPU (%s); images are "
            "decoded on the CPU.",
            type(e).__name__,
        )
        return False
    return True
