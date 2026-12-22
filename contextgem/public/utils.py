# SPDX-FileCopyrightText: Shcherbak AI AS
# SPDX-License-Identifier: Apache-2.0

"""
Module defining public utility functions and classes of the framework.
"""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO

from PIL import Image as PILImage

from contextgem.internal.base.images import (
    _apply_exif_orientation,
    _convert_pil_image_for_png,
)
from contextgem.internal.base.utils import _JsonObjectClassStruct
from contextgem.internal.loggers import _configure_logger_from_env
from contextgem.internal.utils import _release_sat_model


if TYPE_CHECKING:
    from contextgem.public.images import Image


def image_to_base64(source: str | Path | BinaryIO | bytes) -> str:
    """
    Converts an image to its Base64 encoded string representation.

    Helper function that can be used when constructing ``Image`` objects.

    :param source: The image source - can be a file path (str or Path),
        file-like object (BytesIO, file handle, etc.), or raw bytes data.
    :type source: str | Path | BinaryIO | bytes
    :return: A Base64 encoded string representation of the image.
    :rtype: str
    :raises FileNotFoundError: If the image file path does not exist.
    :raises OSError: If the image cannot be read.

    Example:
        >>> from pathlib import Path
        >>> import io
        >>>
        >>> # From file path
        >>> base64_str = image_to_base64("path/to/image.jpg")
        >>>
        >>> # From file handle
        >>> with open("image.png", "rb") as f:
        ...     base64_str = image_to_base64(f)
        >>>
        >>> # From bytes data
        >>> with open("image.webp", "rb") as f:
        ...     image_bytes = f.read()
        >>> base64_str = image_to_base64(image_bytes)
        >>>
        >>> # From BytesIO
        >>> buffer = io.BytesIO(image_bytes)
        >>> base64_str = image_to_base64(buffer)
    """
    if isinstance(source, str | Path):
        # File path
        image_path = Path(source)
        if not image_path.exists():
            raise FileNotFoundError(f"Image file not found: {image_path}")
        try:
            with open(image_path, "rb") as image_file:
                return base64.b64encode(image_file.read()).decode("utf-8")
        except Exception as e:
            raise OSError(f"Cannot read image file {image_path}: {e}") from e
    elif isinstance(source, bytes):
        # Raw bytes data
        return base64.b64encode(source).decode("utf-8")
    else:
        # File-like object (BinaryIO, BytesIO, file handles, etc.)
        try:
            return base64.b64encode(source.read()).decode("utf-8")
        except Exception as e:
            raise OSError(f"Cannot read from file-like object: {e}") from e


def create_image(source: str | Path | PILImage.Image | BinaryIO | bytes) -> Image:
    """
    Creates an Image instance from various image sources.

    This function automatically determines the MIME type and converts the image to base64
    format using Pillow functionality. It supports common image formats including JPEG,
    PNG, and WebP. A photo that a phone or a camera saved as MPO, i.e. as a JPEG image
    followed by further images, usually in a ``.jpg`` file, is a JPEG image.

    :param source: The image source - can be a file path (str or Path), PIL Image object,
        file-like object (BytesIO, file handle, etc.), or raw bytes data. A PIL Image
        object is saved in its format, e.g. JPEG for an image opened from a JPEG
        file, and as PNG if it has none, e.g. an image created in memory with
        ``PIL.Image.new()``, or the result of an operation on another image, or if
        it was opened from a JPEG file and has been given an alpha channel. An image
        in a mode that PNG cannot hold, e.g. CMYK, is converted to RGB for it, or to
        RGBA if it has an alpha channel. A PIL Image object is saved without its EXIF
        data, and one opened from a file with its picture turned as the orientation in
        this data says, e.g. for a portrait photo of a phone. For an image that you
        derive from a photo, e.g. with ``resize()``, ``convert()`` or ``copy()``,
        apply ``PIL.ImageOps.exif_transpose()`` to the photo first. The other
        sources are sent as they are, with the metadata of the file, e.g. the EXIF
        data of a photo, which can have the place where it was taken.
    :type source: str | Path | PILImage.Image | BinaryIO | bytes
    :return: An Image instance with the appropriate MIME type and base64 data.
    :rtype: Image
    :raises ValueError: If the image format is not supported, or if a PIL Image object
        to be saved as PNG is in a mode that PNG cannot hold and whose values have no
        defined range from black to white, e.g. ``"F"``.
    :raises FileNotFoundError: If the image file path does not exist.
    :raises OSError: If the image cannot be opened or processed, e.g. when its
        format cannot be determined.

    Example:
        >>> from pathlib import Path
        >>> from PIL import Image as PILImage
        >>> import io
        >>>
        >>> # From file path
        >>> img = create_image("path/to/image.jpg")
        >>>
        >>> # From PIL Image object
        >>> pil_img = PILImage.open("path/to/image.png")
        >>> img = create_image(pil_img)
        >>>
        >>> # From file-like object
        >>> with open("image.jpg", "rb") as f:
        ...     img = create_image(f)
        >>>
        >>> # From bytes data
        >>> with open("image.png", "rb") as f:
        ...     image_bytes = f.read()
        >>> img = create_image(image_bytes)
        >>>
        >>> # From BytesIO
        >>> buffer = io.BytesIO(image_bytes)
        >>> img = create_image(buffer)
    """

    # Avoid circular imports
    from contextgem.public.images import Image

    # Format mapping from PIL format to MIME type
    format_to_mime = {
        "JPEG": "image/jpeg",
        "JPG": "image/jpeg",
        "PNG": "image/png",
        "WEBP": "image/webp",
        # A JPEG image followed by further images, as phones and cameras save photos
        # in a .jpg file: a decoder of JPEG reads the first image
        "MPO": "image/jpeg",
    }

    # Handle different input types and get original bytes when possible
    # Note: We avoid using PIL compression for non-PIL sources to prevent cross-platform
    # issues (different compression algorithms, library versions, platform-specific defaults)
    original_bytes = None

    if isinstance(source, PILImage.Image):
        # PIL Image object - we need to use PIL since we don't have original bytes
        # and Pillow saves it without its EXIF data, which can say how the picture
        # of a file is to be turned
        pil_image = _apply_exif_orientation(source)
        # An image created in memory, e.g. with `PILImage.new()`, has no format:
        # it is saved as PNG, which keeps its pixels as they are
        image_format = source.format or "PNG"
        if image_format == "MPO":
            # Only the image itself is saved, without the further images of the file
            image_format = "JPEG"
        if image_format == "JPEG" and pil_image.mode in ("LA", "P", "PA", "RGBA"):
            # JPEG has no alpha channel and no palette, which `putalpha()` and
            # `putpalette()` add to the opened image itself
            image_format = "PNG"
        if image_format == "PNG":
            pil_image = _convert_pil_image_for_png(pil_image)
        # For PIL images, we'll need to save to buffer to get bytes

    elif isinstance(source, str | Path):
        # File path - read original bytes directly, use PIL only for format detection
        image_path = Path(source)
        if not image_path.exists():
            raise FileNotFoundError(f"Image file not found: {image_path}")

        try:
            # Read original bytes
            original_bytes = image_path.read_bytes()
            # Use PIL only to detect format
            pil_image = PILImage.open(io.BytesIO(original_bytes))
            image_format = pil_image.format
        except Exception as e:
            raise OSError(f"Cannot open image file {image_path}: {e}") from e

    elif isinstance(source, bytes):
        # Raw bytes data - use directly
        original_bytes = source
        try:
            # Use PIL only to detect format
            pil_image = PILImage.open(io.BytesIO(original_bytes))
            image_format = pil_image.format
        except Exception as e:
            raise OSError(f"Cannot open image from bytes data: {e}") from e

    else:
        # File-like object - read original bytes directly
        try:
            # Read original bytes
            original_bytes = source.read()
            # Use PIL only to detect format
            pil_image = PILImage.open(io.BytesIO(original_bytes))
            image_format = pil_image.format
        except Exception as e:
            raise OSError(f"Cannot open image from file-like object: {e}") from e

    # Convert format to MIME type
    if image_format not in format_to_mime:
        raise ValueError(
            f"Unsupported image format: {image_format}. "
            f"Supported formats: {', '.join(format_to_mime.keys())}"
        )

    mime_type = format_to_mime[image_format]

    # Convert to base64 - use original bytes when available to avoid recompression
    if original_bytes is not None:
        # Use original bytes directly - no compression, no cross-platform issues
        base64_data = image_to_base64(original_bytes)
    else:
        # For PIL Image objects - save to buffer to get bytes
        buffer = io.BytesIO()
        try:
            pil_image.save(buffer, format=image_format, optimize=False)
            buffer.seek(0)
            base64_data = image_to_base64(buffer)
        except Exception as e:
            raise OSError(f"Cannot convert image to base64: {e}") from e
        finally:
            buffer.close()

    return Image(mime_type=mime_type, base64_data=base64_data)  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]


def reload_logger_settings():
    """
    Reloads logger settings from environment variables.

    This function should be called when environment variables related to logging
    have been changed after the module was imported. It re-reads the environment
    variables and reconfigures the logger accordingly.

    :return: None

    Example:
        .. literalinclude:: ../../../dev/usage_examples/docstrings/utils/reload_logger_settings.py
            :language: python
            :caption: Reload logger settings

        .. The example above is not in the installed package. It is shown at
           https://contextgem.shcherbak.ai/api/utils/index.html.md
    """
    _configure_logger_from_env()


def release_sat_model() -> None:
    """
    Releases the SaT model that is kept loaded, to free its memory.

    A SaT model splits the text of a document into sentences, e.g. when an aspect
    or a concept is extracted with references to sentences, and into paragraphs
    with ``paragraph_segmentation_mode="sat"``. It is loaded when a document first
    needs it, which takes about a second for the default model, and is kept
    loaded for the documents that follow, for as long as the process runs.
    The model used last is kept, which holds a large amount of memory: about
    a gigabyte for the default model, and more once it has segmented a long
    document, or several documents at the same time, as it keeps the memory
    that it used for them. Call this function to free that memory,
    e.g. in a long-running process that segments no more documents. A document
    that needs the model then loads it again. A model that a document is being
    segmented with at the time, e.g. in another thread, is released when
    the segmentation ends.

    :return: None
    :rtype: None

    Example:
        .. literalinclude:: ../../../dev/usage_examples/docstrings/utils/release_sat_model.py
            :language: python
            :caption: Release the SaT model

        .. The example above is not in the installed package. It is shown at
           https://contextgem.shcherbak.ai/api/utils/index.html.md
    """
    _release_sat_model()


class JsonObjectClassStruct(_JsonObjectClassStruct):
    """
    A base class for the classes of the structure of a JsonObjectConcept that are defined
    inside a function, in a module with ``from __future__ import annotations``.

    Classes with type annotations, such as dataclasses or Pydantic models, need no base class
    to be a structure of a JsonObjectConcept, with their nested classes: their types are read
    with ``typing.get_type_hints()``, which finds the classes of their module. In a module with
    postponed annotations, the types are strings, and a class defined inside a function cannot
    be found by its name. With this base class, a class named by the annotation of another class
    is found among the subclasses defined in the same function, or in a function that encloses
    it, as Python finds such names: each class of the structure is to inherit from it. A class
    is never found by its name alone, i.e. classes of the same name in other modules or
    functions are not mixed up.

    Example:
        .. literalinclude:: ../../../dev/usage_examples/docstrings/utils/json_object_cls_struct.py
            :language: python
            :caption: Using JsonObjectClassStruct for class hierarchies

        .. The example above is not in the installed package. It is shown at
           https://contextgem.shcherbak.ai/api/utils/index.html.md
    """
