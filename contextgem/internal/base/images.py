# SPDX-FileCopyrightText: Shcherbak AI AS
# SPDX-License-Identifier: Apache-2.0

"""
Module defining base classes for Image class.
"""

from __future__ import annotations

import io
from typing import Literal

from PIL import ExifTags, ImageOps
from PIL import Image as PILImage
from pydantic import Field, field_validator

from contextgem.internal.base.instances import _InstanceBase
from contextgem.internal.decorators import _disable_direct_initialization
from contextgem.internal.typings.types import NonEmptyStr


# The modes of a PIL image that PNG cannot hold and whose colors another mode keeps,
# with that mode: one with an alpha channel for a mode that has one
_PNG_MODE_CONVERSIONS: dict[str, str] = {
    "CMYK": "RGB",
    "HSV": "RGB",
    "LAB": "RGB",
    "RGBX": "RGB",
    "YCbCr": "RGB",
    "La": "LA",
    "PA": "RGBA",
    "RGBa": "RGBA",
}


def _apply_exif_orientation(image: PILImage.Image) -> PILImage.Image:
    """
    Returns the PIL image opened from a file with its picture turned as the orientation
    in its EXIF data says, which is how viewers show the file. Phones save a portrait
    photo lying on its side, with this tag. Pillow does not write the EXIF data when
    it saves an image, so the saved image would stay on its side.

    An image that Pillow made of another one, which has no format, is returned as it
    is: it has the EXIF data of the photo that it was made of, also when it was made
    with ``rotate()`` or ``transpose()``, i.e. when its picture may be upright already.

    :param image: The PIL image. It is not changed.
    :type image: PILImage.Image
    :return: The same image if its picture is not to be turned, otherwise a copy
        without the EXIF data.
    :rtype: PILImage.Image
    """
    if not image.format:
        return image
    try:
        orientation = image.getexif().get(ExifTags.Base.Orientation)
    except Exception:  # noqa: BLE001 - damaged EXIF data, without which it is saved
        return image
    if orientation not in range(2, 9):
        # Without a tag, upright (1), or not a valid orientation
        return image
    # The copy keeps this tag alone: Pillow writes the rest of the EXIF data anew
    # when it removes the tag, which fails for a value of a type that the tag of
    # the value does not have
    upright_image = image.copy()
    for key in ("exif", "Raw profile type exif"):
        upright_image.info.pop(key, None)
    upright_image.getexif()[ExifTags.Base.Orientation] = orientation
    ImageOps.exif_transpose(upright_image, in_place=True)
    return upright_image


def _convert_pil_image_for_png(image: PILImage.Image) -> PILImage.Image:
    """
    Returns the PIL image in a mode in which it can be saved as PNG.

    :param image: The PIL image. It is not changed.
    :type image: PILImage.Image
    :return: The same image if PNG can hold its mode, otherwise the image converted
        to RGB, or to a mode with an alpha channel if it has one.
    :rtype: PILImage.Image
    :raises ValueError: If PNG cannot hold the mode of the image and its values do
        not say what is black and what is white, e.g. for the floats of the mode "F",
        of which a conversion would cut off those outside the range from 0 to 255.
    """
    png_mode = _PNG_MODE_CONVERSIONS.get(image.mode)
    if png_mode is not None:
        converted_image = image.convert(png_mode)
        if image.mode in ("CMYK", "LAB"):
            # The color profile describes the colors before the conversion
            converted_image.info.pop("icc_profile", None)
        return converted_image
    try:
        # The modes that PNG can hold depend on the version of Pillow, e.g. "I"
        PILImage.new(image.mode, (1, 1)).save(io.BytesIO(), format="PNG")
    except OSError as e:
        raise ValueError(
            f"A PIL image in the mode `{image.mode}` cannot be saved as PNG. "
            "Scale its values to the range from 0 (black) to 255 (white), and convert "
            "it to the mode `L`."
        ) from e
    return image


@_disable_direct_initialization
class _Image(_InstanceBase):
    """
    Internal implementation of the Image class.
    """

    mime_type: Literal["image/jpg", "image/jpeg", "image/png", "image/webp"] = Field(
        ..., description="The MIME type of the image."
    )
    base64_data: NonEmptyStr = Field(
        ...,
        description="The base64-encoded data of the image.",
        repr=False,  # do not show in repr due to the excessive base64 string length
    )

    @field_validator("mime_type")
    @classmethod
    def _normalize_mime_type(cls, mime_type: str) -> str:
        """
        Returns the registered MIME type of a JPEG image for "image/jpg", which is
        not registered: the MIME type is sent with the image, and providers list
        the registered ones only.

        :param mime_type: The MIME type of the image.
        :type mime_type: str
        :return: "image/jpeg" for "image/jpg", any other MIME type as it is.
        :rtype: str
        """
        return "image/jpeg" if mime_type == "image/jpg" else mime_type
