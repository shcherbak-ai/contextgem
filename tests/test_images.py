# SPDX-FileCopyrightText: Shcherbak AI AS
# SPDX-License-Identifier: Apache-2.0

"""
Module defining tests for images and vision.
"""

from __future__ import annotations

import base64
import json
import os
import struct
from io import BytesIO
from pathlib import Path
from typing import Any
from unittest.mock import patch

import litellm
import pytest
from PIL import ExifTags, ImageOps
from PIL import Image as PILImage
from PIL.JpegImagePlugin import JpegImageFile

from contextgem.internal.base.concepts import _Concept
from contextgem.public import (
    Aspect,
    ContextGemWarning,
    DateConcept,
    Document,
    DocumentLLM,
    DocumentModelGroup,
    Image,
    JsonObjectConcept,
    JsonObjectExample,
    NumericalConcept,
    StringConcept,
)
from contextgem.public.utils import create_image, image_to_base64
from tests.base import BaseTest
from tests.utils import get_project_root_path, get_test_document_text


class TestImages(BaseTest):
    """
    Tests for images, and for the extraction from images and multimodal documents.
    """

    # Shared objects passed to the `parametrize` decorators of the tests below.
    # The decorators are evaluated in the class body, where the attributes inherited
    # from the base class are not in scope, so the names are bound here.
    llm_extractor = BaseTest.llm_extractor
    llm_reasoner = BaseTest.llm_reasoner
    model_group = BaseTest.model_group

    def test_init_and_attach_image(self):
        """
        Tests for constructing a Image instance and attaching it to a Document instance.
        """

        with pytest.raises(ValueError):
            Image()  # ty: ignore[missing-argument]
        with pytest.raises(ValueError):
            Image(
                mime_type="image/weoighwe",  # invalid MIME type  # type: ignore
                base64_data="base 64 encoded string",
            )
        with pytest.raises(ValueError):
            Image(
                mime_type="image/png",
                base64_data="base 64 encoded string",
                extra=True,  # ty: ignore[unknown-argument]  # extra fields not permitted
            )
        # A document does not depend on the format of its images, which only the
        # requests of an LLM use (see `test_create_image` for the formats)
        image = self.test_img_png_invoice
        document = Document(images=[image])
        with pytest.raises(ValueError):
            Document(images=[image, image])  # duplicate images with same base64 string

        # Test instance serialization and cloning
        self.check_instance_serialization_and_cloning(document)

    @pytest.mark.parametrize(
        "test_image_path",
        [
            "tests/images/invoices/invoice.png",
            "tests/images/invoices/invoice.jpg",
            "tests/images/invoices/invoice.webp",
        ],
    )
    def test_create_image(self, test_image_path: str):
        """
        Tests for the `create_image` utility function with various input types.
        """
        project_root = get_project_root_path()
        full_image_path = project_root / test_image_path

        # Ensure test image exists
        assert full_image_path.exists(), f"Test image not found: {full_image_path}"

        # Test 1: Create Image from file path (string)
        img_from_str_path = create_image(str(full_image_path))
        assert isinstance(img_from_str_path, Image)
        assert img_from_str_path.base64_data
        assert img_from_str_path.mime_type in ["image/png", "image/jpeg", "image/webp"]

        # Test 2: Create Image from file path (Path object)
        img_from_path_obj = create_image(full_image_path)
        assert isinstance(img_from_path_obj, Image)
        assert img_from_path_obj.base64_data
        assert img_from_path_obj.mime_type in ["image/png", "image/jpeg", "image/webp"]

        # Test 3: Create Image from PIL Image object
        pil_image = PILImage.open(full_image_path)
        img_from_pil = create_image(pil_image)
        assert isinstance(img_from_pil, Image)
        assert img_from_pil.base64_data
        assert img_from_pil.mime_type in ["image/png", "image/jpeg", "image/webp"]

        # Test 4: Create Image from file handle
        with open(full_image_path, "rb") as f:
            img_from_file_handle = create_image(f)
            assert isinstance(img_from_file_handle, Image)
            assert img_from_file_handle.base64_data
            assert img_from_file_handle.mime_type in [
                "image/png",
                "image/jpeg",
                "image/webp",
            ]

        # Test 5: Create Image from raw bytes
        with open(full_image_path, "rb") as f:
            image_bytes = f.read()
        img_from_bytes = create_image(image_bytes)
        assert isinstance(img_from_bytes, Image)
        assert img_from_bytes.base64_data
        assert img_from_bytes.mime_type in ["image/png", "image/jpeg", "image/webp"]

        # Test 6: Create Image from BytesIO
        buffer = BytesIO(image_bytes)
        img_from_bytesio = create_image(buffer)
        assert isinstance(img_from_bytesio, Image)
        assert img_from_bytesio.base64_data
        assert img_from_bytesio.mime_type in ["image/png", "image/jpeg", "image/webp"]

        # Test 7: Verify all methods produce equivalent results
        # (they should have the same MIME type and base64 data)
        expected_mime_type = img_from_str_path.mime_type
        assert img_from_path_obj.mime_type == expected_mime_type
        assert img_from_pil.mime_type == expected_mime_type
        assert img_from_file_handle.mime_type == expected_mime_type
        assert img_from_bytes.mime_type == expected_mime_type
        assert img_from_bytesio.mime_type == expected_mime_type

        # All should have same base64 data
        expected_base64 = img_from_str_path.base64_data
        assert img_from_path_obj.base64_data == expected_base64
        # assert img_from_pil.base64_data == expected_base64  # ignore due to PIL compression
        assert img_from_file_handle.base64_data == expected_base64
        assert img_from_bytes.base64_data == expected_base64
        assert img_from_bytesio.base64_data == expected_base64

        # Test 8: A PIL Image without a format, e.g. created in memory, is saved
        # as PNG, with its pixels
        pil_image_no_format = PILImage.new("RGB", (100, 100), color="red")
        assert pil_image_no_format.format is None
        img_from_pil_no_format = create_image(pil_image_no_format)
        assert img_from_pil_no_format.mime_type == "image/png"
        with PILImage.open(
            BytesIO(base64.b64decode(img_from_pil_no_format.base64_data))
        ) as decoded_image:
            assert decoded_image.format == "PNG"
            assert decoded_image.size == (100, 100)
            assert decoded_image.getpixel((0, 0)) == (255, 0, 0)

        # Test error scenarios
        # Test 1: Non-existent file path
        with pytest.raises(FileNotFoundError):
            create_image("non_existent_image.jpg")

        # Test 2: Invalid bytes data
        with pytest.raises(OSError, match="Cannot open image from bytes data"):
            create_image(b"invalid image data")

        # Test 3: Invalid file-like object
        invalid_buffer = BytesIO(b"not an image")
        with pytest.raises(OSError, match="Cannot open image from file-like object"):
            create_image(invalid_buffer)

    def test_image_to_base64(self):
        """
        Tests for the `image_to_base64` utility function with various input types.
        It encodes the bytes of an image whatever its format is.
        """
        project_root = get_project_root_path()
        full_image_path = project_root / "tests/images/invoices/invoice.png"

        # Ensure test image exists
        assert full_image_path.exists(), f"Test image not found: {full_image_path}"

        # Test 1: Convert from file path (string)
        base64_from_str_path = image_to_base64(str(full_image_path))
        assert isinstance(base64_from_str_path, str)

        # Test 2: Convert from file path (Path object)
        base64_from_path_obj = image_to_base64(full_image_path)
        assert isinstance(base64_from_path_obj, str)

        # Test 3: Convert from file handle
        with open(full_image_path, "rb") as f:
            base64_from_file_handle = image_to_base64(f)
            assert isinstance(base64_from_file_handle, str)

        # Test 4: Convert from raw bytes
        with open(full_image_path, "rb") as f:
            image_bytes = f.read()
        base64_from_bytes = image_to_base64(image_bytes)
        assert isinstance(base64_from_bytes, str)

        # Test 5: Convert from BytesIO
        buffer = BytesIO(image_bytes)
        base64_from_bytesio = image_to_base64(buffer)
        assert isinstance(base64_from_bytesio, str)

        # Test 6: Verify all methods produce identical results
        # (they should all have the same base64 data for the same source)
        assert base64_from_str_path == base64_from_path_obj
        assert base64_from_str_path == base64_from_file_handle
        assert base64_from_str_path == base64_from_bytes
        assert base64_from_str_path == base64_from_bytesio

        # Test error scenarios
        # Test 1: Non-existent file path
        with pytest.raises(FileNotFoundError):
            image_to_base64("non_existent_image.jpg")

        # Test 2: Invalid file-like object that can't be read
        invalid_buffer = BytesIO(b"some data")
        invalid_buffer.close()  # Close the buffer to make it unreadable
        with pytest.raises(OSError, match="Cannot read from file-like object"):
            image_to_base64(invalid_buffer)

    def test_document_of_images_has_no_sentences_to_segment(self):
        """
        Tests that a document with images only, which has no paragraphs, is
        created with ``pre_segment_sentences=True``, and that a multimodal concept
        with references to sentences is extracted from it, without references, as
        one with references to paragraphs is.
        """
        image = self.test_img_png_invoice
        assert Document(images=[image], pre_segment_sentences=True).paragraphs == []

        async def acompletion_stub(**kwargs: Any) -> Any:
            """
            Simulates the LLM API with the answer for the concept of the request.

            :param kwargs: Keyword arguments of ``litellm.acompletion``.
            :type kwargs: Any
            :return: The simulated response.
            :rtype: Any
            """
            answer = [{"concept_id": "C0", "extracted_items": ["Acme"]}]
            return litellm.mock_completion(**kwargs, mock_response=json.dumps(answer))

        llm = DocumentLLM(
            model="openai/gpt-6-luna", api_key="test_api_key", role="extractor_vision"
        )
        for reference_depth in ("paragraphs", "sentences"):
            document = Document(images=[image])
            document.concepts = [
                StringConcept(
                    name="Seller",
                    description="Name of the seller",
                    model_role="extractor_vision",
                    modality="multimodal",
                    add_references=True,
                    reference_depth=reference_depth,
                )
            ]
            with (
                patch.object(litellm, "acompletion", acompletion_stub),
                pytest.warns(ContextGemWarning, match="References will not be added"),
            ):
                (concept,) = llm.extract_concepts_from_document(document)
            (item,) = concept.extracted_items
            assert item.value == "Acme"
            assert not item.reference_paragraphs
            assert not item.reference_sentences

    @pytest.mark.vcr
    def test_vision(self):
        """
        Tests for data extraction from document images using vision API.
        """
        with pytest.raises(ValueError):
            Document(images=[])

        # Invoice
        document_concepts = [
            StringConcept(
                name="Invoice number",
                description="Number of the invoice",
                modality="image",
                add_justifications=True,
            ),
            JsonObjectConcept(
                name="Service items",
                description="Service items, their quantity and price",
                structure={
                    "service_name": str,
                    "quantity": int,
                    "price": str,
                },
                examples=[
                    JsonObjectExample(
                        content={
                            "service_name": "Service 1",
                            "quantity": 1,
                            "price": "100.00 EUR",
                        }
                    )
                ],
                model_role="reasoner",
                modality="image",
                add_justifications=True,
            ),
            JsonObjectConcept(
                name="Invoice amounts",
                description="Invoice amounts as they appear in the invoice",
                structure={
                    "line": str,
                    "amount": str,
                },
                modality="image",
            ),
            NumericalConcept(
                name="Total invoice amount",
                description="Total amount of the invoice",
                modality="image",
                numeric_type="float",
                add_justifications=True,
            ),
        ]
        document = Document(
            images=[self.test_img_png_invoice], concepts=document_concepts
        )

        self.config_llm_async_limiter_for_mock_responses(self.model_group)

        self.compare_with_concurrent_execution(
            llm=self.model_group,
            expected_n_calls_no_concurrency=3,
            expected_n_calls_with_concurrency=4,
            func=self.model_group.extract_concepts_from_document,
            func_kwargs={
                "document": document,
            },
            original_container=list(document_concepts),
            assigned_container=list(document.concepts),
            assigned_instance_class=_Concept,
        )

        # Other
        document_concepts = [
            NumericalConcept(
                name="Number of bedrooms",
                description="Number of bedrooms in the floor plan",
                model_role="reasoner",
                modality="image",
                numeric_type="int",
                add_justifications=True,
            ),
            NumericalConcept(
                name="Number of balconies",
                description="Number of balconies in the floor plan",
                model_role="reasoner",
                modality="image",
                numeric_type="int",
                add_justifications=True,
            ),
            StringConcept(
                name="Room names",
                description="Names of the rooms in the floor plan",
                modality="image",
            ),
        ]
        document = Document(
            images=[self.test_img_png_apt_plan], concepts=document_concepts
        )

        self.compare_with_concurrent_execution(
            llm=self.model_group,
            expected_n_calls_no_concurrency=2,
            expected_n_calls_with_concurrency=3,
            func=self.model_group.extract_concepts_from_document,
            func_kwargs={
                "document": document,
            },
            original_container=list(document_concepts),
            assigned_container=list(document.concepts),
            assigned_instance_class=_Concept,
        )

        self.log_extracted_items_for_instance(
            document.get_concept_by_name("Number of bedrooms")
        )
        self.log_extracted_items_for_instance(
            document.get_concept_by_name("Number of balconies")
        )
        self.log_extracted_items_for_instance(
            document.get_concept_by_name("Room names")
        )

        # Check usage tokens
        self.check_usage(self.model_group)
        # Check cost
        self.check_cost(self.model_group)

        # Test error when model is not vision-capable
        llm_not_vision_capable = DocumentLLM(
            model="cerebras/llama-3.3-70b",
            api_key=os.getenv("CONTEXTGEM_OPENAI_API_KEY"),
        )
        with pytest.raises(ValueError, match="does not support vision"):
            llm_not_vision_capable.chat(
                "What's the type of this document?", images=[self.test_img_png_invoice]
            )

    @pytest.mark.vcr
    @pytest.mark.parametrize("llm", [llm_extractor, llm_reasoner, model_group])
    def test_multimodal_concepts(self, llm: DocumentLLM | DocumentModelGroup):
        """
        Tests for multimodal concept extraction from multimodal document (text + images).
        """

        # ===Text + images===
        # Clone for method-scoped state modification
        document_multimodal = self.document_multimodal.clone()
        document_multimodal.add_concepts(
            [
                StringConcept(
                    name="Invoice number",
                    description="Number of the invoice",
                    modality="multimodal",
                    add_references=True,
                    add_justifications=True,
                ),
                DateConcept(
                    name="Invoice date",
                    description="Date of the invoice",
                    modality="multimodal",
                    add_references=True,
                    reference_depth="sentences",
                ),
            ]
        )
        with pytest.warns(
            UserWarning,
            match="When extracting from images, references will not be added",
        ):
            # Document has both text and images - warns that refs will be added only for text
            llm.extract_concepts_from_document(document_multimodal)
        concept_invoice_number = document_multimodal.get_concept_by_name(
            "Invoice number"
        )
        concept_invoice_date = document_multimodal.get_concept_by_name("Invoice date")
        if llm is not self.llm_reasoner:
            self.log_extracted_items_for_instance(concept_invoice_number)
            assert concept_invoice_number.extracted_items
            assert concept_invoice_number.extracted_items[0].reference_paragraphs
            assert concept_invoice_number.extracted_items[0].justification
            assert not all(
                i.reference_paragraphs for i in concept_invoice_number.extracted_items
            )  # refs will be added only for text content, not for images
            assert all(i.justification for i in concept_invoice_number.extracted_items)
        else:
            self.log_extracted_items_for_instance(concept_invoice_date)
            assert concept_invoice_date.extracted_items
            assert concept_invoice_date.extracted_items[0].reference_paragraphs
            assert concept_invoice_date.extracted_items[0].reference_sentences
            assert not all(
                i.reference_paragraphs for i in concept_invoice_date.extracted_items
            )  # refs will be added only for text content, not for images

        # Test together with aspects and other concepts routed to different LLMs
        if isinstance(llm, DocumentModelGroup):
            document_multimodal.add_aspects(
                [
                    Aspect(
                        name="Invoices",
                        description="Provisions on invoices in the contract",
                        concepts=[
                            NumericalConcept(
                                name="Invoice number",
                                description="Number of the invoice",
                            )
                        ],
                    )
                ]
            )
            llm.extract_aspects_from_document(document_multimodal)
            assert document_multimodal.aspects[0].extracted_items
            document_multimodal.add_concepts(
                [
                    StringConcept(
                        name="Document type",
                        description="Guess the type of the document",
                        model_role="reasoner",
                        add_justifications=True,
                    )
                ]
            )
            llm.extract_all(document_multimodal, overwrite_existing=True)
            document_type_concept = document_multimodal.get_concept_by_name(
                "Document type"
            )
            assert document_type_concept.extracted_items
            self.log_extracted_items_for_instance(document_type_concept)
            assert document_multimodal.aspects[0].concepts[0].extracted_items

        # ===Text only===
        document = Document(raw_text=get_test_document_text())
        document.add_concepts(
            [
                StringConcept(
                    name="Document type",
                    description="Type of the document",
                    modality="multimodal",
                )
            ]
        )
        llm.extract_concepts_from_document(document)
        document_type_concept = document.get_concept_by_name("Document type")
        assert document_type_concept.extracted_items

        # ===Images only===
        document = Document(images=[self.test_img_png_invoice])
        document.add_concepts(
            [
                StringConcept(
                    name="Invoice number",
                    description="Number of the invoice",
                    modality="multimodal",
                )
            ]
        )
        llm.extract_concepts_from_document(document)
        invoice_number_concept = document.get_concept_by_name("Invoice number")
        assert invoice_number_concept.extracted_items

    def test_create_image_from_mpo(self, tmp_path: Path):
        """
        Tests that a photo saved as MPO, i.e. as a JPEG image followed by further
        images, as phones and cameras save photos in a ``.jpg`` file, is taken as
        a JPEG image: a file or its bytes as they are, and a PIL image as a JPEG
        image without the further images.
        """
        photo = PILImage.new("RGB", (16, 8), "red")
        buffer = BytesIO()
        photo.save(
            buffer,
            format="MPO",
            save_all=True,
            append_images=[PILImage.new("RGB", (16, 8), "blue")],
        )
        photo_bytes = buffer.getvalue()
        photo_path = tmp_path / "photo.jpg"
        photo_path.write_bytes(photo_bytes)
        with PILImage.open(photo_path) as opened_photo:
            assert opened_photo.format == "MPO"

        for source in (photo_path, str(photo_path), photo_bytes, BytesIO(photo_bytes)):
            image = create_image(source)
            assert image.mime_type == "image/jpeg"
            assert base64.b64decode(image.base64_data) == photo_bytes
        # A decoder that knows JPEG only reads the first image of the bytes
        with JpegImageFile(BytesIO(photo_bytes)) as decoded_image:
            assert decoded_image.format == "JPEG"
            assert decoded_image.size == (16, 8)
            red, _, blue = decoded_image.tobytes()[:3]
            assert red > 200
            assert blue < 50

        with PILImage.open(photo_path) as opened_photo:
            image = create_image(opened_photo)
        assert image.mime_type == "image/jpeg"
        with PILImage.open(BytesIO(base64.b64decode(image.base64_data))) as saved_image:
            assert saved_image.format == "JPEG"
            assert saved_image.size == (16, 8)
            red, _, blue = saved_image.tobytes()[:3]
            assert red > 200
            assert blue < 50

    @pytest.mark.parametrize(
        ("mode", "saved_mode"),
        [
            # The modes that PNG can hold
            ("1", "1"),
            ("L", "L"),
            ("LA", "LA"),
            ("P", "P"),
            ("RGB", "RGB"),
            ("RGBA", "RGBA"),
            ("I;16", "I;16"),
            # ... and those that it cannot hold
            ("CMYK", "RGB"),
            ("HSV", "RGB"),
            ("LAB", "RGB"),
            ("RGBX", "RGB"),
            ("YCbCr", "RGB"),
            ("La", "LA"),
            ("PA", "RGBA"),
            ("RGBa", "RGBA"),
        ],
    )
    def test_create_image_from_pil_image_mode(self, mode: str, saved_mode: str):
        """
        Tests that a PIL image without a format is saved as PNG in any mode that has
        colors: as it is in a mode that PNG can hold, and converted to a mode that
        keeps its colors, and its alpha channel, in another one.
        """
        picture = PILImage.new("RGBA", (16, 8), (200, 40, 30, 128))
        picture.paste((20, 90, 220, 255), (0, 0, 8, 8))
        if mode == "La":
            # Pillow converts only this mode to it
            picture = picture.convert("LA")
        elif mode not in ("LA", "PA", "RGBA", "RGBa"):
            picture = picture.convert("RGB")
        source = picture.convert(mode)
        source.info["icc_profile"] = b"The color profile of the source"
        assert source.mode == mode
        assert source.format is None

        image = create_image(source)
        assert image.mime_type == "image/png"
        image_bytes = base64.b64decode(image.base64_data)
        with PILImage.open(BytesIO(image_bytes)) as saved_image:
            assert saved_image.format == "PNG"
            assert saved_image.mode == saved_mode
            assert saved_image.tobytes() == source.convert(saved_mode).tobytes()
            # The color profile of a converted image does not describe its colors
            # when those of the source were not RGB
            assert ("icc_profile" in saved_image.info) is (mode not in ("CMYK", "LAB"))
        # The source is left as it is
        assert source.mode == mode
        assert "icc_profile" in source.info

        if mode == saved_mode:
            # The bytes of a mode that PNG can hold are those that Pillow writes
            # for the image itself
            buffer = BytesIO()
            source.save(buffer, format="PNG", optimize=False)
            assert image_bytes == buffer.getvalue()

    @pytest.mark.parametrize("mode", ["F", "I;16L"])
    def test_create_image_from_pil_image_mode_without_colors(self, mode: str):
        """
        Tests that a PIL image in a mode that PNG cannot hold, whose values do not say
        what is black and what is white, is rejected with an error that names the mode,
        rather than saved with the values cut off at 255.
        """
        with pytest.raises(ValueError, match=f"mode `{mode}` cannot be saved as PNG"):
            create_image(PILImage.new(mode, (16, 8), 300))
        # ... and taken when it is converted as the error says
        source = PILImage.new(mode, (16, 8), 100)
        assert create_image(source.convert("L")).mime_type == "image/png"

    def test_image_mime_type_of_jpeg(self):
        """
        Tests that the MIME type "image/jpg", which is not registered, is changed to
        "image/jpeg" wherever it is given, so that the requests have the one that
        the providers list. The other MIME types are kept.
        """
        base64_data = image_to_base64(b"The bytes of an image")
        image = Image(mime_type="image/jpg", base64_data=base64_data)
        assert image.mime_type == "image/jpeg"
        assert image.to_dict()["mime_type"] == "image/jpeg"
        # ... also when it is set later, or read from serialized data
        image.mime_type = "image/jpg"
        assert image.mime_type == "image/jpeg"
        data = image.to_dict() | {"mime_type": "image/jpg"}
        assert Image.from_dict(data).mime_type == "image/jpeg"

        sent_urls: list[str] = []

        async def acompletion_stub(**kwargs: Any) -> Any:
            """
            Simulates the LLM API, and keeps the URLs of the images of the request.

            :param kwargs: Keyword arguments of ``litellm.acompletion``.
            :type kwargs: Any
            :return: The simulated response.
            :rtype: Any
            """
            sent_urls.extend(
                part["image_url"]["url"]
                for part in kwargs["messages"][-1]["content"]
                if part["type"] == "image_url"
            )
            return litellm.mock_completion(**kwargs, mock_response="An invoice.")

        llm = DocumentLLM(
            model="openai/gpt-6-luna", api_key="test_api_key", system_message=""
        )
        with patch.object(litellm, "acompletion", acompletion_stub):
            answer = llm.chat(
                "What is in the image?",
                images=[Image(mime_type="image/jpg", base64_data=base64_data)],
            )
        assert answer == "An invoice."
        assert sent_urls == [f"data:image/jpeg;base64,{base64_data}"]

        for mime_type in ("image/jpeg", "image/png", "image/webp"):
            image = Image(mime_type=mime_type, base64_data=base64_data)
            assert image.mime_type == mime_type

    @staticmethod
    def _get_photo_and_picture(
        image_format: str, orientation: int
    ) -> tuple[PILImage.Image, PILImage.Image]:
        """
        Returns an opened photo with the orientation in its EXIF data, next to
        the place where it was taken, and the picture that it shows.

        :param image_format: The format of the file, as Pillow names it.
        :type image_format: str
        :param orientation: The orientation, from 1 to 8.
        :type orientation: int
        :return: The photo and its upright picture, which has another size and
            other colors in each other orientation.
        :rtype: tuple[PILImage.Image, PILImage.Image]
        """
        picture = PILImage.new("RGB", (48, 32), "white")
        for color, box in (
            ("red", (0, 0, 16, 16)),
            ("blue", (32, 0, 48, 16)),
            ("green", (0, 16, 16, 32)),
        ):
            picture.paste(color, box)
        # How the camera has to turn the picture for a viewer to turn it back
        transposition = {
            2: PILImage.Transpose.FLIP_LEFT_RIGHT,
            3: PILImage.Transpose.ROTATE_180,
            4: PILImage.Transpose.FLIP_TOP_BOTTOM,
            5: PILImage.Transpose.TRANSPOSE,
            6: PILImage.Transpose.ROTATE_90,
            7: PILImage.Transpose.TRANSVERSE,
            8: PILImage.Transpose.ROTATE_270,
        }.get(orientation)
        stored_picture = (
            picture if transposition is None else picture.transpose(transposition)
        )
        exif = PILImage.Exif()
        exif[ExifTags.Base.Orientation] = orientation
        exif.get_ifd(ExifTags.IFD.GPSInfo)[ExifTags.GPS.GPSLatitudeRef] = "N"
        # Pillow opens a photo as MPO only if it is followed by a further image
        further = (
            {"save_all": True, "append_images": [PILImage.new("RGB", (48, 32))]}
            if image_format == "MPO"
            else {}
        )
        buffer = BytesIO()
        stored_picture.save(buffer, format=image_format, exif=exif, **further)
        photo = PILImage.open(BytesIO(buffer.getvalue()))
        assert photo.format == image_format
        assert photo.getexif()[ExifTags.Base.Orientation] == orientation
        assert photo.getexif().get_ifd(ExifTags.IFD.GPSInfo)
        return photo, picture

    @pytest.mark.parametrize("orientation", range(1, 9))
    @pytest.mark.parametrize(
        ("image_format", "mime_type", "tolerance"),
        [
            ("JPEG", "image/jpeg", 16),
            ("MPO", "image/jpeg", 16),
            ("PNG", "image/png", 0),
            ("WEBP", "image/webp", 16),
        ],
    )
    def test_create_image_from_pil_image_orientation(
        self, image_format: str, mime_type: str, tolerance: int, orientation: int
    ):
        """
        Tests that an opened photo is saved with its picture upright, as
        the orientation in its EXIF data says, as Pillow does not write this data,
        and that the photo itself is not changed. An image that Pillow made of
        the photo is saved as it is, as it may have been turned already.
        """

        def assert_picture(image: Image, size: tuple[int, int]) -> None:
            """
            Checks that the image shows the upright picture and has no EXIF data.

            :param image: The created image.
            :type image: Image
            :param size: The size that the image is to have.
            :type size: tuple[int, int]
            """
            image_bytes = base64.b64decode(image.base64_data)
            with PILImage.open(BytesIO(image_bytes)) as saved_image:
                assert saved_image.size == size
                # The middle of each of the areas of the picture, as JPEG and WebP
                # mix the colors where two areas meet
                saved_colors, colors = (
                    shown.convert("RGB").resize((3, 2), PILImage.Resampling.NEAREST)
                    for shown in (saved_image, picture)
                )
                assert all(
                    abs(saved_value - value) <= tolerance
                    for saved_value, value in zip(
                        saved_colors.tobytes(), colors.tobytes(), strict=True
                    )
                )
                if tolerance == 0 and size == picture.size:
                    assert saved_image.tobytes() == picture.tobytes()
                assert "exif" not in saved_image.info
                assert not saved_image.getexif()

        photo, picture = self._get_photo_and_picture(image_format, orientation)
        photo.load()
        state = photo.format, photo.mode, photo.size, photo.info.copy(), photo.tobytes()
        image = create_image(photo)
        assert image.mime_type == mime_type
        assert_picture(image, picture.size)
        # An image that Pillow makes of the photo has its EXIF data, but no format.
        # Its bytes are those that Pillow writes for it, whether its picture was
        # turned or not
        for derived_photo in (
            photo.rotate(270, expand=True),
            photo.transpose(PILImage.Transpose.ROTATE_270),
            photo.resize((20, 10)),
            photo.copy(),
        ):
            assert derived_photo.format is None
            assert derived_photo.getexif()[ExifTags.Base.Orientation] == orientation
            image = create_image(derived_photo)
            assert image.mime_type == "image/png"
            buffer = BytesIO()
            derived_photo.save(buffer, format="PNG", optimize=False)
            assert base64.b64decode(image.base64_data) == buffer.getvalue()
        # ... and is upright when it is made of the upright photo
        assert_picture(
            create_image(ImageOps.exif_transpose(photo).resize((24, 16))), (24, 16)
        )

        assert state == (
            photo.format,
            photo.mode,
            photo.size,
            photo.info,
            photo.tobytes(),
        )
        assert photo.getexif()[ExifTags.Base.Orientation] == orientation
        if orientation == 1:
            # The bytes of an upright photo are those that Pillow writes for it
            buffer = BytesIO()
            photo.save(
                buffer,
                format="JPEG" if image_format == "MPO" else image_format,
                optimize=False,
            )
            assert (
                base64.b64decode(create_image(photo).base64_data) == buffer.getvalue()
            )

        # An operation on the opened photo itself, which keeps its format
        photo.thumbnail((24, 24))
        image = create_image(photo)
        assert image.mime_type == mime_type
        assert_picture(image, (24, 16))

    def test_create_image_from_pil_image_damaged_exif(self):
        """
        Tests that an opened photo with EXIF data that Pillow cannot read is saved as
        it is, and that one with an orientation that Pillow can read is saved upright,
        also when Pillow could not write the other EXIF data again.
        """
        # The maker of the camera, a text, as a fraction, and the orientation
        fraction_of_maker = (
            struct.pack("<2sHLH", b"II", 42, 8, 2)
            + struct.pack("<HHLL", ExifTags.Base.Make, 5, 1, 38)
            + struct.pack("<HHLHH", ExifTags.Base.Orientation, 3, 1, 6, 0)
            + struct.pack("<LLL", 0, 1, 2)
        )
        picture = PILImage.new("RGB", (16, 8), "red")
        for exif, size in (
            (b"Not EXIF data", (16, 8)),
            (fraction_of_maker, (8, 16)),
        ):
            for image_format in ("PNG", "WEBP", "JPEG"):
                buffer = BytesIO()
                picture.save(buffer, format=image_format, exif=b"Exif\x00\x00" + exif)
                with PILImage.open(BytesIO(buffer.getvalue())) as photo:
                    assert "exif" in photo.info
                    image = create_image(photo)
                image_bytes = base64.b64decode(image.base64_data)
                with PILImage.open(BytesIO(image_bytes)) as saved_image:
                    assert saved_image.format == image_format
                    assert saved_image.size == size

    @pytest.mark.parametrize("image_format", ["JPEG", "MPO"])
    def test_create_image_from_pil_image_jpeg_mode_changed(self, image_format: str):
        """
        Tests that an image opened from a JPEG file that has been given an alpha
        channel or a palette, which JPEG cannot hold, is saved as PNG with it.
        Pillow changes the opened image itself, which stays a JPEG image for it.
        """
        for mode, changed_mode in (("RGB", "RGBA"), ("L", "LA"), ("L", "P")):
            buffer = BytesIO()
            source = PILImage.new(mode, (16, 8), "white")
            if image_format == "MPO":
                # Pillow opens it as MPO only if it is followed by a further image
                source.save(buffer, format="MPO", save_all=True, append_images=[source])
            else:
                source.save(buffer, format=image_format)
            with PILImage.open(BytesIO(buffer.getvalue())) as opened_image:
                assert create_image(opened_image).mime_type == "image/jpeg"
                if changed_mode == "P":
                    opened_image.putpalette([200, 40, 30] * 256)
                else:
                    opened_image.putalpha(128)
                assert opened_image.format == image_format
                assert opened_image.mode == changed_mode
                image = create_image(opened_image)
                assert image.mime_type == "image/png"
                image_bytes = base64.b64decode(image.base64_data)
                with PILImage.open(BytesIO(image_bytes)) as saved_image:
                    assert saved_image.mode == changed_mode
                    assert (
                        saved_image.convert("RGBA").tobytes()
                        == opened_image.convert("RGBA").tobytes()
                    )
