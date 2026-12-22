# SPDX-FileCopyrightText: Shcherbak AI AS
# SPDX-License-Identifier: Apache-2.0

"""
Module defining tests for serialization.
"""

from __future__ import annotations

import json
import re
import types
from collections.abc import Callable
from copy import deepcopy
from datetime import date
from pathlib import Path
from typing import Any, ClassVar, Literal
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from contextgem import __version__
from contextgem.internal.base import llms as llms_module
from contextgem.internal.base.concepts import _Concept
from contextgem.internal.base.items import _ExtractedItem
from contextgem.internal.base.serialization import _InstanceSerializer
from contextgem.internal.data_models import _Message, _ModelCost, _ModelUsage
from contextgem.internal.items import (
    _BooleanItem,
    _DateItem,
    _FloatItem,
    _IntegerItem,
    _IntegerOrFloatItem,
    _JsonObjectItem,
    _LabelItem,
    _StringItem,
)
from contextgem.public import (
    Aspect,
    BooleanConcept,
    ChatSession,
    DateConcept,
    Document,
    DocumentDecisionModel,
    DocumentLLM,
    DocumentModelGroup,
    ExtractionPipeline,
    Image,
    JsonObjectConcept,
    JsonObjectExample,
    LabelConcept,
    ModelPricing,
    NumericalConcept,
    Paragraph,
    RatingConcept,
    Sentence,
    StringConcept,
    StringExample,
)
from tests.base import BaseTest


class TestSerialization(BaseTest):
    """
    Tests for the serialization, deserialization and cloning of instances.
    """

    # Shared objects passed to the `parametrize` decorators of the tests below.
    # The decorators are evaluated in the class body, where the attributes inherited
    # from the base class are not in scope, so the names are bound here.
    document = BaseTest.document
    document_ua = BaseTest.document_ua
    document_zh = BaseTest.document_zh
    llm_extractor = BaseTest.llm_extractor
    model_group = BaseTest.model_group

    @pytest.mark.vcr
    @pytest.mark.parametrize(
        "document",
        [
            document,
            document_ua,
            document_zh,
        ],
    )
    @pytest.mark.parametrize("llm", [model_group, llm_extractor])
    def test_serialization_and_cloning(
        self, document: Document, llm: DocumentModelGroup | DocumentLLM
    ):
        """
        Tests for custom serialization, deserialization, and cloning of application class instances,
        with preservation of the relevant private attributes.
        """

        self.config_llm_async_limiter_for_mock_responses(llm)

        self.config_llms_for_output_lang(document, llm)

        document = document.clone()  # clone for method-scoped state modification

        # Extraction pipeline serialization
        self.check_instance_serialization_and_cloning(self.extraction_pipeline)
        for aspect in self.extraction_pipeline.aspects:
            self.check_instance_serialization_and_cloning(aspect)
            for concept in aspect.concepts:
                self.check_instance_serialization_and_cloning(concept)
        for concept in self.extraction_pipeline.concepts:
            self.check_instance_serialization_and_cloning(concept)

        # Processed document serialization
        document_aspects = [
            Aspect(
                name="Term and termination",
                description="All clauses addressing term and termination of the contract.",
                concepts=[
                    NumericalConcept(
                        name="Duration",
                        description="Contract duration",
                        numeric_type="int",
                        add_justifications=True,
                        add_references=True,
                        reference_depth="sentences",
                        singular_occurrence=True,
                    ),
                    JsonObjectConcept(
                        name="Duration in years",
                        description="Contract duration in years, if specified.",
                        structure={"years": int | None},
                        examples=[
                            JsonObjectExample(content={"years": 10}),
                            JsonObjectExample(content={"years": None}),
                        ],
                        singular_occurrence=True,
                    ),
                    RatingConcept(
                        name="NDA term adequacy",
                        description="Rate the adequacy of the length of the NDA term, "
                        "from a best practice perspective.",
                        rating_scale=(1, 5),
                        add_justifications=True,
                        justification_depth="balanced",
                        justification_max_sents=5,
                        singular_occurrence=True,
                    ),
                ],
            ),
            Aspect(
                name="Parties",
                description="Parties to the agreement",
                concepts=[
                    StringConcept(
                        name="Contract party name and role",
                        description="Contract party name and role in the contract. "
                        "Exclude information on individual signatories. "
                        "Example: Company ABC (Supplier).",
                        singular_occurrence=False,
                    ),
                    LabelConcept(
                        name="Party types",
                        description="The types of parties involved in the agreement.",
                        labels=[
                            "Individual",
                            "Corporation",
                            "Government entity",
                            "Non-profit organization",
                            "Partnership",
                        ],
                        classification_type="multi_label",
                    ),
                ],
                reference_depth="sentences",
            ),
        ]
        document_images = [
            self.test_img_jpg_invoice,
            self.test_img_jpg_2_invoice,
        ]
        document_concepts = [
            DateConcept(
                name="Start date",
                description="Contract start date",
                add_justifications=True,
                add_references=True,
                reference_depth="sentences",
                singular_occurrence=True,
            ),
            BooleanConcept(
                name="Is a contract",
                description="Document is a contract",
                model_role="reasoner",
                add_justifications=True,
                singular_occurrence=True,
            ),
            LabelConcept(
                name="Contract type",
                description="The type(s) of contract represented by this document",
                labels=[
                    "Non-disclosure agreement",
                    "Employment contract",
                    "Service agreement",
                    "Sales contract",
                    "Lease agreement",
                    "Licensing agreement",
                ],
                classification_type="multi_label",
                model_role="reasoner",
                singular_occurrence=True,  # global document classification
            ),
            StringConcept(
                name="Title",
                description="Contract title",
                singular_occurrence=True,
            ),
            NumericalConcept(
                name="Duration in years",
                description="Contract duration in years",
                model_role="reasoner",
                numeric_type="int",
                add_justifications=True,
                singular_occurrence=True,
            ),
            JsonObjectConcept(
                name="Key aspects",
                description="Names and summaries of key aspects covered in the document",
                structure={
                    "aspects_names_and_summaries": [
                        {
                            "aspect_name": str,
                            "aspect_summary": str,
                        }
                    ]  # intentionally overcomplicated structure
                },
                singular_occurrence=True,
            ),
            RatingConcept(
                name="Contract quality",
                description="Rate contract quality from the perspective "
                "of its adherence to best practices in NDA drafting.",
                rating_scale=(1, 10),
                add_justifications=True,
                justification_depth="comprehensive",
                justification_max_sents=10,
                singular_occurrence=True,
            ),
            StringConcept(
                name="Section titles",
                description="Section titles in the contract",
                singular_occurrence=False,
            ),
            # Vision-related
            BooleanConcept(
                name="Invoice check",
                description="Whether the attached images contain an invoice",
                model_role="reasoner",
                modality="image",
                singular_occurrence=True,
            ),
            StringConcept(
                name="Invoice amount",
                description="The total amount of the attached invoice",
                modality="image",
                singular_occurrence=False,  # multiple invoices in the document
            ),
            StringConcept(
                name="Invoice number",
                description="Number of the invoice",
                modality="image",
                singular_occurrence=False,  # multiple invoices in the document
            ),
            LabelConcept(
                name="Invoice type",
                description="The type of invoice shown in the image",
                labels=[
                    "Commercial invoice",
                    "Proforma invoice",
                    "Tax invoice",
                    "Credit note",
                    "Debit note",
                ],
                classification_type="multi_class",
                modality="image",
                singular_occurrence=False,  # multiple invoices in the document
            ),
        ]
        document.aspects = document_aspects
        document.images = document_images  # ty: ignore[invalid-assignment]
        document.concepts = document_concepts
        document = llm.extract_all(  # ty: ignore[invalid-assignment]
            document,
            max_paragraphs_to_analyze_per_call=30,  # process contract in chunks to test for singular-occurrence concepts
            max_images_to_analyze_per_call=1,  # process invoices 1 by 1, to test for vision concepts in each
        )

        self.log_extracted_items_for_instance(
            document.get_aspect_by_name("Term and termination").get_concept_by_name(
                "NDA term adequacy"
            )
        )
        self.log_extracted_items_for_instance(
            document.get_aspect_by_name("Parties").get_concept_by_name("Party types")
        )
        self.log_extracted_items_for_instance(
            document.get_concept_by_name("Start date")
        )
        self.log_extracted_items_for_instance(
            document.get_concept_by_name("Contract quality")
        )
        self.log_extracted_items_for_instance(
            document.get_concept_by_name("Section titles")
        )
        self.log_extracted_items_for_instance(
            document.get_concept_by_name("Contract type")
        )
        # Vision-related
        self.log_extracted_items_for_instance(
            document.get_concept_by_name("Invoice check")
        )
        self.log_extracted_items_for_instance(
            document.get_concept_by_name("Invoice amount")
        )
        self.log_extracted_items_for_instance(
            document.get_concept_by_name("Invoice number")
        )
        self.log_extracted_items_for_instance(
            document.get_concept_by_name("Key aspects")
        )
        self.log_extracted_items_for_instance(
            document.get_concept_by_name("Invoice type")
        )

        # Document serialization and deserialization (post-extraction)
        self.check_instance_serialization_and_cloning(document)

        # Aspect serialization and deserialization
        for i, aspect in enumerate(document.aspects):
            self.check_extra_data_in_extracted_items(aspect)  # ty: ignore[invalid-argument-type]
            self.check_instance_serialization_and_cloning(aspect)

            for extracted_item in aspect.extracted_items:
                self.check_instance_serialization_and_cloning(extracted_item)
                for para in extracted_item.reference_paragraphs:
                    self.check_instance_serialization_and_cloning(para)
                    for sentence in para.sentences:
                        self.check_instance_serialization_and_cloning(sentence)

            for concept in aspect.concepts:
                # Aspect concept serialization and deserialization
                aspect_concept_dict = concept.to_dict()
                if i == 1:
                    with pytest.raises(TypeError):
                        # Test invalid class to reconstruct from dict
                        NumericalConcept.from_dict(aspect_concept_dict)
                self.check_instance_serialization_and_cloning(concept)
                for extracted_item in concept.extracted_items:
                    self.check_instance_serialization_and_cloning(extracted_item)
                    for para in extracted_item.reference_paragraphs:
                        self.check_instance_serialization_and_cloning(para)
                        for sentence in para.sentences:
                            self.check_instance_serialization_and_cloning(sentence)

        # Document concept serialization and deserialization
        for i, concept in enumerate(document.concepts):
            concept_dict = concept.to_dict()
            if i == 1:
                with pytest.raises(TypeError):
                    # Test invalid class to reconstruct from dict
                    NumericalConcept.from_dict(concept_dict)
            self.check_instance_serialization_and_cloning(concept)
            for extracted_item in concept.extracted_items:
                self.check_instance_serialization_and_cloning(extracted_item)
                for para in extracted_item.reference_paragraphs:
                    self.check_instance_serialization_and_cloning(para)
                    for sentence in para.sentences:
                        self.check_instance_serialization_and_cloning(sentence)

        # Document image serialization and deserialization
        for _i, image in enumerate(document.images):
            self.check_instance_serialization_and_cloning(image)

        # Check with extraction pipeline assignment
        with pytest.raises(ValueError, match="already has aspects"):
            document.assign_pipeline(self.extraction_pipeline)
        document.remove_all_instances()
        document.assign_pipeline(self.extraction_pipeline)
        llm.extract_all(document)
        self.log_extracted_items_for_instance(
            document.get_concept_by_name("Invoice number check")
        )
        self.check_instance_container_states(
            original_container=self.extraction_pipeline.aspects,  # ty: ignore[invalid-argument-type]
            assigned_container=document.aspects,  # ty: ignore[invalid-argument-type]
            assigned_instance_class=Aspect,
        )
        self.check_instance_container_states(
            original_container=list(self.extraction_pipeline.concepts),
            assigned_container=list(document.concepts),
            assigned_instance_class=_Concept,
        )
        self.check_instance_serialization_and_cloning(document)
        self.check_instance_serialization_and_cloning(self.extraction_pipeline)

        # Check serialization of LLM
        self._check_deserialized_llm_config_eq(llm)

        # Check serialization of an LLM with fallback
        self._check_deserialized_llm_config_eq(self.invalid_llm_with_valid_fallback)

        # Check usage tokens
        self.check_usage(llm)
        # Check cost
        self.check_cost(llm)

    def test_item_probabilities_serialization(self, tmp_path: Path):
        """
        Tests the serialization, deserialization and cloning of the extracted items
        that have the probabilities of the options: the probabilities are serialized
        as a list of [option, probability] pairs, and are restored exactly, including
        the types and the order of the options.
        """
        # Item class, item value, probabilities, probabilities as serialized to JSON
        test_cases: list[
            tuple[type[_ExtractedItem], Any, dict[bool | int | str, float], str]
        ] = [
            # Yes/no question
            (
                _BooleanItem,
                True,
                {True: 0.83, False: 0.17},
                "[[true, 0.83], [false, 0.17]]",
            ),
            # Item of an aspect, with the options in another order
            (
                _StringItem,
                "Any notice shall be given in writing.",
                {False: 0.09, True: 0.91},
                "[[false, 0.09], [true, 0.91]]",
            ),
            # One label out of several
            (
                _LabelItem,
                ["written"],
                {"written": 0.71, "email": 0.20, "any": 0.06, "not specified": 0.03},
                (
                    '[["written", 0.71], ["email", 0.2], ["any", 0.06], '
                    '["not specified", 0.03]]'
                ),
            ),
            # Several labels, with the probabilities that do not sum to 1
            (
                _LabelItem,
                ["NDA", "Confidential"],
                {"NDA": 0.97, "Confidential": 0.62, "Employment": 0.08},
                '[["NDA", 0.97], ["Confidential", 0.62], ["Employment", 0.08]]',
            ),
            # Labels in other languages
            (
                _LabelItem,
                ["Конфіденційно"],
                {"Конфіденційно": 0.9, "保密": 0.1},
                '[["Конфіденційно", 0.9], ["保密", 0.1]]',
            ),
            # Rating
            (
                _IntegerItem,
                4,
                {1: 0.0, 2: 0.0, 3: 0.15, 4: 0.55, 5: 0.30},
                "[[1, 0.0], [2, 0.0], [3, 0.15], [4, 0.55], [5, 0.3]]",
            ),
            # Rating, with the options in the descending order
            (
                _IntegerItem,
                4,
                {5: 0.30, 4: 0.55, 3: 0.15, 2: 0.0, 1: 0.0},
                "[[5, 0.3], [4, 0.55], [3, 0.15], [2, 0.0], [1, 0.0]]",
            ),
            # Integers that are equal to booleans as dict keys
            (
                _IntegerItem,
                1,
                {0: 0.25, 1: 0.75},
                "[[0, 0.25], [1, 0.75]]",
            ),
            # Options of all types, including the strings that read as other options
            (
                _StringItem,
                "Random string",
                {True: 0.5, "True": 0.3, 2: 0.2, "2": 0.0, 0: 0.0, "false": 0.0},
                (
                    '[[true, 0.5], ["True", 0.3], [2, 0.2], ["2", 0.0], [0, 0.0], '
                    '["false", 0.0]]'
                ),
            ),
            # Probabilities given as integers
            (
                _BooleanItem,
                False,
                {True: 0, False: 1},
                "[[true, 0.0], [false, 1.0]]",
            ),
            # Probabilities that need all the digits of a float
            (
                _LabelItem,
                ["a"],
                {"a": 1 / 3, "b": 0.1 + 0.2, "c": 1e-17, "d": 5e-324},
                (
                    '[["a", 0.3333333333333333], ["b", 0.30000000000000004], '
                    '["c", 1e-17], ["d", 5e-324]]'
                ),
            ),
            # Other item classes, including the one with own serialization
            (
                _FloatItem,
                1.5,
                {True: 0.83, False: 0.17},
                "[[true, 0.83], [false, 0.17]]",
            ),
            (
                _IntegerOrFloatItem,
                1,
                {1: 0.6, 2: 0.4},
                "[[1, 0.6], [2, 0.4]]",
            ),
            (
                _JsonObjectItem,
                {"hello": "world"},
                {"hello": 0.6, "world": 0.4},
                '[["hello", 0.6], ["world", 0.4]]',
            ),
            (
                _DateItem,
                date(2025, 3, 2),
                {True: 0.83, False: 0.17},
                "[[true, 0.83], [false, 0.17]]",
            ),
        ]

        for index, (item_class, value, probabilities, probabilities_json) in enumerate(
            test_cases
        ):
            item = item_class(value=value, probabilities=probabilities)
            self.check_item_probabilities(item, probabilities)

            # To dict: a list of [option, probability] lists, in which the options
            # keep their types and order when converted to JSON
            item_dict = item.to_dict()
            serialized_probabilities = item_dict["probabilities"]
            assert isinstance(serialized_probabilities, list)
            assert len(serialized_probabilities) == len(probabilities)
            assert all(
                type(pair) is list and len(pair) == 2
                for pair in serialized_probabilities
            )
            assert (
                json.dumps(serialized_probabilities, ensure_ascii=False)
                == probabilities_json
            )

            # To JSON
            item_json = item.to_json()
            assert f'"probabilities": {probabilities_json}' in item_json
            assert json.loads(item_json) == item_dict

            # To disk
            disk_path = tmp_path / f"item_{index}.json"
            item.to_disk(disk_path)
            with open(disk_path, encoding="utf-8") as file:
                item_dict_on_disk = json.load(file)
            assert item_dict_on_disk == item_dict
            assert (
                json.dumps(item_dict_on_disk["probabilities"], ensure_ascii=False)
                == probabilities_json
            )

            # From dict, from JSON, from disk, and cloning
            item_dict_before = deepcopy(item_dict)
            for restored_item in (
                item_class.from_dict(item_dict),
                item_class.from_dict(json.loads(item_json)),
                item_class.from_json(item_json),
                item_class.from_disk(disk_path),
                item.clone(),
                item_class.from_json(item_json).clone(),
                item_class.from_json(item_class.from_disk(disk_path).to_json()),
            ):
                assert type(restored_item) is item_class
                assert restored_item is not item
                assert restored_item.probabilities is not item.probabilities
                self.check_item_probabilities(restored_item, probabilities)
                assert restored_item == item
                assert restored_item.value == item.value
                assert restored_item.unique_id == item.unique_id
                # Serialized again, the restored item gives the same data
                assert restored_item.to_json() == item_json

            # The serialized data is not changed when the item is created from it,
            # and is not shared with the item
            assert item_dict == item_dict_before
            assert (
                json.dumps(item_dict["probabilities"], ensure_ascii=False)
                == probabilities_json
            )
            item_dict["probabilities"][0][1] = 0.5
            item_dict["probabilities"].append(["other", 0.0])
            self.check_item_probabilities(item, probabilities)
            assert item.to_json() == item_json

            # Shared checks of the serialization and cloning of an instance
            self.check_instance_serialization_and_cloning(item)

        # No probabilities
        for index, item in enumerate(
            [
                _BooleanItem(value=True),
                _LabelItem(value=["NDA"], probabilities=None),
                _DateItem(value=date(2025, 3, 2)),
            ]
        ):
            item_dict = item.to_dict()
            assert "probabilities" in item_dict
            assert item_dict["probabilities"] is None
            item_json = item.to_json()
            assert '"probabilities": null' in item_json
            disk_path = tmp_path / f"item_without_probabilities_{index}.json"
            item.to_disk(disk_path)
            for restored_item in (
                type(item).from_dict(item_dict),
                type(item).from_json(item_json),
                type(item).from_disk(disk_path),
                item.clone(),
            ):
                assert restored_item.probabilities is None
                assert restored_item == item
                assert restored_item.to_json() == item_json
            self.check_instance_serialization_and_cloning(item)

    @pytest.mark.parametrize(
        "invalid_serialized_probabilities",
        [
            # Not a list of pairs
            {"True": 0.83, "False": 0.17},  # JSON object, which loses the option types
            [True, 0.83],
            "[[true, 0.83], [false, 0.17]]",
            0.83,
            True,
            # Not a pair
            [[True, 0.83, 0.17]],
            [[True]],
            [[]],
            [{"option": True, "probability": 0.83}],
            ["ab"],
            [[True, 0.83], None],
            # Option of an invalid type
            [[1.0, 0.5]],
            [[None, 0.5]],
            [[[True], 0.5]],
            [[{"option": True}, 0.5]],
            # Repeated option, including the options that are equal as dict keys
            [[True, 0.5], [True, 0.5]],
            [["NDA", 0.5], ["NDA", 0.4]],
            [[True, 0.5], [1, 0.5]],
            [[0, 0.5], [False, 0.5]],
            # Probabilities that are invalid for an item
            [],
            [[True, 1.5]],
            [[True, -0.5]],
            [[True, "0.83"]],
            [[True, True]],
            [[True, None]],
            [[True, [0.83]]],
            [[True, float("nan")]],
            [[True, 0.83], [False, float("inf")]],
        ],
    )
    def test_deserialize_item_with_invalid_probabilities(
        self, invalid_serialized_probabilities: Any, tmp_path: Path
    ):
        """
        Tests that an extracted item is not created from the serialized data
        in which the probabilities are invalid.
        """
        item = _BooleanItem(value=True, probabilities={True: 0.83, False: 0.17})
        item_dict = item.to_dict()
        item_dict["probabilities"] = invalid_serialized_probabilities

        # From dict
        with pytest.raises(ValueError, match="probabilities"):
            _BooleanItem.from_dict(item_dict)

        # From JSON (the `json` module writes and reads a NaN and an infinity)
        item_json = json.dumps(item_dict)
        with pytest.raises(ValueError, match="probabilities"):
            _BooleanItem.from_json(item_json)

        # From disk
        disk_path = tmp_path / "item.json"
        disk_path.write_text(item_json, encoding="utf-8")
        with pytest.raises(ValueError, match="probabilities"):
            _BooleanItem.from_disk(disk_path)

    def test_from_json_error_does_not_hold_string(self, tmp_path: Path):
        """
        Tests that the error raised for a string that is not a valid JSON,
        when an instance is created from it with ``from_json()`` or from a file
        with ``from_disk()``, does not hold the string, e.g. the data of an LLM
        that an API key was added to: the error of the JSON parser keeps the whole
        string as its ``doc`` attribute. The rest of the error, i.e. its message
        and the position of what is invalid, is the same.
        """
        api_key = "sk-test-SECRET-0123456789"
        llm = DocumentLLM(model="openai/gpt-6-luna", api_key=api_key)
        other_llm = DocumentLLM(
            model="openai/gpt-6-luna", api_key=api_key, role="other"
        )
        document = Document(raw_text="Services agreement")
        instances_and_fields = [
            (llm, "api_key"),
            (DocumentModelGroup(models=[llm, other_llm]), "note"),
            (document, "note"),
        ]
        for instance, field in instances_and_fields:
            # The data with the key added to it, which is cut off
            data = instance.to_dict()
            data[field] = api_key
            json_string = json.dumps(data, indent=2)
            assert api_key in json_string
            invalid_json_string = json_string[
                : json_string.index(api_key) + len(api_key)
            ]
            assert api_key in invalid_json_string

            # The error that the JSON parser raises holds the string
            with pytest.raises(json.JSONDecodeError) as parser_exc_info:
                json.loads(invalid_json_string)
            parser_error = parser_exc_info.value
            assert parser_error.doc == invalid_json_string

            with pytest.raises(json.JSONDecodeError) as exc_info:
                type(instance).from_json(invalid_json_string)
            error = exc_info.value
            assert error.doc == ""
            for text in (str(error), repr(error), repr(error.args)):
                assert api_key not in text
            # The rest of the error is the same
            assert str(error) == str(parser_error)
            assert (error.msg, error.pos, error.lineno, error.colno) == (
                parser_error.msg,
                parser_error.pos,
                parser_error.lineno,
                parser_error.colno,
            )

            # The error for a file is the same error, with a note that names
            # the file
            file_path = tmp_path / f"{type(instance).__name__}.json"
            file_path.write_text(invalid_json_string, encoding="utf-8")
            with pytest.raises(json.JSONDecodeError) as exc_info:
                type(instance).from_disk(file_path)
            error = exc_info.value
            assert error.doc == ""
            assert api_key not in str(error)
            assert str(error) == str(parser_error)
            assert error.__notes__ == [f"Failed to load the instance from {file_path}"]

        # A valid string is restored as before
        assert Document.from_json(document.to_json()) == document

    def test_file_errors(self, tmp_path: Path):
        """
        Tests that ``to_disk()`` and ``from_disk()`` raise the error of a file that
        cannot be written or read as it is, e.g. ``FileNotFoundError``, so that
        the calling code can handle it by its type, and that ``from_disk()`` raises
        the error of what the file holds as ``from_json()`` raises it, with a note
        that names the file.
        """
        document = Document(raw_text="Services agreement")
        file_path = tmp_path / "document.json"

        # A file path without the `.json` extension
        for method in (document.to_disk, Document.from_disk):
            with pytest.raises(ValueError, match="must end with '.json'"):
                method(tmp_path / "document.txt")

        # A file that cannot be written or read
        missing_dir_path = tmp_path / "missing_dir" / "document.json"
        with pytest.raises(FileNotFoundError):
            document.to_disk(missing_dir_path)
        with pytest.raises(FileNotFoundError) as exc_info:
            Document.from_disk(missing_dir_path)
        assert not hasattr(exc_info.value, "__notes__")
        # A directory in place of the file (`IsADirectoryError`, or
        # `PermissionError` on Windows)
        dir_path = tmp_path / "dir.json"
        dir_path.mkdir()
        with pytest.raises(OSError):
            document.to_disk(dir_path)
        with pytest.raises(OSError):
            Document.from_disk(dir_path)

        # An instance that cannot be written, e.g. with a string that UTF-8 cannot
        # encode (half of a surrogate pair), leaves an existing file as it was
        document.to_disk(file_path)
        saved_data = file_path.read_bytes()
        unencodable_document = Document(
            raw_text="Services agreement", custom_data={"note": chr(0xD800)}
        )
        with pytest.raises(UnicodeEncodeError):
            unencodable_document.to_disk(file_path)
        assert file_path.read_bytes() == saved_data
        assert Document.from_disk(file_path) == document

        # A file with what is not serialized data of the class
        aspect_data = Aspect(name="Fees", description="Fees and payments").to_json()
        cases: list[tuple[bytes, type[Exception], str]] = [
            (b"\xff{}", UnicodeDecodeError, "utf-8"),
            (b'{"__class__": ', json.JSONDecodeError, "Expecting value"),
            (b"[]", ValueError, "Missing class name"),
            (b"{}", ValueError, "Missing class name"),
            (aspect_data.encode("utf-8"), TypeError, "Class Aspect does not match"),
        ]
        for content, error_class, message in cases:
            file_path.write_bytes(content)
            with pytest.raises(error_class, match=message) as exc_info:
                Document.from_disk(file_path)
            assert exc_info.value.__notes__ == [
                f"Failed to load the instance from {file_path}"
            ]
        # ... which `from_dict()` rejects as well
        with pytest.raises(ValueError, match="Missing class name"):
            Document.from_dict({})

        # A file that can be written and read
        document.to_disk(file_path)
        assert Document.from_disk(file_path) == document

    def test_document_serialization_with_item_probabilities(self, tmp_path: Path):
        """
        Tests that the probabilities of the extracted items of the aspects and
        concepts of a document are kept when the document is serialized,
        deserialized and cloned.
        """
        document = self._get_document_with_extracted_items()
        expected_probabilities = self._document_item_probabilities
        items = self._get_extracted_items(document)
        assert set(items) == set(expected_probabilities)
        for name, item in items.items():
            self.check_item_probabilities(item, expected_probabilities[name])

        # Serialized document
        document_json = document.to_json()
        for probabilities_json in (
            "[[true, 0.91], [false, 0.09]]",
            (
                '[["written", 0.71], ["email", 0.2], ["any", 0.06], '
                '["not specified", 0.03]]'
            ),
            "[[true, 0.83], [false, 0.17]]",
            '[["NDA", 0.97], ["Confidential", 0.62], ["Employment", 0.08]]',
            "[[1, 0.0], [2, 0.0], [3, 0.15], [4, 0.55], [5, 0.3]]",
            "null",
        ):
            assert document_json.count(f'"probabilities": {probabilities_json}') == 1
        assert document_json.count('"probabilities": ') == 6

        # Deserialized and cloned document
        disk_path = tmp_path / "document.json"
        document.to_disk(disk_path)
        for restored_document in (
            Document.from_json(document_json),
            Document.from_dict(document.to_dict()),
            Document.from_dict(json.loads(document_json)),
            Document.from_disk(disk_path),
            document.clone(),
            Document.from_json(Document.from_json(document_json).to_json()),
        ):
            assert restored_document is not document
            assert restored_document == document
            restored_items = self._get_extracted_items(restored_document)
            assert set(restored_items) == set(expected_probabilities)
            for name, restored_item in restored_items.items():
                self.check_item_probabilities(
                    restored_item, expected_probabilities[name]
                )
                assert restored_item == items[name]
                assert restored_item is not items[name]
            # Serialized again, the restored document gives the same data
            assert restored_document.to_json() == document_json

        # A document that differs only in the probabilities of an item is not equal
        document_dict = document.to_dict()
        boolean_item_dict = document_dict["concepts"][0]["_extracted_items"][0]
        assert boolean_item_dict["probabilities"] == [[True, 0.83], [False, 0.17]]
        boolean_item_dict["probabilities"] = [[True, 0.84], [False, 0.16]]
        assert Document.from_dict(document_dict) != document
        boolean_item_dict["probabilities"] = [[True, 0.83], [False, 0.17]]
        assert Document.from_dict(document_dict) == document

        # Shared checks of the serialization and cloning of an instance
        self.check_instance_serialization_and_cloning(document)
        for aspect in document.aspects:
            self.check_instance_serialization_and_cloning(aspect)
            for concept in aspect.concepts:
                self.check_instance_serialization_and_cloning(concept)
        for concept in document.concepts:
            self.check_instance_serialization_and_cloning(concept)

    # Probabilities of the extracted items of the document created by the method
    # below, by the name of the aspect or concept that an item belongs to
    _document_item_probabilities: ClassVar[
        dict[str, dict[bool | int | str, float] | None]
    ] = {
        # Aspect: whether the paragraph belongs to the aspect
        "Notices": {True: 0.91, False: 0.09},
        # Concept of the aspect: one label out of several
        "Notice form": {
            "written": 0.71,
            "email": 0.20,
            "any": 0.06,
            "not specified": 0.03,
        },
        # Concepts of the document: yes/no question, several labels, rating
        "NDA check": {True: 0.83, False: 0.17},
        "Document types": {"NDA": 0.97, "Confidential": 0.62, "Employment": 0.08},
        "Clarity": {1: 0.0, 2: 0.0, 3: 0.15, 4: 0.55, 5: 0.30},
        # Concept of the document with an item that has no probabilities
        "Title": None,
    }

    def _get_document_with_extracted_items(self) -> Document:
        """
        Returns a copy of the test document with an aspect and concepts that have
        extracted items assigned, as after the extraction, with the probabilities
        of the options in ``_document_item_probabilities``.

        :return: The document with the extracted items.
        :rtype: Document
        """
        probabilities = self._document_item_probabilities

        document = self.document.clone()
        document.aspects = [
            Aspect(
                name="Notices",
                description="Clauses on the notices under the agreement",
                concepts=[
                    LabelConcept(
                        name="Notice form",
                        description="Form in which a notice is to be given",
                        labels=["written", "email", "any", "not specified"],
                        classification_type="multi_class",
                    )
                ],
            )
        ]
        document.concepts = [
            BooleanConcept(name="NDA check", description="Document is an NDA"),
            LabelConcept(
                name="Document types",
                description="Types of the document",
                labels=["NDA", "Confidential", "Employment"],
                classification_type="multi_label",
            ),
            RatingConcept(
                name="Clarity",
                description="Clarity of the text of the document",
                rating_scale=(1, 5),
            ),
            StringConcept(name="Title", description="Title of the document"),
        ]

        # Item of the aspect: a paragraph of the document
        aspect = document.get_aspect_by_name("Notices")
        paragraph = document.paragraphs[0]
        aspect_item = _StringItem(
            value=paragraph.raw_text, probabilities=probabilities["Notices"]
        )
        aspect_item.reference_paragraphs = [paragraph]
        aspect.extracted_items = [aspect_item]
        aspect.reference_paragraphs = [paragraph]

        # Items of the concepts
        aspect.get_concept_by_name("Notice form").extracted_items = [
            _LabelItem(value=["written"], probabilities=probabilities["Notice form"])
        ]
        document.get_concept_by_name("NDA check").extracted_items = [
            _BooleanItem(value=True, probabilities=probabilities["NDA check"])
        ]
        document.get_concept_by_name("Document types").extracted_items = [
            _LabelItem(
                value=["NDA", "Confidential"],
                probabilities=probabilities["Document types"],
            )
        ]
        document.get_concept_by_name("Clarity").extracted_items = [
            _IntegerItem(value=4, probabilities=probabilities["Clarity"])
        ]
        document.get_concept_by_name("Title").extracted_items = [
            _StringItem(value="Non-disclosure agreement", probabilities=None)
        ]

        return document

    @staticmethod
    def _get_extracted_items(document: Document) -> dict[str, _ExtractedItem]:
        """
        Returns the extracted items of the document created by
        ``_get_document_with_extracted_items()``, i.e. the single item of each of
        its aspects and concepts.

        :param document: The document with the extracted items.
        :type document: Document
        :return: The extracted items by the name of the aspect or concept that
            an item belongs to.
        :rtype: dict[str, _ExtractedItem]
        """
        instances = [*document.aspects, *document.concepts]
        for aspect in document.aspects:
            instances.extend(aspect.concepts)
        items: dict[str, _ExtractedItem] = {}
        for instance in instances:
            assert len(instance.extracted_items) == 1
            items[instance.name] = instance.extracted_items[0]
        return items

    @pytest.mark.parametrize("restore_method", ["from_dict", "from_json"])
    def test_restored_document_references_its_paragraphs_and_sentences(
        self, restore_method: str, tmp_path: Path
    ):
        """
        Tests that the reference paragraphs and reference sentences of the aspects
        of a document restored from its serialized form, of their sub-aspects,
        and of the extracted items of the aspects and of the concepts at both
        levels, are the paragraphs and sentences of the restored document itself,
        i.e. the same objects, with each of ``from_dict()`` and ``from_json()``
        (which ``from_disk()`` calls with what the file holds): when the document
        is restored, and after more is extracted from the restored document.
        The restored document is equal to the one that was serialized, and is
        serialized to the same data.

        The serialized data has each reference on its own, and each was restored
        as a separate object: an equal copy of a paragraph or of a sentence of
        the document, with the same unique ID.

        LLM API calls are stubbed, i.e. no cassette is required.
        """
        litellm = llms_module.litellm
        # The sentences of each paragraph of the document
        sentence_texts = [
            ["The supplier delivers the goods.", "Delivery takes 30 days."],
            ["The buyer pays the price.", "Payment is due in 14 days."],
            ["Either party may terminate.", "The notice period is 60 days."],
            ["This agreement is governed by the laws of Norway."],
        ]

        async def acompletion_stub(**kwargs: Any):
            """
            Simulates the LLM API. An aspect gets two of the paragraphs that
            the prompt lists, starting with the one at the position of the aspect
            in the prompt, each with its first sentence if the prompt lists
            sentences. A concept gets one item, which references the first
            paragraph that the prompt lists, and its first sentence if
            the prompt lists sentences.
            """
            prompt = kwargs["messages"][-1]["content"]
            concept_ids = re.findall(r"<concept_id>(C\d+)</concept_id>", prompt)
            aspect_ids = re.findall(r"<aspect_id>(A\d+)</aspect_id>", prompt)
            n_paragraphs = len(re.findall(r'<paragraph id="P\d+">', prompt))
            assert n_paragraphs >= 2
            with_sentences = bool(re.search(r'<sentence id="P\d+-S\d+">', prompt))
            content: list[dict[str, Any]] = []
            for concept_id in concept_ids:
                references: dict[str, Any] = (
                    {
                        "reference_paragraphs": [
                            {
                                "reference_paragraph_id": "P0",
                                "reference_sentence_ids": ["P0-S0"],
                            }
                        ]
                    }
                    if with_sentences
                    else {"reference_paragraph_ids": ["P0"]}
                )
                content.append(
                    {
                        "concept_id": concept_id,
                        "extracted_items": [{"value": "30 days", **references}],
                    }
                )
            for aspect_position, aspect_id in enumerate(aspect_ids):
                paragraph_ids = sorted(
                    f"P{(aspect_position + shift) % n_paragraphs}" for shift in range(2)
                )
                content.append(
                    {
                        "aspect_id": aspect_id,
                        "paragraphs": [
                            {
                                "paragraph_id": paragraph_id,
                                "sentences": [{"sentence_id": f"{paragraph_id}-S0"}],
                            }
                            for paragraph_id in paragraph_ids
                        ],
                    }
                    if with_sentences
                    else {"aspect_id": aspect_id, "paragraph_ids": paragraph_ids}
                )
            return types.SimpleNamespace(
                choices=[
                    types.SimpleNamespace(
                        message=types.SimpleNamespace(content=json.dumps(content))
                    )
                ],
                usage=types.SimpleNamespace(prompt_tokens=1, completion_tokens=1),
            )

        def create_concept(
            name: str, reference_depth: Literal["paragraphs", "sentences"]
        ) -> StringConcept:
            """
            Creates a concept with references of the given depth.
            """
            return StringConcept(
                name=name,
                description=f"Description of {name}",
                add_references=True,
                reference_depth=reference_depth,
            )

        def create_aspect(
            name: str, reference_depth: Literal["paragraphs", "sentences"]
        ) -> Aspect:
            """
            Creates an aspect with a sub-aspect, each with a concept.
            """
            return Aspect(
                name=name,
                description=f"Description of {name}",
                reference_depth=reference_depth,
                concepts=[create_concept(f"Concept of {name}", reference_depth)],
                aspects=[
                    Aspect(
                        name=f"Sub-aspect of {name}",
                        description=f"Description of the sub-aspect of {name}",
                        reference_depth=reference_depth,
                        concepts=[
                            create_concept(
                                f"Concept of the sub-aspect of {name}", reference_depth
                            )
                        ],
                    )
                ],
            )

        def check_references(document: Document) -> tuple[int, int, int]:
            """
            Checks that each reference paragraph and each reference sentence of
            the aspects of the document, at both levels, and of the extracted
            items of the aspects and of the concepts, is a paragraph or
            a sentence of the document itself, i.e. the same object. Returns
            the numbers of the aspects and items checked, of their reference
            paragraphs, and of their reference sentences.
            """
            holders: list[Any] = []
            concepts = list(document.concepts)
            for aspect in document.aspects:
                for instance in (aspect, *aspect.aspects):
                    assert instance._is_processed
                    holders.extend([instance, *instance.extracted_items])
                    concepts.extend(instance.concepts)
            for concept in concepts:
                holders.extend(concept.extracted_items)
            n_paragraphs = n_sentences = 0
            for holder in holders:
                for paragraph in holder.reference_paragraphs:
                    position = document.get_paragraph_index(paragraph)
                    assert paragraph is document.paragraphs[position]
                    n_paragraphs += 1
                for sentence in holder.reference_sentences:
                    paragraph_position, position = document.get_sentence_index(sentence)
                    document_paragraph = document.paragraphs[paragraph_position]
                    assert sentence is document_paragraph.sentences[position]
                    n_sentences += 1
            return len(holders), n_paragraphs, n_sentences

        def restore(document: Document, file_name: str) -> Document:
            """
            Serializes the document and restores it with the method under test.
            Checks that the restored document is equal to the document, and is
            serialized to the same data.
            """
            serialized_dict = document.to_dict()
            serialized_json = document.to_json()
            disk_path = tmp_path / file_name
            document.to_disk(disk_path)
            if restore_method == "from_dict":
                restored_document = Document.from_dict(serialized_dict)
            else:
                restored_document = Document.from_json(serialized_json)
            assert restored_document is not document
            assert restored_document == document
            assert restored_document.to_dict() == serialized_dict
            assert restored_document.to_json() == serialized_json
            restored_disk_path = tmp_path / f"restored_{file_name}"
            restored_document.to_disk(restored_disk_path)
            assert restored_disk_path.read_bytes() == disk_path.read_bytes()
            # The paragraphs of the restored document are its own
            assert not any(
                paragraph is document_paragraph
                for paragraph, document_paragraph in zip(
                    restored_document.paragraphs, document.paragraphs, strict=True
                )
            )
            return restored_document

        with patch.object(litellm, "acompletion", new=acompletion_stub):
            for reference_depth in ("paragraphs", "sentences"):
                # With sentences as the references, each item of an aspect and of
                # a concept references a sentence, and each aspect the sentences
                # of its two items
                with_sentences = reference_depth == "sentences"
                llm = DocumentLLM(model="openai/gpt-6-luna", api_key="test_api_key")
                document = Document(
                    paragraphs=[
                        Paragraph(
                            raw_text=" ".join(texts),
                            sentences=[Sentence(raw_text=text) for text in texts],
                        )
                        for texts in sentence_texts
                    ]
                )
                document.aspects = [
                    create_aspect(f"Aspect {i}", reference_depth) for i in range(2)
                ]
                document.concepts = [
                    create_concept("Document concept", reference_depth)
                ]
                llm.extract_all(document)

                # === The restored document ===
                restored_document = restore(document, f"{reference_depth}.json")
                # 2 aspects and 2 sub-aspects, each with 2 items, and 5 concepts,
                # each with an item
                all_extracted = (17, 21, 21 if with_sentences else 0)
                assert check_references(restored_document) == all_extracted

                # === More is extracted from the restored document ===
                # An aspect with a sub-aspect, and a concept at each level
                restored_document.add_aspects(
                    [create_aspect("Added aspect", reference_depth)]
                )
                restored_document.add_concepts(
                    [create_concept("Added document concept", reference_depth)]
                )
                added_aspect = restored_document.get_aspect_by_name("Added aspect")
                llm.extract_aspects_from_document(
                    restored_document, from_aspects=[added_aspect]
                )
                llm.extract_concepts_from_aspect(added_aspect, restored_document)
                llm.extract_concepts_from_document(
                    restored_document,
                    from_concepts=[
                        restored_document.get_concept_by_name("Added document concept")
                    ],
                )
                # 3 aspects and 3 sub-aspects, each with 2 items, and 8 concepts,
                # each with an item
                more_extracted = (26, 32, 32 if with_sentences else 0)
                assert check_references(restored_document) == more_extracted

                # ... and the document is restored again
                restored_document = restore(
                    restored_document, f"{reference_depth}_more.json"
                )
                assert check_references(restored_document) == more_extracted
                # What was extracted first is restored as it was extracted
                for restored_aspect, aspect in zip(
                    restored_document.aspects[:2], document.aspects, strict=True
                ):
                    assert restored_aspect == aspect

    def test_restored_document_references_in_inconsistent_serialized_data(self):
        """
        Tests how a document is restored from serialized data in which
        a reference is not an equal copy of a paragraph of the document:

        - a reference with the unique ID of a paragraph of the document and with
          other content, e.g. without the sentences that the paragraph has, is
          restored as the paragraph of the document, i.e. the document is
          serialized again with the content of its paragraph in the reference;
        - a reference with a unique ID that no paragraph or sentence of
          the document has is restored as a separate object, as it is serialized.

        Data of the first kind was serialized when the references were copies:
        e.g. when the sentences of a document were segmented after a sub-aspect
        was extracted, the paragraphs of the sub-aspect were left without them.
        """
        sentence_texts = [
            ["The supplier delivers the goods.", "Delivery takes 30 days."],
            ["The buyer pays the price.", "Payment is due in 14 days."],
        ]
        document = Document(
            paragraphs=[
                Paragraph(
                    raw_text=" ".join(texts),
                    sentences=[Sentence(raw_text=text) for text in texts],
                )
                for texts in sentence_texts
            ]
        )
        document.aspects = [Aspect(name="Duties", description="Duties of the parties")]
        (aspect,) = document.aspects
        items = []
        for paragraph in document.paragraphs:
            item = _StringItem(value=paragraph.raw_text)
            item.reference_paragraphs = [paragraph]
            items.append(item)
        aspect.extracted_items = items  # ty: ignore[invalid-assignment]
        aspect.reference_paragraphs = list(document.paragraphs)
        aspect._is_processed = True
        serialized = document.to_dict()
        assert Document.from_dict(serialized).to_dict() == serialized

        # === A reference with other content than the paragraph of the document ===
        stale_serialized = deepcopy(serialized)
        aspect_dict = stale_serialized["aspects"][0]
        item_dict = aspect_dict["_extracted_items"][0]
        for paragraph_dict in (
            aspect_dict["_reference_paragraphs"][0],
            item_dict["_reference_paragraphs"][0],
        ):
            assert paragraph_dict == serialized["paragraphs"][0]
            assert len(paragraph_dict["sentences"]) == 2
            paragraph_dict["sentences"] = []
        assert stale_serialized != serialized
        restored_document = Document.from_dict(stale_serialized)
        (restored_aspect,) = restored_document.aspects
        for position, paragraph in enumerate(restored_document.paragraphs):
            assert restored_aspect.reference_paragraphs[position] is paragraph
            (item_paragraph,) = restored_aspect.extracted_items[
                position
            ].reference_paragraphs
            assert item_paragraph is paragraph
            assert len(paragraph.sentences) == len(sentence_texts[position])
        # The document is equal to the one that has no such copies
        assert restored_document == document
        assert restored_document.to_dict() == serialized

        # === A reference that the document has no paragraph or sentence for ===
        other_paragraph = Paragraph(
            raw_text="Another text. Of another document.",
            sentences=[
                Sentence(raw_text="Another text."),
                Sentence(raw_text="Of another document."),
            ],
        )
        other_serialized = deepcopy(serialized)
        aspect_dict = other_serialized["aspects"][0]
        other_paragraph_dict = other_paragraph.to_dict()
        other_sentence_dict = other_paragraph.sentences[1].to_dict()
        # The version, which the data of an object serialized on its own has, is only
        # at the top level of the data of a document
        for reference_dict in (other_paragraph_dict, other_sentence_dict):
            del reference_dict["__version__"]
        aspect_dict["_reference_paragraphs"].insert(1, other_paragraph_dict)
        aspect_dict["_reference_sentences"] = [other_sentence_dict]
        restored_document = Document.from_dict(other_serialized)
        (restored_aspect,) = restored_document.aspects
        first_paragraph, restored_other_paragraph, second_paragraph = (
            restored_aspect.reference_paragraphs
        )
        assert first_paragraph is restored_document.paragraphs[0]
        assert second_paragraph is restored_document.paragraphs[1]
        assert restored_other_paragraph == other_paragraph
        assert restored_other_paragraph is not other_paragraph
        assert restored_aspect.reference_sentences == [other_paragraph.sentences[1]]
        assert restored_document.to_dict() == other_serialized

    def test_from_dict_rejects_unknown_private_keys(self):
        """
        Tests that serialized data with a key that starts with an underscore and is not
        a private attribute of the class, e.g. ``__dict__`` or the name of a method, is
        rejected with an error that names the key and the class, for an instance
        and for one nested in it. It was set on the instance as it is, so that it
        replaced the validated fields or a method. Each such key of the serialized
        data of an instance is one of its private attributes, which it is restored with.
        """

        def create_llm(**kwargs: Any) -> DocumentLLM:
            """
            Returns an LLM, which no requests are sent with.
            """
            return DocumentLLM(
                model="openai/gpt-6-luna",
                pricing_details=ModelPricing(
                    input_per_1m_tokens=1, output_per_1m_tokens=2
                ),
                **kwargs,
            )

        paragraph = Paragraph(raw_text="Text.", sentences=[Sentence(raw_text="Text.")])
        params: dict[str, Any] = {"name": "Name", "description": "Description"}
        item_values: list[tuple[type[_ExtractedItem], Any]] = [
            (_StringItem, "a"),
            (_BooleanItem, True),
            (_IntegerItem, 1),
            (_FloatItem, 1.5),
            (_IntegerOrFloatItem, 1.5),
            (_JsonObjectItem, {"a": 1}),
            (_LabelItem, ["a"]),
            (_DateItem, date(2026, 1, 1)),
        ]
        items: list[_ExtractedItem] = []
        for item_class, value in item_values:
            item = item_class(value=value)
            item.reference_paragraphs = [paragraph]
            item.reference_sentences = paragraph.sentences
            items.append(item)
        string_example = StringExample(content="a")
        json_object_example = JsonObjectExample(content={"a": 1})
        concepts: list[_Concept] = [
            StringConcept(examples=[string_example], **params),
            BooleanConcept(**params),
            NumericalConcept(**params),
            DateConcept(**params),
            RatingConcept(rating_scale=(1, 5), **params),
            LabelConcept(labels=["a", "b"], **params),
            JsonObjectConcept(
                structure={"a": int}, examples=[json_object_example], **params
            ),
        ]
        concepts[0].extracted_items = [items[0]]
        concepts[0]._is_processed = True
        aspect = Aspect(
            aspects=[Aspect(name="Sub-aspect", description="Description of a part")],
            concepts=[concepts[0].clone()],
            **params,
        )
        document = Document(
            paragraphs=[paragraph],
            images=[Image(mime_type="image/png", base64_data="YQ==")],
            aspects=[aspect],
            concepts=[concepts[0].clone()],
        )
        instances: list[_InstanceSerializer] = [
            document,
            paragraph,
            *paragraph.sentences,
            *document.images,
            aspect,
            *concepts,
            string_example,
            json_object_example,
            *items,
            ExtractionPipeline(aspects=[aspect], concepts=[concepts[0].clone()]),
            create_llm(fallback_models=[create_llm(is_fallback=True, timeout=30)]),
            DocumentDecisionModel(model="openai/gpt-6-luna"),
            DocumentModelGroup(
                models=[create_llm(role="text"), create_llm(role="reasoner")]
            ),
            ModelPricing(input_per_1m_tokens=1, output_per_1m_tokens=2),
            ChatSession(),
            _Message(role="user", content="Hello"),
            _ModelUsage(input=1),
            _ModelCost(),
        ]
        for instance in instances:
            instance_class = type(instance)
            serialized = instance.to_dict()
            private_keys = {key for key in serialized if key.startswith("_")}
            assert private_keys - {"__class__", "__version__"} <= set(
                instance_class.__private_attributes__
            )
            assert instance_class.from_dict(serialized).to_dict() == serialized

            for key, value in (
                ("__dict__", {"name": ["not", "a", "string"]}),
                ("__pydantic_fields_set__", ["name"]),
                ("_unknown", 1),
                ("_serialize_structure_dict", "text"),
                ("__init__", None),
            ):
                with pytest.raises(ValueError) as exc_info:
                    instance_class.from_dict({**serialized, key: value})
                assert (
                    f"Unexpected key '{key}' in the serialized data of "
                    f"{instance_class.__name__}"
                ) in str(exc_info.value)

        # In the data of an instance nested in the data given, also as JSON
        serialized = document.to_dict()
        serialized["aspects"][0]["concepts"][0]["_process_item_value"] = "text"
        for restore in (
            lambda: Document.from_dict(serialized),
            lambda: Document.from_json(json.dumps(serialized)),
        ):
            with pytest.raises(
                ValueError,
                match="'_process_item_value' in the serialized data of StringConcept",
            ):
                restore()

    def _get_instances_with_nested_instances(self) -> list[_InstanceSerializer]:
        """
        Returns instances of the classes that are serialized, each with other
        instances nested in it.

        :return: A document with extracted items, an aspect of it, a pipeline, an LLM,
            a decision model and a model group.
        :rtype: list[_InstanceSerializer]
        """
        document = self._get_document_with_extracted_items()
        date_concept = DateConcept(name="Date", description="Date of the document")
        date_concept.extracted_items = [_DateItem(value=date(2026, 1, 1))]
        document.concepts = [*document.concepts, date_concept]
        model = "openai/gpt-6-luna"
        pricing = ModelPricing(input_per_1m_tokens=1, output_per_1m_tokens=2)
        return [
            document,
            document.aspects[0],
            ExtractionPipeline(aspects=document.aspects, concepts=document.concepts),
            DocumentLLM(
                model=model,
                pricing_details=pricing,
                fallback_models=[
                    DocumentLLM(model=model, is_fallback=True, timeout=30)
                ],
            ),
            DocumentDecisionModel(
                model=model,
                fallback_models=[
                    DocumentDecisionModel(model=model, is_fallback=True, timeout=30)
                ],
            ),
            DocumentModelGroup(
                models=[
                    DocumentLLM(model=model, role="text"),
                    DocumentLLM(model=model, role="reasoner"),
                ]
            ),
        ]

    def test_version_in_serialized_data(self, tmp_path: Path):
        """
        Tests that the serialized data has the version of ContextGem that wrote it,
        once, at its top level, and that the version makes no difference to the restored
        instance: data without the version, with another version, or with nested data
        that has a version of its own loads in the same way.
        """
        for instance in self._get_instances_with_nested_instances():
            instance_class = type(instance)
            disk_path = tmp_path / f"{instance_class.__name__}.json"
            instance.to_disk(disk_path)
            serialized = instance.to_dict()
            serialized_json = instance.to_json()
            for data_json in (
                json.dumps(serialized),
                serialized_json,
                disk_path.read_text(encoding="utf-8"),
            ):
                assert json.loads(data_json)["__version__"] == __version__
                assert data_json.count("__version__") == 1
                assert data_json.count("__class__") > 1

            # Data without the version, of another version, and with nested data that
            # was serialized on its own
            unversioned = {k: v for k, v in serialized.items() if k != "__version__"}
            other_version = {**serialized, "__version__": "0.0.1"}
            nested_version = deepcopy(serialized)
            nested_key = next(
                key
                for key in ("aspects", "concepts", "models", "fallback_models")
                if nested_version.get(key)
            )
            nested_version[nested_key][0]["__version__"] = "0.0.1"

            passed_data = deepcopy(serialized)
            for restored in (
                instance_class.from_dict(passed_data),
                instance_class.from_json(serialized_json),
                instance_class.from_disk(disk_path),
                instance_class.from_dict(unversioned),
                instance_class.from_json(json.dumps(unversioned)),
                instance_class.from_dict(other_version),
                instance_class.from_json(json.dumps(other_version)),
                instance_class.from_dict(nested_version),
            ):
                # The version is not a part of the restored instance, which is
                # serialized with the installed version
                assert not hasattr(restored, "__version__")
                assert restored.to_dict() == serialized
                assert restored.to_json() == serialized_json
                # A restored model has a rate limiter of its own, i.e. is not equal
                if isinstance(instance, Document | Aspect | ExtractionPipeline):
                    assert restored == instance
            # The data passed is left as it was
            assert passed_data == serialized

            # A clone is a copy of the instance, not of its serialized data
            if isinstance(instance, Document | Aspect | ExtractionPipeline):
                clone = instance.clone()
                assert not hasattr(clone, "__version__")
                assert clone == instance
                assert clone.to_dict() == serialized

    def test_version_in_error_of_serialized_data(self, tmp_path: Path):
        """
        Tests that the error of serialized data that does not load has a note on
        the versions if another version than the installed one wrote the data, or if
        the data does not have its version. The error is the one that the same data
        with the installed version raises, which has no such note.
        """
        versions_note = (
            f"The installed version is {__version__}. Serialized data is only "
            "guaranteed to load in the version that wrote it."
        )
        # The versions of the data (None if it has none), with the notes on them
        versions: list[tuple[str | None, list[str]]] = [
            (__version__, []),
            (
                "0.0.1",
                [
                    "The serialized data was written by ContextGem 0.0.1. "
                    + versions_note
                ],
            ),
            (
                None,
                [
                    "The serialized data does not say which version of ContextGem "
                    "wrote it, like all data written by 1.7.0 or an earlier version. "
                    + versions_note
                ],
            ),
        ]

        document, aspect, _, llm, decision_model, model_group = (
            instance.to_dict()
            for instance in self._get_instances_with_nested_instances()
        )
        invalid_date_item = deepcopy(document)
        invalid_date_item["concepts"][-1]["_extracted_items"][0]["value"] = "Monday"
        missing_class = {k: v for k, v in document.items() if k != "__class__"}
        # The data that does not load, with the error and a text of its message
        cases: list[
            tuple[type[_InstanceSerializer], dict[str, Any], type[Exception], str]
        ] = [
            (Document, document | {"_old": 1}, ValueError, "'_old'"),
            (Document, document | {"old": 1}, ValidationError, "old"),
            (Document, invalid_date_item, ValueError, "Monday"),
            (Document, missing_class, ValueError, "Missing class name"),
            (Document, aspect, TypeError, "Aspect does not match"),
            (Aspect, aspect | {"name": 1}, ValidationError, "name"),
            (DocumentLLM, llm | {"old": 1}, ValidationError, "old"),
            (
                DocumentDecisionModel,
                decision_model | {"timeout": "x"},
                ValidationError,
                "timeout",
            ),
            (DocumentModelGroup, model_group | {"_old": 1}, ValueError, "'_old'"),
        ]
        disk_path = tmp_path / "instance.json"
        file_note = f"Failed to load the instance from {disk_path}"
        for instance_class, data, error_class, text in cases:
            messages: list[list[str]] = []
            for version, version_notes in versions:
                versioned = data | {"__version__": version}
                if version is None:
                    del versioned["__version__"]
                # Data with neither a version nor a class was written by no version
                has_marker = bool(versioned.keys() & {"__version__", "__class__"})
                notes = version_notes if has_marker else []
                data_json = json.dumps(versioned)
                disk_path.write_text(data_json, encoding="utf-8")
                messages.append([])
                loads: list[tuple[Callable[[Any], Any], Any, list[str]]] = [
                    (instance_class.from_dict, versioned, notes),
                    (instance_class.from_json, data_json, notes),
                    (instance_class.from_disk, disk_path, [*notes, file_note]),
                ]
                for load, source, expected_notes in loads:
                    with pytest.raises(error_class, match=text) as exc_info:
                        load(source)
                    assert type(exc_info.value) is error_class
                    assert getattr(exc_info.value, "__notes__", []) == expected_notes
                    messages[-1].append(str(exc_info.value))
            assert messages[0] == messages[1] == messages[2]

        # What is not JSON, or not a JSON object, has no version
        for content in ("", "{", "[]", "null", '"__class__"'):
            with pytest.raises(ValueError) as exc_info:
                Document.from_json(content)
            assert not hasattr(exc_info.value, "__notes__")

    def test_serialized_data_that_is_not_valid_raises_value_or_type_error(self):
        """
        Tests that serialized data with one value replaced or one key removed either
        loads or raises ``ValueError`` or ``TypeError``, which the loading methods
        document, and no other error, e.g. the ``AttributeError`` or ``KeyError`` of
        the code that reads the data; and that an object of a class that
        the installed version does not have is named.
        """
        document = Document(raw_text="The fee is 100 euros.\n\nIt is due monthly.")
        fees = Aspect(
            name="Fees",
            description="What is paid",
            concepts=[
                DateConcept(name="Due date", description="When the fee is due"),
                LabelConcept(
                    name="Kind", description="Kind of fee", labels=["fixed", "other"]
                ),
            ],
            aspects=[Aspect(name="Late fees", description="For a delay")],
        )
        fees_item = _StringItem(value=document.paragraphs[0].raw_text)
        fees_item.reference_paragraphs = [document.paragraphs[0]]
        fees.extracted_items = [fees_item]
        fees.reference_paragraphs = [document.paragraphs[0]]
        fees.concepts[0].extracted_items = [_DateItem(value=date(2026, 1, 31))]
        fees.concepts[1].extracted_items = [_LabelItem(value=["fixed"])]
        amount = NumericalConcept(
            name="Amount", description="How much", add_references=True
        )
        amount_item = _IntegerOrFloatItem(value=100)
        amount_item.reference_paragraphs = [document.paragraphs[0]]
        amount.extracted_items = [amount_item]
        document.aspects = [fees]
        document.concepts = [amount]
        data = document.to_dict()
        assert Document.from_dict(deepcopy(data)) == document

        def containers(value: Any) -> list[dict[str, Any] | list[Any]]:
            """
            Returns the dicts and lists of the data, at all levels.
            """
            found: list[dict[str, Any] | list[Any]] = []
            if isinstance(value, dict | list):
                found.append(value)
                for item in value.values() if isinstance(value, dict) else value:
                    found.extend(containers(item))
            return found

        n_containers = len(containers(data))
        replacements: list[Any] = [None, 5, "soon", [], {}, [None], {"a": 1}]
        other_errors: list[str] = []
        n_loaded = n_rejected = 0
        for container_index in range(n_containers):
            keys = list(
                container.keys()
                if isinstance(container := containers(data)[container_index], dict)
                else range(len(container))
            )
            for key in keys:
                for replacement in [*replacements, ...]:
                    changed = deepcopy(data)
                    changed_container: Any = containers(changed)[container_index]
                    if replacement is ...:
                        del changed_container[key]
                    else:
                        changed_container[key] = replacement
                    try:
                        Document.from_dict(changed)
                    except (ValueError, TypeError):
                        n_rejected += 1
                    except Exception as error:  # noqa: BLE001 - any other error is what the test looks for
                        other_errors.append(
                            f"{container_index}.{key} = {replacement!r}: "
                            f"{type(error).__name__}: {error}"
                        )
                    else:
                        n_loaded += 1
        assert not other_errors, other_errors[:10]
        assert n_rejected > 100
        assert n_loaded > 10

        # The error of the code that read the data is the cause of the one raised
        changed = deepcopy(data)
        changed["aspects"][0]["concepts"][0]["_extracted_items"] = [5]
        with pytest.raises(ValueError, match="The serialized data is not valid: ") as e:
            Document.from_dict(changed)
        assert isinstance(e.value.__cause__, AttributeError | LookupError)

        # An object of a class that this version does not have
        changed = deepcopy(data)
        changed["concepts"][0]["__class__"] = "DurationConcept"
        with pytest.raises(
            TypeError,
            match=re.escape(
                "The serialized data has an object of the class `DurationConcept`, "
                "which this version of ContextGem does not have."
            ),
        ) as exc_info:
            Document.from_dict(changed | {"__version__": "99.0.0"})
        assert exc_info.value.__notes__ == [
            (
                f"The serialized data was written by ContextGem 99.0.0. The installed "
                f"version is {__version__}. Serialized data is only guaranteed to load "
                f"in the version that wrote it."
            )
        ]
