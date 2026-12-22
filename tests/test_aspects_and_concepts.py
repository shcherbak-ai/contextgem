# SPDX-FileCopyrightText: Shcherbak AI AS
# SPDX-License-Identifier: Apache-2.0

"""
Module defining tests for aspects and concepts.
"""

from __future__ import annotations

import json
import os
import re
import types
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass, field, make_dataclass
from datetime import date
from enum import Enum, IntEnum
from operator import is_
from typing import Any, Dict, List, Literal, Optional, cast  # noqa: UP035
from unittest.mock import patch

import pytest
from pydantic import BaseModel, Field, ValidationError, field_validator

from contextgem.internal.base import llms as llms_module
from contextgem.internal.base.concepts import _Concept
from contextgem.internal.base.instances import _have_same_definition
from contextgem.internal.base.items import _ExtractedItem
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
from contextgem.internal.loggers import logger
from contextgem.internal.typings.strings_to_types import _deserialize_type_hint
from contextgem.internal.typings.types import ItemProbabilities
from contextgem.public import (
    Aspect,
    BooleanConcept,
    DateConcept,
    Document,
    DocumentLLM,
    DocumentModelGroup,
    ExtractionPipeline,
    JsonObjectClassStruct,
    JsonObjectConcept,
    JsonObjectExample,
    LabelConcept,
    NumericalConcept,
    Paragraph,
    RatingConcept,
    Sentence,
    StringConcept,
    StringExample,
)
from tests.base import BaseTest
from tests.utils import (
    capture_logs,
    get_project_root_path,
    get_test_document_text,
)


@dataclass
class _PlainAddress:
    """
    An address, as a class that does not inherit from JsonObjectClassStruct.
    """

    city: str


class _Customer(JsonObjectClassStruct):
    """
    A class of a customer, at module level, whose field names a class defined in
    its body (see `test_json_object_class_structures`).
    """

    class Address(JsonObjectClassStruct):
        """
        The address of the customer.
        """

        city: str

    name: str
    address: Address


class TestAspectsAndConcepts(BaseTest):
    """
    Tests for the initialization and validation of aspects, concepts, examples
    and extracted items, and for the extraction of concepts of specific types.
    """

    # Shared objects passed to the `parametrize` decorators of the tests below.
    # The decorators are evaluated in the class body, where the attributes inherited
    # from the base class are not in scope, so the names are bound here.
    llm_extractor = BaseTest.llm_extractor
    model_group = BaseTest.model_group

    def test_init_aspect(self):
        """
        Tests the initializing and error handling of the `Aspect` class.
        """

        with pytest.raises(ValueError):
            Aspect()  # ty: ignore[missing-argument]
        with pytest.raises(ValueError):
            Aspect(
                name="Categories of confidential information",
                description="Clauses describing confidential information covered by the NDA",
                extra=True,  # ty: ignore[unknown-argument]  # extra fields not permitted
            )
        with pytest.raises(ValueError):
            Aspect(
                name="Categories of confidential information",
                description="Clauses describing confidential information covered by the NDA",
                model_role="",  # invalid model role (empty label)
            )
        with pytest.raises(ValueError):
            Aspect(
                name="Categories of confidential information",
                description="Clauses describing confidential information covered by the NDA",
                modality="image",  # ty: ignore[unknown-argument]  # aspects are extracted from text only
            )
        aspect = Aspect(
            name="Categories of confidential information",
            description="Clauses describing confidential information covered by the NDA",
            add_justifications=True,
        )
        aspect_concepts = [
            StringConcept(
                name="Business Information",
                description="Categories of Business Information",
            ),
            StringConcept(
                name="Technical Information",
                description="Categories of Technical Information",
                model_role="reasoner",
            ),
        ]
        aspect.concepts = aspect_concepts
        assert aspect.concepts is not aspect_concepts
        # Validate assignment
        with pytest.raises(ValueError, match="non-empty list"):
            aspect.add_aspects([])  # empty list
        with pytest.raises(ValueError):
            aspect.add_concepts(
                [  # ty: ignore[invalid-argument-type]
                    1,  # invalid type
                ]
            )
        with pytest.raises(ValueError, match="non-empty list"):
            aspect.add_concepts([])  # empty list
        with pytest.raises(ValueError):
            aspect.add_concepts(
                [
                    StringConcept(  # duplicate name and description
                        name="Business Information",
                        description="Categories of Business Information",
                        add_justifications=True,
                    )
                ]
            )
        with pytest.raises(ValueError, match="extracted from text only"):
            aspect.add_concepts(
                [
                    StringConcept(
                        name="Random",
                        description="Random",
                        modality="image",  # invalid modality for aspect-level concept
                    )
                ]
            )
        with pytest.raises(ValueError, match="extracted from text only"):
            aspect.add_concepts(
                [
                    StringConcept(
                        name="Random",
                        description="Random",
                        modality="multimodal",  # invalid modality for aspect-level concept
                    )
                ]
            )

        # Invalid sequence types
        with pytest.raises(ValueError, match="list"):
            aspect.add_concepts(
                (
                    StringConcept(
                        name="Random",
                        description="Random",
                    ),
                )  # tuple instead of list  # type: ignore
            )
        with pytest.raises(ValueError, match="list"):
            aspect.concepts = (
                StringConcept(
                    name="Random",
                    description="Random",
                ),
            )  # tuple instead of list
        with pytest.raises(ValueError, match="list"):
            aspect.concepts = {1, 2, 3}  # set instead of list  # type: ignore
        with pytest.raises(ValueError, match="list"):
            aspect.concepts = range(10)  # range instead of list  # type: ignore

        # Test adding a sub-aspect with the same name or description as the main aspect
        sub_aspect_same_name = Aspect(
            name="Categories of confidential information",  # Same name as parent aspect
            description="Different description",
        )
        with pytest.raises(ValueError):
            aspect.add_aspects([sub_aspect_same_name])

        sub_aspect_same_description = Aspect(
            name="Different name",
            description="Clauses describing confidential information covered by the NDA",  # Same description as parent aspect
        )
        with pytest.raises(ValueError):
            aspect.add_aspects([sub_aspect_same_description])

        # Test that only one level of nesting is allowed for sub-aspects
        main_aspect = Aspect(
            name="Main Aspect",
            description="Main aspect description",
        )
        sub_aspect = Aspect(
            name="Sub Aspect",
            description="Sub aspect description",
            model_role="reasoner",
        )
        sub_sub_aspect = Aspect(
            name="Sub-Sub Aspect",
            description="Sub-sub aspect description",
        )

        # Adding a sub-aspect to the main aspect should work
        main_aspect.add_aspects([sub_aspect])
        assert len(main_aspect.aspects) == 1
        assert main_aspect._nesting_level == 0

        sub_aspect = main_aspect.aspects[0]
        assert sub_aspect._nesting_level == 1

        # Trying to add a sub-sub-aspect to the sub-aspect will raise ValueError
        with pytest.raises(ValueError, match="maximum nesting level"):
            sub_aspect.add_aspects(
                [sub_sub_aspect]
            )  # would be nesting level 2, max is 1

        # Verify no changes occurred due to invalid assignment
        logger.debug(sub_aspect.aspects)  # ty: ignore[invalid-argument-type]
        assert not sub_aspect.aspects

        # Verify no changes occurred due to invalid assignments
        assert not aspect.aspects

        # Invalid extracted items
        with pytest.raises(ValueError):
            aspect.extracted_items = [1, True]  # type: ignore
        # No changes due to invalid assignments
        assert aspect.concepts == aspect_concepts
        assert aspect.concepts is not aspect_concepts
        with pytest.raises(ValueError):
            aspect.get_concept_by_name("Non-existent")  # not assigned concept

        # Adding concepts
        aspect.add_concepts(
            [
                StringConcept(
                    name="Personnel Information",
                    description="Categories of information on personnel and staff",
                    add_justifications=True,
                )
            ]
        )
        assert len(aspect.concepts) == 3
        assert aspect.get_concepts_by_names(
            ["Business Information", "Technical Information", "Personnel Information"]
        )

        # Removal of concepts
        aspect.remove_concept_by_name("Technical Information")
        assert len(aspect.concepts) == 2
        assert len(aspect_concepts) == 2
        with pytest.raises(ValueError):
            aspect.get_concept_by_name("Technical Information")  # not assigned concept
        aspect.remove_all_concepts()
        assert len(aspect.concepts) == 0
        assert len(aspect_concepts) == 2

        # List field items' unique IDs
        concept = aspect_concepts[0]
        with pytest.raises(ValueError):
            aspect.add_concepts([concept, concept])

        # Test instance serialization and cloning
        self.check_instance_serialization_and_cloning(aspect)

    def test_init_and_validate_string_concept(self):
        """
        Tests the initialization of the StringConcept class with valid and invalid input parameters.
        """
        # Valid initialization
        string_concept = StringConcept(
            name="Business Information",
            description="Categories of Business Information",
            add_justifications=True,
        )

        # Test with invalid extra parameters
        with pytest.raises(ValueError):
            StringConcept(
                name="Invalid Params",
                description="Test invalid parameters",
                extra_param=True,  # type: ignore
            )

        # Test attaching extracted items
        string_concept.extracted_items = [_StringItem(value="Confidential data")]

        # Test with invalid items
        with pytest.raises(ValueError):
            string_concept.extracted_items = [
                _BooleanItem(value=True)
            ]  # must be _StringItem

        # Test instance serialization and cloning
        self.check_instance_serialization_and_cloning(string_concept)

    def test_init_and_validate_boolean_concept(self):
        """
        Tests the initialization of the BooleanConcept class with valid and invalid input parameters.
        """
        # Valid initialization
        boolean_concept = BooleanConcept(
            name="Contract type check",
            description="Contract is an NDA",
            add_justifications=True,
        )

        # Test with invalid extra parameters
        with pytest.raises(ValueError):
            BooleanConcept(
                name="Invalid Params",
                description="Test invalid parameters",
                extra_param=True,  # type: ignore
            )

        # Test attaching extracted items
        boolean_concept.extracted_items = [_BooleanItem(value=True)]

        # Test with invalid items
        with pytest.raises(ValueError):
            boolean_concept.extracted_items = [
                _StringItem(value="True")
            ]  # must be _BooleanItem
        with pytest.raises(ValueError):
            boolean_concept.extracted_items = [
                _BooleanItem(value=None)  # type: ignore
            ]  # must be _BooleanItem

        # Test instance serialization and cloning
        self.check_instance_serialization_and_cloning(boolean_concept)

    @pytest.mark.vcr
    def test_extract_bool_values(self):
        """
        Tests the extraction of a BooleanConcept instance.
        """
        concept_positive_1 = BooleanConcept(
            name="NDA check",
            description="Document is an NDA",
            add_justifications=True,
        )
        concept_positive_2 = BooleanConcept(
            name="Liability section check",
            description="Document has a section on liability",
            add_justifications=False,
            add_references=True,
        )
        concept_negative_1 = BooleanConcept(
            name="Supplier agreement check",
            description="Document is a supplier agreement",
            add_justifications=True,
            add_references=True,
            reference_depth="sentences",
        )
        concept_negative_2 = BooleanConcept(
            name="Payment terms section check",
            description="Document includes a section on payment terms",
            add_justifications=False,
        )
        concept_impossible_to_determine_1 = BooleanConcept(
            name="Bitcoin price check",
            description="Bitcoin price is above $100,000",
            add_justifications=True,
        )
        concept_impossible_to_determine_2 = BooleanConcept(
            name="Weather check",
            description="Weather in Oslo is above 30 degrees today",
            add_justifications=False,
        )
        document = self.document.clone()
        document.add_concepts(
            [
                concept_positive_1,
                concept_positive_2,
                concept_negative_1,
                concept_negative_2,
                concept_impossible_to_determine_1,
                concept_impossible_to_determine_2,
            ]
        )
        (
            concept_positive_1,
            concept_positive_2,
            concept_negative_1,
            concept_negative_2,
            concept_impossible_to_determine_1,
            concept_impossible_to_determine_2,
        ) = self.llm_extractor.extract_concepts_from_document(
            document, use_concurrency=True
        )
        assert concept_positive_1.extracted_items
        assert concept_positive_2.extracted_items
        assert concept_negative_1.extracted_items
        assert concept_negative_2.extracted_items
        assert concept_positive_1.extracted_items[0].value is True
        assert concept_positive_2.extracted_items[0].value is True
        assert concept_negative_1.extracted_items[0].value is False
        assert concept_negative_2.extracted_items[0].value is False
        assert (
            not concept_impossible_to_determine_1.extracted_items
            or concept_impossible_to_determine_1.extracted_items[0].value is False
        )
        assert (
            not concept_impossible_to_determine_2.extracted_items
            or concept_impossible_to_determine_2.extracted_items[0].value is False
        )

        # Test multiple items of the same concept
        text = """
        CONSOLIDATED AUDIT REPORT - Q3 2024

        SUBSIDIARY COMPLIANCE REVIEW:

        1. TechCorp North America: The audit identified several GDPR compliance gaps 
        in data processing procedures. Immediate remediation required.

        2. XYZ Europe Ltd: All regulatory requirements met. No compliance issues 
        identified during the review period.

        3. ABC Asia Pacific: GDPR compliance satisfactory, however, local data 
        residency requirements in Singapore market not fully addressed.
        """
        document = Document(raw_text=text)
        concept_multiple_items = BooleanConcept(
            name="Has Regulatory Compliance Issues",
            description="Entity has outstanding regulatory compliance violations or issues. "
            "Analyze and extract the value for each mentioned entity.",
            singular_occurrence=False,  # Allow multiple items (default)
            add_references=True,
            reference_depth="sentences",
        )
        document.add_concepts([concept_multiple_items])
        (concept_multiple_items,) = self.llm_extractor.extract_concepts_from_document(
            document
        )
        assert len(concept_multiple_items.extracted_items) == 3
        assert concept_multiple_items.extracted_items[0].value is True
        assert concept_multiple_items.extracted_items[1].value is False
        assert concept_multiple_items.extracted_items[2].value is True

        # Check that we have identical behaviour when bool is a return type
        # in a JsonObjectConcept field
        json_obj_concept_positive = JsonObjectConcept(
            name="NDA check",
            description="Document is an NDA",
            add_justifications=True,
            structure={
                "is_nda": bool,
            },
        )
        json_obj_concept_negative = JsonObjectConcept(
            name="Supplier agreement check",
            description="Document is a supplier agreement",
            add_justifications=True,
            add_references=True,
            reference_depth="sentences",
            structure={
                "is_supplier_agreement": bool,
            },
        )
        json_obj_concept_impossible_to_determine = JsonObjectConcept(
            name="Bitcoin price check",
            description="Bitcoin price is above $100,000",
            add_justifications=True,
            structure={
                "bitcoin_price_is_above_100k": bool,
            },
        )
        document = self.document.clone()
        document.add_concepts(
            [
                json_obj_concept_positive,
                json_obj_concept_negative,
                json_obj_concept_impossible_to_determine,
            ]
        )
        (
            json_obj_concept_positive,
            json_obj_concept_negative,
            json_obj_concept_impossible_to_determine,
        ) = self.llm_extractor.extract_concepts_from_document(
            document, use_concurrency=True
        )
        assert json_obj_concept_positive.extracted_items
        assert json_obj_concept_negative.extracted_items
        assert json_obj_concept_positive.extracted_items[0].value["is_nda"] is True
        assert (
            json_obj_concept_negative.extracted_items[0].value["is_supplier_agreement"]
            is False
        )
        assert (
            not json_obj_concept_impossible_to_determine.extracted_items
            or json_obj_concept_impossible_to_determine.extracted_items[0].value[
                "bitcoin_price_is_above_100k"
            ]
            is False
        )

    def test_init_and_validate_numerical_concept(self):
        """
        Tests for initialization and usage of NumericalConcept with different types.
        """
        # Test initialization with different numeric_type values
        int_concept = NumericalConcept(
            name="Integer concept",
            description="Test integer concept",
            numeric_type="int",
        )
        float_concept = NumericalConcept(
            name="Float concept", description="Test float concept", numeric_type="float"
        )
        any_concept = NumericalConcept(
            name="Any numeric concept",
            description="Test any numeric concept",
            numeric_type="any",
        )

        # Test with invalid numeric_type
        with pytest.raises(ValueError):
            NumericalConcept(
                name="Invalid type",
                description="Test invalid type",
                numeric_type="string",  # type: ignore
            )

        # Test attaching extracted items
        # Integer concept should accept only integer items
        int_item = _IntegerItem(value=42)
        int_concept.extracted_items = [int_item]

        # Should reject float items for int concept
        with pytest.raises(ValueError):
            int_concept.extracted_items = [_FloatItem(value=42.5)]

        # Float concept should accept only float items
        float_item = _FloatItem(value=3.14)
        float_concept.extracted_items = [float_item]

        # Should reject integer items for float concept
        with pytest.raises(ValueError):
            float_concept.extracted_items = [_IntegerItem(value=3)]

        # Any numeric concept should accept both integer and float items
        any_concept.extracted_items = [_IntegerOrFloatItem(value=20)]
        any_concept.extracted_items = [_IntegerOrFloatItem(value=20.5)]
        # Should reject integer items for any numeric concept
        with pytest.raises(ValueError):
            any_concept.extracted_items = [_IntegerItem(value=10)]
        # Should reject float items for any numeric concept
        with pytest.raises(ValueError):
            any_concept.extracted_items = [_FloatItem(value=10.5)]

        # Test with justifications and references
        concept_with_refs = NumericalConcept(
            name="Concept with refs",
            description="Test concept with references",
            numeric_type="any",
            add_justifications=True,
            add_references=True,
            reference_depth="sentences",
        )

        # Test instance serialization and cloning
        self.check_instance_serialization_and_cloning(int_concept)
        self.check_instance_serialization_and_cloning(float_concept)
        self.check_instance_serialization_and_cloning(any_concept)
        self.check_instance_serialization_and_cloning(concept_with_refs)

    def test_init_and_validate_rating_concept(self):
        """
        Tests the initialization of the RatingConcept class with valid and invalid input parameters.
        """

        # Valid initialization
        valid_rating_concept = RatingConcept(
            name="Customer Satisfaction",
            description="Rating of customer satisfaction",
            rating_scale=(1, 5),
        )

        # Test property access
        assert valid_rating_concept._rating_start == 1
        assert valid_rating_concept._rating_end == 5

        # Invalid initialization
        with pytest.raises(ValueError):
            RatingConcept(
                name="Invalid Concept",
                description="Test invalid concept",
                rating_scale=(),  # empty tuple
            )

        with pytest.raises(ValueError):
            RatingConcept(
                name="Invalid Concept",
                description="Test invalid concept",
                rating_scale=(-1, 5),  # negative start
            )

        with pytest.raises(ValueError):
            RatingConcept(
                name="Invalid Concept",
                description="Test invalid concept",
                rating_scale=(1, 0),  # zero end
            )

        with pytest.raises(ValueError):
            RatingConcept(
                name="Invalid Concept",
                description="Test invalid concept",
                rating_scale=(5, 5),  # equal start and end
            )

        with pytest.raises(ValueError):
            RatingConcept(
                name="Invalid Concept",
                description="Test invalid concept",
                rating_scale=(10, 5),  # start greater than end
            )

        with pytest.raises(ValueError):
            RatingConcept(
                name="Invalid Concept",
                description="Test invalid concept",
                rating_scale=(1,),  # tuple with invalid length (1 element)
            )

        with pytest.raises(ValueError):
            RatingConcept(
                name="Invalid Concept",
                description="Test invalid concept",
                rating_scale=(
                    1,
                    1,
                    2,
                ),  # tuple with invalid length (3 elements)
            )

        with pytest.raises(ValueError):
            RatingConcept(
                name="Invalid Concept",
                description="Test invalid concept",
                rating_scale=(1.5, 3),  # float element
            )

        with pytest.raises(ValueError):
            RatingConcept(
                name="Invalid Concept",
                description="Test invalid concept",
                rating_scale={"start": 1, "end": 5},  # not a tuple
            )

        # Test attaching extracted items
        rating_item = _IntegerItem(value=3)
        valid_rating_concept.extracted_items = [rating_item]

        # Duplicated items
        with pytest.raises(ValueError):
            valid_rating_concept.extracted_items = [rating_item, rating_item]

        # Test with out-of-range values
        with pytest.raises(ValueError):
            valid_rating_concept.extracted_items = [
                _IntegerItem(value=0)
            ]  # below min (1)

        with pytest.raises(ValueError):
            valid_rating_concept._process_item_value(0)

        with pytest.raises(ValueError):
            valid_rating_concept.extracted_items = [
                _IntegerItem(value=6)
            ]  # above max (5)

        with pytest.raises(ValueError):
            valid_rating_concept._process_item_value(6)

        # Test with non-integer items
        with pytest.raises(ValueError):
            valid_rating_concept.extracted_items = [_FloatItem(value=3.5)]  # type: ignore

        # Test with justifications and references
        concept_with_refs = RatingConcept(
            name="Concept with refs",
            description="Test concept with references",
            rating_scale=(1, 10),
            add_justifications=True,
            add_references=True,
            reference_depth="sentences",
        )

        # Test instance serialization and cloning
        self.check_instance_serialization_and_cloning(valid_rating_concept)
        self.check_instance_serialization_and_cloning(concept_with_refs)

    def test_init_and_validate_json_object_concept(self):
        """
        Tests the initialization of the JsonObjectConcept class with valid and invalid input parameters.
        """
        # Base class direct initialization
        with pytest.raises(TypeError):
            _Concept(  # ty: ignore[abstract-class-instantiation]  # checks the refusal
                name="Test", description="Test"
            )
        with pytest.raises(ValueError):
            JsonObjectConcept()  # ty: ignore[missing-argument]
        with pytest.raises(ValueError):
            JsonObjectConcept(
                name="Business Information",
                description="Categories of Business Information",
                structure={
                    "test": str,
                },
                extra=True,  # ty: ignore[unknown-argument]  # extra fields not permitted
            )
        with pytest.raises(ValueError):
            JsonObjectConcept(
                name="Business Information",
                description="Categories of Business Information",
                structure={
                    "_test": str,  # cannot start with underscores as these attrs will not be validated by pydantic
                    "info": str,
                },
            )
        with pytest.raises(ValueError):
            JsonObjectConcept(
                name="Business Information",
                description="Categories of Business Information",
                structure={
                    "test": str,
                },
                modality="image",
                add_references=True,
                # references are not supported in vision concepts
            )

        # Define all structures to test
        # 1. Simple dictionary structure
        dict_struct = {
            "category": str,
            "descriptions": List[str],  # noqa: UP006
        }

        # 2. Class structure
        class Struct:
            category: str
            descriptions: list[str]

        # 3. Pydantic structure
        class PydanticStruct(BaseModel):
            category: str
            descriptions: list[str]

        # 4. Structure with optional types
        optional_struct = {
            "required_field": str,
            "optional_str": Optional[str],  # noqa: UP045
            "optional_int": Optional[int],  # noqa: UP045
            "optional_float": float | None,
            "optional_bool": bool | None,
            "union_syntax": str | None,
        }

        # 5. Structure with literal types
        literal_struct = {
            "status": Literal["active", "inactive", "pending"],
            "role": Literal["admin", "user", "guest"],
            "priority": Literal[1, 2, 3],
        }

        # 6. Nested dictionary structure
        nested_dict_struct = {
            "name": str,
            "age": int,
            "contact": {
                "email": str,
                "phone": str,
                "address": {"street": str, "city": str, "country": str},
            },
        }

        # 7. Structure with list of dictionaries
        list_of_dicts_struct = {
            "name": str,
            "skills": [{"name": str, "level": int}],
        }

        # 8. Classes with type annotations for nested structures
        # We also add fields to test warnings (field logic will be discarded)
        @dataclass
        class Address(JsonObjectClassStruct):
            street: str = field(metadata={"description": "Street address"})
            city: str = field(repr=True)
            country: str = field(compare=True)

        @dataclass
        class Contact(JsonObjectClassStruct):
            email: str = field(metadata={"description": "test"})
            phone: str = field(metadata={"format": "international"})
            address: Address = field(repr=False)
            contact_type: Optional[  # noqa: UP045
                Literal["primary", "secondary", "emergency", None]  # noqa: PYI030, PYI061 - the form is tested
                | Literal["union", "literal", None]  # noqa: PYI061 - the form is tested
            ] = field(default=None)  # intentionally messed up type hint for testing

        @dataclass
        class Person(JsonObjectClassStruct):
            name: str = field(compare=True)
            age: int = field(metadata={"min": 0, "max": 120})
            contact: Contact = field(repr=False)

        # 9. Pydantic models for nested structures
        class AddressModel(BaseModel, JsonObjectClassStruct):
            street: str
            city: str
            country: str

        class ContactModel(BaseModel, JsonObjectClassStruct):
            email: str
            phone: str
            address: AddressModel

        class PersonModel(BaseModel, JsonObjectClassStruct):
            name: str
            age: int
            contact: ContactModel

        # 10. Super complex structure combining everything
        super_complex_struct = {
            "user": PersonModel,
            "status": Literal["active", "inactive"],
            "permissions": [
                {"resource": str, "access": Literal["read", "write", "admin"]}
            ],
            "settings": {
                "theme": str,
                "notifications": {
                    "email": bool,
                    "sms": bool,
                    "frequency": Literal["daily", "weekly", "monthly"],
                },
            },
        }

        # 11. Structure with list[cls]
        @dataclass
        class Item(JsonObjectClassStruct):
            id: int
            name: str
            active: bool

        list_of_class_struct = {"title": str, "items": list[Item]}

        # Class structure containing a list[cls] type hint
        @dataclass
        class ClassWithListOfClasses(JsonObjectClassStruct):
            name: str
            description: str
            items: list[Item]

        # 12. Structure with Dict mapping
        dict_mapping_struct = {
            "name": str,
            "scores": Dict[str, int],  # noqa: UP006
        }

        # 13. Pydantic model with Field() validations
        # We add fields to test warnings (field logic will be discarded)
        class ValidatedModel(BaseModel, JsonObjectClassStruct):
            name: str = Field(..., min_length=3, max_length=50)
            age: int = Field(..., ge=18, le=100)
            email: str = Field(
                ..., pattern=r"^[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+$"
            )
            tags: list[str] = Field(default_factory=list, max_length=5)
            score: float = Field(default=0.0, ge=0.0, le=10.0)

        validated_model_struct = ValidatedModel

        # 14. Nested structure with dict having union type values
        @dataclass
        class ConfigSettings(JsonObjectClassStruct):
            enabled: bool
            values: dict[
                str, int | float | str | bool | None
            ]  # Union type as dict value
            description: str

        @dataclass
        class AppConfiguration(JsonObjectClassStruct):
            app_name: str
            version: str
            settings: ConfigSettings

        # 15. Pydantic model with field validators
        class UserProfile(BaseModel, JsonObjectClassStruct):
            name: str
            email: str
            age: int

            @field_validator("email")
            @classmethod
            def validate_email(cls, v):
                if "@" not in v:
                    raise ValueError("Email must contain @ symbol")
                return v

            @field_validator("age")
            @classmethod
            def validate_age(cls, v):
                if v < 0 or v > 120:
                    raise ValueError("Age must be between 0 and 120")
                return v

        # 16. Structure with list instances using primitive types
        list_instance_primitives_struct = {
            "product_names": [Literal["laptop", "mouse", "keyboard"]],
            "scores": [int],
            "prices": [float],
            "active_flags": [bool],
            "mixed_numbers": [int | float],
            "optional_tags": [str | None],
        }

        # 17. Structure with list instances using classes
        @dataclass
        class Product(JsonObjectClassStruct):
            id: int
            name: str
            price: float

        list_instance_classes_struct = {
            "title": str,
            "products": [Product],
            "categories": [Literal["electronics", "books", "clothing"]],
        }

        # Define valid examples for each structure
        valid_examples = {
            "ClassWithListOfClasses": {
                "name": "Collection of Items",
                "description": "A collection of multiple items",
                "items": [
                    {"id": 1, "name": "First Item", "active": True},
                    {"id": 2, "name": "Second Item", "active": False},
                    {"id": 3, "name": "Third Item", "active": True},
                ],
            },
            "dict_struct": {
                "category": "test",
                "descriptions": ["test1", "test2", "test3"],
            },
            "Struct": {
                "category": "test",
                "descriptions": ["test1", "test2", "test3"],
            },
            "PydanticStruct": {
                "category": "test",
                "descriptions": ["test1", "test2", "test3"],
            },
            "optional_struct": {
                "required_field": "value",
                "optional_str": "string value",
                "optional_int": 123,
                "optional_float": 45.67,
                "optional_bool": True,
                "union_syntax": None,
            },
            "literal_struct": {
                "status": "active",
                "role": "admin",
                "priority": 1,
            },
            "nested_dict_struct": {
                "name": "John Doe",
                "age": 30,
                "contact": {
                    "email": "john@example.com",
                    "phone": "123-456-7890",
                    "address": {
                        "street": "123 Main St",
                        "city": "Anytown",
                        "country": "USA",
                    },
                },
            },
            "list_of_dicts_struct": {
                "name": "Jane Smith",
                "skills": [
                    {"name": "Python", "level": 5},
                    {"name": "JavaScript", "level": 4},
                ],
            },
            "Person": {
                "name": "Alice Johnson",
                "age": 28,
                "contact": {
                    "email": "alice@example.com",
                    "phone": "987-654-3210",
                    "address": {
                        "street": "456 Oak Ave",
                        "city": "Somewhere",
                        "country": "Canada",
                    },
                    "contact_type": "primary",
                },
            },
            "PersonModel": {
                "name": "Bob Brown",
                "age": 35,
                "contact": {
                    "email": "bob@example.com",
                    "phone": "555-123-4567",
                    "address": {
                        "street": "789 Pine St",
                        "city": "Elsewhere",
                        "country": "UK",
                    },
                },
            },
            "super_complex_struct": {
                "user": {
                    "name": "Charlie Davis",
                    "age": 42,
                    "contact": {
                        "email": "charlie@example.com",
                        "phone": "111-222-3333",
                        "address": {
                            "street": "101 Maple Dr",
                            "city": "Nowhere",
                            "country": "Australia",
                        },
                    },
                },
                "status": "active",
                "permissions": [
                    {"resource": "files", "access": "read"},
                    {"resource": "users", "access": "admin"},
                ],
                "settings": {
                    "theme": "dark",
                    "notifications": {
                        "email": True,
                        "sms": False,
                        "frequency": "weekly",
                    },
                },
            },
            "list_of_class_struct": {
                "title": "My Item Collection",
                "items": [
                    {"id": 1, "name": "First Item", "active": True},
                    {"id": 2, "name": "Second Item", "active": False},
                ],
            },
            "dict_mapping_struct": {
                "name": "Student Results",
                "scores": {"math": 95, "science": 87, "history": 78},
            },
            "ValidatedModel": {
                "name": "John Doe",
                "age": 35,
                "email": "john.doe@example.com",
                "tags": ["developer", "python"],
                "score": 8.5,
            },
            "AppConfiguration": {
                "app_name": "TestApp",
                "version": "1.0.0",
                "settings": {
                    "enabled": True,
                    "values": {
                        "timeout": 30,
                        "rate_limit": 5.5,
                        "api_key": "abc123",
                        "debug_mode": False,
                        "cache": None,
                    },
                    "description": "Test configuration settings",
                },
            },
            "UserProfile": {
                "name": "John Smith",
                "email": "john@example.com",
                "age": 30,
            },
            "list_instance_primitives_struct": {
                "product_names": ["laptop", "mouse", "keyboard"],
                "scores": [95, 87, 78],
                "prices": [999.99, 25.50, 75.00],
                "active_flags": [True, False, True],
                "mixed_numbers": [10, 15.5, 20],
                "optional_tags": ["sale", None, "premium"],
            },
            "list_instance_classes_struct": {
                "title": "Product Catalog",
                "products": [
                    {"id": 1, "name": "Laptop", "price": 999.99},
                    {"id": 2, "name": "Mouse", "price": 25.50},
                    {"id": 3, "name": "Keyboard", "price": 75.00},
                ],
                "categories": ["electronics", "electronics", "electronics"],
            },
        }

        def change_example(struct_name: str, **changes: Any) -> dict[str, Any]:
            """
            Returns the valid example of the structure with some of its fields
            changed, i.e. an example that is invalid for no other reason.
            """
            return {**valid_examples[struct_name], **changes}

        # Define invalid examples for each structure, each with the errors that it
        # gives: the types of the errors by the fields that they are found in
        invalid_category_examples: list[tuple[Any, dict[str, str]]] = [
            # Missing required fields
            (
                {"category": None},
                {"category": "string_type", "descriptions": "missing"},
            ),
            ({"descriptions": ["test"]}, {"category": "missing"}),
            # Wrong type
            (
                {"category": "test", "descriptions": "not a list"},
                {"descriptions": "list_type"},
            ),
            # Not a dict
            ([], {"": "model_type"}),
        ]
        contact = valid_examples["nested_dict_struct"]["contact"]
        invalid_person_examples: list[tuple[Any, dict[str, str]]] = [
            # Missing required field
            ({"name": "John", "contact": contact}, {"age": "missing"}),
            # Wrong type
            ({"name": "John", "age": "30", "contact": contact}, {"age": "int_type"}),
            # Incomplete nested structure
            (
                {"name": "John", "age": 30, "contact": {}},
                {
                    "contact.email": "missing",
                    "contact.phone": "missing",
                    "contact.address": "missing",
                },
            ),
            (
                {"name": "John", "age": 30, "contact": {"email": "john@example.com"}},
                {"contact.phone": "missing", "contact.address": "missing"},
            ),
        ]
        invalid_examples: dict[str, list[tuple[Any, dict[str, str]]]] = {
            "ClassWithListOfClasses": [
                # Missing required fields
                ({"name": "Test"}, {"description": "missing", "items": "missing"}),
                ({"name": "Test", "description": "Test"}, {"items": "missing"}),
                ({"name": "Test", "items": []}, {"description": "missing"}),
                # Wrong type for items
                (
                    change_example("ClassWithListOfClasses", items={}),
                    {"items": "list_type"},
                ),
                # Wrong type for id (must be int)
                (
                    change_example(
                        "ClassWithListOfClasses",
                        items=[{"id": "1", "name": "Test", "active": True}],
                    ),
                    {"items.0.id": "int_type"},
                ),
                # Missing required field in item
                (
                    change_example(
                        "ClassWithListOfClasses",
                        items=[{"name": "Test", "active": True}],
                    ),
                    {"items.0.id": "missing"},
                ),
            ],
            "dict_struct": invalid_category_examples,
            "Struct": invalid_category_examples,
            "PydanticStruct": invalid_category_examples,
            "optional_struct": [
                # Missing required field
                ({}, {"required_field": "missing"}),
                ({"optional_str": "test"}, {"required_field": "missing"}),
                # Wrong type for required field
                ({"required_field": 123}, {"required_field": "string_type"}),
                # Wrong type for optional field
                (
                    {"required_field": "value", "optional_str": 123},
                    {"optional_str": "string_type"},
                ),
            ],
            "literal_struct": [
                # Invalid literal value
                (
                    change_example("literal_struct", status="unknown"),
                    {"status": "value_error"},
                ),
                (
                    change_example("literal_struct", role="superuser"),
                    {"role": "value_error"},
                ),
                (
                    change_example("literal_struct", priority=4),
                    {"priority": "value_error"},
                ),
                # Wrong type for literal
                (
                    change_example("literal_struct", priority="1"),
                    {"priority": "value_error"},
                ),
            ],
            "nested_dict_struct": invalid_person_examples,
            "list_of_dicts_struct": [
                # Wrong type for list
                ({"name": "Jane", "skills": "Python"}, {"skills": "list_type"}),
                # Missing required field in list item
                (
                    {"name": "Jane", "skills": [{"name": "Python"}]},
                    {"skills.0.level": "missing"},
                ),
                (
                    {"name": "Jane", "skills": [{"level": 5}]},
                    {"skills.0.name": "missing"},
                ),
            ],
            "Person": invalid_person_examples,
            "PersonModel": invalid_person_examples,
            "super_complex_struct": [
                # Incomplete user structure
                (
                    change_example("super_complex_struct", user={}),
                    {
                        "user.name": "missing",
                        "user.age": "missing",
                        "user.contact": "missing",
                    },
                ),
                # Invalid literal value
                (
                    change_example("super_complex_struct", status="unknown"),
                    {"status": "value_error"},
                ),
                # Incomplete contact
                (
                    change_example(
                        "super_complex_struct",
                        user={"name": "Charlie", "age": 42, "contact": {}},
                    ),
                    {
                        "user.contact.email": "missing",
                        "user.contact.phone": "missing",
                        "user.contact.address": "missing",
                    },
                ),
            ],
            "list_of_class_struct": [
                # Missing required fields
                ({"title": "Collection"}, {"items": "missing"}),
                ({"items": []}, {"title": "missing"}),
                # Wrong type for items
                ({"title": "Collection", "items": {}}, {"items": "list_type"}),
                # Wrong type for id (must be int)
                (
                    {
                        "title": "Collection",
                        "items": [{"id": "1", "name": "Item", "active": True}],
                    },
                    {"items.0.id": "int_type"},
                ),
                # Missing required field in item
                (
                    {
                        "title": "Collection",
                        "items": [{"name": "Item", "active": True}],
                    },
                    {"items.0.id": "missing"},
                ),
            ],
            "dict_mapping_struct": [
                # Missing required field
                ({"name": "Results"}, {"scores": "missing"}),
                # Wrong type for scores
                ({"name": "Results", "scores": []}, {"scores": "dict_type"}),
                # Wrong value type in scores
                (
                    {"name": "Results", "scores": {"math": "A"}},
                    {"scores.math": "int_type"},
                ),
            ],
            "ValidatedModel": [
                # Some fields are missing
                (
                    {"name": "John Doe", "age": 35, "email": "john.doe@example.com"},
                    {"tags": "missing", "score": "missing"},
                ),
                # Name field is of wrong type. The other values do not pass
                # the validations of the fields of the model, which are discarded.
                (
                    {
                        "name": 1,
                        "age": 17,
                        "email": "john.doe@example.com",
                        "tags": ["one", "two", "three", "four", "five", "six"],
                        "score": 11.0,
                    },
                    {"name": "string_type"},
                ),
            ],
            "AppConfiguration": [
                # Missing nested structure
                ({"app_name": "TestApp", "version": "1.0.0"}, {"settings": "missing"}),
                # Missing values dict
                (
                    change_example(
                        "AppConfiguration",
                        settings={"enabled": True, "description": "Test settings"},
                    ),
                    {"settings.values": "missing"},
                ),
            ],
            "UserProfile": [
                # Missing email
                ({"name": "John", "age": 30}, {"email": "missing"}),
            ],
            "list_instance_primitives_struct": [
                # Missing required fields
                (
                    {"prices": [999.99, 25.50]},
                    {
                        "product_names": "missing",
                        "scores": "missing",
                        "active_flags": "missing",
                        "mixed_numbers": "missing",
                        "optional_tags": "missing",
                    },
                ),
                # Wrong type for list field
                (
                    change_example(
                        "list_instance_primitives_struct", product_names="not a list"
                    ),
                    {"product_names": "list_type"},
                ),
                # Wrong type for optional list
                (
                    change_example(
                        "list_instance_primitives_struct", optional_tags="not a list"
                    ),
                    {"optional_tags": "list_type"},
                ),
                # Wrong type in list element
                (
                    change_example(
                        "list_instance_primitives_struct", scores=[95, "invalid"]
                    ),
                    {"scores.1": "int_type"},
                ),
                (
                    change_example(
                        "list_instance_primitives_struct", active_flags=["True", False]
                    ),
                    {"active_flags.0": "bool_type"},
                ),
                # Wrong type in union
                (
                    change_example(
                        "list_instance_primitives_struct", mixed_numbers=[10, "invalid"]
                    ),
                    {
                        "mixed_numbers.1.int": "int_type",
                        "mixed_numbers.1.float": "float_type",
                    },
                ),
            ],
            "list_instance_classes_struct": [
                # Missing required fields
                ({"products": []}, {"title": "missing", "categories": "missing"}),
                (
                    {"title": "Catalog"},
                    {"products": "missing", "categories": "missing"},
                ),
                # Wrong type for products
                (
                    change_example("list_instance_classes_struct", products={}),
                    {"products": "list_type"},
                ),
                # Wrong type for id
                (
                    change_example(
                        "list_instance_classes_struct",
                        products=[{"id": "1", "name": "Test", "price": 10.0}],
                    ),
                    {"products.0.id": "int_type"},
                ),
                # Missing required field in product
                (
                    change_example(
                        "list_instance_classes_struct",
                        products=[{"name": "Test", "price": 10.0}],
                    ),
                    {"products.0.id": "missing"},
                ),
                # Invalid literal value
                (
                    change_example(
                        "list_instance_classes_struct", categories=["invalid"]
                    ),
                    {"categories.0": "value_error"},
                ),
            ],
        }

        # Map structure objects to their names
        structure_map = {
            "dict_struct": dict_struct,
            "Struct": Struct,
            "PydanticStruct": PydanticStruct,
            "optional_struct": optional_struct,
            "literal_struct": literal_struct,
            "nested_dict_struct": nested_dict_struct,
            "list_of_dicts_struct": list_of_dicts_struct,
            "Person": Person,
            "PersonModel": PersonModel,
            "super_complex_struct": super_complex_struct,
            "list_of_class_struct": list_of_class_struct,
            "ClassWithListOfClasses": ClassWithListOfClasses,
            "dict_mapping_struct": dict_mapping_struct,
            "ValidatedModel": validated_model_struct,
            "AppConfiguration": AppConfiguration,
            "UserProfile": UserProfile,
            "list_instance_primitives_struct": list_instance_primitives_struct,
            "list_instance_classes_struct": list_instance_classes_struct,
        }

        # Utility function to test a structure
        def test_structure(struct_name: str, structure: Any) -> JsonObjectConcept:
            """
            Utility function to test a JsonObjectConcept structure.

            :param struct_name: Name of the structure being tested.
            :type struct_name: str
            :param structure: The structure definition to test.
            :type structure: Any
            :return: The JsonObjectConcept instance.
            :rtype: JsonObjectConcept
            """
            # Create concept with the structure
            concept = JsonObjectConcept(
                name=f"{struct_name} Concept",
                description=f"Testing {struct_name} structure",
                structure=structure,
                examples=[JsonObjectExample(content=valid_examples[struct_name])],
            )

            # Test instance serialization and cloning
            self.check_instance_serialization_and_cloning(concept)

            # Test valid extracted data
            validator = concept._get_structure_validator()
            valid_data = validator.model_validate(valid_examples[struct_name])
            assert valid_data is not None

            # Test invalid extracted data
            for invalid_example, expected_errors in invalid_examples[struct_name]:
                with pytest.raises(ValidationError) as exc_info:
                    validator.model_validate(invalid_example)
                assert {
                    ".".join(map(str, error["loc"])): error["type"]
                    for error in exc_info.value.errors()
                } == expected_errors

            # Test name assignment
            concept.name = f"Updated {struct_name}"
            with pytest.raises(ValueError):
                concept.name = True  # type: ignore
            assert concept.name == f"Updated {struct_name}"

            # Test invalid extracted items
            with pytest.raises(ValueError):
                concept.extracted_items = [1, True]  # type: ignore

            return concept

        # Test each structure
        for struct_name, structure in structure_map.items():
            test_structure(struct_name, structure)

        # Test invalid structure cases
        with pytest.raises(ValueError):
            JsonObjectConcept(
                name="Invalid Structure",
                description="Testing invalid structure",
                structure={str: str},  # invalid mapping
            )

        with pytest.raises(ValueError):
            JsonObjectConcept(
                name="Invalid Structure",
                description="Testing invalid structure",
                structure={int: "integer"},  # invalid mapping
            )

        with pytest.raises(ValueError):
            JsonObjectConcept(
                name="Invalid Structure",
                description="Testing invalid structure",
                structure={},  # empty mapping
            )

        with pytest.raises(ValueError):
            JsonObjectConcept(
                name="Invalid Structure",
                description="Testing invalid structure",
                structure={"random": Exception},  # invalid value type
            )

        # Test with invalid type hints as structure values
        with pytest.raises(ValueError):
            JsonObjectConcept(
                name="Invalid Optional Type",
                description="Test with invalid Optional type",
                structure={"field": Optional[Person]},  # noqa: UP045
            )

        with pytest.raises(ValueError):
            JsonObjectConcept(
                name="Invalid Dict Type",
                description="Test with invalid dict type",
                structure={"field": dict[str, Item]},  # cls as value
            )

        with pytest.raises(ValueError):
            JsonObjectConcept(
                name="Invalid Dict Type",
                description="Test with invalid dict type",
                structure={"field": dict[Item, str]},  # cls as key
            )

        # Test with Any type (should fail)
        with pytest.raises(ValueError):
            JsonObjectConcept(
                name="Any Concept",
                description="Testing Any type",
                structure={"test": Any},  # unclear type
            )

        # Test with raw list and dicts (should fail)
        with pytest.raises(ValueError):
            JsonObjectConcept(
                name="Raw List and Dicts Concept",
                description="Testing raw list and dicts",
                structure={"test": list},  # unclear type
            )
        with pytest.raises(ValueError):
            JsonObjectConcept(
                name="Raw List and Dicts Concept",
                description="Testing raw list and dicts",
                structure={"test": dict},  # unclear type
            )

        # Test with unclear types in dataclasses (should fail)
        with pytest.raises(ValueError):

            @dataclass
            class StudentWithUnclearAny(JsonObjectClassStruct):
                name: str
                courses: Any  # unclear type - should fail

            JsonObjectConcept(
                name="Unclear Any Class Concept",
                description="Testing unclear any type in dataclass",
                structure=StudentWithUnclearAny,
            )

        with pytest.raises(ValueError):

            @dataclass
            class StudentWithUnclearDict(JsonObjectClassStruct):
                name: str
                grades: dict  # unclear type - should fail

            JsonObjectConcept(
                name="Unclear Dict Class Concept",
                description="Testing unclear dict type in dataclass",
                structure=StudentWithUnclearDict,
            )

        # Test with vision extractor and justifications (should work)
        vision_concept = JsonObjectConcept(
            name="Vision Concept with Justifications",
            description="Testing vision concept with justifications",
            structure={
                "category": str,
                "description": str,
                "score": int | float | None,
            },
            modality="image",
            add_justifications=True,
        )

        # Test instance serialization and cloning
        self.check_instance_serialization_and_cloning(vision_concept)

    def test_json_object_class_structures(self):
        """
        Tests the structures of JSON object concepts given as classes defined inside
        functions, in this module, which has postponed annotations, i.e. the types of
        their fields are strings: the classes that inherit from JsonObjectClassStruct
        are found among the classes of the functions that they are defined in, and
        a class is never taken for another class of the same name, e.g. in another
        function or module. Classes without the base class are rejected with an
        error that names the concept and says what to do.
        """

        def create_invoice() -> type:
            """
            Returns a class of an invoice, with a class `Address` of its own.
            """

            @dataclass
            class Address(JsonObjectClassStruct):
                iban: str

            @dataclass
            class Invoice(JsonObjectClassStruct):
                number: str
                address: Address
                history: list[Address]

            return Invoice

        def create_parcel() -> type:
            """
            Returns a class of a parcel, with another class `Address` of its own,
            and a class of a function that encloses the class that names it.
            """

            @dataclass
            class Address(JsonObjectClassStruct):
                street: str

            def create_class() -> type:
                """
                Returns the class of the parcel, in a function of its own.
                """

                @dataclass
                class Parcel(JsonObjectClassStruct):
                    weight: float
                    address: Address

                return Parcel

            return create_class()

        def structure_of(structure: Any) -> type | dict[str, Any]:
            """
            Returns the structure of a concept created with the structure.
            """
            return JsonObjectConcept(
                name="Thing", description="A thing", structure=structure
            ).structure

        invoice_structure = {
            "number": str,
            "address": {"iban": str},
            "history": [{"iban": str}],
        }
        invoice = create_invoice()
        assert invoice.__annotations__["address"] == "Address"
        parcel = create_parcel()
        assert structure_of(invoice) == invoice_structure
        assert structure_of(parcel) == {"weight": float, "address": {"street": str}}
        # The classes of another call of the function, defined after the others
        assert structure_of(create_invoice()) == invoice_structure
        assert structure_of(invoice) == invoice_structure

        # A class defined in the body of the class that names it, at module level
        # and in a function, and an inherited field that names such a class of its
        # base class, in a subclass defined in a function
        @dataclass
        class Order(JsonObjectClassStruct):
            @dataclass
            class Line(JsonObjectClassStruct):
                sku: str

            lines: list[Line]

        class Customer(_Customer):
            email: str

        assert structure_of(_Customer) == {"name": str, "address": {"city": str}}
        assert structure_of(Order) == {"lines": [{"sku": str}]}
        assert structure_of(Customer) == {
            "name": str,
            "address": {"city": str},
            "email": str,
        }

        # A class of the same name as a subclass, which is not a subclass itself,
        # e.g. an `Address` of another module
        other_address = make_dataclass("Address", [("postcode", str)])
        assert structure_of({"address": other_address}) == {
            "address": {"postcode": str}
        }

        # Classes without the base class
        @dataclass
        class LocalAddress:
            street: str

        @dataclass
        class LocalPerson:
            name: str
            address: LocalAddress

        for structure in [
            LocalPerson,
            {"person": LocalPerson},
            {"people": list[LocalPerson]},
            {"people": [LocalPerson]},
        ]:
            with pytest.raises(ValueError) as exc_info:
                JsonObjectConcept(
                    name="Person", description="A person", structure=structure
                )
            message = str(exc_info.value)
            assert "concept `Person`" in message
            assert "name 'LocalAddress' is not defined" in message
            assert (
                "Let the classes of the structure inherit from JsonObjectClassStruct"
                in message
            )

    def test_json_object_field_names_are_distinct_and_not_empty(self):
        """
        Tests that a structure is rejected when two of its field names differ only
        by the whitespace around them, which is removed from a field name, or when
        a field of a nested object has no name, as one of the structure itself.
        """
        with pytest.raises(ValueError, match=r"field names \['total'\] are given"):
            JsonObjectConcept(
                name="Invoice",
                description="Invoice data",
                structure={"total": float, "total ": str},
            )
        for structure in (
            {"": str},
            {"seller": {"": str}},
            {"seller": {" ": str}},
            {"items": [{"": str}]},
        ):
            with pytest.raises(ValueError):
                JsonObjectConcept(
                    name="Invoice", description="Invoice data", structure=structure
                )
        # The whitespace around a name is removed
        concept = JsonObjectConcept(
            name="Invoice", description="Invoice data", structure={" total ": float}
        )
        assert concept.structure == {"total": float}

    def test_json_object_class_inside_another_type_is_rejected(self):
        """
        Tests that a class of a structure, i.e. a dataclass, a Pydantic model or
        a JsonObjectClassStruct subclass, is accepted only as the type of a field
        and of the items of a list that is the type of a field, whether the structure
        is a dictionary or a class: in a union, in a mapping or in a list in another
        type, where it would not be converted to a nested structure, it is rejected
        with an error that names the field and the supported forms. Each structure
        that is accepted is rendered in the prompt and is the same after serialization.
        """

        @dataclass
        class Person:
            name: str

        @dataclass
        class Company:
            title: str

        class PersonModel(BaseModel):
            name: str

        class CompanyModel(BaseModel):
            title: str

        class PersonStruct(JsonObjectClassStruct):
            name: str

        class CompanyStruct(JsonObjectClassStruct):
            title: str

        def structures_of(field_type: Any) -> list[Any]:
            """
            Returns the structures with a field of the type: a dictionary, nested
            dictionaries and classes.
            """
            fields = [("party", field_type)]
            structures: list[Any] = [
                {"party": field_type},
                {"deal": {"party": field_type}},
                {"deals": [{"party": field_type}]},
            ]
            for bases in ((), (JsonObjectClassStruct,)):
                deal = make_dataclass("Deal", fields, bases=bases)
                structures += [deal, {"deal": deal}, {"deals": list[deal]}]  # ty: ignore[invalid-type-form]
            return structures

        params: dict[str, Any] = {"name": "Parties", "description": "Parties named"}
        for person, company in (
            (Person, Company),
            (PersonModel, CompanyModel),
            (PersonStruct, CompanyStruct),
        ):
            for field_type in (
                person | company,
                person | str,
                list[person] | str,
                list[person | None],
                list[person | company],
                [person | company],
                list[list[person]],
                List[List[person]],  # noqa: UP006
                dict[str, person],
                dict[str, person | None],
                dict[str, list[person]],
                list[dict[str, person]],
            ):
                for structure in structures_of(field_type):
                    with pytest.raises(ValueError) as exc_info:
                        JsonObjectConcept(structure=structure, **params)
                    message = str(exc_info.value)
                    assert "party" in message
                    assert "in concept `Parties`" in message
                    name = person.__name__
                    assert (
                        f"A class can only be the type of a field (`{name}`), or of "
                        f"the items of a list that is the type of a field "
                        f"(`list[{name}]` or `[{name}]`)"
                    ) in message
            # An optional class has an error of its own
            for structure in structures_of(person | None):
                with pytest.raises(ValueError, match="Invalid Optional type at"):
                    JsonObjectConcept(structure=structure, **params)

            for field_type, converted_type, value in (
                (person, {"name": str}, {"name": "Ada"}),
                (list[person], [{"name": str}], [{"name": "Ada"}]),
                ([person], [{"name": str}], [{"name": "Ada"}]),
            ):
                for structure in structures_of(field_type):
                    concept = JsonObjectConcept(structure=structure, **params)
                    content: dict[str, Any] = {"party": value}
                    expected: dict[str, Any] = {"party": converted_type}
                    concept_structure = concept.structure
                    assert isinstance(concept_structure, dict)
                    if "deal" in concept_structure:
                        content, expected = {"deal": content}, {"deal": expected}
                    elif "deals" in concept_structure:
                        content, expected = {"deals": [content]}, {"deals": [expected]}
                    assert concept_structure == expected
                    assert '"name": str' in concept._format_structure_in_prompt()
                    assert concept._process_item_value(content) == content
                    self.check_instance_serialization_and_cloning(concept)

    def test_json_object_literal_of_enum_members_is_rejected(self):
        """
        Tests that a structure with a Literal of the members of an enum, also of one
        whose members are strings or integers, is rejected with an error that says to
        list the values themselves: a value extracted from a document is never
        a member of the enum. The Literal of the values is accepted.
        """

        class Color(Enum):
            RED = "red"

        class StringColor(str, Enum):  # noqa: UP042 - the form that enums have before `StrEnum`
            RED = "red"

        class Level(IntEnum):
            LOW = 1

        params: dict[str, Any] = {"name": "Paint", "description": "Paint named"}
        for member in (StringColor.RED, Level.LOW, Color.RED):
            literal = Literal[member]  # ty: ignore[invalid-type-form]  # a value known only at runtime
            for field_type in (
                literal,
                Literal["other", member],  # ty: ignore[invalid-type-form]
                literal | None,
                literal | float,
                list[literal],
                [literal],
                dict[str, literal],
            ):
                fields = [("color", field_type)]
                for structure in (
                    {"color": field_type},
                    {"items": [{"color": field_type}]},
                    make_dataclass("Item", fields),
                    make_dataclass("Item", fields, bases=(JsonObjectClassStruct,)),
                ):
                    with pytest.raises(ValueError) as exc_info:
                        JsonObjectConcept(structure=structure, **params)
                    message = str(exc_info.value)
                    assert "color" in message
                    assert "the values themselves" in message
                    assert "not the members of an enum" in message
            with pytest.raises(ValueError):
                JsonObjectConcept(structure={"color": dict[literal, str]}, **params)

            if isinstance(member, Color):
                continue
            concept = JsonObjectConcept(
                structure={"color": Literal[member.value]},  # ty: ignore[invalid-type-form]
                **params,
            )
            content = {"color": member.value}
            assert concept._process_item_value(content) == content
            self.check_instance_serialization_and_cloning(concept)

    def test_json_object_literal_values_survive_serialization(self):
        """
        Tests that each value of a Literal of a structure is the same value of the same
        type after serialization, whatever characters a string has, among them the ones
        that the serialized type is made of, and whether a number is written with
        an exponent: the restored concept accepts the values that the concept does.
        The serialized form of the types is checked too, as saved data has it.
        """
        serialized_values: list[tuple[Any, str]] = [
            ("x] | y", '"x] | y"'),
            ("a | b", '"a | b"'),
            ("[a] | [b", '"[a] | [b"'),
            ("a, b]", '"a, b]"'),
            ("] | [", '"] | ["'),
            ('say "x] | y"', '"say \\"x] | y\\""'),
            ("it's] | 'y'", "\"it's] | 'y'\""),
            ("c:\\x] | y\\", '"c:\\\\x] | y\\\\"'),
            ('a\\"] | "b', '"a\\\\\\"] | \\"b"'),
            ("1e-05", '"1e-05"'),
            (1e-05, "1e-05"),
            (1e16, "1e+16"),
            (-1e20, "-1e+20"),
            (2.5, "2.5"),
            (3.0, "3.0"),
            (3, "3"),
            (10**20, "100000000000000000000"),
        ]
        params: dict[str, Any] = {"name": "Code", "description": "Code named"}
        for value, serialized in serialized_values:
            literal = Literal[value]  # ty: ignore[invalid-type-form]  # a value known only at runtime
            field_types = {
                "single": (literal, f"literal[{serialized}]"),
                "several": (
                    Literal["other", value, True],  # ty: ignore[invalid-type-form]
                    f'literal["other", {serialized}, true]',
                ),
                "optional": (literal | None, f"optional[literal[{serialized}]]"),
                "union": (bool | literal, f"union[bool, literal[{serialized}]]"),
                "listed": (list[literal], f"list[literal[{serialized}]]"),
                "instance": ([literal], f"list_instance[literal[{serialized}]]"),
                "mapping": (dict[str, literal], f"dict[str, literal[{serialized}]]"),
            }
            concept = JsonObjectConcept(
                structure={
                    name: field_type for name, (field_type, _) in field_types.items()
                },
                **params,
            )
            assert concept.to_dict()["structure"] == {
                name: serialized_type
                for name, (_, serialized_type) in field_types.items()
            }
            restored = JsonObjectConcept.from_json(concept.to_json())
            # Literals are equal only with values of the same types
            assert restored.structure == concept.structure
            assert (
                restored._format_structure_in_prompt()
                == concept._format_structure_in_prompt()
            )
            content = {
                **dict.fromkeys(("single", "several", "optional", "union"), value),
                "listed": [value],
                "instance": [value],
                "mapping": {"key": value},
            }
            for instance in (concept, restored):
                assert instance._process_item_value(content) == content
            self.check_instance_serialization_and_cloning(concept)

        # The strings of an annotation that is parsed from its text, as its names are
        # not found, e.g. with `Literal` imported for type checking only, are in single
        # quotes
        assert _deserialize_type_hint("Literal['a, b', 'c] | d'] | None") == (
            Literal["a, b", "c] | d"] | None
        )

    def test_json_object_list_type_hint_of_class_with_classes(self):
        """
        Tests that a class structure in a list type hint (``list[Class]``) is
        converted as one in a list instance (``[Class]``) is, with the classes in
        its own fields: its items are validated, and the concept is serialized.
        """

        class Person(JsonObjectClassStruct):
            name: str
            address: _PlainAddress
            previous_addresses: list[_PlainAddress]

        person = {
            "name": "Ada",
            "address": {"city": "Oslo"},
            "previous_addresses": [{"city": "Bergen"}],
        }
        concepts = [
            JsonObjectConcept(
                name="People", description="People named", structure=structure
            )
            for structure in ({"people": list[Person]}, {"people": [Person]})
        ]
        for concept in concepts:
            assert concept.structure == {
                "people": [
                    {
                        "name": str,
                        "address": {"city": str},
                        "previous_addresses": [{"city": str}],
                    }
                ]
            }
            assert concept._process_item_value({"people": [person]})
            # A value that is not of the structure is rejected
            with pytest.raises(ValueError):
                concept._process_item_value(
                    {"people": [{**person, "address": {"city": 1}}]}
                )
            self.check_instance_serialization_and_cloning(concept)
        first, second = concepts
        assert first._format_structure_in_prompt() == (
            second._format_structure_in_prompt()
        )

    @pytest.mark.vcr
    def test_extract_complex_json_object_concept(self):
        """
        Tests the extraction of a complex JsonObjectConcept from a text file, validating
        that the structure representation is properly included in the prompt and that
        the concept is correctly extracted.
        """

        @dataclass
        class Address(JsonObjectClassStruct):
            street: str
            city: str
            country: str

        @dataclass
        class Contact(JsonObjectClassStruct):
            email: str
            phone: str
            address: Address
            contact_type: (
                Literal["primary", "secondary", "emergency"]  # noqa: PYI030 - the form is tested
                | Literal["union", "literal"]
                | None
            )  # intentionally messed up type hint for testing

        @dataclass
        class PersonModel(JsonObjectClassStruct):
            name: str
            age: int
            contact: Contact

        # Define an Item class for use in list[cls]
        @dataclass
        class UserItem(JsonObjectClassStruct):
            id: int
            name: str
            description: str
            is_active: bool

        # Define the complex structure
        super_complex_struct = {
            "user": PersonModel,
            "status": Literal["active", "inactive"],
            "permissions": [
                {"resource": str, "access": Literal["read", "write", "admin"]}
            ],
            "settings": {
                "theme": str,
                "notifications": {
                    "email": bool,
                    "sms": bool,
                    "frequency": Literal["daily", "weekly", "monthly"],
                },
            },
            "related_items": [
                UserItem
            ],  # Add [cls] nested structure (equivalent to list[cls])
            "security_level": Literal["Basic", "Advanced", "Enterprise"] | None,
        }

        # Create a JsonObjectConcept with this structure
        complex_concept = JsonObjectConcept(
            name="User System Profile",
            description="Comprehensive user profile with system access permissions and settings",
            structure=super_complex_struct,
            examples=[
                JsonObjectExample(
                    content={
                        "user": {
                            "name": "Charlie Davis",
                            "age": 42,
                            "contact": {
                                "email": "charlie@example.com",
                                "phone": "111-222-3333",
                                "address": {
                                    "street": "101 Maple Dr",
                                    "city": "Nowhere",
                                    "country": "Australia",
                                },
                                "contact_type": "primary",
                            },
                        },
                        "status": "active",
                        "permissions": [
                            {"resource": "files", "access": "read"},
                            {"resource": "users", "access": "admin"},
                        ],
                        "settings": {
                            "theme": "dark",
                            "notifications": {
                                "email": True,
                                "sms": False,
                                "frequency": "weekly",
                            },
                        },
                        "related_items": [
                            {
                                "id": 1,
                                "name": "Document Review",
                                "description": "Annual document review task",
                                "is_active": True,
                            },
                            {
                                "id": 2,
                                "name": "Access Audit",
                                "description": "System access verification",
                                "is_active": False,
                            },
                        ],
                        "security_level": "Advanced",
                    }
                )
            ],
        )

        # Load the test text file as a Document
        with open(
            os.path.join(
                get_project_root_path(),
                "tests",
                "other_files",
                "complex_user_profile.txt",
            ),
            encoding="utf-8",
        ) as f:
            text_content = f.read()

        # Create a Document from the text content and add the complex concept
        document = Document(raw_text=text_content)
        document.concepts = [complex_concept]

        # Get the structure representation that should be included in the prompt
        structure_str = complex_concept._format_structure_in_prompt()

        # Verify that the structure representation contains key elements
        assert '"user"' in structure_str
        assert '"name": str' in structure_str
        assert '"age": int' in structure_str
        assert '"status": "active" or "inactive"' in structure_str
        assert '"permissions"' in structure_str
        assert '"resource": str' in structure_str
        assert '"access": "read" or "write" or "admin"' in structure_str
        assert '"theme": str' in structure_str
        assert '"email": bool' in structure_str
        assert '"frequency": "daily" or "weekly" or "monthly"' in structure_str
        assert (
            '"security_level": "Basic" or "Advanced" or "Enterprise" or null'
            in structure_str
        )
        assert (
            '"contact_type": "primary" or "secondary" or "emergency" or "union" or "literal" or null'
            in structure_str
        )

        # Verify the list[cls] structure representation
        assert '"related_items"' in structure_str
        assert '"id": int' in structure_str
        assert '"description": str' in structure_str
        assert '"is_active": bool' in structure_str

        # Extract the concept
        extracted_concepts = self.llm_extractor.extract_concepts_from_document(document)

        # Verify prompt content from the LLM call log
        prompt_string = self.llm_extractor.get_usage()[-1].usage.calls[-1].prompt
        assert structure_str in prompt_string

        # Validate extraction results
        assert len(extracted_concepts) == 1
        extracted_concept = extracted_concepts[0]
        assert extracted_concept.extracted_items
        extracted_item = extracted_concept.extracted_items[0]
        extracted_data = extracted_item.value

        # Validate the extracted data structure
        assert "user" in extracted_data
        assert extracted_data["user"]["name"] == "Charlie Davis"
        assert extracted_data["user"]["age"] == 42
        assert extracted_data["user"]["contact"]["email"] == "charlie@example.com"
        assert extracted_data["user"]["contact"]["address"]["city"] == "Nowhere"
        assert extracted_data["user"]["contact"]["contact_type"] == "primary"
        assert extracted_data["status"] == "active"
        assert isinstance(extracted_data["permissions"], list)
        assert len(extracted_data["permissions"]) >= 1
        assert "resource" in extracted_data["permissions"][0]
        assert "access" in extracted_data["permissions"][0]
        assert "settings" in extracted_data
        assert "theme" in extracted_data["settings"]
        assert "notifications" in extracted_data["settings"]
        assert "email" in extracted_data["settings"]["notifications"]
        assert "frequency" in extracted_data["settings"]["notifications"]
        assert "security_level" in extracted_data
        assert extracted_data["security_level"] == "Advanced"

        # Validate the list[cls] structure in the extracted data
        assert "related_items" in extracted_data
        assert isinstance(extracted_data["related_items"], list)
        assert len(extracted_data["related_items"]) >= 1
        assert "id" in extracted_data["related_items"][0]
        assert "name" in extracted_data["related_items"][0]
        assert "description" in extracted_data["related_items"][0]
        assert "is_active" in extracted_data["related_items"][0]

        # Log the extracted item for debugging
        self.log_extracted_items_for_instance(extracted_concept)

        # Test instance serialization and cloning
        self.check_instance_serialization_and_cloning(complex_concept)
        self.check_instance_serialization_and_cloning(document)

    def test_invalid_llm_output_is_logged_without_its_values(self):
        """
        Tests that the errors logged on an LLM output that cannot be used say
        where and how the output is invalid, but give none of its values, which
        can hold text of the document: a key of an item beside its value,
        a field of a JSON object of another type than its structure gives, a date
        that cannot be parsed, and a label that is not a label of the concept.

        LLM API calls are stubbed, i.e. no cassette is required.
        """
        litellm = llms_module.litellm
        sensitive_text = "Patient Jane Roe, born on 4 March 1971, treated in ward 7"
        answers: list[str] = []

        async def acompletion_stub(**kwargs: Any):
            """
            Simulates the LLM API: returns the next answer of the queue.
            """
            return types.SimpleNamespace(
                choices=[
                    types.SimpleNamespace(
                        message=types.SimpleNamespace(content=answers.pop(0))
                    )
                ],
                usage=types.SimpleNamespace(prompt_tokens=1, completion_tokens=1),
            )

        def answer(items: list[Any]) -> str:
            """
            Returns an answer with the given items for the concept of the prompt.
            """
            return json.dumps([{"concept_id": "C0", "extracted_items": items}])

        def json_object_concept() -> JsonObjectConcept:
            """
            Returns a JSON object concept with justifications and references.
            """
            return JsonObjectConcept(
                name="Alert",
                description="The alert in the record",
                structure={"title": str, "severity": str},
                add_justifications=True,
                add_references=True,
            )

        cases = [
            (
                json_object_concept(),
                answer(
                    [
                        {
                            "value": {"severity": "high"},
                            "title": sensitive_text,
                            "justification": "Stated in the record.",
                            "reference_paragraph_ids": ["P0"],
                        }
                    ]
                ),
                "`0.extracted_items.0.*`: Extra inputs are not permitted",
            ),
            (
                json_object_concept(),
                answer(
                    [
                        {
                            "value": {"title": [sensitive_text], "severity": "high"},
                            "justification": "Stated in the record.",
                            "reference_paragraph_ids": ["P0"],
                        }
                    ]
                ),
                "`title`: Input should be a valid string",
            ),
            (
                DateConcept(name="Birth date", description="The birth date"),
                answer([sensitive_text]),
                "Failed to parse a date string of concept `Birth date`",
            ),
            (
                LabelConcept(
                    name="Record type",
                    description="The type of the record",
                    labels=["Admission", "Discharge"],
                ),
                answer([{"labels": [sensitive_text]}]),
                "Invalid labels for concept `Record type`: 1 of 1 labels",
            ),
        ]
        llm = DocumentLLM(
            model="openai/gpt-6-luna",
            api_key="test_api_key",
            max_retries_invalid_data=0,
        )
        for concept, llm_answer, expected_message_part in cases:
            document = Document(raw_text="Admission record of ward 7.")
            document.concepts = [concept]
            answers[:] = [llm_answer]
            with (
                patch.object(litellm, "acompletion", new=acompletion_stub),
                capture_logs() as messages,
            ):
                llm.extract_concepts_from_document(
                    document, raise_exception_on_extraction_error=False
                )
            # The document holds a copy of the concept
            assert not document.concepts[0].extracted_items
            assert any(expected_message_part in message for message in messages), (
                messages
            )
            for message in messages:
                assert "Jane Roe" not in message
                assert "1971" not in message

    def test_init_and_validate_date_concept(self):
        """
        Tests the initialization of the DateConcept class with valid and invalid input parameters.
        """

        # Valid initialization with default date format
        default_date_concept = DateConcept(
            name="Contract Date",
            description="Date when the contract was signed",
        )

        # Test with invalid extra parameters
        with pytest.raises(ValueError):
            DateConcept(
                name="Invalid Params",
                description="Test invalid parameters",
                extra_param=True,  # type: ignore
            )

        # Test attaching extracted items
        # Create a date string that matches the default format
        date_str = "02-03-2025"
        date_obj = default_date_concept._string_to_date(date_str)
        default_date_concept.extracted_items = [_DateItem(value=date_obj)]

        # Test with invalid date string
        with pytest.raises(ValueError):
            date_str = "2025-01-01"
            date_obj = default_date_concept._string_to_date(date_str)

        # Test with invalid items
        with pytest.raises(ValueError):
            default_date_concept.extracted_items = [
                _StringItem(value="15/01/2023")
            ]  # must be _DateItem

        with pytest.raises(ValueError):
            _DateItem(value="01-01-2025")  # must be a date object

        # Test with justifications and references
        date_concept_with_refs = DateConcept(
            name="Date with refs",
            description="Test date concept with references",
            add_justifications=True,
            add_references=True,
            reference_depth="sentences",
        )

        # Test instance serialization and cloning
        self.check_instance_serialization_and_cloning(default_date_concept)
        self.check_instance_serialization_and_cloning(date_concept_with_refs)

    def test_init_and_validate_label_concept(self):
        """
        Tests the initialization of the LabelConcept class with valid and invalid input parameters.
        """
        # Valid initialization with multi-class classification, which logs nothing:
        # the advice on a catch-all label is in the docstring
        with capture_logs() as messages:
            multi_class_concept = LabelConcept(
                name="Document Type",
                description="Classify the type of legal document",
                labels=["NDA", "Consultancy Agreement", "Privacy Policy", "Other"],
                classification_type="multi_class",
                add_justifications=True,
            )
        assert messages == []

        # Valid initialization with multi-label classification
        multi_label_concept = LabelConcept(
            name="Content Topics",
            description="Identify all relevant topics covered in the document",
            labels=["Finance", "Legal", "Technology", "HR", "Operations", "Marketing"],
            classification_type="multi_label",
            model_role="reasoner",
            add_references=True,
            reference_depth="sentences",
        )

        # Test with invalid extra parameters
        with pytest.raises(ValueError):
            LabelConcept(
                name="Invalid Params",
                description="Test invalid parameters",
                labels=["A", "B", "C"],
                extra_param=True,  # type: ignore
            )

        # Test with insufficient labels (less than 2)
        with pytest.raises(ValueError):
            LabelConcept(
                name="Too Few Labels",
                description="Test with only one label",
                labels=["OnlyOne"],
            )

        # Test with duplicate labels
        with pytest.raises(ValueError):
            LabelConcept(
                name="Duplicate Labels",
                description="Test with duplicate labels",
                labels=["A", "B", "a", "C"],  # duplicate labels (case-insensitive)
            )

        # Test with invalid classification type
        with pytest.raises(ValueError):
            LabelConcept(
                name="Invalid Classification",
                description="Test invalid classification type",
                labels=["A", "B", "C"],
                classification_type="invalid_type",  # type: ignore
            )

        # Test with invalid label types (non-string types in labels list)
        with pytest.raises(ValueError):
            LabelConcept(
                name="Invalid Label Types",
                description="Test with non-string label types",
                labels=["A", 123, "C"],  # Integer in labels list  # type: ignore
            )

        # Test attaching extracted items for multi-class
        multi_class_item = _LabelItem(value=["NDA"])
        multi_class_concept.extracted_items = [multi_class_item]

        # Test attaching extracted items for multi-label
        multi_label_item = _LabelItem(value=["Finance", "Legal"])
        multi_label_concept.extracted_items = [multi_label_item]

        # Test with invalid items (wrong type)
        with pytest.raises(ValueError):
            multi_class_concept.extracted_items = [  # ty: ignore[invalid-assignment]
                _StringItem(value="NDA")
            ]  # must be _LabelItem

        # Test with invalid labels in extracted item
        with pytest.raises(ValueError):
            multi_class_concept.extracted_items = [
                _LabelItem(value=["InvalidLabel"])
            ]  # label not in predefined set

        # Test multi-class constraint validation (only one label allowed)
        with pytest.raises(ValueError):
            multi_class_concept._process_item_value({"labels": ["NDA", "Other"]})

        # Test multi-label allows multiple labels
        processed_labels = multi_label_concept._process_item_value(
            {"labels": ["Finance", "Legal", "Technology"]}
        )
        assert processed_labels == ["Finance", "Legal", "Technology"]

        # Test _format_labels_in_prompt property
        assert (
            multi_class_concept._format_labels_in_prompt
            == '["NDA", "Consultancy Agreement", "Privacy Policy", "Other"]'
        )
        assert (
            multi_label_concept._format_labels_in_prompt
            == '["Finance", "Legal", "Technology", "HR", "Operations", "Marketing"]'
        )

        # Test _item_type_in_prompt property
        assert multi_class_concept._item_type_in_prompt == "dict"
        assert multi_label_concept._item_type_in_prompt == "dict"

        # Test with justifications and references
        concept_with_refs = LabelConcept(
            name="Concept with refs",
            description="Test concept with references",
            labels=["Category1", "Category2", "Category3"],
            classification_type="multi_label",
            add_justifications=True,
            add_references=True,
            reference_depth="sentences",
            singular_occurrence=True,
        )

        # Test instance serialization and cloning
        self.check_instance_serialization_and_cloning(multi_class_concept)
        self.check_instance_serialization_and_cloning(multi_label_concept)
        self.check_instance_serialization_and_cloning(concept_with_refs)

    @pytest.mark.vcr
    @pytest.mark.parametrize("llm", [model_group, llm_extractor])
    def test_extract_label_concept(self, llm: DocumentModelGroup | DocumentLLM):
        """
        Tests for label concept extraction from document using LLMs.
        """

        self.config_llm_async_limiter_for_mock_responses(llm)

        # Create a document with content suitable for label classification
        document = Document(raw_text=get_test_document_text())

        # Test multi-class classification
        document_type_concept = LabelConcept(
            name="Document Type",
            description="Classify the type of legal document",
            labels=[
                "NDA",
                "Consultancy Agreement",
                "Privacy Policy",
                "Employment Contract",
                "Other",
            ],
            classification_type="multi_class",
            add_justifications=True,
            add_references=True,
            reference_depth="paragraphs",
            singular_occurrence=True,
        )

        # Test multi-label classification
        content_topics_concept = LabelConcept(
            name="Content Topics",
            description="Identify all relevant topics covered in this legal document",
            labels=[
                "Confidentiality",
                "Technology",
                "Finance",
                "Legal Compliance",
                "Third Party Relations",
                "Contract Terms",
            ],
            classification_type="multi_label",
            add_justifications=True,
            add_references=True,
            reference_depth="sentences",
        )

        # Assign concepts to document
        document_concepts = [document_type_concept, content_topics_concept]
        document.concepts = document_concepts
        assert document.concepts is not document_concepts

        # LLM extraction
        self.compare_with_concurrent_execution(
            llm=llm,
            expected_n_calls_no_concurrency=2,
            expected_n_calls_with_concurrency=2,
            func=llm.extract_concepts_from_document,
            func_kwargs={
                "document": document,
            },
            original_container=list(document_concepts),
            assigned_container=list(document.concepts),
            assigned_instance_class=_Concept,
        )
        self.check_extra_data_in_extracted_items(document)

        # Verify extraction results
        extracted_document_type = document.get_concept_by_name("Document Type")
        extracted_content_topics = document.get_concept_by_name("Content Topics")

        # Check that items were extracted
        assert extracted_document_type.extracted_items
        assert extracted_content_topics.extracted_items

        # Verify multi-class constraint (only one label)
        document_type_item = extracted_document_type.extracted_items[0]
        assert len(document_type_item.value) == 1
        assert document_type_item.value[0] in document_type_concept.labels

        # Verify multi-label allows multiple labels
        content_topics_item = extracted_content_topics.extracted_items[0]
        assert len(content_topics_item.value) >= 1
        for label in content_topics_item.value:
            assert label in content_topics_concept.labels

        # Verify justifications and references are present
        assert document_type_item.justification
        assert document_type_item.reference_paragraphs
        assert content_topics_item.justification
        assert content_topics_item.reference_sentences

        # Verify that extraction references resolve to positions in the document,
        # in document order
        ref_para_indices = [
            document.get_paragraph_index(p)
            for p in document_type_item.reference_paragraphs
        ]
        assert ref_para_indices == sorted(ref_para_indices)
        ref_sent_positions = [
            document.get_sentence_index(s)
            for s in content_topics_item.reference_sentences
        ]
        assert ref_sent_positions == sorted(ref_sent_positions)

        # Log extracted items for verification
        self.log_extracted_items_for_instance(extracted_document_type)
        self.log_extracted_items_for_instance(extracted_content_topics)

        # Test scenario where no labels apply
        # Note: The framework allows empty extracted_items when multi-label classification
        # is used and no predefined labels apply. This is the expected behavior
        # as documented in LabelConcept.
        irrelevant_concept = LabelConcept(
            name="Technical Specifications",
            description="Identify technical specifications mentioned in the document",
            labels=[
                "Cooking Recipes",
                "Nutrition Information",
            ],
            classification_type="multi_label",
        )

        document.add_concepts([irrelevant_concept])
        llm.extract_concepts_from_document(
            document,
            from_concepts=[document.get_concept_by_name("Technical Specifications")],
        )

        # Should have empty extracted_items when no labels apply
        assert not document.get_concept_by_name(
            "Technical Specifications"
        ).extracted_items

        # For multi-class classification, a label is always returned, even if
        # it does not perfectly fit the content. This is the expected behavior
        # as documented in LabelConcept.
        irrelevant_concept = LabelConcept(
            name="Technical Specifications",
            description="Identify technical specifications mentioned in the document",
            labels=[
                "Cooking Recipes",
                "Nutrition Information",
            ],
            classification_type="multi_class",
        )
        document.concepts = [irrelevant_concept]
        llm.extract_concepts_from_document(document)
        technical_specifications_concept = document.get_concept_by_name(
            "Technical Specifications"
        )
        assert technical_specifications_concept.extracted_items
        assert (
            len(technical_specifications_concept.extracted_items[0].value) == 1
        )  # should always return a single label
        assert (
            technical_specifications_concept.extracted_items[0].value[0]
            in irrelevant_concept.labels
        )

        # Overwrite check
        with pytest.raises(ValueError):
            llm.extract_concepts_from_document(document)

        # Test instance serialization and cloning
        self.check_instance_serialization_and_cloning(document)

        # Check usage tokens
        self.check_usage(llm)
        # Check cost
        self.check_cost(llm)

    def test_label_concept_amount_of_items_in_prompt(self):
        """
        Tests that the prompt asks for at least one extracted item of a multi-class
        label concept, whose label must always be selected, and for exactly one
        if the concept has a singular occurrence, while it allows no items for
        a multi-label concept.

        LLM API calls are stubbed, i.e. no cassette is required.
        """
        litellm = llms_module.litellm
        prompts: list[str] = []

        async def acompletion_stub(**kwargs: Any):
            """
            Simulates the LLM API: records the prompt, and returns no items for
            the concept of the prompt.
            """
            prompts.append(kwargs["messages"][-1]["content"])
            return types.SimpleNamespace(
                choices=[
                    types.SimpleNamespace(
                        message=types.SimpleNamespace(
                            content='[{"concept_id": "C0", "extracted_items": []}]'
                        )
                    )
                ],
                usage=types.SimpleNamespace(prompt_tokens=1, completion_tokens=1),
            )

        labels = ["Contract", "Invoice", "Other"]
        # The amount of items that the prompt gives, by the classification type
        # and the singular occurrence of the concept
        expected_amounts: dict[
            tuple[Literal["multi_class", "multi_label"], bool], str
        ] = {
            ("multi_class", False): (
                "This concept must have one or more extracted items, never zero."
            ),
            ("multi_class", True): (
                "This concept must have exactly one extracted item, "
                "never zero or multiple items."
            ),
            ("multi_label", False): (
                "This concept may have zero, one, or multiple extracted items."
            ),
            ("multi_label", True): (
                "This concept may have zero or one extracted item, "
                "never multiple items."
            ),
        }
        llm = DocumentLLM(model="openai/gpt-6-luna", api_key="test_api_key")
        for concept_kind, expected_amount in expected_amounts.items():
            classification_type, singular = concept_kind
            document = Document(raw_text="The parties sign the agreement below.")
            document.concepts = [
                LabelConcept(
                    name="Document type",
                    description="The type of the document",
                    labels=labels,
                    classification_type=classification_type,
                    singular_occurrence=singular,
                )
            ]
            prompts.clear()
            with patch.object(litellm, "acompletion", new=acompletion_stub):
                llm.extract_concepts_from_document(document)
            [prompt] = prompts
            amount_lines = [
                line.strip()
                for line in prompt.splitlines()
                if line.strip().startswith("<amount_of_extracted_items>")
            ]
            expected_line = (
                f"<amount_of_extracted_items>{expected_amount}"
                f"</amount_of_extracted_items>"
            )
            assert amount_lines == [expected_line]
            # The instruction on the labels agrees with the amount of items
            assert (
                'Never leave the "extracted_items" array empty for this concept.'
                in prompt
            ) == (classification_type == "multi_class")

    def test_init_example(self):
        """
        Tests the initialization of the example classes.
        """
        example = StringExample(content="Test")
        StringConcept(
            name="test",
            description="test",
            examples=[example],
        )
        with pytest.raises(ValueError):
            # Examples with same unique ID
            StringConcept(
                name="test",
                description="test",
                examples=[example, example],
            )
        with pytest.raises(ValueError):
            StringExample(content=1)  # type: ignore
        # Test instance serialization and cloning
        self.check_instance_serialization_and_cloning(example)

        example = JsonObjectExample(content={"category": "test", "description": "test"})
        JsonObjectConcept(
            name="test",
            description="test",
            structure={"category": str, "description": str},
            examples=[example],
        )
        with pytest.raises(ValueError):
            # Examples with same unique ID
            JsonObjectConcept(
                name="test",
                structure={"category": str, "description": str},
                description="test",
                examples=[example, example],
            )
        with pytest.raises(ValueError):
            # Example structure does not align with the expected structure of the concept
            JsonObjectConcept(
                name="test",
                structure={"category": int, "value": float},
                description="test",
                examples=[example],
            )
        with pytest.raises(ValueError):
            JsonObjectExample(content={"category": str, "valid": bool})
        # Test instance serialization and cloning
        self.check_instance_serialization_and_cloning(example)

    def test_init_item(self):
        """
        Tests the initialization of the extracted item classes.
        """
        _StringItem(value="Random string")
        _BooleanItem(value=True)
        _IntegerItem(value=1)
        _FloatItem(value=1.0)
        _IntegerOrFloatItem(value=1)
        _IntegerOrFloatItem(value=1.0)
        _JsonObjectItem(value={"hello": "world"})
        _LabelItem(value=["NDA"])
        with pytest.raises(TypeError):
            _ExtractedItem(value=1)
        with pytest.raises(ValueError):
            _StringItem()  # ty: ignore[missing-argument]
        with pytest.raises(ValueError):
            _BooleanItem(value=1)  # type: ignore
        with pytest.raises(ValueError):
            _BooleanItem()  # ty: ignore[missing-argument]
        with pytest.raises(ValueError):
            _BooleanItem(value="True")  # type: ignore
        with pytest.raises(ValueError):
            _IntegerOrFloatItem()  # ty: ignore[missing-argument]
        with pytest.raises(ValueError):
            _IntegerOrFloatItem(value=int)  # type: ignore
        with pytest.raises(ValueError):
            _JsonObjectItem()  # ty: ignore[missing-argument]
        with pytest.raises(ValueError):
            _JsonObjectItem(value={})
        # A nested object may be empty, e.g. a mapping with no entries, which
        # the structure of the concept decides on
        assert _JsonObjectItem(value={"hello": {}}).value == {"hello": {}}
        with pytest.raises(ValueError):
            _StringItem(
                value="Random string",
                extra=True,  # ty: ignore[unknown-argument]  # extra fields not permitted
            )
        with pytest.raises(ValueError):
            _LabelItem(value=[])
        with pytest.raises(ValueError):
            _LabelItem(value="NDA")

        # References: set on the item, not passed to it, with unique IDs
        para = Paragraph(raw_text="Test")
        with pytest.raises(ValueError, match="Extra inputs are not permitted"):
            _IntegerOrFloatItem(value=1.0, reference_paragraphs=[para])  # type: ignore
        item = _IntegerOrFloatItem(value=1.0)
        item.reference_paragraphs = [para]
        with pytest.raises(ValueError, match="Paragraph contain duplicates"):
            item.reference_paragraphs = [para, para]
        with pytest.raises(ValueError, match="must be a list of `_Paragraph` objects"):
            item.reference_paragraphs = [Sentence(raw_text="Test")]  # type: ignore
        assert item.reference_paragraphs == [para]
        sent = Sentence(raw_text="Test")
        item.reference_sentences = [sent]
        with pytest.raises(ValueError, match="Sentence contain duplicates"):
            item.reference_sentences = [sent, sent]
        with pytest.raises(ValueError, match="must be a list of `_Sentence` objects"):
            item.reference_sentences = [para]  # type: ignore
        assert item.reference_sentences == [sent]

        # Frozen state
        item = _IntegerOrFloatItem(value=1)
        with pytest.raises(ValueError):
            item.value = 2.0

        # Test instance serialization and cloning
        self.check_instance_serialization_and_cloning(item)

    def test_init_item_with_probabilities(self):
        """
        Tests the initialization of the extracted item classes with the probabilities
        of the options of the closed question that an item answers.
        """
        # No probabilities by default, which is the case for the items
        # extracted by an LLM
        for item in [
            _StringItem(value="Random string"),
            _BooleanItem(value=True),
            _IntegerItem(value=1),
            _FloatItem(value=1.0),
            _IntegerOrFloatItem(value=1),
            _JsonObjectItem(value={"hello": "world"}),
            _DateItem(value=date(2025, 3, 2)),
            _LabelItem(value=["NDA"]),
            _BooleanItem(value=True, justification="Random justification"),
        ]:
            assert item.probabilities is None
            assert "probabilities" not in item.model_fields_set
        assert _BooleanItem(value=True, probabilities=None).probabilities is None

        # Yes/no question: `True` and `False` are the options
        boolean_probabilities: ItemProbabilities = {True: 0.83, False: 0.17}
        source_probabilities = dict(boolean_probabilities)
        boolean_item = _BooleanItem(value=True, probabilities=source_probabilities)
        self.check_item_probabilities(boolean_item, boolean_probabilities)
        # The item does not share the dict it was created with
        source_probabilities[True] = 0.5
        del source_probabilities[False]
        self.check_item_probabilities(boolean_item, boolean_probabilities)

        # Item of an aspect: whether the paragraph belongs to the aspect
        string_item = _StringItem(
            value="Any notice shall be given in writing.",
            probabilities={True: 0.6, False: 0.4},
        )
        self.check_item_probabilities(string_item, {True: 0.6, False: 0.4})

        # One label out of several: the labels are the options
        multi_class_probabilities: ItemProbabilities = {
            "written": 0.71,
            "email": 0.20,
            "any": 0.06,
            "not specified": 0.03,
        }
        multi_class_item = _LabelItem(
            value=["written"], probabilities=multi_class_probabilities
        )
        self.check_item_probabilities(multi_class_item, multi_class_probabilities)

        # Several labels: each label has its own probability, i.e. the probabilities
        # are not required to sum to 1
        multi_label_probabilities: ItemProbabilities = {
            "NDA": 0.97,
            "Confidential": 0.62,
            "Other": 0.08,
        }
        assert sum(multi_label_probabilities.values()) > 1
        multi_label_item = _LabelItem(
            value=["NDA", "Confidential"], probabilities=multi_label_probabilities
        )
        self.check_item_probabilities(multi_label_item, multi_label_probabilities)
        probabilities_with_other_sums: list[ItemProbabilities] = [
            {"NDA": 0.1, "Confidential": 0.2, "Other": 0.3},
            {"NDA": 0.0, "Confidential": 0.0, "Other": 0.0},
            {"NDA": 1.0, "Confidential": 1.0, "Other": 1.0},
        ]
        for probabilities in probabilities_with_other_sums:
            self.check_item_probabilities(
                _LabelItem(value=["NDA"], probabilities=probabilities), probabilities
            )

        # Rating: the integers of the rating scale are the options
        rating_probabilities: ItemProbabilities = {
            1: 0.0,
            2: 0.0,
            3: 0.15,
            4: 0.55,
            5: 0.30,
        }
        rating_item = _IntegerItem(value=4, probabilities=rating_probabilities)
        self.check_item_probabilities(rating_item, rating_probabilities)

        # The other item classes accept the probabilities in the same way
        other_item_classes_and_values: list[tuple[type[_ExtractedItem], Any]] = [
            (_FloatItem, 1.5),
            (_IntegerOrFloatItem, 1),
            (_IntegerOrFloatItem, 1.5),
            (_JsonObjectItem, {"hello": "world"}),
            (_DateItem, date(2025, 3, 2)),
        ]
        for item_class, value in other_item_classes_and_values:
            for probabilities in (
                boolean_probabilities,
                multi_class_probabilities,
                rating_probabilities,
            ):
                item = item_class(value=value, probabilities=probabilities)
                assert type(item) is item_class
                assert item.value == value
                self.check_item_probabilities(item, probabilities)

        # The limits of the range are valid probabilities, and an integer
        # is converted to a float
        self.check_item_probabilities(
            _BooleanItem(value=True, probabilities={True: 1.0, False: 0.0}),
            {True: 1.0, False: 0.0},
        )
        item = _BooleanItem(value=False, probabilities={True: 0, False: 1})
        assert item.probabilities is not None
        assert [type(probability) for probability in item.probabilities.values()] == [
            float,
            float,
        ]
        self.check_item_probabilities(item, {True: 0.0, False: 1.0})

        # A single option
        self.check_item_probabilities(
            _LabelItem(value=["NDA"], probabilities={"NDA": 0.97}), {"NDA": 0.97}
        )

        # The order of the options is kept as given
        probabilities_in_other_orders: list[ItemProbabilities] = [
            {False: 0.17, True: 0.83},
            {5: 0.30, 1: 0.0, 4: 0.55, 3: 0.15, 2: 0.0},
            {"not specified": 0.03, "written": 0.71, "any": 0.06, "email": 0.20},
        ]
        for probabilities in probabilities_in_other_orders:
            self.check_item_probabilities(
                _StringItem(value="Random string", probabilities=probabilities),
                probabilities,
            )

        # The probabilities are kept with the other data of the item
        item = _BooleanItem(
            value=True,
            justification="Random justification",
            probabilities={True: 0.83, False: 0.17},
            custom_data={"source": "test"},
        )
        assert item.value is True
        assert item.justification == "Random justification"
        assert item.custom_data == {"source": "test"}
        self.check_item_probabilities(item, {True: 0.83, False: 0.17})

        # Frozen state
        with pytest.raises(ValueError):
            boolean_item.probabilities = {True: 0.5, False: 0.5}
        with pytest.raises(ValueError):
            boolean_item.probabilities = None
        self.check_item_probabilities(boolean_item, {True: 0.83, False: 0.17})
        item_without_probabilities = _BooleanItem(value=True)
        with pytest.raises(ValueError):
            item_without_probabilities.probabilities = {True: 0.5, False: 0.5}
        assert item_without_probabilities.probabilities is None

        # The items with probabilities are attached to the concepts and to the aspect
        # as the items without them
        boolean_concept = BooleanConcept(name="NDA check", description="Is an NDA")
        boolean_concept.extracted_items = [boolean_item]
        multi_class_concept = LabelConcept(
            name="Notice form",
            description="Form in which a notice is to be given",
            labels=["written", "email", "any", "not specified"],
            classification_type="multi_class",
        )
        multi_class_concept.extracted_items = [multi_class_item]
        multi_label_concept = LabelConcept(
            name="Document types",
            description="Types of the document",
            labels=["NDA", "Confidential", "Other"],
            classification_type="multi_label",
        )
        multi_label_concept.extracted_items = [multi_label_item]
        rating_concept = RatingConcept(
            name="Clarity", description="Clarity of the text", rating_scale=(1, 5)
        )
        rating_concept.extracted_items = [rating_item]
        aspect = Aspect(name="Notices", description="Clauses on notices")
        aspect.extracted_items = [string_item]
        instances_and_probabilities: list[
            tuple[Aspect | _Concept, ItemProbabilities]
        ] = [
            (boolean_concept, boolean_probabilities),
            (multi_class_concept, multi_class_probabilities),
            (multi_label_concept, multi_label_probabilities),
            (rating_concept, rating_probabilities),
            (aspect, {True: 0.6, False: 0.4}),
        ]
        for instance, expected_probabilities in instances_and_probabilities:
            assert len(instance.extracted_items) == 1
            self.check_item_probabilities(
                instance.extracted_items[0], expected_probabilities
            )

    def test_item_probabilities_option_types(self):
        """
        Tests that the options in the probabilities of an extracted item keep their
        exact types, i.e. that an option is never converted to an option of another
        type that is equal to it as a dict key (``True == 1``). An option of a type
        that is not allowed is rejected (see ``test_validate_item_probabilities``).
        """
        # Booleans are kept as booleans
        boolean_item = _BooleanItem(value=True, probabilities={True: 0.83, False: 0.17})
        assert boolean_item.probabilities is not None
        assert [type(option) for option in boolean_item.probabilities] == [bool, bool]
        assert list(boolean_item.probabilities) == [True, False]
        assert all(
            option is True or option is False for option in boolean_item.probabilities
        )

        # Integers are kept as integers, including the ones that are equal
        # to booleans, e.g. on a rating scale that starts at 0
        integer_item = _IntegerItem(value=1, probabilities={0: 0.25, 1: 0.75})
        assert integer_item.probabilities is not None
        assert [type(option) for option in integer_item.probabilities] == [int, int]
        self.check_item_probabilities(integer_item, {0: 0.25, 1: 0.75})
        # The dicts are equal, which is why the types are checked separately
        assert integer_item.probabilities == {False: 0.25, True: 0.75}
        with pytest.raises(AssertionError):
            self.check_item_probabilities(integer_item, {False: 0.25, True: 0.75})

        # Strings are kept as strings, including the ones that read as other options
        string_options: ItemProbabilities = {
            "1": 0.4,
            "0": 0.3,
            "True": 0.2,
            "false": 0.1,
            " a ": 0.0,
        }
        label_item = _LabelItem(value=["1"], probabilities=string_options)
        assert label_item.probabilities is not None
        assert [type(option) for option in label_item.probabilities] == [str] * 5
        self.check_item_probabilities(label_item, string_options)

        # Options of different types are kept apart in the same dict
        mixed_options: ItemProbabilities = {
            True: 0.5,
            "True": 0.3,
            2: 0.2,
            "2": 0.0,
            0: 0.0,
        }
        mixed_item = _StringItem(value="Random string", probabilities=mixed_options)
        assert mixed_item.probabilities is not None
        assert [type(option) for option in mixed_item.probabilities] == [
            bool,
            str,
            int,
            str,
            int,
        ]
        self.check_item_probabilities(mixed_item, mixed_options)

        # Large and negative integers are valid options
        integer_options: ItemProbabilities = {-1: 0.5, 10**30: 0.5}
        self.check_item_probabilities(
            _IntegerItem(value=1, probabilities=integer_options), integer_options
        )

    @pytest.mark.parametrize(
        "invalid_probabilities",
        [
            # Empty
            {},
            # Not a dict
            [[True, 0.83], [False, 0.17]],  # serialized form
            [(True, 0.83), (False, 0.17)],
            ((True, 0.83), (False, 0.17)),
            [True, False],
            "0.83",
            0.83,
            True,
            # Probability is not a number
            {True: True, False: False},
            {True: "0.83", False: "0.17"},
            {True: None},
            {True: [0.83]},
            {True: {True: 0.83}},
            # Probability is not a finite number
            {True: float("nan")},
            {True: float("inf")},
            {True: float("-inf")},
            # Probability is outside of the range
            {True: -0.01},
            {True: 1.01},
            {True: -1},
            {True: 2},
            {True: 83.0, False: 17.0},  # percentages
            # One invalid probability among the valid ones
            {1: 0.0, 2: 0.0, 3: 0.15, 4: 0.55, 5: 3},
            {"written": 0.71, "email": float("nan"), "any": 0.06},
            # Option of an invalid type, which is not converted to an option:
            # with a non-strict validation, `1.0` would become `True`
            {1.0: 0.5},
            {0.0: 0.5},
            {0.5: 0.5},
            {None: 0.5},
            {b"written": 0.5},
            {("NDA", "Other"): 0.5},
            {True: 0.5, 1.5: 0.5},
        ],
    )
    def test_validate_item_probabilities(self, invalid_probabilities: Any):
        """
        Tests that invalid probabilities of an extracted item are rejected.
        """
        item_classes_and_values: list[tuple[type[_ExtractedItem], Any]] = [
            (_BooleanItem, True),
            (_StringItem, "Random string"),
            (_IntegerItem, 1),
            (_LabelItem, ["NDA"]),
        ]
        for item_class, value in item_classes_and_values:
            with pytest.raises(ValueError, match="probabilities"):
                item_class(value=value, probabilities=invalid_probabilities)

    def test_item_probabilities_equality(self):
        """
        Tests that the probabilities of an extracted item take part in the comparison
        of the items, i.e. that two items that differ only in probabilities
        are not equal.
        """
        item = _BooleanItem(value=True, probabilities={True: 0.83, False: 0.17})

        def item_with_probabilities(
            serialized_probabilities: list[list[Any]] | None,
        ) -> _BooleanItem:
            """
            Returns a copy of the item that differs from it only in probabilities.

            Two items that are created separately are never equal, as they have
            different unique IDs, i.e. such a copy is created from the serialized
            item, which keeps the unique ID.

            :param serialized_probabilities: The probabilities of the copy, as the
                list of [option, probability] pairs that they are serialized to.
            :type serialized_probabilities: list[list[Any]] | None
            :return: The copy of the item with the given probabilities.
            :rtype: _BooleanItem
            """
            item_dict = item.to_dict()
            item_dict["probabilities"] = serialized_probabilities
            return _BooleanItem.from_dict(item_dict)

        # Same probabilities
        assert item.clone() == item
        assert item_with_probabilities([[True, 0.83], [False, 0.17]]) == item
        assert item == item_with_probabilities([[True, 0.83], [False, 0.17]])

        # Another probability of an option
        assert item_with_probabilities([[True, 0.82], [False, 0.17]]) != item
        assert item != item_with_probabilities([[True, 0.82], [False, 0.17]])

        # Other options
        assert item_with_probabilities([[True, 0.83]]) != item
        assert (
            item_with_probabilities([[True, 0.83], [False, 0.17], ["a", 0.0]]) != item
        )
        assert item_with_probabilities([["True", 0.83], ["False", 0.17]]) != item

        # No probabilities
        item_without_probabilities = item_with_probabilities(None)
        assert item_without_probabilities.probabilities is None
        assert item_without_probabilities != item
        assert item != item_without_probabilities
        assert item_without_probabilities == item_with_probabilities(None)
        assert item_without_probabilities.clone() == item_without_probabilities

        # Options of another type that are equal as dict keys (`True == 1`)
        item_with_integer_options = item_with_probabilities([[1, 0.83], [0, 0.17]])
        assert item_with_integer_options.probabilities == item.probabilities
        assert item_with_integer_options != item
        assert item != item_with_integer_options
        assert item_with_integer_options == item_with_probabilities(
            [[1, 0.83], [0, 0.17]]
        )
        assert item_with_probabilities([[True, 0.83], [0, 0.17]]) != item

        # The same options with the same probabilities in another order: the items
        # are equal, as the dicts are
        item_with_other_order = item_with_probabilities([[False, 0.17], [True, 0.83]])
        assert item_with_other_order.probabilities is not None
        assert list(item_with_other_order.probabilities) == [False, True]
        assert item_with_other_order == item

        # Separately created items are not equal with or without probabilities,
        # as they have different unique IDs
        assert _BooleanItem(value=True, probabilities={True: 0.83, False: 0.17}) != item
        assert _BooleanItem(value=True) != _BooleanItem(value=True)

        # Objects of other types
        assert item != {True: 0.83, False: 0.17}
        assert item != [[True, 0.83], [False, 0.17]]
        assert (
            _StringItem(value="True", probabilities={True: 0.83, False: 0.17}) != item
        )

    def test_is_processed_is_read_only(self):
        """
        Tests that an aspect and a concept of each type have the read-only property
        ``is_processed``: it cannot be assigned or passed when the instance is
        created, does not follow from the extracted items, and is kept when
        the instance is cloned or serialized. What the extraction sets it to is
        tested in ``test_is_processed_tells_failed_extraction_from_empty_one`` of
        ``TestDecisionModels``.
        """
        params: dict[str, Any] = {"name": "Name", "description": "Description"}
        instances = [
            Aspect(**params),
            StringConcept(**params),
            BooleanConcept(**params),
            NumericalConcept(**params),
            DateConcept(**params),
            RatingConcept(**params, rating_scale=(1, 5)),
            JsonObjectConcept(**params, structure={"key": str}),
            LabelConcept(**params, labels=["one", "two"]),
        ]
        for instance in instances:
            assert instance.is_processed is False
            with pytest.raises(AttributeError, match="is_processed"):
                instance.is_processed = True  # ty: ignore[invalid-assignment]
            assert instance.is_processed is False

            # An extraction that found nothing, as the extraction methods mark it
            instance._is_processed = True
            assert instance.is_processed is True
            assert not instance.extracted_items
            assert instance.clone().is_processed is True
            restored_instance = type(instance).from_dict(instance.to_dict())
            assert restored_instance.is_processed is True
            assert "is_processed" not in instance.to_dict()

            instance._reset_extraction()
            assert instance.is_processed is False

        with pytest.raises(ValueError, match="is_processed"):
            Aspect(**params, is_processed=True)  # ty: ignore[unknown-argument]
        with pytest.raises(ValueError, match="is_processed"):
            StringConcept(**params, is_processed=True)  # ty: ignore[unknown-argument]

        # Items assigned by the calling code are not those of an extraction
        concept = StringConcept(**params)
        concept.extracted_items = [_StringItem(value="value")]
        assert concept.is_processed is False

    @staticmethod
    @contextmanager
    def _stub_llm_api_by_names() -> Generator[list[list[str]]]:
        """
        Replaces the LLM API with a stand-in that extracts the first paragraph for
        each aspect of a request, and its name for each concept, and gives the names
        that each request was for, in the order of the requests.
        """
        requested_names: list[list[str]] = []

        async def acompletion_stub(**kwargs: Any) -> Any:
            """
            Simulates the LLM API.
            """
            prompt = kwargs["messages"][-1]["content"]
            aspect_names = re.findall(r"<aspect_name>([^<]+)</", prompt)
            concept_names = re.findall(r"<concept_name>([^<]+)</", prompt)
            requested_names.append(aspect_names or concept_names)
            answer: list[dict[str, Any]] = [
                {"aspect_id": f"A{i}", "paragraph_ids": ["P0"]}
                for i in range(len(aspect_names))
            ] or [
                {"concept_id": f"C{i}", "extracted_items": [name]}
                for i, name in enumerate(concept_names)
            ]
            return llms_module.litellm.mock_completion(
                **kwargs, mock_response=json.dumps(answer)
            )

        with patch.object(llms_module.litellm, "acompletion", new=acompletion_stub):
            yield requested_names

    @pytest.mark.parametrize("attr_name", ["aspects", "concepts"])
    @pytest.mark.parametrize("container", ["document", "aspect", "pipeline"])
    def test_adding_instances_keeps_the_existing_ones(
        self, container: str, attr_name: str
    ):
        """
        Tests that ``add_aspects()`` and ``add_concepts()`` leave the aspects and
        concepts that a document, an aspect or a pipeline has as the same objects,
        and add copies of the given ones; that a list with a repeated name is
        rejected and leaves the instance as it was; that the list is a validated one
        afterwards, i.e. only a later change in place is validated where
        the document is used; and that an assigned list is still copied as a whole.
        """

        def create_instance(name: str) -> Any:
            """
            Creates an aspect or a concept of the name.
            """
            instance_class = Aspect if attr_name == "aspects" else StringConcept
            return instance_class(name=name, description=f"Description of {name}")

        owners: dict[str, Any] = {
            "document": Document(raw_text="The fee is 100 euros."),
            "aspect": Aspect(name="Fees", description="What is paid"),
            "pipeline": ExtractionPipeline(),
        }
        owner = owners[container]
        add = getattr(owner, f"add_{attr_name}")
        given = [create_instance(name) for name in ("First", "Second", "Third")]
        assert add(given[:1]) is owner
        (first,) = getattr(owner, attr_name)
        assert first is not given[0]
        assert first.unique_id == given[0].unique_id

        # An instance that is put in the list by the calling code is kept as well
        appended = create_instance("Appended")
        getattr(owner, attr_name).append(appended)
        with patch.object(
            type(owner),
            "_validate_lists_changed_in_place",
            autospec=True,
            side_effect=AssertionError("A valid list is validated again."),
        ):
            add(given[1:])
            instances = list(getattr(owner, attr_name))
            assert instances[0] is first
            assert instances[1] is appended
            for instance, given_instance in zip(instances[2:], given[1:], strict=True):
                assert instance is not given_instance
                assert instance.unique_id == given_instance.unique_id
            # The list is validated by then
            owner.to_dict()

        # === Rejected instances ===
        for rejected, error in (
            ([create_instance("Fourth"), create_instance("FIRST")], "unique names"),
            ([given[0]], "contain duplicates"),
        ):
            with pytest.raises(ValueError, match=error):
                add(rejected)
            assert all(map(is_, getattr(owner, attr_name), instances))
            assert len(getattr(owner, attr_name)) == len(instances)

        # === Lists changed in place afterwards ===
        getattr(owner, attr_name).append(create_instance("first"))
        with pytest.raises(ValueError, match="was changed in place, and is no longer"):
            owner.to_dict()
        with pytest.raises(ValueError, match="unique names"):
            add([create_instance("Fourth")])
        getattr(owner, attr_name).pop()
        owner.to_dict()

        # === Assigned lists ===
        setattr(owner, attr_name, getattr(owner, attr_name))
        assert [i.name for i in getattr(owner, attr_name)] == [
            i.name for i in instances
        ]
        assert not any(map(is_, getattr(owner, attr_name), instances))

    def test_held_instances_have_what_is_extracted(self):
        """
        Tests that the aspects and concepts that the calling code got from a document,
        or from an aspect of it, before others were added have what is extracted
        afterwards, and keep what was extracted before.

        The LLM API is stubbed, i.e. no cassette is required.
        """
        llm = DocumentLLM(model="openai/gpt-6-luna", api_key="test_api_key")
        document = Document(raw_text="The fee is 100 euros.\n\nIt is due monthly.")
        document.add_concepts([StringConcept(name="Seller", description="Who sells")])
        document.add_aspects([Aspect(name="Fees", description="What is paid")])
        (seller,), (fees,) = document.concepts, document.aspects
        fees.add_concepts([StringConcept(name="Amount", description="How much")])
        (amount,) = fees.concepts

        document.add_concepts([StringConcept(name="Buyer", description="Who buys")])
        document.add_aspects([Aspect(name="Term", description="How long")])
        fees.add_concepts([StringConcept(name="Currency", description="Which money")])
        with self._stub_llm_api_by_names():
            llm.extract_all(document)
            assert [item.value for item in seller.extracted_items] == ["Seller"]
            assert [item.value for item in amount.extracted_items] == ["Amount"]
            assert [item.value for item in fees.extracted_items] == [
                "The fee is 100 euros."
            ]
            assert fees.reference_paragraphs[0] is document.paragraphs[0]

            # What is added to an extracted document leaves its results alone
            items = [i.extracted_items[0] for i in (seller, fees, amount)]
            document.add_concepts([StringConcept(name="Date", description="When")])
            fees.add_concepts([StringConcept(name="Payer", description="Who pays")])
            fees.add_aspects([Aspect(name="Late fees", description="For a delay")])
            assert document.get_concept_by_name("Seller") is seller
            assert document.get_aspect_by_name("Fees") is fees
            assert fees.get_concept_by_name("Amount") is amount
            for instance, item in zip((seller, fees, amount), items, strict=True):
                assert instance.extracted_items[0] is item
            assert fees.reference_paragraphs[0] is document.paragraphs[0]

            # The ones that were extracted already are not extracted again
            date = document.get_concept_by_name("Date")
            (extracted,) = llm.extract_concepts_from_document(
                document, from_concepts=[date]
            )
            assert extracted is date
            assert [item.value for item in date.extracted_items] == ["Date"]

    def test_held_instances_stay_on_removal_and_for_sub_aspects(self):
        """
        Tests that the aspects and concepts that stay when others are removed are
        the same objects, also when a name is not found and nothing is removed, and
        that the sub-aspects of an aspect are extracted in place: a sub-aspect that
        the calling code got before the extraction has what is extracted for it,
        and so has a concept of it.

        The LLM API is stubbed, i.e. no cassette is required.
        """

        def create(instance_class: type, *names: str) -> list[Any]:
            """
            Creates an aspect or a concept of each name.
            """
            return [
                instance_class(name=name, description=f"Description of {name}")
                for name in names
            ]

        llm = DocumentLLM(model="openai/gpt-6-luna", api_key="test_api_key")
        document = Document(raw_text="The fee is 100 euros.\n\nIt is due monthly.")
        document.add_concepts(create(StringConcept, "Seller", "Buyer", "Agent"))
        document.add_aspects(create(Aspect, "Fees", "Term", "Law"))
        seller, fees = document.concepts[0], document.aspects[0]
        fees.add_concepts(create(StringConcept, "Amount", "Currency", "Payer"))
        fees.add_aspects(create(Aspect, "Late fees", "Discounts", "Taxes"))
        amount, late_fees = fees.concepts[0], fees.aspects[0]
        late_fees.add_concepts(create(StringConcept, "Rate"))
        (rate,) = late_fees.concepts

        document.remove_concept_by_name("Buyer")
        document.remove_aspects_by_names(["Term"])
        fees.remove_concepts_by_names(["Currency"])
        fees.remove_aspect_by_name("Discounts")
        for container, concept, aspect in (
            (document, seller, fees),
            (fees, amount, late_fees),
        ):
            assert len(container.concepts) == len(container.aspects) == 2
            assert container.concepts[0] is concept
            assert container.aspects[0] is aspect
            # A name that is not found: nothing is removed, and nothing is copied
            with pytest.raises(ValueError, match="not found"):
                container.remove_concepts_by_names([concept.name, "Missing"])
            with pytest.raises(ValueError, match="not found"):
                container.remove_aspects_by_names([aspect.name, "Missing"])
            assert len(container.concepts) == len(container.aspects) == 2
            assert container.concepts[0] is concept
            assert container.aspects[0] is aspect
        # An assigned list is still copied as a whole
        fees.concepts = fees.concepts
        assert fees.concepts[0] is not amount and fees.concepts[0] == amount
        amount = fees.concepts[0]

        with self._stub_llm_api_by_names():
            llm.extract_all(document)
        assert document.aspects[0] is fees
        assert fees.aspects[0] is late_fees
        assert late_fees.concepts[0] is rate
        first_paragraph = document.paragraphs[0]
        for aspect in (fees, late_fees):
            assert aspect.is_processed
            assert [item.value for item in aspect.extracted_items] == [
                first_paragraph.raw_text
            ]
            assert aspect.reference_paragraphs[0] is first_paragraph
        for concept in (seller, amount, rate):
            assert concept.values == [concept.name]

        # A sub-aspect that is removed afterwards leaves the others with their items
        fees.remove_aspect_by_name("Taxes")
        assert fees.aspects == [late_fees] and fees.aspects[0] is late_fees
        assert late_fees.reference_paragraphs[0] is first_paragraph
        assert rate.values == ["Rate"]

    def test_definitions_differ_by_the_types_of_their_values(self):
        """
        Tests that two concepts whose params differ only by the type of a value
        that Python has equal, e.g. ``True`` and ``1`` in the content of an example,
        are not defined in the same way: one does not select the other.
        """
        llm = DocumentLLM(model="openai/gpt-6-luna", api_key="test_api_key")

        def create_concept(value: Any) -> JsonObjectConcept:
            """
            Creates a concept with an example of the value.
            """
            return JsonObjectConcept(
                name="Flags",
                description="The flags of the contract",
                structure={"flag": bool | int | float, "names": list[str]},
                examples=[
                    JsonObjectExample(content={"flag": value, "names": ["a", "b"]})
                ],
            )

        document = Document(raw_text="The fee is 100 euros.")
        document.add_concepts([create_concept(True)])
        (concept,) = document.concepts
        with self._stub_llm_api_by_names() as requested_names:
            for value in (1, 1.0):
                with pytest.raises(ValueError, match="Flags"):
                    llm.extract_concepts_from_document(
                        document, from_concepts=[create_concept(value)]
                    )
                assert not _have_same_definition(concept, create_concept(value))
            assert not requested_names
        # The same value, and the same types in the other values
        assert _have_same_definition(concept, create_concept(True))
        assert not _have_same_definition((1, 2), [1, 2])
        assert not _have_same_definition({"a": 1}, {"a": 1, "b": 2})
        assert _have_same_definition({"a": [1, "b"]}, {"a": [1, "b"]})

    def test_repeated_name_or_description_is_named(self):
        """
        Tests that the error for aspects or concepts with the same name, or with
        the same description, says which they are, also when they differ by case.
        """
        document = Document(raw_text="The fee is 100 euros.")
        document.add_concepts([StringConcept(name="Fee", description="The amount")])
        with pytest.raises(
            ValueError,
            match=re.escape(
                "StringConcepts of the document must have unique names and unique "
                "descriptions (case-insensitive): more than one has the name `FEE`."
            ),
        ):
            document.add_concepts([StringConcept(name="FEE", description="Other")])
        with pytest.raises(
            ValueError,
            match=re.escape(
                "(case-insensitive): `Fee` and `Charge` have the same description."
            ),
        ):
            document.add_concepts(
                [StringConcept(name="Charge", description="the amount")]
            )
        with pytest.raises(
            ValueError,
            match=re.escape("`Fees` and `Charges` have the same description."),
        ):
            Document(
                raw_text="The fee is 100 euros.",
                aspects=[
                    Aspect(name="Fees", description="What is paid"),
                    Aspect(name="Charges", description="What is paid"),
                ],
            )
        assert [concept.name for concept in document.concepts] == ["Fee"]

    def test_instances_are_selected_by_identity_or_definition(self):
        """
        Tests that the aspects and concepts given to the extraction methods stand for
        those of the document that they are, or that are defined in the same way:
        a copy made before the document's own was extracted, the object that was
        added, and one created separately. What is extracted is the document's own.
        One with another definition is rejected, and so is one that several of
        the document are defined as.

        The LLM API is stubbed, i.e. no cassette is required.
        """

        def create_concept(name: str, **kwargs: Any) -> StringConcept:
            """
            Creates a concept of the name, with an example of its own.
            """
            examples = [StringExample(content=f"Example of {name}")]
            return StringConcept(
                name=name, description=f"The {name}", examples=examples, **kwargs
            )

        def create_aspect(**kwargs: Any) -> Aspect:
            """
            Creates an aspect with a concept and a sub-aspect.
            """
            return Aspect(
                name="Fees",
                description="What is paid",
                concepts=[create_concept("Amount")],
                aspects=[
                    Aspect(
                        name="Late fees",
                        description="For a delay",
                        concepts=[create_concept("Interest")],
                    )
                ],
                **kwargs,
            )

        llm = DocumentLLM(model="openai/gpt-6-luna", api_key="test_api_key")
        document = Document(raw_text="The fee is 100 euros.\n\nIt is due monthly.")
        added_concept, added_aspect = create_concept("Seller"), create_aspect()
        document.add_concepts([added_concept, create_concept("Buyer")])
        document.add_aspects([added_aspect])
        (seller, buyer), (fees,) = document.concepts, document.aspects
        seller_copy, fees_copy = seller.clone(), fees.clone()

        with self._stub_llm_api_by_names() as requested_names:
            llm.extract_all(document)
            seller.custom_data = {"record": 1}
            serialized = document.to_dict()
            (amount,), (late_fees,) = fees.concepts, fees.aspects
            requested_names.clear()

            # === Concepts of the document ===
            for given in (seller, seller_copy, added_concept, create_concept("Seller")):
                given_items = list(given.extracted_items)
                (extracted,) = llm.extract_concepts_from_document(
                    document, from_concepts=[given, seller], overwrite_existing=True
                )
                assert extracted is seller
                assert document.concepts[0] is seller
                assert [item.value for item in seller.extracted_items] == ["Seller"]
                if given is not seller:
                    assert given.extracted_items == given_items == []
                # The document's own is extracted already
                with pytest.raises(ValueError, match="have already been processed"):
                    llm.extract_concepts_from_document(document, from_concepts=[given])
            assert requested_names == [["Seller"]] * 4

            # === The aspect and its concepts, and the sub-aspect ===
            for given in (fees, fees_copy, added_aspect, create_aspect()):
                requested_names.clear()
                (extracted,) = llm.extract_concepts_from_aspect(
                    given,
                    document,
                    from_concepts=given.concepts,
                    overwrite_existing=True,
                )
                assert extracted is amount
                (extracted,) = llm.extract_concepts_from_aspect(
                    given.aspects[0], document, overwrite_existing=True
                )
                assert extracted is late_fees.concepts[0]
                assert requested_names == [["Amount"], ["Interest"]]
                assert fees_copy.concepts[0].extracted_items == []
            (extracted,) = llm.extract_aspects_from_document(
                document, from_aspects=[create_aspect()], overwrite_existing=True
            )
            assert extracted is fees
            assert fees.is_processed

            # === Other definitions ===
            requested_names.clear()
            document = Document.from_dict(serialized)
            for concept in (
                create_concept("Seller", add_references=True),
                create_concept("Price"),
                BooleanConcept(name="Seller", description="The Seller"),
                StringConcept(name="Seller", description="The Seller"),
            ):
                with pytest.raises(ValueError, match="must be assigned to the docume"):
                    llm.extract_concepts_from_document(
                        document, from_concepts=[concept], overwrite_existing=True
                    )
            other_aspect = create_aspect()
            other_aspect.aspects[0].concepts[0].description = "Another description"
            for aspect in (create_aspect(reference_depth="sentences"), other_aspect):
                with pytest.raises(ValueError, match="must be assigned to the docume"):
                    llm.extract_aspects_from_document(
                        document, from_aspects=[aspect], overwrite_existing=True
                    )
                with pytest.raises(ValueError, match="must be assigned to the docume"):
                    llm.extract_concepts_from_aspect(
                        aspect, document, overwrite_existing=True
                    )

            # === Several of the document with the same definition ===
            # The names are checked when the list is assigned or changed, and not
            # when a concept is renamed
            seller, buyer = cast("list[StringConcept]", document.concepts)
            buyer.name, buyer.description = seller.name, seller.description
            buyer.examples = seller.examples
            with pytest.raises(
                ValueError, match="Concept `Seller` is ambiguous: 2 concepts are defin"
            ):
                llm.extract_concepts_from_document(
                    document, from_concepts=[added_concept], overwrite_existing=True
                )
            assert not requested_names
            (extracted,) = llm.extract_concepts_from_document(
                document, from_concepts=[buyer], overwrite_existing=True
            )
            assert extracted is buyer

    def test_definitions_of_concepts_of_each_type(self):
        """
        Tests that a concept of each type has the same definition as one created
        separately with the same params, as its copy with other data and with
        extracted items, and as the one restored from its serialized form, and not
        the same as one with another value of any param.
        """
        params: dict[str, Any] = {"name": "Name", "description": "Description"}
        concepts: list[tuple[type[_Concept], dict[str, Any], dict[str, Any]]] = [
            (
                StringConcept,
                {"examples": [StringExample(content="One")]},
                {"examples": [StringExample(content="Two")]},
            ),
            (BooleanConcept, {"decision_threshold": 0.7}, {"decision_threshold": 0.8}),
            (NumericalConcept, {"numeric_type": "int"}, {"numeric_type": "float"}),
            (DateConcept, {}, {"singular_occurrence": True}),
            (RatingConcept, {"rating_scale": (1, 5)}, {"rating_scale": (1, 6)}),
            (
                JsonObjectConcept,
                {
                    "structure": {"address": _PlainAddress, "names": list[str]},
                    "examples": [
                        JsonObjectExample(
                            content={"address": {"city": "Oslo"}, "names": []}
                        )
                    ],
                },
                {"structure": {"address": _PlainAddress, "names": list[int]}},
            ),
            (
                LabelConcept,
                {"labels": ["one", "two"]},
                {"labels": ["two", "one"]},
            ),
        ]
        for concept_class, type_params, other_params in concepts:
            concept = concept_class(**params, **type_params)
            again = concept_class(**params, **type_params)
            assert again != concept
            assert _have_same_definition(again, concept)
            assert _have_same_definition(
                concept_class.from_dict(concept.to_dict()), concept
            )
            extracted = concept.clone()
            extracted.custom_data = {"record": 1}
            extracted._is_processed = True
            assert extracted != concept
            assert _have_same_definition(extracted, concept)
            changes: list[dict[str, Any]] = [
                other_params,
                {"name": "Another name"},
                {"description": "Another description"},
                {"model_role": "other"},
                {"add_justifications": True},
            ]
            for changed_params in changes:
                other = concept_class(**{**params, **type_params, **changed_params})
                assert not _have_same_definition(other, concept)
        # Of the same params and of different types
        assert not _have_same_definition(StringConcept(**params), DateConcept(**params))

    @pytest.mark.parametrize(
        ("concept_class", "type_params", "items"),
        [
            pytest.param(
                StringConcept,
                {},
                [_StringItem(value="One"), _StringItem(value="Two")],
                id="string",
            ),
            pytest.param(
                BooleanConcept,
                {},
                [_BooleanItem(value=False), _BooleanItem(value=True)],
                id="boolean",
            ),
            pytest.param(
                NumericalConcept,
                {},
                [_IntegerOrFloatItem(value=0), _IntegerOrFloatItem(value=1.5)],
                id="numerical",
            ),
            pytest.param(
                RatingConcept,
                {"rating_scale": (0, 5)},
                [_IntegerItem(value=0), _IntegerItem(value=5)],
                id="rating",
            ),
            pytest.param(
                JsonObjectConcept,
                {"structure": {"city": str}},
                [
                    _JsonObjectItem(value={"city": "Oslo"}),
                    _JsonObjectItem(value={"city": "Bergen"}),
                ],
                id="json_object",
            ),
            pytest.param(
                DateConcept,
                {},
                [
                    _DateItem(value=date(2026, 1, 31)),
                    _DateItem(value=date(2025, 1, 31)),
                ],
                id="date",
            ),
            pytest.param(
                LabelConcept,
                {"labels": ["NDA", "Other"], "classification_type": "multi_label"},
                [_LabelItem(value=["NDA"]), _LabelItem(value=["NDA", "Other"])],
                id="label",
            ),
        ],
    )
    def test_values_of_concepts(
        self,
        concept_class: type[_Concept],
        type_params: dict[str, Any],
        items: list[Any],
    ):
        """
        Tests that a concept of each type gives the value of its first extracted item
        in ``value`` and the values of all of them in ``values``, as they are in
        the items, e.g. the list of labels of an item of a label concept; that they
        are None and an empty list without extracted items; and that both are plain
        read-only properties: no fields, not serialized and not compared.
        """
        concept = concept_class(name="Name", description="Description", **type_params)
        fields = set(concept_class.model_fields)
        assert not {"value", "values"} & (
            fields | set(concept_class.model_computed_fields)
        )
        assert concept.value is None
        assert concept.values == []
        serialized = concept.to_dict()

        concept.extracted_items = items
        values = [item.value for item in items]
        assert concept.value is items[0].value
        assert concept.values == values
        assert [type(value) for value in concept.values] == [
            type(value) for value in values
        ]
        concept.extracted_items = items[1:]
        assert concept.value is items[1].value
        assert concept.values == values[1:]
        # The list is not the state of the concept
        concept.values.clear()
        assert concept.values == values[1:]

        assert set(concept.to_dict()) == set(serialized)
        assert not {"value", "values"} & set(serialized)
        assert not {"value", "values"} & set(json.loads(concept.to_json()))
        restored = concept_class.from_dict(concept.to_dict())
        assert restored == concept
        assert restored.values == concept.values

        for name in ("value", "values"):
            with pytest.raises(AttributeError, match=name):
                setattr(concept, name, getattr(concept, name))
            with pytest.raises(ValidationError, match=name):
                concept_class(
                    name="Name",
                    description="Description",
                    **type_params,
                    **{name: None},
                )
        assert concept.values == values[1:]
        concept._reset_extraction()
        assert concept.value is None
        assert concept.values == []
