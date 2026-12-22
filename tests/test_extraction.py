# SPDX-FileCopyrightText: Shcherbak AI AS
# SPDX-License-Identifier: Apache-2.0

"""
Module defining tests for the extraction of aspects and concepts.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import threading
import traceback
import types
import warnings
from contextlib import contextmanager
from typing import Any, Literal
from unittest.mock import patch

import pytest
from aiolimiter import AsyncLimiter

from contextgem.internal.base import aspects as aspects_module
from contextgem.internal.base import documents as documents_module
from contextgem.internal.base import llms as llms_module
from contextgem.internal.base import models as models_module
from contextgem.internal.base.concepts import _Concept
from contextgem.internal.data_models import _Message, _ModelCall, _ModelUsage
from contextgem.internal.exceptions import (
    ContextGemWarning,
    ModelAPIError,
    ModelExtractionError,
    ModelRefusalError,
    UnknownPricesWarning,
)
from contextgem.internal.loggers import logger
from contextgem.internal.utils import _split_text_into_paragraphs
from contextgem.public import (
    Aspect,
    BooleanConcept,
    DateConcept,
    Document,
    DocumentDecisionModel,
    DocumentLLM,
    DocumentModelGroup,
    JsonObjectConcept,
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


class TestExtraction(BaseTest):
    """
    Tests for the extraction of aspects and concepts from documents with LLMs,
    and for the handling of extraction errors.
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
    def test_model_extraction_error_exception(self):
        """
        Tests for raising an exception when a model extraction error occurs.
        """

        @contextmanager
        def capture_logger_warnings():
            """
            Context manager to capture logger WARNING messages
            """
            import logging as stdlib_logging

            captured_logs = []

            class CaptureHandler(stdlib_logging.Handler):
                """
                Handler to capture log messages for testing.
                """

                def emit(self, record):
                    """
                    Emits a log message.
                    """
                    captured_logs.append(record.getMessage())

            # Create and add the capture handler
            capture_handler = CaptureHandler()
            capture_handler.setLevel(stdlib_logging.WARNING)
            logger.addHandler(capture_handler)

            try:
                yield captured_logs
            finally:
                logger.removeHandler(capture_handler)

        document = Document(raw_text=get_test_document_text())
        aspect = Aspect(name="Liability", description="Liability clauses")
        aspect_concept = StringConcept(
            name="Liability cap",
            description="Liability cap",
        )
        aspect.add_concepts([aspect_concept])
        document_concept = NumericalConcept(
            name="Contract term", description="Contract term"
        )
        document.add_aspects([aspect])
        document.add_concepts([document_concept])

        # === With retries ===
        # raise_exception_on_extraction_error is True by default
        llm = DocumentLLM(
            model="ollama/llama3.1:8b",
            api_base="http://localhost:11434",
            max_retries_invalid_data=1,  # default is 3
        )

        async def _invalid_json_query_stub(
            self,
            messages: list[_Message],
            model_call_obj: _ModelCall,
            num_retries_failed_request: int = 3,
            max_retries_failed_request: int = 0,
            async_limiter: AsyncLimiter | None = None,
            drop_params: bool = False,
            raise_exception_on_model_api_error: bool = True,
            has_fallback_pending: bool = False,
            failed_instances_msg: str = "",
        ):
            """
            Simulates a successful call that returns invalid JSON.

            Same params as `llm._query_llm`.
            """
            return "<<<not-json>>>", _ModelUsage()

        _orig_query_llm = llm._query_llm
        llm._query_llm = types.MethodType(_invalid_json_query_stub, llm)
        try:
            with pytest.raises(ModelExtractionError, match=r"invalid data.*1 retries"):
                llm.extract_aspects_from_document(
                    document,
                    overwrite_existing=True,
                )
            with pytest.raises(ValueError, match=r"Aspect.*not yet processed"):
                # Aspect has a concept, and since the aspect was not extracted,
                # there's no aspect context to extract the concept from
                llm.extract_concepts_from_aspect(
                    document.aspects[0],
                    document,
                    overwrite_existing=True,
                )
            with pytest.raises(ModelExtractionError, match=r"invalid data.*1 retries"):
                llm.extract_concepts_from_document(
                    document,
                    overwrite_existing=True,
                )
            with pytest.raises(ModelExtractionError, match=r"invalid data.*1 retries"):
                llm.extract_all(
                    document,
                    overwrite_existing=True,
                )

            # But should issue a warning if `raise_exception_on_extraction_error` is False
            with capture_logger_warnings() as captured_logs:
                llm.extract_aspects_from_document(
                    document,
                    overwrite_existing=True,
                    raise_exception_on_extraction_error=False,
                )
                assert any(
                    re.search(r"invalid data.*1 retries", log) for log in captured_logs
                ), (
                    f"Expected warning pattern 'invalid data.*1 retries' not found in logs: {captured_logs}"
                )

            with pytest.raises(ValueError, match=r"Aspect.*not yet processed"):
                # Aspect has a concept, and since the aspect was not extracted,
                # there's no aspect context to extract the concept from
                llm.extract_concepts_from_aspect(
                    document.aspects[0],
                    document,
                    overwrite_existing=True,
                    raise_exception_on_extraction_error=False,
                )

            with capture_logger_warnings() as captured_logs:
                llm.extract_concepts_from_document(
                    document,
                    overwrite_existing=True,
                    raise_exception_on_extraction_error=False,
                )
                assert any(
                    re.search(r"invalid data.*1 retries", log) for log in captured_logs
                ), (
                    f"Expected warning pattern 'invalid data.*1 retries' not found in logs: {captured_logs}"
                )

            # The concept of the aspect is not extracted, with a warning, as the
            # aspect was not extracted: there's no aspect context to extract it
            # from. The concept of the document is still extracted.
            with capture_logger_warnings() as captured_logs:
                llm.extract_all(
                    document,
                    overwrite_existing=True,
                    raise_exception_on_extraction_error=False,
                )
                assert any(
                    "Concepts of aspect `Liability`" in log for log in captured_logs
                ), captured_logs
                assert any(
                    re.search(
                        r"Failed concepts: \['Contract term'\]\. LLM `[^`]+` "
                        r"returned invalid data: LLM output is not JSON: .* "
                        r"\(1 retries\)",
                        log,
                    )
                    for log in captured_logs
                ), captured_logs
        finally:
            llm._query_llm = _orig_query_llm

        # === Without retries ===
        # raise_exception_on_extraction_error is True by default
        llm = DocumentLLM(
            model="ollama/llama3.1:8b",
            api_base="http://localhost:11434",
            max_retries_invalid_data=0,
        )

        _orig_query_llm_no_retry = llm._query_llm
        llm._query_llm = types.MethodType(_invalid_json_query_stub, llm)
        try:
            with pytest.raises(ModelExtractionError, match=r"invalid data.*0 retries"):
                llm.extract_aspects_from_document(
                    document,
                    overwrite_existing=True,
                )
            with pytest.raises(ValueError, match=r"Aspect.*not yet processed"):
                # Aspect has a concept, and since the aspect was not extracted,
                # there's no aspect context to extract the concept from
                llm.extract_concepts_from_aspect(
                    document.aspects[0],
                    document,
                    overwrite_existing=True,
                )
            with pytest.raises(ModelExtractionError, match=r"invalid data.*0 retries"):
                llm.extract_concepts_from_document(
                    document,
                    overwrite_existing=True,
                )
            with pytest.raises(ModelExtractionError, match=r"invalid data.*0 retries"):
                llm.extract_all(
                    document,
                    overwrite_existing=True,
                )

            # But should issue a warning if `raise_exception_on_extraction_error` is False
            with capture_logger_warnings() as captured_logs:
                llm.extract_aspects_from_document(
                    document,
                    overwrite_existing=True,
                    raise_exception_on_extraction_error=False,
                )
                assert any(
                    re.search(r"invalid data.*0 retries", log) for log in captured_logs
                ), (
                    f"Expected warning pattern 'invalid data.*0 retries' not found in logs: {captured_logs}"
                )

            with pytest.raises(ValueError, match=r"Aspect.*not yet processed"):
                # Aspect has a concept, and since the aspect was not extracted,
                # there's no aspect context to extract the concept from
                llm.extract_concepts_from_aspect(
                    document.aspects[0],
                    document,
                    overwrite_existing=True,
                    raise_exception_on_extraction_error=False,
                )

            with capture_logger_warnings() as captured_logs:
                llm.extract_concepts_from_document(
                    document,
                    overwrite_existing=True,
                    raise_exception_on_extraction_error=False,
                )
                assert any(
                    re.search(r"invalid data.*0 retries", log) for log in captured_logs
                ), (
                    f"Expected warning pattern 'invalid data.*0 retries' not found in logs: {captured_logs}"
                )

            # The concept of the aspect is not extracted, with a warning, as the
            # aspect was not extracted: there's no aspect context to extract it
            # from. The concept of the document is still extracted.
            with capture_logger_warnings() as captured_logs:
                llm.extract_all(
                    document,
                    overwrite_existing=True,
                    raise_exception_on_extraction_error=False,
                )
                assert any(
                    "Concepts of aspect `Liability`" in log for log in captured_logs
                ), captured_logs
                assert any(
                    re.search(
                        r"Failed concepts: \['Contract term'\]\. LLM `[^`]+` "
                        r"returned invalid data: LLM output is not JSON: .* "
                        r"\(0 retries\)",
                        log,
                    )
                    for log in captured_logs
                ), captured_logs
        finally:
            llm._query_llm = _orig_query_llm_no_retry

        # === Test invalid LLM without fallback LLM ===
        # raise_exception_on_extraction_error is True by default
        # (an invalid model is not a transient error, i.e. the request is not retried)
        with pytest.raises(ModelAPIError, match=r"LLM API.*0 retries"):
            self.llm_invalid.extract_aspects_from_document(
                document,
                overwrite_existing=True,
            )
        with pytest.raises(ValueError, match=r"Aspect.*not yet processed"):
            # Aspect has a concept, and since the aspect was not extracted,
            # there's no aspect context to extract the concept from
            self.llm_invalid.extract_concepts_from_aspect(
                document.aspects[0],
                document,
                overwrite_existing=True,
            )
        with pytest.raises(ModelAPIError, match=r"LLM API.*0 retries"):
            self.llm_invalid.extract_concepts_from_document(
                document,
                overwrite_existing=True,
            )
        with pytest.raises(ModelAPIError, match=r"LLM API.*0 retries"):
            self.llm_invalid.extract_all(
                document,
                overwrite_existing=True,
            )

        # But should issue a warning if `raise_exception_on_extraction_error` is False
        with capture_logger_warnings() as captured_logs:
            self.llm_invalid.extract_aspects_from_document(
                document,
                overwrite_existing=True,
                raise_exception_on_extraction_error=False,
            )
            assert any(re.search(r"LLM API", log) for log in captured_logs), (
                f"Expected warning pattern 'LLM API' not found in logs: {captured_logs}"
            )

        with pytest.raises(ValueError, match=r"Aspect.*not yet processed"):
            # Aspect has a concept, and since the aspect was not extracted,
            # there's no aspect context to extract the concept from
            self.llm_invalid.extract_concepts_from_aspect(
                document.aspects[0],
                document,
                overwrite_existing=True,
                raise_exception_on_extraction_error=False,
            )

        with capture_logger_warnings() as captured_logs:
            self.llm_invalid.extract_concepts_from_document(
                document,
                overwrite_existing=True,
                raise_exception_on_extraction_error=False,
            )
            assert any(re.search(r"LLM API", log) for log in captured_logs), (
                f"Expected warning pattern 'LLM API' not found in logs: {captured_logs}"
            )

        # The concept of the aspect is not extracted, with a warning, as the aspect
        # was not extracted, and the failure of the request for the concept of
        # the document is a warning too
        with capture_logger_warnings() as captured_logs:
            self.llm_invalid.extract_all(
                document,
                overwrite_existing=True,
                raise_exception_on_extraction_error=False,
            )
            assert any(
                "Concepts of aspect `Liability`" in log for log in captured_logs
            ), captured_logs
            assert any(re.search(r"LLM API", log) for log in captured_logs), (
                captured_logs
            )

        # === Test with fallback LLM, with valid (populated) extraction results ===
        # raise_exception_on_extraction_error is True by default
        extracted_aspects = (
            self.invalid_llm_with_valid_fallback.extract_aspects_from_document(
                document,
                overwrite_existing=True,
            )
        )
        assert all(i.extracted_items for i in extracted_aspects)
        extracted_concepts = (
            self.invalid_llm_with_valid_fallback.extract_concepts_from_document(
                document,
                overwrite_existing=True,
            )
        )
        assert all(i.extracted_items for i in extracted_concepts)
        processed_document = self.invalid_llm_with_valid_fallback.extract_all(
            document,
            overwrite_existing=True,
        )
        assert all(i.extracted_items for i in processed_document.aspects)
        assert all(i.extracted_items for i in processed_document.concepts)
        assert all(i.extracted_items for i in document.aspects[0].concepts)

    @pytest.mark.vcr
    @pytest.mark.parametrize("llm", [model_group, llm_extractor])
    def test_extract_aspects_from_document(self, llm: DocumentModelGroup | DocumentLLM):
        """
        Tests the aspects extraction functionality of LLMs.
        """

        self.config_llm_async_limiter_for_mock_responses(llm)

        document = self.document.clone()  # clone for method-scoped state modification

        # Check for unsupported modality (aspects are extracted from text only)
        with pytest.raises(ValueError):
            Aspect(
                name="Parties",
                description="Information on the parties in the contract",
                modality="image",  # ty: ignore[unknown-argument]
            )

        document_aspects = [
            Aspect(
                name="Parties",
                description="Information on the parties in the contract",
            ),
        ]
        document.aspects = document_aspects
        assert document.aspects is not document_aspects

        # Aspects validation

        # Attachment to document
        with pytest.raises(ValueError):
            detached_aspects = [
                Aspect(name="Random", description="Random"),
            ]
            llm.extract_aspects_from_document(document, from_aspects=detached_aspects)

        # Invalid aspect types
        invalid_aspects = [1, True]
        with pytest.raises(ValueError):
            document.aspects = invalid_aspects  # ty: ignore[invalid-assignment]
        with pytest.raises(ValueError):
            llm.extract_aspects_from_document(
                document,
                from_aspects=invalid_aspects,  # ty: ignore[invalid-argument-type]
            )

        # Invalid sequence types for "from_aspects"
        with pytest.raises(ValueError, match="list"):
            llm.extract_aspects_from_document(
                document,
                from_aspects=tuple(document_aspects),
            )
        with pytest.raises(ValueError, match="list"):
            llm.extract_aspects_from_document(
                document,
                from_aspects={1, 2, 3},  # type: ignore
            )

        # Duplicates check
        duplicate_aspects = [
            Aspect(
                name="Parties",
                description="Information on the parties in the contract",
            ),
            Aspect(
                name="Parties",
                description="Information on the parties in the contract",
                model_role="reasoner",
                add_justifications=True,
            ),
        ]
        with pytest.raises(ValueError):
            document.aspects = duplicate_aspects
        duplicate_name_aspects = [
            Aspect(name="Parties", description="Desc 1"),
            Aspect(name="Parties", description="Desc 2"),
        ]
        with pytest.raises(ValueError):
            document.aspects = duplicate_name_aspects
        duplicate_description_aspects = [
            Aspect(name="Name 1", description="Description"),
            Aspect(name="Name 2", description="Description"),
        ]
        with pytest.raises(ValueError):
            document.aspects = duplicate_description_aspects

        # No partial update check
        assert document.aspects == document_aspects
        assert document.aspects is not document_aspects

        # LLM extraction
        document_aspects = [
            Aspect(
                name="Parties",
                description="Information on the parties in the contract",
            ),
            Aspect(
                name="Term",
                description="Clauses addressing term of the contract",
            ),
            Aspect(
                name="Exclusions from confidential information",
                description="Clauses addressing exclusions from the confidential information.",
                reference_depth="sentences",
                aspects=[  # sub-aspects
                    Aspect(
                        name="Information in possession of the receiving party",
                        description="Information already in possession of the receiving party",
                    ),
                    Aspect(
                        name="Information received from a third party",
                        description="Information received from a third party",
                    ),
                    Aspect(
                        name="Independently developed information",
                        description="Information developed independently by the receiving party",
                        reference_depth="sentences",
                        add_justifications=True,
                        justification_depth="balanced",
                    ),
                ],
            ),
            Aspect(
                name="Definition of confidential information",
                description="Clauses defining confidential information",
            ),
            Aspect(
                name="Purpose",
                description="Purpose of the agreement",
            ),
            Aspect(
                name="Obligations of the receiving party",
                description="Clauses describing the obligations of the receiving party",
                reference_depth="sentences",
            ),
            Aspect(
                name="Non-compete",
                description="Clauses containing non-compete provisions",
                model_role="reasoner",
            ),
            Aspect(
                name="Penalties",
                description="Clauses describing penalties for breaching the contract",
                model_role="reasoner",
            ),
        ]
        document.aspects = document_aspects

        # LLM extraction
        self.compare_with_concurrent_execution(
            llm=llm,
            expected_n_calls_no_concurrency=(3 if llm.is_group else 2) * 3
            + 2,  # *3 due to 30 (1/3) paras per call, +2 due to sub-aspects
            expected_n_calls_with_concurrency=len(document.aspects) * 3
            + 3,  # *3 due to 30 (1/3) paras per call, +3 due to sub-aspects
            func=llm.extract_aspects_from_document,
            func_kwargs={
                "document": document,
                "max_paragraphs_to_analyze_per_call": 30,
            },
            original_container=document_aspects,
            assigned_container=document.aspects,
            assigned_instance_class=Aspect,
        )
        check_aspects = document.get_aspects_by_names(
            [
                "Parties",
                "Term",
                "Exclusions from confidential information",
                "Definition of confidential information",
            ]
        )
        for aspect in check_aspects:
            self.check_extra_data_in_extracted_items(aspect)  # ty: ignore[invalid-argument-type]

        # Overwrite check
        with pytest.raises(ValueError):
            llm.extract_aspects_from_document(document)
        with pytest.raises(ValueError):
            llm.extract_aspects_from_document(document, from_aspects=document_aspects)
        overwrite_aspects = [document.get_aspect_by_name("Parties")]
        extracted_aspects = llm.extract_aspects_from_document(
            document,
            from_aspects=overwrite_aspects,
            overwrite_existing=True,
        )
        assert overwrite_aspects == extracted_aspects
        self.check_instance_container_states(
            original_container=[document_aspects[0]],
            assigned_container=extracted_aspects,  # ty: ignore[invalid-argument-type]
            assigned_instance_class=Aspect,
        )

        # Log sub-aspects for testing
        self.log_extracted_items_for_instance(
            document.get_aspect_by_name(  # ty: ignore[invalid-argument-type]
                "Exclusions from confidential information"
            ).get_aspect_by_name("Information in possession of the receiving party"),
            full_repr=False,
        )
        self.log_extracted_items_for_instance(
            document.get_aspect_by_name(  # ty: ignore[invalid-argument-type]
                "Exclusions from confidential information"
            ).get_aspect_by_name("Information received from a third party"),
            full_repr=False,
        )
        self.log_extracted_items_for_instance(
            document.get_aspect_by_name(  # ty: ignore[invalid-argument-type]
                "Exclusions from confidential information"
            ).get_aspect_by_name("Independently developed information"),
            full_repr=False,
        )

        # Check usage tokens
        self.check_usage(llm)
        # Check cost
        self.check_cost(llm)

    @pytest.mark.vcr
    @pytest.mark.parametrize("llm", [model_group, llm_extractor])
    def test_extract_concepts_from_aspect(self, llm: DocumentModelGroup | DocumentLLM):
        """
        Tests for concept extraction from aspect.
        """

        self.config_llm_async_limiter_for_mock_responses(llm)

        document = self.document.clone()  # clone for method-scoped state modification

        aspect_concepts = [
            BooleanConcept(
                name="Information in all forms",
                description="Confidential information can be conveyed in all forms.",
                add_references=True,
                reference_depth="sentences",
            ),
            StringConcept(
                name="Business Information",
                description="Categories of Business Information",
            ),
            StringConcept(
                name="Technical Information",
                description="Categories of Technical Information",
            ),
            StringConcept(
                name="Customer and Market Information",
                description="Categories of Customer and Market Information",
            ),
            StringConcept(
                name="Personnel and Internal Information",
                description="Categories of Personnel and Internal Information",
            ),
            StringConcept(
                name="Intellectual Property",
                description="Categories of Intellectual Property covered in the document",
                examples=[
                    StringExample(content="patents"),
                    StringExample(content="source code"),
                ],
            ),
            BooleanConcept(
                name="Software code",
                description="Whether software code is explicitly included into the confidential information.",
                add_references=True,
                reference_depth="sentences",
            ),
        ]
        aspects = [
            Aspect(
                name="Confidential information",
                description="Clauses describing confidential information covered by the NDA",
                concepts=aspect_concepts,
            )
        ]

        # Concepts validation

        # Attachment to aspect
        with pytest.raises(ValueError):
            document.aspects = []
            llm.extract_concepts_from_aspect(aspect=aspects[0], document=document)

        # LLM extraction
        document.aspects = aspects
        assert document.aspects is not aspects
        attached_aspect = document.get_aspect_by_name("Confidential information")

        # Attempt concept extraction first, without pre-extraction of the aspect.
        assert not attached_aspect.extracted_items
        with pytest.raises(ValueError):
            llm.extract_concepts_from_aspect(aspect=attached_aspect, document=document)

        # Aspects first
        self.compare_with_concurrent_execution(
            llm=llm,
            expected_n_calls_no_concurrency=1,
            expected_n_calls_with_concurrency=1,
            func=llm.extract_aspects_from_document,
            func_kwargs={
                "document": document,
            },
            original_container=aspects,
            assigned_container=document.aspects,
            assigned_instance_class=Aspect,
        )
        # Then concepts
        self.compare_with_concurrent_execution(
            llm=llm,
            expected_n_calls_no_concurrency=2,
            expected_n_calls_with_concurrency=7,
            func=llm.extract_concepts_from_aspect,
            func_kwargs={
                "aspect": attached_aspect,
                "document": document,
            },
            original_container=list(aspects[0].concepts),
            assigned_container=list(attached_aspect.concepts),
            assigned_instance_class=_Concept,
        )

        # Aspect-scoped concept references resolve to positions in the document,
        # in document order (the LLM sees only the aspect's reference paragraphs
        # as context for this extraction path)
        for concept_name in ("Information in all forms", "Software code"):
            concept_with_refs = attached_aspect.get_concept_by_name(concept_name)
            assert concept_with_refs.extracted_items
            for extracted_item in concept_with_refs.extracted_items:
                assert extracted_item.reference_paragraphs
                item_ref_para_indices = [
                    document.get_paragraph_index(p)
                    for p in extracted_item.reference_paragraphs
                ]
                assert item_ref_para_indices == sorted(item_ref_para_indices)
                assert extracted_item.reference_sentences
                item_ref_sent_positions = [
                    document.get_sentence_index(s)
                    for s in extracted_item.reference_sentences
                ]
                assert item_ref_sent_positions == sorted(item_ref_sent_positions)

        # No concepts defined for aspect. Logger warning and empty list returned.
        aspects_without_concepts = [
            Aspect(
                name="Term and termination",
                description="All clauses addressing term and termination of the contract",
                concepts=[],
                add_justifications=True,
            ),
        ]
        document.aspects = aspects_without_concepts
        assert document.aspects is not aspects_without_concepts
        llm.extract_aspects_from_document(document)
        extracted_concepts = llm.extract_concepts_from_aspect(
            aspect=document.get_aspect_by_name("Term and termination"),
            document=document,
        )
        self.check_instance_container_states(
            original_container=aspects_without_concepts,
            assigned_container=document.aspects,
            assigned_instance_class=Aspect,
        )
        assert extracted_concepts == []

        # Invalid concepts passed
        document.aspects = aspects
        assert document.aspects is not aspects
        llm.extract_aspects_from_document(document)
        attached_aspect = document.get_aspect_by_name("Confidential information")
        with pytest.raises(ValueError):
            no_concepts = []
            llm.extract_concepts_from_aspect(
                aspect=attached_aspect,
                document=document,
                from_concepts=no_concepts,
            )
        with pytest.raises(ValueError):
            invalid_concepts = [1, True]
            llm.extract_concepts_from_aspect(
                aspect=attached_aspect,
                document=document,
                from_concepts=invalid_concepts,  # ty: ignore[invalid-argument-type]
            )
        with pytest.raises(ValueError):
            detached_concepts = [
                StringConcept(name="Random", description="Random"),
            ]
            llm.extract_concepts_from_aspect(
                aspect=attached_aspect,
                document=document,
                from_concepts=detached_concepts,
            )

        # Invalid sequence types for "from_concepts"
        with pytest.raises(ValueError, match="list"):
            llm.extract_concepts_from_aspect(
                aspect=attached_aspect,
                document=document,
                from_concepts=tuple(attached_aspect.concepts),
            )
        with pytest.raises(ValueError, match="list"):
            llm.extract_concepts_from_aspect(
                aspect=attached_aspect,
                document=document,
                from_concepts={1, 2, 3},  # type: ignore
            )

        # Duplicates check
        duplicate_concepts = [
            StringConcept(
                name="Title",
                description="Contract title",
                add_justifications=True,
            ),
            StringConcept(
                name="Title",
                description="Contract title",
                model_role="reasoner",
            ),
        ]
        with pytest.raises(ValueError):
            attached_aspect.concepts = duplicate_concepts
        duplicate_name_concepts = [
            StringConcept(
                name="Title",
                description="Desc 1",
            ),
            BooleanConcept(
                name="Title",
                description="Desc 2",
            ),
        ]
        with pytest.raises(ValueError):
            attached_aspect.concepts = duplicate_name_concepts
        duplicate_description_concepts = [
            StringConcept(name="Name 1", description="Description"),
            NumericalConcept(
                name="Name 2", description="Description", numeric_type="int"
            ),
        ]
        with pytest.raises(ValueError):
            attached_aspect.concepts = duplicate_description_concepts

        # No partial update check
        assert attached_aspect.concepts == aspect_concepts
        assert attached_aspect.concepts is not aspect_concepts

        # LLM extraction
        extracted_concepts = llm.extract_concepts_from_aspect(
            aspect=attached_aspect, document=document
        )
        assert attached_aspect.concepts == extracted_concepts
        self.check_instance_container_states(
            original_container=aspect_concepts,  # ty: ignore[invalid-argument-type]
            assigned_container=list(attached_aspect.concepts),
            assigned_instance_class=_Concept,
        )

        # Extract with different paragraph chunks for context
        extracted_concepts = llm.extract_concepts_from_aspect(
            aspect=attached_aspect,
            document=document,
            overwrite_existing=True,
            max_paragraphs_to_analyze_per_call=30,
        )
        assert attached_aspect.concepts == extracted_concepts
        self.check_instance_container_states(
            original_container=aspect_concepts,  # ty: ignore[invalid-argument-type]
            assigned_container=list(attached_aspect.concepts),
            assigned_instance_class=_Concept,
        )

        # Overwrite check
        with pytest.raises(ValueError):
            llm.extract_concepts_from_aspect(aspect=attached_aspect, document=document)
        with pytest.raises(ValueError):
            llm.extract_concepts_from_aspect(
                aspect=attached_aspect,
                document=document,
                from_concepts=attached_aspect.concepts,
            )
        overwrite_concepts = [attached_aspect.concepts[0]]
        extracted_concepts = llm.extract_concepts_from_aspect(
            aspect=attached_aspect,
            document=document,
            from_concepts=overwrite_concepts,
            overwrite_existing=True,
        )
        assert attached_aspect.concepts[0] == extracted_concepts[0]
        self.check_instance_container_states(
            original_container=[aspects[0].concepts[0]],
            assigned_container=extracted_concepts,
            assigned_instance_class=_Concept,
        )

        # Test concepts extraction from sub-aspects
        # Define an aspect with optional concept(s), using natural language
        logger.info("Testing concepts extraction from sub-aspects")
        main_aspect = Aspect(
            name="Liability",
            description="Clauses defining the liability of the Supplier, "
            "including total liability and penalties for breach",
        )
        sub_aspects = [
            Aspect(
                name="Total liability",
                description="Total liability",
                concepts=[
                    StringConcept(
                        name="Liability cap",
                        description="Total liability cap amount",
                    ),
                    NumericalConcept(
                        name="Liability amount period",
                        description="Period (in months) that applies as the basis for calculating the liability amount",
                        numeric_type="int",
                    ),
                ],
            ),
            Aspect(
                name="Penalties for breach",
                description="Penalties for breach",
                concepts=[
                    StringConcept(
                        name="Penalty amount",
                        description="Penalty amount",
                    )
                ],
            ),
            Aspect(
                name="Cookie recipe",  # intentionally empty, out-of-scope
                description="Cookie recipe",
                concepts=[
                    StringConcept(
                        name="Pasta recipe",
                        description="Pasta recipe",
                    )
                ],
            ),
        ]
        main_aspect.add_aspects(sub_aspects)  # ty: ignore[invalid-argument-type]
        document = self.document.clone()
        document.aspects = [main_aspect]
        llm.extract_all(document)
        total_liability_sub_aspect = document.get_aspect_by_name(
            "Liability"
        ).get_aspect_by_name("Total liability")
        assert all(i.extracted_items for i in total_liability_sub_aspect.concepts)
        self.log_extracted_items_for_instance(total_liability_sub_aspect)  # ty: ignore[invalid-argument-type]
        penalties_for_breach_sub_aspect = document.get_aspect_by_name(
            "Liability"
        ).get_aspect_by_name("Penalties for breach")
        assert all(i.extracted_items for i in penalties_for_breach_sub_aspect.concepts)
        self.log_extracted_items_for_instance(penalties_for_breach_sub_aspect)  # ty: ignore[invalid-argument-type]
        assert (
            not document.get_aspect_by_name("Liability")
            .get_aspect_by_name("Cookie recipe")
            .extracted_items
        )

        # Check usage tokens
        self.check_usage(llm)
        # Check cost
        self.check_cost(llm)

    @pytest.mark.vcr
    @pytest.mark.parametrize("llm", [model_group, llm_extractor])
    def test_extract_concepts_from_document(
        self, llm: DocumentModelGroup | DocumentLLM
    ):
        """
        Tests for concept extraction from document.
        """

        self.config_llm_async_limiter_for_mock_responses(llm)

        document = self.document.clone()  # clone for method-scoped state modification

        document_concepts = [
            StringConcept(
                name="Title",
                description="Contract title",
            ),
            BooleanConcept(
                name="Is a contract",
                description="Document is a contract",
                model_role="reasoner",
                add_justifications=True,
            ),
        ]
        document.concepts = document_concepts
        assert document.concepts is not document_concepts

        # Concepts validation

        # Attachment to document
        with pytest.raises(ValueError):
            detached_concepts = [
                StringConcept(name="Random", description="Random"),
            ]
            llm.extract_concepts_from_document(
                document, from_concepts=detached_concepts
            )

        # Invalid types
        with pytest.raises(ValueError):
            invalid_concepts = [1, True]
            document.concepts = invalid_concepts  # ty: ignore[invalid-assignment]

        # Invalid sequence types for "from_concepts"
        with pytest.raises(ValueError, match="list"):
            llm.extract_concepts_from_document(
                document,
                from_concepts=tuple(document.concepts),
            )
        with pytest.raises(ValueError, match="list"):
            llm.extract_concepts_from_document(
                document,
                from_concepts={1, 2, 3},  # type: ignore
            )

        # No partial update check
        assert document.concepts == document_concepts
        assert document.concepts is not document_concepts

        document_concepts = [
            DateConcept(
                name="Effective Date",
                description="Contract start date",
            ),
            BooleanConcept(
                name="Is a contract",
                description="Document is a contract",
                add_justifications=True,
            ),
            StringConcept(
                name="Title",
                description="Contract title",
            ),
            StringConcept(
                name="Parties",
                description="Names of contract parties",
                add_references=True,
            ),
            StringConcept(
                name="Duration",
                description="Contract duration",
                add_references=True,
            ),
            NumericalConcept(
                name="Duration in years",
                description="Contract duration in years",
                model_role="reasoner",
                numeric_type="int",
            ),
            BooleanConcept(
                name="Contract type check",
                description="Contract is a shareholder's agreement",
                add_justifications=True,
            ),
            RatingConcept(
                name="Contract quality",
                description="Contract quality from NDA best practice perspective.",
                rating_scale=(1, 10),
                add_justifications=True,
                justification_depth="balanced",
                justification_max_sents=5,
            ),
        ]
        document.concepts = document_concepts
        assert document.concepts is not document_concepts

        # Duplicates check
        duplicate_concepts = [
            StringConcept(
                name="Title",
                description="Contract title",
            ),
            StringConcept(
                name="Title",
                description="Contract title",
                model_role="reasoner",
                add_justifications=True,
            ),
        ]
        with pytest.raises(ValueError):
            document.concepts = duplicate_concepts
        duplicate_name_concepts = [
            StringConcept(
                name="Title",
                description="Desc 1",
            ),
            BooleanConcept(
                name="Title",
                description="Desc 2",
            ),
        ]
        with pytest.raises(ValueError):
            document.concepts = duplicate_name_concepts
        duplicate_description_concepts = [
            StringConcept(name="Name 1", description="Description"),
            NumericalConcept(
                name="Name 2", description="Description", numeric_type="int"
            ),
        ]
        with pytest.raises(ValueError):
            document.concepts = duplicate_description_concepts

        # No partial update check
        assert document.concepts == document_concepts
        assert document.concepts is not document_concepts

        # LLM extraction
        self.compare_with_concurrent_execution(
            llm=llm,
            expected_n_calls_no_concurrency=(5 if llm.is_group else 4),
            expected_n_calls_with_concurrency=len(document.concepts),
            func=llm.extract_concepts_from_document,
            func_kwargs={
                "document": document,
            },
            original_container=list(document_concepts),
            assigned_container=list(document.concepts),
            assigned_instance_class=_Concept,
        )
        self.check_extra_data_in_extracted_items(document)

        self.log_extracted_items_for_instance(
            document.get_concept_by_name("Effective Date")
        )
        self.log_extracted_items_for_instance(
            document.get_concept_by_name("Contract quality")
        )

        # Overwrite check
        with pytest.raises(ValueError):
            llm.extract_concepts_from_document(document)
        with pytest.raises(ValueError):
            llm.extract_concepts_from_document(
                document, from_concepts=document.concepts
            )
        overwrite_concepts = [document.concepts[0]]
        extracted_concepts = llm.extract_concepts_from_document(
            document, from_concepts=overwrite_concepts, overwrite_existing=True
        )
        assert overwrite_concepts == extracted_concepts
        self.check_instance_container_states(
            original_container=[document_concepts[0]],
            assigned_container=extracted_concepts,
            assigned_instance_class=_Concept,
        )

        # Extract with different paragraph chunks for context
        extracted_concepts = llm.extract_concepts_from_document(
            document,
            from_concepts=overwrite_concepts,
            overwrite_existing=True,
            max_paragraphs_to_analyze_per_call=20,
        )
        assert overwrite_concepts == extracted_concepts
        self.check_instance_container_states(
            original_container=[document_concepts[0]],
            assigned_container=extracted_concepts,
            assigned_instance_class=_Concept,
        )

        # Check usage tokens
        self.check_usage(llm)
        # Check cost
        self.check_cost(llm)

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
    def test_extract_all(
        self, document: Document, llm: DocumentModelGroup | DocumentLLM
    ):
        """
        Tests for extracting all aspects and concepts from the document and its aspects.
        """

        self.config_llm_async_limiter_for_mock_responses(llm)

        self.config_llms_for_output_lang(document, llm)

        is_non_eng_document = document in [self.document_ua, self.document_zh]
        document = document.clone()  # clone for method-scoped state modification

        # Standard scenario - concepts are defined
        document_aspects = [
            Aspect(
                name="Term and termination",
                description="All clauses addressing term and termination of the contract.",
                concepts=[
                    StringConcept(
                        name="Contract term",
                        description="Contract term",
                    ),
                    NumericalConcept(
                        name="Duration",
                        description="Contract duration in years",
                        numeric_type="int",
                        add_justifications=True,
                        add_references=True,
                        reference_depth="sentences",
                    ),
                ],
            ),
            Aspect(
                name="Parties",
                description="Parties to the agreement",
                concepts=[
                    StringConcept(
                        name="Contract party name",
                        description="Contract party name in the contract. "
                        "Exclude information on individual signatories.",
                    ),
                    StringConcept(
                        name="Contract party name and role",
                        description="Contract party name and role in the contract. "
                        "Exclude information on individual signatories.",
                        examples=[StringExample(content="Company ABC (Supplier)")],
                    ),
                ],
                add_justifications=True,
            ),
        ]
        document_concepts = [
            BooleanConcept(
                name="Is a contract",
                description="Document is a contract",
                model_role="reasoner",
            ),
            StringConcept(
                name="Title",
                description="Contract title",
            ),
            StringConcept(
                name="Start date",
                description="Contract start date",
                add_justifications=True,
            ),
            JsonObjectConcept(
                name="Key aspects",
                description="Names of key aspects covered in the document",
                structure={"aspect_names": list[str]},
            ),
        ]
        document.aspects = document_aspects
        assert document.aspects is not document_aspects
        document.concepts = document_concepts
        assert document.concepts is not document_concepts

        # LLM extraction
        self.compare_with_concurrent_execution(
            llm=llm,
            expected_n_calls_no_concurrency=(8 if llm.is_group else 7),
            expected_n_calls_with_concurrency=10,
            func=llm.extract_all,
            func_kwargs={
                "document": document,
            },
            original_container=list(document_aspects),
            assigned_container=list(document.aspects),
            assigned_instance_class=Aspect,
        )
        if is_non_eng_document:
            # Skip further processing for non-ENG docs.
            return

        # Overwrite check
        with pytest.raises(ValueError):
            llm.extract_all(document)
        document = llm.extract_all(document, overwrite_existing=True)  # ty: ignore[invalid-assignment]
        self.check_instance_container_states(
            original_container=list(document_aspects),
            assigned_container=list(document.aspects),  # ty: ignore[invalid-argument-type]
            assigned_instance_class=Aspect,
        )
        self.check_instance_container_states(
            original_container=list(document_concepts),
            assigned_container=list(document.concepts),
            assigned_instance_class=_Concept,
        )

        # No defined concepts - just a logger message must appear and no error thrown, empty list returned
        document_aspects = [
            Aspect(
                name="Term and termination",
                description="All clauses addressing term and termination of the contract.",
                concepts=[],
            ),
            Aspect(
                name="Parties",
                description="Parties to the agreement",
                concepts=[],
            ),
        ]
        document_concepts = []
        document.aspects = document_aspects
        assert document.aspects is not document_aspects
        document.concepts = document_concepts
        assert document.concepts is not document_concepts

        # LLM extraction
        document = llm.extract_all(document)  # ty: ignore[invalid-assignment]
        self.check_instance_container_states(
            original_container=document_aspects,
            assigned_container=document.aspects,  # ty: ignore[invalid-argument-type]
            assigned_instance_class=Aspect,
        )

        # No aspects, just document concepts
        document.aspects = []
        document_concepts = [
            BooleanConcept(
                name="Is a contract",
                description="Document is a contract",
                model_role="reasoner",
            ),
            StringConcept(
                name="Title",
                description="Contract title",
            ),
            StringConcept(
                name="Start date",
                description="Contract start date",
            ),
        ]
        document.concepts = document_concepts
        assert document.concepts is not document_concepts
        document = llm.extract_all(document)  # ty: ignore[invalid-assignment]
        self.check_instance_container_states(
            original_container=list(document_concepts),
            assigned_container=list(document.concepts),
            assigned_instance_class=_Concept,
        )

        with pytest.raises(ValueError):
            # Must override existing concepts
            llm.extract_all(document)

        # Check usage tokens
        self.check_usage(llm)
        # Check cost
        self.check_cost(llm)

    @pytest.mark.vcr
    @pytest.mark.parametrize("llm", [model_group, llm_extractor])
    def test_aspect_extraction_from_paragraphs(
        self, llm: DocumentModelGroup | DocumentLLM
    ):
        """
        Tests for extracting aspects if only paragraphs are provided for a document.
        """

        self.config_llm_async_limiter_for_mock_responses(llm)

        paragraphs = _split_text_into_paragraphs(get_test_document_text())
        paragraphs = [Paragraph(raw_text=i) for i in paragraphs]
        document = Document(paragraphs=paragraphs)
        assert document.raw_text  # to be populated from paragraphs
        aspects_to_extract = [
            Aspect(
                name="Parties",
                description="Information on the parties in the contract",
                add_justifications=True,
            ),
            Aspect(
                name="Term and termination",
                description="Term and termination clauses",
                reference_depth="sentences",
            ),
            Aspect(
                name="Anomalies",
                description="Anomalies in the contract. A contract anomaly is any deviation, inconsistency, "
                "or irregularity in a contract's terms, structure, or execution - such as bizarre "
                "clauses about intergalactic jurisdiction, mandatory sock-wearing policies, "
                "or payment in rare seashells - that may indicate errors, conflicts, or potential risks.",
                reference_depth="sentences",
            ),
        ]
        document.aspects = aspects_to_extract
        extracted_aspects = llm.extract_aspects_from_document(
            document, use_concurrency=True
        )
        assert document.aspects == extracted_aspects
        self.check_instance_container_states(
            original_container=aspects_to_extract,
            assigned_container=document.aspects,
            assigned_instance_class=Aspect,
        )
        for aspect in extracted_aspects:
            self.check_extra_data_in_extracted_items(aspect)  # ty: ignore[invalid-argument-type]

        # Extract with different paragraph chunks for context
        extracted_aspects = llm.extract_aspects_from_document(
            document,
            overwrite_existing=True,
            max_paragraphs_to_analyze_per_call=15,
            use_concurrency=True,
        )
        assert document.aspects == extracted_aspects
        self.check_instance_container_states(
            original_container=aspects_to_extract,
            assigned_container=document.aspects,
            assigned_instance_class=Aspect,
        )

        # Check usage tokens
        self.check_usage(llm)
        # Check cost
        self.check_cost(llm)

    @pytest.mark.vcr
    def test_extract_with_additional_context(self):
        """
        Tests for LLM extraction from a document with additional context for paragraphs.
        """

        doc = Document.from_disk(self.test_doc_with_additional_context_path)
        assert all(paragraph.additional_context for paragraph in doc.paragraphs)

        # Create a new model group with new usage stats,
        # as we need to isolate the prompts for inspection.
        # The LLM without a role extracts from text, while the concepts to be
        # extracted from images are routed to a separate LLM by the role.
        model_group = DocumentModelGroup(
            models=[
                DocumentLLM(**self._llm_extractor_kwargs_openai),
                DocumentLLM(
                    **self._llm_extractor_kwargs_openai,
                    role="vision",
                ),
            ]
        )

        def check_additional_context_in_prompt(prompt_kwargs_key: str) -> None:
            """
            Validates that the additional context is included in the prompts that list
            paragraphs, and is not included in the prompts with the text as a whole.

            :param prompt_kwargs_key: The key in prompt_kwargs to check ('text' or 'paragraphs')
            :type prompt_kwargs_key: str
            """
            # Only check text extraction calls, made by the LLM without a role
            call_objs = next(
                i for i in model_group.get_usage() if i.role is None
            ).usage.calls
            text_call_objs = [
                c
                for c in call_objs
                if (
                    "data_type" not in c.prompt_kwargs
                    or c.prompt_kwargs["data_type"] == "text"
                )
                and prompt_kwargs_key in c.prompt_kwargs
            ]
            assert text_call_objs, f"No text call objects found for {prompt_kwargs_key}"

            # We may have multiple text extraction calls when chunking document text,
            # i.e. submitting text fragments for extraction in the same pipeline.
            # We need to check each call separately.
            for text_call_obj in text_call_objs:
                if prompt_kwargs_key == "paragraphs":
                    assert text_call_obj.prompt_kwargs.get(
                        "additional_context_for_paras_or_sents"
                    )
                    assert "additional context information" in text_call_obj.prompt
                    assert all(
                        paragraph.additional_context in text_call_obj.prompt
                        for paragraph in text_call_obj.prompt_kwargs["paragraphs"]
                    )
                else:
                    assert (
                        "additional_context_for_paras_or_sents"
                        not in text_call_obj.prompt_kwargs
                    )
                    assert "<additional_context>" not in text_call_obj.prompt

        # Test concept extraction
        doc.concepts = [
            NumericalConcept(
                name="Hidden gems count",
                description="Number of hidden gems in the document",
                numeric_type="int",
            ),
            StringConcept(
                name="Invoice total amount",
                description="Total amount of the invoice",
                model_role="vision",
                modality="image",
            ),
        ]

        # Test extraction from full text
        extracted_concepts = model_group.extract_concepts_from_document(doc)
        assert extracted_concepts[0].extracted_items
        logger.debug(extracted_concepts[0].extracted_items[0].value)
        assert extracted_concepts[0].extracted_items[0].value == 3
        assert extracted_concepts[1].extracted_items
        logger.debug(extracted_concepts[1].extracted_items[0].value)
        assert "4800" in extracted_concepts[1].extracted_items[0].value
        check_additional_context_in_prompt(prompt_kwargs_key="text")

        # Test extraction with max paragraphs
        extracted_concepts = model_group.extract_concepts_from_document(
            doc, max_paragraphs_to_analyze_per_call=25, overwrite_existing=True
        )
        assert extracted_concepts[0].extracted_items
        check_additional_context_in_prompt(prompt_kwargs_key="text")

        # Test aspect extraction

        # Test with paragraph-level refs (default)
        doc.aspects = [
            Aspect(
                name="Obligations of the receiving party",
                description="Clauses describing the obligations of the receiving party",
            )
        ]
        extracted_aspects = model_group.extract_aspects_from_document(doc)
        assert extracted_aspects[0].extracted_items
        assert extracted_aspects[0].extracted_items[0].reference_paragraphs
        # Aspect references resolve to positions in the document, in document order
        aspect_ref_para_indices = [
            doc.get_paragraph_index(p)
            for p in extracted_aspects[0].reference_paragraphs
        ]
        assert aspect_ref_para_indices == sorted(aspect_ref_para_indices)
        check_additional_context_in_prompt(prompt_kwargs_key="paragraphs")

        # Test with sentence-level refs
        doc.aspects = [
            Aspect(
                name="Obligations of the receiving party",
                description="Clauses describing the obligations of the receiving party",
                reference_depth="sentences",
            )
        ]
        extracted_aspects = model_group.extract_aspects_from_document(doc)
        assert extracted_aspects[0].extracted_items
        assert extracted_aspects[0].extracted_items[0].reference_sentences
        # Aspect references resolve to positions in the document, in document order
        aspect_ref_sent_positions = [
            doc.get_sentence_index(s) for s in extracted_aspects[0].reference_sentences
        ]
        assert aspect_ref_sent_positions == sorted(aspect_ref_sent_positions)
        # Each sentence inherits the additional context of its paragraph
        assert all(
            sentence.additional_context == paragraph.additional_context
            for paragraph in doc.paragraphs
            for sentence in paragraph.sentences
        )
        check_additional_context_in_prompt(prompt_kwargs_key="paragraphs")
        # The prompt shows the context that a sentence shares with its paragraph
        # once, as that of the paragraph
        sentence_call_objs = [
            c
            for c in next(
                i for i in model_group.get_usage() if i.role is None
            ).usage.calls
            if c.prompt_kwargs.get("reference_depth") == "sentences"
        ]
        assert sentence_call_objs
        for call_obj in sentence_call_objs:
            shown = [
                context
                for context in re.findall(
                    r"<additional_context>\s*(.*?)\s*</additional_context>",
                    call_obj.prompt,
                    re.DOTALL,
                )
                if context
            ]
            assert len(shown) == len(call_obj.prompt_kwargs["paragraphs"])

        # Test serialization and cloning after LLM extraction
        self.check_instance_serialization_and_cloning(doc)
        for aspect in doc.aspects:
            self.check_instance_serialization_and_cloning(aspect)
        for concept in doc.concepts:
            self.check_instance_serialization_and_cloning(concept)
        for paragraph in doc.paragraphs:
            self.check_instance_serialization_and_cloning(paragraph)
            for sentence in paragraph.sentences:
                self.check_instance_serialization_and_cloning(sentence)
        for sentence in doc.sentences:
            self.check_instance_serialization_and_cloning(sentence)
        for image in doc.images:
            self.check_instance_serialization_and_cloning(image)

    @pytest.mark.vcr
    def test_very_long_doc_extraction(self):
        """
        Tests for very long document extraction (200+ pages).
        """
        # Load the test text file as a Document
        with open(
            os.path.join(
                get_project_root_path(),
                "tests",
                "other_files",
                "gdpr_modified_for_testing.txt",
            ),
            encoding="utf-8",
        ) as f:
            text_content = f.read()
        doc_concepts = [
            StringConcept(
                name="Document title",
                description="Title of the current document",
                singular_occurrence=True,
            ),
            LabelConcept(
                name="Document type",
                description="Type of the current document",
                labels=["legislation", "contract", "other"],
                singular_occurrence=True,
            ),
            StringConcept(
                name="Entry into force date",
                description=(
                    "Date of the entry into force of the current document. "
                    "Only focus on the entry into force date for the current document, "
                    "not for other documents. If no specific date is mentioned, "
                    "look for the provision on how this date is determined. "
                    "Note that the entry into force date may not be the same as "
                    "the publication date."
                ),
            ),  # entry into force date is modified in the test doc
            StringConcept(
                name="Anomalies",
                description="Anomalies in the document: unusual or unexpected content",
            ),  # anomaly is in the middle of the document
        ]
        doc = Document(raw_text=text_content)
        doc.concepts = doc_concepts

        # First, test hitting the max input tokens limit
        # A suggestion to use the optimization guide is included in the error message
        too_long_doc = Document(raw_text=text_content * 5)
        too_long_doc.concepts = doc_concepts
        llm_short_context = DocumentLLM(
            model="anthropic/claude-haiku-4-5",  # 200k context window
            api_key="...",  # dummy key (pre-call validation will fail)
        )
        with pytest.raises(
            ValueError,
            match="https://contextgem.shcherbak.ai/optimizations/optimization_long_docs/",
        ):
            llm_short_context.extract_concepts_from_document(
                too_long_doc,
            )

        # Use params optimized for very long documents (200+ pages)
        extracted_concepts = self.llm_extractor.extract_concepts_from_document(
            doc,
            max_paragraphs_to_analyze_per_call=500,  # split into paragraph chunks
            use_concurrency=True,
        )

        assert extracted_concepts[0].extracted_items
        self.log_extracted_items_for_instance(extracted_concepts[0])
        assert extracted_concepts[1].extracted_items
        self.log_extracted_items_for_instance(extracted_concepts[1])
        assert extracted_concepts[2].extracted_items
        self.log_extracted_items_for_instance(extracted_concepts[2])
        assert extracted_concepts[3].extracted_items
        self.log_extracted_items_for_instance(extracted_concepts[3])

        # We intentionally modified the entry into force date in the GDPR test doc,
        # to check that the LLM does not rely on the general (pre-trained) knowledge alone,
        # but instead actually uses the document text for extraction
        match_found = False
        for extracted_item in extracted_concepts[2].extracted_items:
            if "thirtieth" in extracted_item.value or "30" in extracted_item.value:
                match_found = True
                break
        assert match_found, "No modified entry into force date found"

        # We intentionally added an anomaly in the middle of the document.
        match_found = False
        for extracted_item in extracted_concepts[3].extracted_items:
            if "Texas" in extracted_item.value:
                match_found = True
                break
        assert match_found, "No anomaly found in the middle of the document"

    def test_repeated_instances_are_extracted_once(self):
        """
        Tests that an aspect or a concept that is passed to an extraction method
        more than once is extracted once: it is listed in one prompt, once, gets
        its items once, and is returned once, with and without concurrency.

        LLM API calls are stubbed, i.e. no cassette is required.
        """
        litellm = llms_module.litellm
        # The IDs of the aspects or concepts that each prompt lists
        listed_ids: list[list[str]] = []

        async def acompletion_stub(**kwargs: Any):
            """
            Simulates the LLM API: each aspect that the prompt lists is found in
            the first paragraph, and each concept listed gets one item.
            """
            prompt = kwargs["messages"][-1]["content"]
            concept_ids = re.findall(r"<concept_id>(C\d+)</concept_id>", prompt)
            aspect_ids = re.findall(r"<aspect_id>(A\d+)</aspect_id>", prompt)
            listed_ids.append(concept_ids or aspect_ids)
            content = (
                [
                    {"concept_id": concept_id, "extracted_items": ["Item"]}
                    for concept_id in concept_ids
                ]
                if concept_ids
                else [
                    {"aspect_id": aspect_id, "paragraph_ids": ["P0"]}
                    for aspect_id in aspect_ids
                ]
            )
            return types.SimpleNamespace(
                choices=[
                    types.SimpleNamespace(
                        message=types.SimpleNamespace(content=json.dumps(content))
                    )
                ],
                usage=types.SimpleNamespace(prompt_tokens=1, completion_tokens=1),
            )

        def create_document() -> Document:
            """
            Creates a document with two aspects, each with a sub-aspect and
            a concept, and with two document-level concepts.
            """
            document = Document(
                raw_text="Services agreement\n\nThe parties agree as follows."
            )
            document.aspects = [
                Aspect(
                    name=f"Aspect {i}",
                    description=f"Clauses on topic {i}",
                    aspects=[
                        Aspect(
                            name=f"Sub-aspect {i}",
                            description=f"Clauses on a part of topic {i}",
                        )
                    ],
                    concepts=[
                        StringConcept(
                            name=f"Aspect concept {i}",
                            description=f"Detail of topic {i}",
                        )
                    ],
                )
                for i in range(2)
            ]
            document.concepts = [
                StringConcept(name=f"Concept {i}", description=f"Detail {i}")
                for i in range(2)
            ]
            return document

        for extraction_kwargs in [{}, {"use_concurrency": True}]:
            llm = DocumentLLM(model="openai/gpt-6-luna", api_key="test_api_key")
            # With concurrency, each instance is listed in a prompt of its own
            in_separate_prompts = bool(extraction_kwargs)

            with patch.object(litellm, "acompletion", new=acompletion_stub):
                # === Aspects of the document ===
                document = create_document()
                aspect, other_aspect = document.aspects
                listed_ids.clear()
                extracted_aspects = llm.extract_aspects_from_document(
                    document,
                    from_aspects=[aspect, other_aspect, aspect],
                    **extraction_kwargs,
                )
                # The aspects, then the sub-aspect of each of them
                assert sorted(listed_ids) == (
                    [["A0"]] * 4
                    if in_separate_prompts
                    else [["A0"], ["A0"], ["A0", "A1"]]
                )
                # The distinct aspects, in the order given
                assert [id(i) for i in extracted_aspects] == [
                    id(aspect),
                    id(other_aspect),
                ]
                for extracted_aspect in extracted_aspects:
                    assert len(extracted_aspect.extracted_items) == 1
                    assert len(extracted_aspect.reference_paragraphs) == 1
                    assert len(extracted_aspect.aspects[0].extracted_items) == 1

                # === Concepts of an aspect ===
                (concept,) = aspect.concepts
                listed_ids.clear()
                extracted_concepts = llm.extract_concepts_from_aspect(
                    aspect,
                    document,
                    from_concepts=[concept, concept, concept],
                    **extraction_kwargs,
                )
                assert listed_ids == [["C0"]]
                assert [id(i) for i in extracted_concepts] == [id(concept)]
                assert [item.value for item in concept.extracted_items] == ["Item"]

                # === Concepts of the document ===
                concept, other_concept = document.concepts
                listed_ids.clear()
                extracted_concepts = llm.extract_concepts_from_document(
                    document,
                    from_concepts=[other_concept, concept, other_concept, concept],
                    **extraction_kwargs,
                )
                assert sorted(listed_ids) == (
                    [["C0"], ["C0"]] if in_separate_prompts else [["C0", "C1"]]
                )
                assert [id(i) for i in extracted_concepts] == [
                    id(other_concept),
                    id(concept),
                ]
                for extracted_concept in extracted_concepts:
                    assert [
                        item.value for item in extracted_concept.extracted_items
                    ] == ["Item"]

            # A request for each prompt, and no other
            usage = llm.get_usage()[0].usage
            assert len(usage.calls) == (4 + 1 + 2 if in_separate_prompts else 3 + 1 + 1)

        # === In a model group ===
        model_group = DocumentModelGroup(
            models=[
                DocumentLLM(model="openai/gpt-6-luna", api_key="test_api_key"),
                DocumentLLM(
                    model="openai/gpt-5.6-luna", api_key="test_api_key", role="other"
                ),
            ]
        )
        document = create_document()
        concept, other_concept = document.concepts
        other_concept.model_role = "other"
        listed_ids.clear()
        with patch.object(litellm, "acompletion", new=acompletion_stub):
            extracted_concepts = model_group.extract_concepts_from_document(
                document, from_concepts=[concept, other_concept, concept, other_concept]
            )
        # Each concept is extracted once, by the LLM with its role
        assert listed_ids == [["C0"], ["C0"]]
        assert [id(i) for i in extracted_concepts] == [id(concept), id(other_concept)]
        for extracted_concept in extracted_concepts:
            assert [item.value for item in extracted_concept.extracted_items] == [
                "Item"
            ]

    def test_overwrite_existing_resets_aspect_references(self):
        """
        Tests that an aspect extracted again with ``overwrite_existing=True`` has
        the reference paragraphs and sentences of its new items only, so that its
        sub-aspects and its concepts are extracted from them, and that
        the references of an aspect are still added to without it.

        LLM API calls are stubbed, i.e. no cassette is required.
        """
        litellm = llms_module.litellm
        texts = [
            "Services agreement",
            "The client shall pay a fee of 5,000 euros every month.",
            "Either party may terminate this agreement with a notice of 30 days.",
            "This agreement is governed by the laws of Norway.",
        ]
        responses: list[str] = []
        prompts: list[str] = []

        async def acompletion_stub(**kwargs: Any):
            """
            Simulates the LLM API: records the prompt, and returns the next
            response of the queue.
            """
            prompts.append(kwargs["messages"][-1]["content"])
            return types.SimpleNamespace(
                choices=[
                    types.SimpleNamespace(
                        message=types.SimpleNamespace(content=responses.pop(0))
                    )
                ],
                usage=types.SimpleNamespace(prompt_tokens=1, completion_tokens=1),
            )

        def create_document() -> Document:
            """
            Creates a document with one sentence in each paragraph, and an aspect
            whose items are sentences, with a sub-aspect and a concept.
            """
            document = Document(
                paragraphs=[
                    Paragraph(raw_text=text, sentences=[Sentence(raw_text=text)])
                    for text in texts
                ]
            )
            document.aspects = [
                Aspect(
                    name="Termination",
                    description="Clauses on termination",
                    reference_depth="sentences",
                    aspects=[Aspect(name="Notices", description="Clauses on notices")],
                    concepts=[
                        StringConcept(
                            name="Notice period",
                            description="Length of the notice period",
                        )
                    ],
                )
            ]
            return document

        def get_aspect_response(paragraph_positions: list[int]) -> str:
            """
            Returns the response of the LLM with the first sentence of each of
            the given paragraphs extracted for the aspect.
            """
            paragraphs_json = ", ".join(
                f'{{"paragraph_id": "P{position}", '
                f'"sentences": [{{"sentence_id": "P{position}-S0"}}]}}'
                for position in paragraph_positions
            )
            return f'[{{"aspect_id": "A0", "paragraphs": [{paragraphs_json}]}}]'

        sub_aspect_response = '[{"aspect_id": "A0", "paragraph_ids": ["P0"]}]'
        llm = DocumentLLM(model="openai/gpt-6-luna", api_key="test_api_key")
        document = create_document()
        (aspect,) = document.aspects
        paragraphs = document.paragraphs

        with patch.object(litellm, "acompletion", new=acompletion_stub):
            # === The first extraction ===
            responses.extend([get_aspect_response([1, 2]), sub_aspect_response])
            llm.extract_aspects_from_document(document)
            assert [i.value for i in aspect.extracted_items] == texts[1:3]
            assert [id(i) for i in aspect.reference_paragraphs] == [
                id(paragraphs[1]),
                id(paragraphs[2]),
            ]
            assert [id(i) for i in aspect.reference_sentences] == [
                id(paragraphs[1].sentences[0]),
                id(paragraphs[2].sentences[0]),
            ]
            # The sub-aspect is extracted from the paragraphs of the aspect
            assert texts[1] in prompts[1] and texts[2] in prompts[1]
            assert texts[0] not in prompts[1] and texts[3] not in prompts[1]

            # === The aspect is extracted again, without one of the paragraphs ===
            prompts.clear()
            responses.extend([get_aspect_response([2]), sub_aspect_response])
            llm.extract_aspects_from_document(document, overwrite_existing=True)
            assert [i.value for i in aspect.extracted_items] == [texts[2]]
            # The references are those of the new items only
            assert [id(i) for i in aspect.reference_paragraphs] == [id(paragraphs[2])]
            assert [id(i) for i in aspect.reference_sentences] == [
                id(paragraphs[2].sentences[0])
            ]
            assert [id(i) for i in aspect.reference_paragraphs] == [
                id(paragraph)
                for item in aspect.extracted_items
                for paragraph in item.reference_paragraphs
            ]
            assert [id(i) for i in aspect.reference_sentences] == [
                id(sentence)
                for item in aspect.extracted_items
                for sentence in item.reference_sentences
            ]
            # The sub-aspect is extracted from the new paragraphs only
            assert len(prompts) == 2
            assert texts[2] in prompts[1]
            assert texts[1] not in prompts[1]
            assert [i.value for i in aspect.aspects[0].extracted_items] == [texts[2]]
            # ... and so is the concept of the aspect
            prompts.clear()
            responses.append('[{"concept_id": "C0", "extracted_items": ["30 days"]}]')
            llm.extract_concepts_from_aspect(aspect, document)
            (concept_prompt,) = prompts
            assert texts[2] in concept_prompt
            assert texts[1] not in concept_prompt
            assert aspect.concepts[0].extracted_items[0].value == "30 days"

            # An aspect that nothing is extracted for any more has no references
            responses.append(get_aspect_response([]))
            llm.extract_aspects_from_document(document, overwrite_existing=True)
            assert aspect._is_processed
            assert not aspect.extracted_items
            assert not aspect.reference_paragraphs
            assert not aspect.reference_sentences

            # === Without overwriting ===
            # The references that an aspect has are kept, and those of its items
            # are added to them, as before
            document = create_document()
            (aspect,) = document.aspects
            paragraphs = document.paragraphs
            aspect.reference_paragraphs = [paragraphs[0]]
            aspect.reference_sentences = [paragraphs[0].sentences[0]]
            responses.extend([get_aspect_response([2]), sub_aspect_response])
            llm.extract_aspects_from_document(document)
            assert [id(i) for i in aspect.reference_paragraphs] == [
                id(paragraphs[0]),
                id(paragraphs[2]),
            ]
            assert [id(i) for i in aspect.reference_sentences] == [
                id(paragraphs[0].sentences[0]),
                id(paragraphs[2].sentences[0]),
            ]
        assert not responses

    def test_negative_max_per_call_params_are_rejected(self):
        """
        Tests that a negative max number of paragraphs or of images to analyze
        per call is rejected by each extraction method that takes it, before any
        request is sent and before anything else is checked, for an LLM,
        a decision model and a model group. With a negative max number of
        paragraphs, an LLM was sent nothing and extracted nothing, without
        an error.

        The APIs are stubbed, i.e. no cassette is required.
        """
        litellm = llms_module.litellm
        requests_sent: list[dict[str, Any]] = []

        async def api_stub(**kwargs: Any):
            """
            Records a request, which is sent where none is expected.
            """
            requests_sent.append(kwargs)
            raise AssertionError("A request was sent")

        def create_document() -> Document:
            """
            Creates a document with an aspect that has a concept, and with
            a document-level concept, all of which a decision model can extract.
            """
            document = Document(
                raw_text="Services agreement\n\nThe parties agree as follows."
            )
            document.aspects = [
                Aspect(
                    name="Parties",
                    description="Clauses on the parties",
                    concepts=[
                        BooleanConcept(
                            name="Parties named",
                            description="The parties are named",
                        )
                    ],
                )
            ]
            document.concepts = [
                BooleanConcept(
                    name="Agreement", description="The document is an agreement"
                )
            ]
            return document

        models = [
            DocumentLLM(model="openai/gpt-6-luna", api_key="test_api_key"),
            DocumentDecisionModel(model="typesafe/jev-latest", api_key="test_api_key"),
            DocumentModelGroup(
                models=[
                    DocumentLLM(model="openai/gpt-6-luna", api_key="test_api_key"),
                    DocumentDecisionModel(
                        model="typesafe/jev-latest",
                        api_key="test_api_key",
                        role="other",
                    ),
                ]
            ),
        ]
        with (
            patch.object(litellm, "acompletion", new=api_stub),
            patch.object(litellm, "adecisions", new=api_stub),
        ):
            for model in models:
                for value in (-1, -50):
                    # === Max number of paragraphs ===
                    document = create_document()
                    (aspect,) = document.aspects
                    error = (
                        rf"^`max_paragraphs_to_analyze_per_call` cannot be negative: "
                        rf"got {value}\. Use 0, the default, to set no limit\.$"
                    )
                    with pytest.raises(ValueError, match=error):
                        model.extract_all(
                            document, max_paragraphs_to_analyze_per_call=value
                        )
                    with pytest.raises(ValueError, match=error):
                        model.extract_aspects_from_document(
                            document, max_paragraphs_to_analyze_per_call=value
                        )
                    # The aspect is not extracted yet, which is checked only
                    # after the max number
                    with pytest.raises(ValueError, match=error):
                        model.extract_concepts_from_aspect(
                            aspect, document, max_paragraphs_to_analyze_per_call=value
                        )
                    with pytest.raises(ValueError, match=error):
                        model.extract_concepts_from_document(
                            document, max_paragraphs_to_analyze_per_call=value
                        )

                    # === Max number of images ===
                    error = (
                        rf"^`max_images_to_analyze_per_call` cannot be negative: "
                        rf"got {value}\. Use 0, the default, to set no limit\.$"
                    )
                    with pytest.raises(ValueError, match=error):
                        model.extract_all(
                            document, max_images_to_analyze_per_call=value
                        )
                    with pytest.raises(ValueError, match=error):
                        model.extract_concepts_from_document(
                            document, max_images_to_analyze_per_call=value
                        )

                    # Nothing is extracted, and nothing is marked as processed
                    instances = [aspect, *aspect.concepts, *document.concepts]
                    assert not any(i.extracted_items for i in instances)
                    assert not any(i._is_processed for i in instances)
        # No request is sent
        assert not requests_sent

    def test_error_raised_in_concurrent_call_is_raised_as_it_is(self):
        """
        Tests that an error raised in an extraction call, other than a failure
        of the model that is reported through the result of the call (a failed
        API request, a cut-off response, an output that cannot be used), reaches
        the calling code as it is with concurrency, as it does without it:
        whatever the retries for invalid data are, with the concepts extracted
        in one call and in several calls, whether or not an exception is to be
        raised on an extraction error, and for an LLM, a decision model and
        a model group. Such an error is the one for a prompt that exceeds
        the context window of an LLM, when there is no fallback LLM left to try,
        and any other error.

        With concurrency and several calls, such an error was taken for
        an output of the model that cannot be used: the call was made again,
        or, with no retries for invalid data and no fallback model,
        the extraction failed with an error on invalid JSON, or only warned
        of it.

        The APIs are stubbed, i.e. no cassette is required.
        """
        litellm = llms_module.litellm
        primary_model = "openai/gpt-6-luna"
        fallback_model = "openai/gpt-5.6-luna"
        n_concepts = 4
        get_model_info = litellm.get_model_info
        validate_parsed_llm_output = models_module._validate_parsed_llm_output
        # The models that are given a context window too small for any prompt
        small_context_window_models: set[str] = set()
        requested_models: list[str] = []

        def get_model_info_stub(model: str, *args: Any, **kwargs: Any) -> Any:
            """
            Returns the info of the model, with a context window of 10 tokens
            for a model that is given a small one.
            """
            model_info = dict(get_model_info(model, *args, **kwargs))
            if model in small_context_window_models:
                model_info["max_input_tokens"] = 10
            return model_info

        def respond(request: dict[str, Any]) -> Any:
            """
            Creates the response of the LLM API to the request: an item for
            each concept that the prompt lists.
            """
            prompt = request["messages"][-1]["content"]
            content = [
                {"concept_id": concept_id, "extracted_items": [True]}
                for concept_id in re.findall(r"<concept_id>(C\d+)</concept_id>", prompt)
            ]
            return types.SimpleNamespace(
                choices=[
                    types.SimpleNamespace(
                        message=types.SimpleNamespace(content=json.dumps(content))
                    )
                ],
                usage=types.SimpleNamespace(prompt_tokens=10, completion_tokens=5),
            )

        async def acompletion_stub(**kwargs: Any):
            """
            Simulates the LLM API: records the model of the request, and
            responds to the request.
            """
            requested_models.append(kwargs["model"])
            return respond(kwargs)

        async def adecisions_stub(**kwargs: Any):
            """
            Records a request to a decision model, which is sent where none
            is expected.
            """
            requested_models.append(kwargs["model"])
            raise AssertionError("A request was sent")

        def create_llm(
            max_retries_invalid_data: int, with_fallback: bool = False
        ) -> DocumentLLM:
            """
            Creates an LLM with the given number of retries for invalid data,
            optionally with a fallback LLM.
            """
            llm = DocumentLLM(
                model=primary_model,
                api_key="test_api_key",
                max_retries_invalid_data=max_retries_invalid_data,
            )
            if with_fallback:
                llm.fallback_models = [
                    DocumentLLM(
                        model=fallback_model, api_key="test_api_key", is_fallback=True
                    )
                ]
            return llm

        def create_document(with_text: bool = True) -> Document:
            """
            Creates a document that has a text, or only an image, with concepts
            that both an LLM and a decision model can extract from a text. In
            a model group, half of the concepts are routed to the model with
            the role "other".
            """
            document = (
                Document(raw_text="Services agreement\n\nThe parties agree as follows.")
                if with_text
                else Document(images=[self.test_img_png_invoice])
            )
            document.concepts = [
                BooleanConcept(
                    name=f"Concept {i}",
                    description=f"Topic {i} is covered",
                    model_role="other" if i % 2 else None,
                )
                for i in range(n_concepts)
            ]
            return document

        def get_context_window_error(model: str) -> str:
            """
            Returns the pattern of the error for a prompt that exceeds
            the context window of the model.
            """
            return (
                r"^Input messages contain \d+ tokens, which exceeds the model's "
                rf"maximum input tokens of 10 for model `{re.escape(model)}`\. "
            )

        def check_error_is_raised_as_it_is(
            model: DocumentLLM | DocumentDecisionModel | DocumentModelGroup,
            error: str,
            document_has_text: bool = True,
        ) -> None:
            """
            Checks that the extraction of the concepts fails with the given
            error, which is raised in a call before any request is sent, in
            the same way with and without concurrency: with each concept
            extracted in a call of its own and with all the concepts of a model
            extracted in one call, and whether or not an exception is to be
            raised on an extraction error.
            """
            for raise_exception in (True, False):
                for max_items_per_call in (1, n_concepts):
                    error_messages = []
                    for use_concurrency in (False, True):
                        document = create_document(with_text=document_has_text)
                        requested_models.clear()
                        with pytest.raises(ValueError, match=error) as exc_info:
                            model.extract_concepts_from_document(
                                document,
                                max_items_per_call=max_items_per_call,
                                use_concurrency=use_concurrency,
                                raise_exception_on_extraction_error=raise_exception,
                            )
                        error_messages.append(str(exc_info.value))
                        assert not requested_models
                        assert not any(
                            i.extracted_items or i._is_processed
                            for i in document.concepts
                        )
                    # The same error with and without concurrency
                    assert error_messages[0] == error_messages[1]

        async def check_other_calls_are_stopped(
            llm: DocumentLLM, raise_exception: bool
        ) -> None:
            """
            Extracts the concepts concurrently, each in a call of its own, with
            an error raised when the response for the first concept is
            processed, and checks that the error is raised as it is when
            the other calls are stopped. By the time of the error, the call of
            the second concept is completed, and the requests of the other
            calls are sent and not answered.
            """
            document = create_document()
            failed, completed, *in_flight = document.concepts
            error = RuntimeError("Simulated error")
            requests: list[tuple[str, str]] = []
            cancelled_requests: list[str] = []

            async def answer_in_turn(**kwargs: Any):
                """
                Simulates the LLM API: the request for the second concept is
                answered at once, the request for the first concept when
                the second concept is extracted, and the other requests are
                not answered.
                """
                (name,) = re.findall(
                    r"<concept_name>(Concept \d)</concept_name>",
                    kwargs["messages"][-1]["content"],
                )
                requests.append((kwargs["model"], name))
                if name == failed.name:
                    for _ in range(1000):
                        if completed._is_processed:
                            break
                        await asyncio.sleep(0)
                elif name != completed.name:
                    try:
                        await asyncio.sleep(5)
                    except asyncio.CancelledError:
                        cancelled_requests.append(name)
                        raise
                return respond(kwargs)

            def validate_or_fail(**kwargs: Any) -> Any:
                """
                Fails the processing of the response for the first concept,
                i.e. of the response that is received when the second concept
                is extracted, and validates the response for the second one.
                """
                if completed._is_processed:
                    raise error
                return validate_parsed_llm_output(**kwargs)

            with (
                patch.object(litellm, "acompletion", new=answer_in_turn),
                patch.object(
                    models_module, "_validate_parsed_llm_output", new=validate_or_fail
                ),
                pytest.raises(RuntimeError) as exc_info,
            ):
                await llm.extract_concepts_from_document_async(
                    document,
                    use_concurrency=True,
                    raise_exception_on_extraction_error=raise_exception,
                )
            assert exc_info.value is error
            # The requests in flight are cancelled, and no task is left running
            assert sorted(cancelled_requests) == [i.name for i in in_flight]
            current_task = asyncio.current_task()
            assert not [
                task
                for task in asyncio.all_tasks()
                if task is not current_task and not task.done()
            ]
            # No call is made again, and no fallback LLM is tried
            assert sorted(requests) == [
                (primary_model, i.name) for i in document.concepts
            ]
            # The concept extracted by then keeps its item. The usage counts
            # the request for it, and the request whose response the error was
            # raised for; the requests cancelled in flight are not counted.
            assert [i.value for i in completed.extracted_items] == [True]
            assert not any(
                i.extracted_items or i._is_processed for i in (failed, *in_flight)
            )
            usage = llm.get_usage()[0].usage
            assert (usage.input, usage.output) == (20, 10)
            assert len(usage.calls) == 2

        # Without and with the retries for invalid data
        llms = [create_llm(0), create_llm(3)]
        llms_with_fallback = [
            create_llm(0, with_fallback=True),
            create_llm(3, with_fallback=True),
        ]
        decision_model = DocumentDecisionModel(
            model="typesafe/jev-latest", api_key="test_api_key"
        )
        model_group = DocumentModelGroup(
            models=[
                create_llm(0),
                DocumentDecisionModel(
                    model="typesafe/jev-latest", api_key="test_api_key", role="other"
                ),
            ]
        )
        with (
            patch.object(litellm, "acompletion", new=acompletion_stub),
            patch.object(litellm, "adecisions", new=adecisions_stub),
            patch.object(litellm, "get_model_info", new=get_model_info_stub),
        ):
            # === The prompt exceeds the context window of the LLM ===
            # No fallback LLM: the error of the LLM is raised
            small_context_window_models.add(primary_model)
            for llm in llms:
                check_error_is_raised_as_it_is(
                    llm, error=get_context_window_error(primary_model)
                )
            # The error names the concepts of its call in a note, as the error of
            # a failed request does, and its message has no names
            for max_items_per_call, concept_names in (
                (1, ["Concept 0"]),
                (n_concepts, [f"Concept {i}" for i in range(n_concepts)]),
            ):
                with pytest.raises(ValueError) as exc_info:
                    llms[0].extract_concepts_from_document(
                        create_document(), max_items_per_call=max_items_per_call
                    )
                assert exc_info.value.__notes__ == [f"Failed concepts: {concept_names}"]
                assert "Concept" not in str(exc_info.value)
            # A call that fails in this way is not made again: with concurrency,
            # each call is recorded once at most, as unfinished
            llm = llms[1]
            llm.reset_usage_and_cost()
            with pytest.raises(ValueError):
                llm.extract_concepts_from_document(
                    create_document(), use_concurrency=True
                )
            calls = llm.get_usage()[0].usage.calls
            assert 1 <= len(calls) <= n_concepts
            assert all(call.timestamp_received is None for call in calls)

            # A fallback LLM with a larger context window takes over
            for llm in llms_with_fallback:
                for max_items_per_call in (1, n_concepts):
                    for use_concurrency in (False, True):
                        document = create_document()
                        requested_models.clear()
                        llm.extract_concepts_from_document(
                            document,
                            max_items_per_call=max_items_per_call,
                            use_concurrency=use_concurrency,
                        )
                        # A request for each call, to the fallback LLM only
                        assert requested_models == [fallback_model] * (
                            n_concepts // max_items_per_call
                        )
                        assert all(i.extracted_items for i in document.concepts)
            # The error logged for the prompt that is not sent names the concepts
            with patch.object(logger, "error") as log_error:
                llms_with_fallback[0].extract_concepts_from_document(
                    create_document(), max_items_per_call=1
                )
            not_sent = [
                call.args[0]
                for call in log_error.call_args_list
                if call.args[0].startswith("The request is not sent to the LLM: ")
            ]
            assert [error.rpartition(" Failed ")[2] for error in not_sent] == [
                f"concepts: ['Concept {i}']" for i in range(n_concepts)
            ]

            # A fallback LLM whose context window is too small as well:
            # the error of the fallback LLM, the last one to try, is raised
            small_context_window_models.add(fallback_model)
            for llm in llms_with_fallback:
                check_error_is_raised_as_it_is(
                    llm, error=get_context_window_error(fallback_model)
                )
            small_context_window_models.clear()

            # === The document has no text to extract the concepts from ===
            # The error is raised in each call, by a model of any kind
            for model in [*llms, decision_model, model_group]:
                check_error_is_raised_as_it_is(
                    model,
                    error=r"^Document lacks text or paragraphs for concept "
                    r"extraction\.$",
                    document_has_text=False,
                )

            # === An error of another type, raised when a response is processed ===
            for llm in [*llms, llms_with_fallback[0]]:
                for raise_exception in (True, False):
                    llm.reset_usage_and_cost()
                    asyncio.run(check_other_calls_are_stopped(llm, raise_exception))

    def test_failed_concurrent_call_stops_other_calls(self):
        """
        Tests that, with concurrency, a call that fails the extraction stops
        the other calls of the same model before its error is raised, as an error
        that is not a failure of the model does: the requests in flight are
        cancelled, no request is sent afterwards, no task is left running, and
        the items and the usage of the calls completed by then are kept. Such
        a call is one whose API request fails, or whose response is cut off at
        the max output tokens, with no fallback model left to try, among
        the first calls and among the calls made again, for an LLM, a decision
        model and in a model group. The same applies to a call whose data is
        invalid and that is not made again: a call made again whose data is still
        invalid after the last retry, and a call of a model that has no retries
        for invalid data and no fallback model, i.e. of an LLM or a decision model
        with ``max_retries_invalid_data=0``.

        A failure that does not fail the extraction changes nothing: the other
        calls go on when a fallback model is yet to be tried, and when
        the failure is only warned of.

        The other calls were completed, and the requests not yet sent were
        sent, before the error of such a call was raised.

        The APIs are stubbed, i.e. no cassette is required.
        """
        # The types of the responses of litellm to a decision model, which only
        # this test of the module builds
        from litellm.types import decisions as decision_types

        litellm = llms_module.litellm
        primary_model = "openai/gpt-6-luna"
        fallback_model = "openai/gpt-5.6-luna"
        decision_model = "typesafe/jev-latest"
        concept_names = [f"Concept {i}" for i in range(4)]
        invalid_answer = "<<<not-json>>>"
        cut_off_answer = '[{"concept_id": "C0", "extracted_items": [tr'
        api_error = litellm.AuthenticationError(
            message="Simulated API error", model=primary_model, llm_provider="openai"
        )
        # The outcome of a request that is not answered, i.e. stays in flight
        in_flight = object()
        # The outcomes of the requests to a model for a concept, in turn, by
        # the model and the name of the concept: an error to raise, a text for
        # the LLM to return, or a request in flight, optionally with a condition
        # that the request waits for. A request with no outcome set is answered
        # at once, with an item for the concept.
        outcomes: dict[tuple[str, str], list[Any]] = {}
        # The requests sent, answered, failed and cancelled in flight, each as
        # the model and the name of the concept
        requests: list[tuple[str, str]] = []
        responses: list[tuple[str, str]] = []
        failed_requests: list[tuple[str, str]] = []
        cancelled_requests: list[tuple[str, str]] = []

        async def send_request(model: str, text: str) -> Any:
            """
            Records the request of the model for the concept that the text names,
            and gives its outcome, when the condition of the outcome is met:
            raises the error, or returns the text to answer with, or None for
            the answer with an item. A request in flight is answered only if it
            is not cancelled within five seconds.
            """
            (name,) = set(re.findall(r"Concept \d", text))
            request = (model, name)
            requests.append(request)
            outcome = outcomes[request].pop(0) if outcomes.get(request) else None
            if isinstance(outcome, tuple):
                condition, outcome = outcome
                for _ in range(1000):
                    if condition():
                        break
                    await asyncio.sleep(0)
            if outcome is in_flight:
                try:
                    await asyncio.sleep(5)
                except asyncio.CancelledError:
                    cancelled_requests.append(request)
                    raise
                outcome = None
            if isinstance(outcome, Exception):
                failed_requests.append(request)
                raise outcome
            responses.append(request)
            return outcome

        async def acompletion_stub(**kwargs: Any):
            """
            Simulates the LLM API. A response uses 10 input tokens, and is cut
            off if its text is the cut-off answer.
            """
            content = await send_request(
                kwargs["model"], kwargs["messages"][-1]["content"]
            )
            if content is None:
                content = json.dumps([{"concept_id": "C0", "extracted_items": [True]}])
            return types.SimpleNamespace(
                choices=[
                    types.SimpleNamespace(
                        message=types.SimpleNamespace(content=content),
                        finish_reason="length" if content == cut_off_answer else "stop",
                    )
                ],
                usage=types.SimpleNamespace(prompt_tokens=10, completion_tokens=5),
            )

        async def adecisions_stub(**kwargs: Any):
            """
            Simulates the API of the decision model, which answers "yes" to
            the question of the request, or gives no answer to it if the outcome
            of the request is the invalid answer. A response uses 10 input
            tokens.
            """
            (question,) = kwargs["questions"]
            outcome = await send_request(kwargs["model"], question["instructions"])
            return decision_types.OpenAIDecisionResponse(
                model="jev-1.13.0",
                answers=(
                    ()
                    if outcome == invalid_answer
                    else (
                        decision_types.OpenAIPredicateAnswer(
                            name=question["name"], probability=0.9
                        ),
                    )
                ),
                usage=decision_types.OpenAIDecisionUsage(
                    input_tokens=10,
                    output_tokens=0,
                    total_tokens=10,
                    input_tokens_details=decision_types.OpenAIDecisionInputTokensDetails(
                        cached_tokens=0, cache_write_tokens=0
                    ),
                ),
            )

        def create_llm(with_fallback: bool = False, **kwargs: Any) -> DocumentLLM:
            """
            Creates an LLM, optionally with a fallback LLM.
            """
            llm = DocumentLLM(model=primary_model, api_key="test_api_key", **kwargs)
            if with_fallback:
                llm.fallback_models = [
                    DocumentLLM(
                        model=fallback_model, api_key="test_api_key", is_fallback=True
                    )
                ]
            return llm

        def create_decision_model(**kwargs: Any) -> DocumentDecisionModel:
            """
            Creates a decision model.
            """
            return DocumentDecisionModel(
                model=decision_model, api_key="test_api_key", **kwargs
            )

        def create_document() -> Document:
            """
            Creates a document of two paragraphs with four concepts that both
            an LLM and a decision model can extract. In a model group, each second
            concept is routed to the model with the role "other".
            """
            document = Document(
                raw_text="Services agreement\n\nThe parties agree as follows."
            )
            document.concepts = [
                BooleanConcept(
                    name=name,
                    description=f"Topic {i} is covered",
                    model_role="other" if i % 2 else None,
                )
                for i, name in enumerate(concept_names)
            ]
            return document

        def set_outcomes(request_outcomes: dict[tuple[str, str], list[Any]]) -> None:
            """
            Sets the outcomes of the requests to a model for a concept, and
            resets the records.
            """
            outcomes.clear()
            outcomes.update(request_outcomes)
            for record in (requests, responses, failed_requests, cancelled_requests):
                record.clear()

        async def extract(
            model: DocumentLLM | DocumentDecisionModel | DocumentModelGroup,
            document: Document,
            **kwargs: Any,
        ) -> Exception | None:
            """
            Extracts the concepts of the document concurrently, each in a call
            of its own, and returns the error raised, if any. Checks that
            the extraction leaves no task running, i.e. that nothing is sent
            after it.
            """
            tasks_before = asyncio.all_tasks()
            error = None
            try:
                await model.extract_concepts_from_document_async(
                    document, use_concurrency=True, **kwargs
                )
            except Exception as e:  # noqa: BLE001 - the error is returned to the test
                error = e
            assert not [
                task for task in asyncio.all_tasks() - tasks_before if not task.done()
            ]
            return error

        def check_outcome(
            model: DocumentLLM | DocumentDecisionModel | DocumentModelGroup,
            document: Document,
            expected_requests: list[tuple[str, str]],
            cancelled: list[tuple[str, str]],
            extracted: list[str],
        ) -> None:
            """
            Checks the requests sent, the requests cancelled in flight, and
            the concepts extracted, by their names. Checks that the usage recorded
            for the model, with its fallback models, or for the models of
            the group, is that of the requests completed: each request that got
            a response with its tokens, and each request that failed as a call
            without a response. A request cancelled in flight is not recorded.
            """
            assert sorted(requests) == sorted(expected_requests)
            assert sorted(cancelled_requests) == sorted(cancelled)
            for concept in document.concepts:
                is_extracted = concept.name in extracted
                assert bool(concept.extracted_items) == is_extracted
                assert concept._is_processed == is_extracted
            for usage_info in model.get_usage():
                usage = usage_info.usage
                n_responses = [m for m, _ in responses].count(usage_info.model)
                n_failed = [m for m, _ in failed_requests].count(usage_info.model)
                assert usage.input == 10 * n_responses
                assert len(usage.calls) == n_responses + n_failed
                assert [
                    call.timestamp_received is not None for call in usage.calls
                ].count(True) == n_responses

        with (
            patch.object(litellm, "acompletion", new=acompletion_stub),
            patch.object(litellm, "adecisions", new=adecisions_stub),
        ):
            # === A failed API request and a cut-off response of an LLM ===
            # Each call takes two requests, one for each paragraph. The request for
            # the first concept fails, or is answered with a cut-off response,
            # when the call of the second concept is completed. By then, the LLM
            # returned invalid data for the third concept, and the first request
            # for the fourth concept is in flight.
            for failure, error_message in [
                (api_error, r"^Exception occurred while calling LLM API"),
                (cut_off_answer, r"was cut off at the max output tokens"),
            ]:
                llm = create_llm()
                document = create_document()
                failed, completed, invalid, unanswered = concept_names
                set_outcomes(
                    {
                        (primary_model, failed): [
                            (
                                lambda c=document.concepts[1]: c._is_processed,
                                failure,
                            )
                        ],
                        (primary_model, invalid): [invalid_answer],
                        (primary_model, unanswered): [in_flight],
                    }
                )
                error = asyncio.run(
                    extract(llm, document, max_paragraphs_to_analyze_per_call=1)
                )
                # The error is the one that such a failure raises
                assert isinstance(error, ModelAPIError)
                assert re.search(error_message, str(error))
                if failure is api_error:
                    assert error.original_error is api_error
                    assert error.retry_count == 0
                # The request in flight is cancelled, and no request is sent
                # afterwards: neither the second request for the fourth concept,
                # nor the request for the third concept again
                check_outcome(
                    llm,
                    document,
                    expected_requests=[
                        (primary_model, failed),
                        (primary_model, completed),
                        (primary_model, completed),
                        (primary_model, invalid),
                        (primary_model, unanswered),
                    ],
                    cancelled=[(primary_model, unanswered)],
                    extracted=[completed],
                )

            # === A failed API request of a decision model ===
            # The request for the first concept fails when the call of the second
            # concept is completed, with the other requests in flight
            model = create_decision_model()
            document = create_document()
            failed, completed, *unanswered_concepts = concept_names
            set_outcomes(
                {
                    (decision_model, failed): [
                        (lambda c=document.concepts[1]: c._is_processed, api_error)
                    ],
                    **{(decision_model, i): [in_flight] for i in unanswered_concepts},
                }
            )
            error = asyncio.run(extract(model, document))
            assert isinstance(error, ModelAPIError)
            assert re.search(
                r"^Exception occurred while calling decision model API", str(error)
            )
            assert error.original_error is api_error
            assert error.retry_count == 0
            check_outcome(
                model,
                document,
                expected_requests=[(decision_model, i) for i in concept_names],
                cancelled=[(decision_model, i) for i in unanswered_concepts],
                extracted=[completed],
            )

            # === A call made again: the fallback LLM fails as well ===
            # The requests of the LLM for the first two concepts fail. The request
            # of the fallback LLM for the first concept fails when its request
            # for the second concept is in flight.
            llm = create_llm(with_fallback=True)
            document = create_document()
            failed, unanswered, *completed_concepts = concept_names
            set_outcomes(
                {
                    (primary_model, failed): [api_error],
                    (primary_model, unanswered): [api_error],
                    (fallback_model, failed): [
                        (lambda: (fallback_model, unanswered) in requests, api_error)
                    ],
                    (fallback_model, unanswered): [in_flight],
                }
            )
            error = asyncio.run(extract(llm, document))
            assert isinstance(error, ModelAPIError)
            assert error.original_error is api_error
            check_outcome(
                llm,
                document,
                expected_requests=[
                    *((primary_model, i) for i in concept_names),
                    (fallback_model, failed),
                    (fallback_model, unanswered),
                ],
                cancelled=[(fallback_model, unanswered)],
                extracted=completed_concepts,
            )

            # === A call made again: the data is still invalid after the last retry ===
            # The LLM returns invalid data for the first two concepts. Requested
            # again, it returns invalid data for the first concept when
            # the request sent again for the second concept is in flight.
            llm = create_llm(max_retries_invalid_data=1)
            document = create_document()
            failed, unanswered, *completed_concepts = concept_names
            set_outcomes(
                {
                    (primary_model, failed): [
                        invalid_answer,
                        (
                            lambda: requests.count((primary_model, unanswered)) == 2,
                            invalid_answer,
                        ),
                    ],
                    (primary_model, unanswered): [invalid_answer, in_flight],
                }
            )
            error = asyncio.run(extract(llm, document))
            assert isinstance(error, ModelExtractionError)
            assert "invalid data" in str(error)
            assert error.retry_count == 1
            check_outcome(
                llm,
                document,
                expected_requests=[
                    *((primary_model, i) for i in concept_names),
                    (primary_model, failed),
                    (primary_model, unanswered),
                ],
                cancelled=[(primary_model, unanswered)],
                extracted=completed_concepts,
            )

            # === Invalid data, and the call is not made again ===
            # The model has no retries for invalid data and no fallback model. It
            # returns invalid data for the first concept when the call of
            # the second concept is completed, with the other requests in flight.
            for create_model, model_name, error_message in [
                (
                    lambda: create_llm(max_retries_invalid_data=0),
                    primary_model,
                    "invalid data returned by LLM",
                ),
                (
                    lambda: create_decision_model(max_retries_invalid_data=0),
                    decision_model,
                    "an invalid response returned by decision model",
                ),
            ]:
                failed, completed, *unanswered_concepts = concept_names
                # Without concurrency, the error is raised for the first call
                model = create_model()
                set_outcomes({(model_name, failed): [invalid_answer]})
                with pytest.raises(ModelExtractionError) as exc_info:
                    model.extract_concepts_from_document(
                        create_document(), max_items_per_call=1
                    )
                assert requests == [(model_name, failed)]

                model = create_model()
                document = create_document()
                set_outcomes(
                    {
                        (model_name, failed): [
                            (
                                lambda c=document.concepts[1]: c._is_processed,
                                invalid_answer,
                            )
                        ],
                        **{(model_name, i): [in_flight] for i in unanswered_concepts},
                    }
                )
                error = asyncio.run(extract(model, document))
                # The error is the one raised without concurrency
                assert isinstance(error, ModelExtractionError)
                assert error_message in str(error)
                assert str(error) == str(exc_info.value)
                assert error.retry_count == 0
                check_outcome(
                    model,
                    document,
                    expected_requests=[(model_name, i) for i in concept_names],
                    cancelled=[(model_name, i) for i in unanswered_concepts],
                    extracted=[completed],
                )

            # === A model group ===
            # The request of the LLM for its first concept fails when its request
            # for its other concept, and the requests of the decision model, are
            # in flight: the other call of the LLM is stopped, as the calls of
            # the decision model are
            group = DocumentModelGroup(
                models=[create_llm(), create_decision_model(role="other")]
            )
            document = create_document()
            failed_request, *unanswered_requests = [
                (decision_model if concept.model_role else primary_model, concept.name)
                for concept in document.concepts
            ]
            set_outcomes(
                {
                    failed_request: [(lambda: len(requests) == 4, api_error)],
                    **{request: [in_flight] for request in unanswered_requests},
                }
            )
            error = asyncio.run(extract(group, document))
            assert isinstance(error, ModelAPIError)
            assert error.original_error is api_error
            check_outcome(
                group,
                document,
                expected_requests=[failed_request, *unanswered_requests],
                cancelled=unanswered_requests,
                extracted=[],
            )

            # === A failure that does not fail the extraction ===
            # The request of the LLM for the first concept fails when the other
            # requests are in flight, and they are answered afterwards
            for with_fallback in (True, False):
                llm = create_llm(with_fallback=with_fallback)
                document = create_document()
                failed, *other_concepts = concept_names
                set_outcomes(
                    {
                        (primary_model, failed): [
                            (lambda: len(requests) == 4, api_error)
                        ],
                        **{
                            (primary_model, i): [(lambda: bool(failed_requests), None)]
                            for i in other_concepts
                        },
                    }
                )
                if with_fallback:
                    # The fallback LLM is tried for the first concept
                    error = asyncio.run(extract(llm, document))
                else:
                    # A warning is logged for the first concept
                    with patch.object(
                        logger, "warning", wraps=logger.warning
                    ) as log_warning:
                        error = asyncio.run(
                            extract(
                                llm, document, raise_exception_on_extraction_error=False
                            )
                        )
                    assert any(
                        "Exception occurred while calling LLM API" in str(call.args[0])
                        for call in log_warning.call_args_list
                    )
                assert error is None
                check_outcome(
                    llm,
                    document,
                    expected_requests=[
                        *((primary_model, i) for i in concept_names),
                        *([(fallback_model, failed)] if with_fallback else []),
                    ],
                    cancelled=[],
                    extracted=concept_names if with_fallback else other_concepts,
                )

            # The same for invalid data that an LLM without retries for it returns
            # for the first concept: the other requests are answered after it
            for with_fallback in (True, False):
                llm = create_llm(
                    with_fallback=with_fallback, max_retries_invalid_data=0
                )
                document = create_document()
                failed, *other_concepts = concept_names
                set_outcomes(
                    {
                        (primary_model, failed): [
                            (lambda: len(requests) == 4, invalid_answer)
                        ],
                        **{
                            (primary_model, i): [(lambda: bool(responses), None)]
                            for i in other_concepts
                        },
                    }
                )
                if with_fallback:
                    # The fallback LLM is tried for the first concept
                    error = asyncio.run(extract(llm, document))
                else:
                    # A warning is logged for the first concept
                    with patch.object(
                        logger, "warning", wraps=logger.warning
                    ) as log_warning:
                        error = asyncio.run(
                            extract(
                                llm, document, raise_exception_on_extraction_error=False
                            )
                        )
                    assert any(
                        re.search(
                            r"invalid data.*\(0 retries\)\. If you want to raise",
                            str(call.args[0]),
                        )
                        for call in log_warning.call_args_list
                    )
                assert error is None
                check_outcome(
                    llm,
                    document,
                    expected_requests=[
                        *((primary_model, i) for i in concept_names),
                        *([(fallback_model, failed)] if with_fallback else []),
                    ],
                    cancelled=[],
                    extracted=concept_names if with_fallback else other_concepts,
                )

    def test_log_of_failed_call_tells_what_happened(self):
        """
        Tests that the log of an extraction tells what happened to a call that
        failed, for aspects and for concepts, with and without concurrency, for
        an LLM and a decision model, each with a fallback model of either kind:

        - a call is logged as one whose LLM returned invalid data only when
          the LLM returned a response that cannot be used;
        - a call is logged as retried for invalid data only when it is made again
          with the model that returned invalid data for it, numbered among
          the retries of that model;
        - the fallback model to be tried is not announced as an LLM, which
          a fallback decision model is not.

        A prompt that exceeds the context window of the LLM, and a failed API
        request, were also logged as an LLM that returned invalid data, when
        a fallback model was yet to be tried or a warning was issued instead of
        an exception, although the LLM returned nothing. A response cut off at
        the max output tokens was also logged as a JSON that failed
        the validation. The first call of a fallback model was logged as a retry
        for the invalid output of that model, whatever the failure it was tried
        for. A request that still failed for its params after they were dropped
        was not logged as failed.

        The APIs are stubbed, i.e. no cassette is required.
        """
        import logging as stdlib_logging

        # The types of the responses of litellm to a decision model
        from litellm.types import decisions as decision_types

        litellm = llms_module.litellm
        primary_model = "openai/gpt-6-luna"
        fallback_model = "openai/gpt-5.6-luna"
        decision_model = "typesafe/jev-latest"
        fallback_decision_model = "typesafe/jev-1.13.0"
        n_instances = 2
        invalid_answer = "<<<not-json>>>"
        cut_off_answer = '[{"concept_id": "C0", "extracted_items": [tr'
        api_error = litellm.AuthenticationError(
            message="Simulated API error", model=primary_model, llm_provider="openai"
        )
        unsupported_params_error = litellm.UnsupportedParamsError(
            message="Simulated error", model=primary_model, llm_provider="openai"
        )
        get_model_info = litellm.get_model_info
        # Whether the LLM is given a context window too small for any prompt
        small_context_window: list[bool] = [False]
        # The outcomes of the requests that a model is sent for an aspect or
        # a concept, in turn, by the model: an error to raise, or a text for
        # the model to return. A request with no outcome set is answered with
        # an item for the aspect or the concept.
        outcomes: dict[str, list[Any]] = {}
        # The number of the requests sent, by the model and the name of the aspect
        # or the concept
        n_requests: dict[tuple[str, str], int] = {}

        @contextmanager
        def capture_logs():
            """
            Captures the lines logged for the calls of an extraction, i.e. at
            the INFO, WARNING and ERROR levels, each as its level and its message.
            """
            captured_logs: list[str] = []

            class CaptureHandler(stdlib_logging.Handler):
                """
                Handler to capture log messages for testing.
                """

                def emit(self, record):
                    """
                    Adds the level and the message of the record to the captured ones.
                    """
                    if record.levelname in ("INFO", "WARNING", "ERROR"):
                        captured_logs.append(
                            f"{record.levelname}: {record.getMessage()}"
                        )

            capture_handler = CaptureHandler()
            capture_handler.setLevel(stdlib_logging.INFO)
            logger.addHandler(capture_handler)
            try:
                yield captured_logs
            finally:
                logger.removeHandler(capture_handler)

        def get_model_info_stub(model: str, *args: Any, **kwargs: Any) -> Any:
            """
            Returns the info of the model, with a context window of 10 tokens
            for the LLM when it is given a small one.
            """
            model_info = dict(get_model_info(model, *args, **kwargs))
            if model == primary_model and small_context_window[0]:
                model_info["max_input_tokens"] = 10
            return model_info

        def get_outcome(model: str, text: str) -> Any:
            """
            Gives the outcome of the next request of the model for the aspect or
            the concept that the text names: raises the error, or returns
            the text to answer with, or None for the answer with an item.
            """
            (name,) = set(re.findall(r"Topic \d", text))
            position = n_requests.get((model, name), 0)
            n_requests[(model, name)] = position + 1
            model_outcomes = outcomes.get(model, [])
            outcome = (
                model_outcomes[position] if position < len(model_outcomes) else None
            )
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        async def acompletion_stub(**kwargs: Any):
            """
            Simulates the LLM API. A response is cut off if its text is
            the cut-off answer.
            """
            prompt = kwargs["messages"][-1]["content"]
            content = get_outcome(kwargs["model"], prompt)
            if content is None:
                content = json.dumps(
                    [{"concept_id": "C0", "extracted_items": [True]}]
                    if re.search(r"<concept_id>C0</concept_id>", prompt)
                    else [{"aspect_id": "A0", "paragraph_ids": ["P0"]}]
                )
            return types.SimpleNamespace(
                choices=[
                    types.SimpleNamespace(
                        message=types.SimpleNamespace(content=content),
                        finish_reason="length" if content == cut_off_answer else "stop",
                    )
                ],
                usage=types.SimpleNamespace(prompt_tokens=10, completion_tokens=5),
            )

        async def adecisions_stub(**kwargs: Any):
            """
            Simulates the API of the decision model, which answers "yes" to
            the question of the request, or gives no answer to it if the outcome
            of the request is the invalid answer.
            """
            (question,) = kwargs["questions"]
            outcome = get_outcome(kwargs["model"], question["instructions"])
            return decision_types.OpenAIDecisionResponse(
                model="jev-1.13.0",
                answers=(
                    ()
                    if outcome == invalid_answer
                    else (
                        decision_types.OpenAIPredicateAnswer(
                            name=question["name"], probability=0.9
                        ),
                    )
                ),
                usage=decision_types.OpenAIDecisionUsage(
                    input_tokens=10,
                    output_tokens=0,
                    total_tokens=10,
                    input_tokens_details=decision_types.OpenAIDecisionInputTokensDetails(
                        cached_tokens=0, cache_write_tokens=0
                    ),
                ),
            )

        def create_model(
            model: str, **kwargs: Any
        ) -> DocumentLLM | DocumentDecisionModel:
            """
            Creates an LLM or a decision model, by the provider of the model.
            """
            model_class = (
                DocumentDecisionModel if model.startswith("typesafe/") else DocumentLLM
            )
            return model_class(model=model, api_key="test_api_key", **kwargs)

        def create_document(instance_type: str) -> Document:
            """
            Creates a document of one paragraph with two aspects, or with two
            concepts, that both an LLM and a decision model can extract.
            """
            document = Document(raw_text="The parties agree as follows.")
            if instance_type == "aspect":
                document.aspects = [
                    Aspect(name=f"Topic {i}", description=f"Clauses on Topic {i}")
                    for i in range(n_instances)
                ]
            else:
                document.concepts = [
                    BooleanConcept(
                        name=f"Topic {i}", description=f"Topic {i} is covered"
                    )
                    for i in range(n_instances)
                ]
            return document

        def check_log(
            models: list[str],
            expected_log: list[str],
            request_outcomes: dict[str, list[Any]] | None = None,
            with_small_context_window: bool = False,
            raise_exception: bool = True,
            extracted: bool = True,
            **model_kwargs: Any,
        ) -> None:
            """
            Extracts the aspects, and the concepts, of a document with the first
            of the models, which has the other ones as its fallback models, each
            aspect or concept in a call of its own, without and with concurrency.
            Checks that each call is logged with the expected lines, and that
            nothing else is logged. A line is expected by its level and
            the beginning of its message, with the type of what is extracted
            in place of ``{type}``. The events of the calls are logged only,
            i.e. no warning of ContextGem is issued for them.
            """
            for instance_type in ("aspect", "concept"):
                expected = [line.format(type=instance_type) for line in expected_log]
                for use_concurrency in (False, True):
                    outcomes.clear()
                    outcomes.update(request_outcomes or {})
                    n_requests.clear()
                    small_context_window[0] = with_small_context_window
                    model = create_model(models[0], **model_kwargs)
                    model.fallback_models = [
                        create_model(fallback, is_fallback=True)
                        for fallback in models[1:]
                    ]
                    document = create_document(instance_type)
                    extract = (
                        model.extract_aspects_from_document
                        if instance_type == "aspect"
                        else model.extract_concepts_from_document
                    )
                    extraction_kwargs: dict[str, Any] = {
                        "max_items_per_call": 1,
                        "use_concurrency": use_concurrency,
                        "raise_exception_on_extraction_error": raise_exception,
                    }
                    with (
                        capture_logs() as captured_logs,
                        warnings.catch_warnings(record=True) as caught_warnings,
                    ):
                        warnings.simplefilter("always")
                        extract(document, **extraction_kwargs)
                    assert not [
                        caught_warning
                        for caught_warning in caught_warnings
                        if issubclass(caught_warning.category, ContextGemWarning)
                    ]
                    # Each line logged, as the expected line it begins with, if any
                    logged = [
                        next(
                            (
                                line
                                for line in sorted(expected, key=len, reverse=True)
                                if captured_line.startswith(line)
                            ),
                            captured_line,
                        )
                        for captured_line in captured_logs
                    ]
                    # The lines of each call, and no other lines. The calls are
                    # logged one after another without concurrency.
                    if use_concurrency:
                        assert sorted(logged) == sorted(expected * n_instances), (
                            captured_logs
                        )
                    else:
                        assert logged == expected * n_instances, captured_logs
                    instances = (
                        document.aspects
                        if instance_type == "aspect"
                        else document.concepts
                    )
                    assert all(bool(i.extracted_items) == extracted for i in instances)

        # The lines logged for the failures, and for what follows them
        prompt_not_sent = "ERROR: The request is not sent to the LLM: Input messages "
        llm_api_error = "Exception occurred while calling LLM API: litellm.Auth"
        cut_off_response = (
            f"ERROR: The response of LLM `{primary_model}` was cut off at the max "
            f"output tokens"
        )
        # ... and the warning that the call failed, when no exception is raised
        cut_off_warning = (
            f"WARNING: The response of LLM `{primary_model}` was cut off at the "
            f"max output tokens"
        )
        # An LLM that returned a response that is not a valid JSON
        not_valid_json = [
            (
                "ERROR: LLM output is not JSON: it cannot be parsed as a JSON array "
                "or object"
            ),
            "ERROR: LLM returned invalid data for {type}s",
        ]
        fallback_pending = "INFO: The call will be retried with a fallback model."
        trying_fallback_llm = f"INFO: Trying with fallback LLM {fallback_model} (1/1)"
        trying_fallback_decision_model = (
            f"INFO: Trying with fallback decision model {fallback_decision_model} (1/1)"
        )

        with (
            patch.object(litellm, "acompletion", new=acompletion_stub),
            patch.object(litellm, "adecisions", new=adecisions_stub),
            patch.object(litellm, "get_model_info", new=get_model_info_stub),
        ):
            # === The prompt exceeds the context window of the LLM ===
            # No request is sent, i.e. the LLM returns nothing, and the fallback
            # model is called for the first time
            for fallback, trying_fallback in [
                (fallback_model, trying_fallback_llm),
                (fallback_decision_model, trying_fallback_decision_model),
            ]:
                check_log(
                    [primary_model, fallback],
                    [prompt_not_sent, fallback_pending, trying_fallback],
                    with_small_context_window=True,
                )

            # === The API request of the LLM fails ===
            for fallback, trying_fallback in [
                (fallback_model, trying_fallback_llm),
                (fallback_decision_model, trying_fallback_decision_model),
            ]:
                check_log(
                    [primary_model, fallback],
                    [f"ERROR: {llm_api_error}", fallback_pending, trying_fallback],
                    request_outcomes={primary_model: [api_error]},
                )
            # The request of the fallback LLM fails too, and a warning is logged
            check_log(
                [primary_model, fallback_model],
                [
                    f"ERROR: {llm_api_error}",
                    fallback_pending,
                    trying_fallback_llm,
                    f"ERROR: {llm_api_error}",
                    f"WARNING: {llm_api_error}",
                ],
                request_outcomes={
                    primary_model: [api_error],
                    fallback_model: [api_error],
                },
                raise_exception=False,
                extracted=False,
            )
            # No fallback model, and a warning is logged
            check_log(
                [primary_model],
                [f"ERROR: {llm_api_error}", f"WARNING: {llm_api_error}"],
                request_outcomes={primary_model: [api_error]},
                raise_exception=False,
                extracted=False,
            )
            # The params of the request are not supported for the model, and
            # the request fails for them also when it is sent without them
            check_log(
                [primary_model, fallback_model],
                [
                    (
                        f"WARNING: The request to LLM `{primary_model}` has params that "
                        f"are not supported for the model, and is sent without them: "
                    ),
                    (
                        "ERROR: Exception occurred while calling LLM API with "
                        "drop_params=True: "
                    ),
                    fallback_pending,
                    trying_fallback_llm,
                ],
                request_outcomes={primary_model: [unsupported_params_error] * 2},
            )

            # === The response of the LLM is cut off at the max output tokens ===
            check_log(
                [primary_model, fallback_model],
                [cut_off_response, fallback_pending, trying_fallback_llm],
                request_outcomes={primary_model: [cut_off_answer]},
            )
            # No fallback model, and a warning is logged
            check_log(
                [primary_model],
                [cut_off_response, cut_off_warning],
                request_outcomes={primary_model: [cut_off_answer]},
                raise_exception=False,
                extracted=False,
            )

            # === The LLM returns invalid data ===
            # The call is made again twice with the LLM, and then with
            # the fallback LLM, which returns invalid data for its first call,
            # i.e. is called again: its first retry of the three it has by
            # default, after its first call, as a primary LLM has
            check_log(
                [primary_model, fallback_model],
                [
                    *not_valid_json,
                    "INFO: Retrying {type}s with invalid data (1/2)",
                    *not_valid_json,
                    "INFO: Retrying {type}s with invalid data (2/2)",
                    *not_valid_json,
                    trying_fallback_llm,
                    *not_valid_json,
                    "INFO: Retrying {type}s with invalid data (1/3)",
                ],
                request_outcomes={
                    primary_model: [invalid_answer] * 3,
                    fallback_model: [invalid_answer],
                },
                max_retries_invalid_data=2,
            )
            # The call is not made again with the LLM, and the fallback decision
            # model, which did not return an invalid response, is called once
            check_log(
                [primary_model, fallback_decision_model],
                [*not_valid_json, trying_fallback_decision_model],
                request_outcomes={primary_model: [invalid_answer]},
                max_retries_invalid_data=0,
            )

            # === A decision model ===
            # Its API request fails, and the fallback LLM is called for the first
            # time, i.e. not for a JSON that is not valid
            check_log(
                [decision_model, fallback_model],
                [
                    "ERROR: Exception occurred while calling decision model API: ",
                    fallback_pending,
                    trying_fallback_llm,
                ],
                request_outcomes={decision_model: [api_error]},
            )
            # It returns an invalid response, and the call is made again with it,
            # by default up to three times, as with an LLM
            invalid_decision_response = (
                "ERROR: Decision model `"
                + decision_model
                + "` returned an invalid response for {type} `Topic "
            )
            check_log(
                [decision_model, fallback_decision_model],
                [
                    invalid_decision_response,
                    "INFO: Retrying {type}s with an invalid response (1/3)",
                ],
                request_outcomes={decision_model: [invalid_answer]},
            )
            # The response is still invalid after its retries, and the fallback
            # decision model is called
            check_log(
                [decision_model, fallback_decision_model],
                [
                    invalid_decision_response,
                    "INFO: Retrying {type}s with an invalid response (1/1)",
                    invalid_decision_response,
                    trying_fallback_decision_model,
                ],
                request_outcomes={decision_model: [invalid_answer] * 2},
                max_retries_invalid_data=1,
            )

    def test_fallback_model_has_its_own_retries_for_invalid_data(self):
        """
        Tests that a fallback model that returns invalid data during extraction is
        called as a primary model with the same setting is: once, and then again
        as many times as it has retries for invalid data, i.e. up to
        ``1 + max_retries_invalid_data`` times, a fallback LLM as a fallback
        decision model. Also tests that the number of retries
        reported when the data stays invalid, in ``ModelExtractionError`` and in
        the warning issued instead of it, is the number of times that the model
        the report is for, i.e. the last one tried, was called again, and that
        each of these calls is logged as a retry of that model.

        A fallback LLM was called one time fewer than a primary LLM with the same
        ``max_retries_invalid_data``: three times with the default of 3, and not
        again at all with 1. The first call of a fallback model was reported as
        a retry, e.g. one retry for a fallback decision model, which is called
        once.

        Checked for aspects and for concepts, with and without concurrency, with
        an exception raised and with a warning issued instead of it. The APIs are
        stubbed, i.e. no cassette is required.
        """
        import logging as stdlib_logging

        # The types of the responses of litellm to a decision model
        from litellm.types import decisions as decision_types

        litellm = llms_module.litellm
        llm_model = "openai/gpt-6-luna"
        decision_model = "typesafe/jev-latest"
        n_instances = 2
        invalid_answer = "<<<not-json>>>"
        cut_off_answer = '[{"concept_id": "C0", "extracted_items": [tr'
        api_error = litellm.AuthenticationError(
            message="Simulated API error", model=llm_model, llm_provider="openai"
        )
        # The outcomes of the requests that a model is sent for an aspect or
        # a concept, in turn, by the position of the model in the chain (0 for
        # the primary model): an error to raise, a text for the model to return,
        # or None for an answer with an item. The last outcome is that of all
        # the further requests.
        outcomes: dict[int, list[Any]] = {}
        # The requests sent, each as the position of the model in the chain and
        # the name of the aspect or the concept
        requests: list[tuple[int, str]] = []
        # The lines logged on the fallback models tried and on the retries
        logged: list[str] = []

        class CaptureHandler(stdlib_logging.Handler):
            """
            Handler to capture log messages for testing.
            """

            def emit(self, record):
                """
                Adds the message of the record to the captured ones, if it tells
                that a fallback model is tried or that a call is made again.
                """
                message = record.getMessage()
                if message.startswith(("Trying with fallback ", "Retrying ")):
                    logged.append(message)

        def get_outcome(api_key: str, text: str) -> Any:
            """
            Records the request of a model for the aspect or the concept that
            the text names, and gives its outcome: raises the error, or returns
            the text to answer with, or None for the answer with an item.
            The API key of a model tells its position in the chain.
            """
            position = int(api_key.removeprefix("key-"))
            (name,) = set(re.findall(r"Topic \d", text))
            n_previous_requests = requests.count((position, name))
            requests.append((position, name))
            model_outcomes = outcomes[position]
            outcome = model_outcomes[min(n_previous_requests, len(model_outcomes) - 1)]
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        async def acompletion_stub(**kwargs: Any):
            """
            Simulates the LLM API. A response is cut off if its text is
            the cut-off answer.
            """
            prompt = kwargs["messages"][-1]["content"]
            content = get_outcome(kwargs["api_key"], prompt)
            if content is None:
                content = json.dumps(
                    [{"concept_id": "C0", "extracted_items": [True]}]
                    if re.search(r"<concept_id>C0</concept_id>", prompt)
                    else [{"aspect_id": "A0", "paragraph_ids": ["P0"]}]
                )
            return types.SimpleNamespace(
                choices=[
                    types.SimpleNamespace(
                        message=types.SimpleNamespace(content=content),
                        finish_reason="length" if content == cut_off_answer else "stop",
                    )
                ],
                usage=types.SimpleNamespace(prompt_tokens=10, completion_tokens=5),
            )

        async def adecisions_stub(**kwargs: Any):
            """
            Simulates the API of the decision model, which answers "yes" to
            the question of the request, or gives no answer to it if the outcome
            of the request is the invalid answer.
            """
            (question,) = kwargs["questions"]
            outcome = get_outcome(kwargs["api_key"], question["instructions"])
            return decision_types.OpenAIDecisionResponse(
                model="jev-1.13.0",
                answers=(
                    ()
                    if outcome == invalid_answer
                    else (
                        decision_types.OpenAIPredicateAnswer(
                            name=question["name"], probability=0.9
                        ),
                    )
                ),
                usage=decision_types.OpenAIDecisionUsage(
                    input_tokens=10,
                    output_tokens=0,
                    total_tokens=10,
                    input_tokens_details=decision_types.OpenAIDecisionInputTokensDetails(
                        cached_tokens=0, cache_write_tokens=0
                    ),
                ),
            )

        def create_model(
            chain: list[tuple[str, int]],
        ) -> DocumentLLM | DocumentDecisionModel:
            """
            Creates the primary model of a chain, with the other models of
            the chain as its fallback models. A model of the chain is given as
            its kind, "llm" or "decision", and its ``max_retries_invalid_data``.
            """
            models: list[DocumentLLM | DocumentDecisionModel] = []
            for position, (kind, retries) in enumerate(chain):
                model_kwargs: dict[str, Any] = {
                    "api_key": f"key-{position}",
                    "is_fallback": position > 0,
                    "max_retries_invalid_data": retries,
                }
                model = (
                    DocumentDecisionModel(model=decision_model, **model_kwargs)
                    if kind == "decision"
                    else DocumentLLM(model=llm_model, **model_kwargs)
                )
                # The requests to the stubbed APIs are not to be paced
                model.async_limiter = AsyncLimiter(1000, 1)
                models.append(model)
            models[0].fallback_models = [*models[1:]]
            return models[0]

        def create_document(instance_type: str) -> Document:
            """
            Creates a document of one paragraph with two aspects, or with two
            concepts, that both an LLM and a decision model can extract.
            """
            document = Document(raw_text="The parties agree as follows.")
            if instance_type == "aspect":
                document.aspects = [
                    Aspect(name=f"Topic {i}", description=f"Clauses on Topic {i}")
                    for i in range(n_instances)
                ]
            else:
                document.concepts = [
                    BooleanConcept(
                        name=f"Topic {i}", description=f"Topic {i} is covered"
                    )
                    for i in range(n_instances)
                ]
            return document

        def extract(
            chain: list[tuple[str, int]],
            instance_type: str,
            use_concurrency: bool,
            raise_exception: bool = True,
            request_outcomes: dict[int, list[Any]] | None = None,
        ) -> Document:
            """
            Extracts the aspects, or the concepts, of a document with the primary
            model of the chain, each aspect or concept in a call of its own.
            Each model returns invalid data for each request, unless other
            outcomes of the requests are given.
            """
            outcomes.clear()
            outcomes.update(
                request_outcomes
                or {position: [invalid_answer] for position in range(len(chain))}
            )
            requests.clear()
            logged.clear()
            model = create_model(chain)
            document = create_document(instance_type)
            extract_instances = (
                model.extract_aspects_from_document
                if instance_type == "aspect"
                else model.extract_concepts_from_document
            )
            extract_instances(
                document,
                max_items_per_call=1,
                use_concurrency=use_concurrency,
                raise_exception_on_extraction_error=raise_exception,
            )
            return document

        def get_calls() -> list[list[int]]:
            """
            Returns the positions of the models in the order of the requests
            sent to them, for each aspect or concept, i.e. for each call.
            """
            return [
                [position for position, name in requests if name == f"Topic {i}"]
                for i in range(n_instances)
            ]

        def get_expected_call(chain: list[tuple[str, int]]) -> list[int]:
            """
            Returns the positions of the models in the order of the requests of
            a call for which each model of the chain returns invalid data: each
            model in turn is sent a request, and then as many requests again as
            it has retries for invalid data.
            """
            return [
                position
                for position, (_, retries) in enumerate(chain)
                for _ in range(1 + retries)
            ]

        def get_expected_log(
            chain: list[tuple[str, int]], instance_type: str
        ) -> list[str]:
            """
            Returns the lines logged for such a call: a line for each fallback
            model tried, and a line for each retry of a model, numbered among
            the retries of that model.
            """
            expected_log: list[str] = []
            for position, (kind, retries) in enumerate(chain):
                if position > 0:
                    fallback = (
                        f"decision model {decision_model}"
                        if kind == "decision"
                        else f"LLM {llm_model}"
                    )
                    expected_log.append(
                        f"Trying with fallback {fallback} ({position}/{len(chain) - 1})"
                    )
                invalid_output = (
                    "an invalid response" if kind == "decision" else "invalid data"
                )
                expected_log += [
                    f"Retrying {instance_type}s with {invalid_output} "
                    f"({i + 1}/{retries})"
                    for i in range(retries)
                ]
            return expected_log

        def llm(retries: int) -> tuple[str, int]:
            """
            Returns an LLM of a chain, with its retries for invalid data.
            """
            return "llm", retries

        def dm(retries: int) -> tuple[str, int]:
            """
            Returns a decision model of a chain, with its retries for invalid data.
            """
            return "decision", retries

        chains: list[list[tuple[str, int]]] = [
            # A primary model on its own, with 0, 1 or 3 retries for invalid data
            *[[primary(n)] for primary in (llm, dm) for n in (0, 1, 3)],
            # A fallback model with 0, 1 or 3 retries
            *[
                [primary, fallback(n)]
                for primary in (llm(0), llm(1), llm(3), dm(0), dm(1))
                for fallback in (llm, dm)
                for n in (0, 1, 3)
            ],
            # Two fallback models
            [llm(0), llm(0), llm(0)],
            [llm(1), llm(1), llm(1)],
            [llm(3), llm(3), llm(3)],
            [llm(3), llm(1), llm(0)],
            [llm(1), dm(0), llm(3)],
            [llm(1), llm(3), dm(0)],
            [dm(0), llm(1), llm(3)],
            [dm(0), dm(0), llm(1)],
            [dm(1), dm(3), dm(0)],
        ]
        combinations = [
            (instance_type, use_concurrency)
            for instance_type in ("aspect", "concept")
            for use_concurrency in (False, True)
        ]

        capture_handler = CaptureHandler()
        capture_handler.setLevel(stdlib_logging.INFO)
        logger.addHandler(capture_handler)
        try:
            with (
                patch.object(litellm, "acompletion", new=acompletion_stub),
                patch.object(litellm, "adecisions", new=adecisions_stub),
            ):
                # === Each model of the chain returns invalid data ===
                for chain in chains:
                    expected_call = get_expected_call(chain)
                    # The model that failed last, which the report is for:
                    # the kind of the model, what it returned, and the number
                    # of times that it was called again
                    last_kind, last_retries = chain[-1]
                    reported = (
                        "due to an invalid response returned by decision model"
                        if last_kind == "decision"
                        else "due to invalid data returned by LLM"
                    )
                    # Also the model and what is wrong with its response
                    reason = (
                        r"\. Decision model `[^`]+` returned an invalid response "
                        r"for .*\."
                        if last_kind == "decision"
                        else r"\. LLM `[^`]+` returned invalid data: LLM output is "
                        r"not JSON: it cannot be parsed as a JSON array or object"
                    )
                    for instance_type, use_concurrency in combinations:
                        expected_log = get_expected_log(chain, instance_type)

                        # An exception is raised for the first call that fails
                        with pytest.raises(
                            ModelExtractionError,
                            match=rf"{reported}\. Failed [^\]]*\]{reason} "
                            rf"\(after {last_retries} retries\)$",
                        ) as exc_info:
                            extract(chain, instance_type, use_concurrency)
                        assert exc_info.value.retry_count == last_retries
                        if use_concurrency:
                            # The call that failed is made with each model of
                            # the chain, and is logged in full. The other call
                            # is stopped at some point.
                            assert expected_call in get_calls()
                            assert all(
                                call == expected_call[: len(call)]
                                for call in get_calls()
                            )
                            assert set(logged) == set(expected_log)
                        else:
                            # The other call is not made
                            assert get_calls() == [expected_call, []]
                            assert logged == expected_log

                        # A warning is logged for each call instead
                        with patch.object(
                            logger, "warning", wraps=logger.warning
                        ) as log_warning:
                            document = extract(
                                chain,
                                instance_type,
                                use_concurrency,
                                raise_exception=False,
                            )
                        warning_messages = [
                            str(call.args[0])
                            for call in log_warning.call_args_list
                            if "could not be processed" in str(call.args[0])
                        ]
                        assert len(warning_messages) == n_instances
                        assert all(
                            re.search(
                                rf"{reported}\. Failed [^\]]*\]{reason} "
                                rf"\({last_retries} retries\)\. ",
                                message,
                            )
                            for message in warning_messages
                        ), warning_messages
                        assert get_calls() == [expected_call] * n_instances
                        if use_concurrency:
                            assert sorted(logged) == sorted(expected_log * n_instances)
                        else:
                            assert logged == expected_log * n_instances
                        instances = (
                            document.aspects
                            if instance_type == "aspect"
                            else document.concepts
                        )
                        assert not any(i.extracted_items for i in instances)

                # === A fallback model returns valid data in the last call it has ===
                # I.e. in its last retry: nothing fails, and nothing is reported
                valid_last_call_chains: list[list[tuple[str, int]]] = [
                    [llm(0), llm(1)],
                    [llm(3), llm(3)],
                    [dm(0), llm(1)],
                    [llm(1), llm(1), llm(3)],
                    [llm(1), dm(2)],
                    [dm(1), dm(1)],
                ]
                for chain in valid_last_call_chains:
                    last_position = len(chain) - 1
                    request_outcomes: dict[int, list[Any]] = {
                        position: [invalid_answer] for position in range(last_position)
                    }
                    request_outcomes[last_position] = [
                        *([invalid_answer] * chain[-1][1]),
                        None,
                    ]
                    for instance_type, use_concurrency in combinations:
                        document = extract(
                            chain,
                            instance_type,
                            use_concurrency,
                            request_outcomes=request_outcomes,
                        )
                        assert get_calls() == [get_expected_call(chain)] * n_instances
                        instances = (
                            document.aspects
                            if instance_type == "aspect"
                            else document.concepts
                        )
                        assert all(i.extracted_items for i in instances)

                # === The failures other than invalid data ===
                # A fallback LLM whose API request fails, or whose response is
                # cut off at the max output tokens, is not called again, whether
                # this happens in its first call or in a retry
                fallback_outcomes_and_n_calls: list[tuple[list[Any], int]] = [
                    ([api_error], 1),
                    ([cut_off_answer], 1),
                    ([invalid_answer, api_error], 2),
                    ([invalid_answer, cut_off_answer], 2),
                ]
                for (
                    fallback_outcomes,
                    n_fallback_calls,
                ) in fallback_outcomes_and_n_calls:
                    for instance_type, use_concurrency in combinations:
                        with pytest.raises(ModelAPIError):
                            extract(
                                [llm(1), llm(3)],
                                instance_type,
                                use_concurrency,
                                request_outcomes={
                                    0: [invalid_answer],
                                    1: fallback_outcomes,
                                },
                            )
                        assert [0, 0] + [1] * n_fallback_calls in get_calls()
                        assert all(
                            call.count(1) <= n_fallback_calls for call in get_calls()
                        )
                # The primary LLM that fails in such a way is not called again
                # either, and the fallback LLM has its retries for invalid data
                # whatever the failure that it is tried for
                for primary_outcome in (api_error, cut_off_answer):
                    for instance_type, use_concurrency in combinations:
                        with pytest.raises(
                            ModelExtractionError, match=r"\(after 1 retries\)$"
                        ) as exc_info:
                            extract(
                                [llm(3), llm(1)],
                                instance_type,
                                use_concurrency,
                                request_outcomes={
                                    0: [primary_outcome],
                                    1: [invalid_answer],
                                },
                            )
                        assert exc_info.value.retry_count == 1
                        assert [0, 1, 1] in get_calls()
                        assert all(call.count(0) <= 1 for call in get_calls())
        finally:
            logger.removeHandler(capture_handler)

    def test_concepts_with_sentence_references_after_aspects_are_extracted(self):
        """
        Tests that a concept with references to sentences is extracted from
        an aspect, and from a sub-aspect, also when the sentences of the document
        are segmented only after the aspects were extracted: when the concept is
        attached after that, when the document is restored from its serialized
        form in between, and when another call segmented the sentences in
        between.

        The paragraphs of a sub-aspect, and of any aspect of a restored document,
        were copies of the paragraphs of the document, which the sentences
        segmented later did not reach: the extraction from a sub-aspect failed
        with an error that the sub-aspect is not assigned to the document, and
        the prompt for an aspect of a restored document had no text. They are
        the paragraphs of the document itself.

        LLM API calls are stubbed, i.e. no cassette is required.
        """
        litellm = llms_module.litellm
        paragraph_texts = [
            "The supplier delivers the goods. Delivery takes 30 days.",
            "The buyer pays the price. Payment is due in 14 days.",
            "This agreement is governed by the laws of Norway.",
        ]
        sentence_texts = [re.split(r"(?<=\.) ", text) for text in paragraph_texts]
        # The texts that the sentence segmentation is run on, by each run
        segmented_texts: list[list[str]] = []
        prompts: list[str] = []

        class SentenceSplitter:
            """
            Replaces the SaT model: splits a text after each full stop.
            """

            def split(self, texts: list[str], **kwargs: Any) -> list[list[str]]:
                """
                Splits each of the texts into sentences.

                :param texts: The texts of the paragraphs.
                :type texts: list[str]
                :param kwargs: The options of the segmentation, e.g. the batch
                    size, which the stub does not use.
                :type kwargs: Any
                :return: The sentences of each paragraph.
                :rtype: list[list[str]]
                """
                segmented_texts.append(sorted(texts))
                return [re.split(r"(?<=\.) ", text) for text in texts]

        async def acompletion_stub(**kwargs: Any):
            """
            Simulates the LLM API: the first two paragraphs that a prompt lists
            are extracted for each aspect, and each concept gets one item, with
            the second sentence of the first paragraph listed as its reference.
            """
            prompt = kwargs["messages"][-1]["content"]
            prompts.append(prompt)
            concept_ids = re.findall(r"<concept_id>(C\d+)</concept_id>", prompt)
            aspect_ids = re.findall(r"<aspect_id>(A\d+)</aspect_id>", prompt)
            content = (
                [
                    {
                        "concept_id": concept_id,
                        "extracted_items": [
                            {
                                "value": "30 days",
                                "reference_paragraphs": [
                                    {
                                        "reference_paragraph_id": "P0",
                                        "reference_sentence_ids": ["P0-S1"],
                                    }
                                ],
                            }
                        ],
                    }
                    for concept_id in concept_ids
                ]
                if concept_ids
                else [
                    {"aspect_id": aspect_id, "paragraph_ids": ["P0", "P1"]}
                    for aspect_id in aspect_ids
                ]
            )
            return types.SimpleNamespace(
                choices=[
                    types.SimpleNamespace(
                        message=types.SimpleNamespace(content=json.dumps(content))
                    )
                ],
                usage=types.SimpleNamespace(prompt_tokens=1, completion_tokens=1),
            )

        def create_concept() -> StringConcept:
            """
            Creates a concept with references to sentences.
            """
            return StringConcept(
                name="Number of days",
                description="Number of days of a deadline",
                add_references=True,
                reference_depth="sentences",
            )

        with (
            patch.object(litellm, "acompletion", new=acompletion_stub),
            patch.object(
                documents_module,
                "_get_sat_model",
                new=lambda model_id: SentenceSplitter(),
            ),
        ):
            for scenario in ("attached_after", "restored", "segmented_by_other_call"):
                llm = DocumentLLM(model="openai/gpt-6-luna", api_key="test_api_key")
                document = Document(raw_text="\n\n".join(paragraph_texts))
                document.aspects = [
                    Aspect(
                        name="Duties",
                        description="Duties of the parties",
                        aspects=[
                            Aspect(
                                name="Deadlines",
                                description="Deadlines of the duties",
                            )
                        ],
                    )
                ]
                # Nothing requires sentences when the aspects are extracted
                llm.extract_aspects_from_document(document)
                assert not document.sentences
                assert not segmented_texts

                if scenario == "restored":
                    document = Document.from_dict(document.to_dict())
                    # The paragraphs of the aspect are those of the document
                    assert [
                        id(paragraph)
                        for paragraph in document.aspects[0].reference_paragraphs
                    ] == [id(paragraph) for paragraph in document.paragraphs[:2]]
                elif scenario == "segmented_by_other_call":
                    document.concepts = [create_concept()]
                    llm.extract_concepts_from_document(document)
                    assert document.sentences

                (aspect,) = document.aspects
                aspect.concepts = [create_concept()]
                aspect.aspects[0].concepts = [create_concept()]
                prompts.clear()
                llm.extract_concepts_from_aspect(aspect, document)

                # The sentences are segmented once, for the paragraphs of
                # the document, which are those of the aspect and of the sub-aspect
                assert segmented_texts == [sorted(paragraph_texts)], scenario
                # The aspect and the sub-aspect have the first two paragraphs:
                # the prompt for the concept of each lists their sentences
                assert len(prompts) == 2, scenario
                for prompt in prompts:
                    for paragraph_position, texts in enumerate(sentence_texts[:2]):
                        for sentence_position, text in enumerate(texts):
                            sentence_id = f"P{paragraph_position}-S{sentence_position}"
                            assert f'<sentence id="{sentence_id}">' in prompt
                            assert text in prompt
                    assert paragraph_texts[2] not in prompt

                for instance in (aspect, aspect.aspects[0]):
                    (concept,) = instance.concepts
                    (item,) = concept.extracted_items
                    assert item.value == "30 days"
                    # The references of the item are found in the document
                    (reference_paragraph,) = item.reference_paragraphs
                    (reference_sentence,) = item.reference_sentences
                    assert reference_sentence.raw_text == sentence_texts[0][1]
                    assert document.get_paragraph_index(reference_paragraph) == 0
                    assert document.get_sentence_index(reference_sentence) == (0, 1)
                    # The paragraphs of the aspect are the paragraphs of
                    # the document, i.e. they have their sentences
                    assert len(instance.reference_paragraphs) == 2
                    for paragraph in instance.reference_paragraphs:
                        document_paragraph = document.paragraphs[
                            document.get_paragraph_index(paragraph)
                        ]
                        assert paragraph is document_paragraph
                        assert paragraph.sentences
                    # ... as are the references of the item
                    assert reference_paragraph is document.paragraphs[0]
                    assert reference_sentence is document.paragraphs[0].sentences[1]
                segmented_texts.clear()

    def test_aspect_reference_sentences_are_those_of_its_items(self):
        """
        Tests that the reference sentences of an aspect with sentences as its
        items (``reference_depth="sentences"``) are the reference sentences of
        its extracted items, in the order of the items, each once: when
        the aspect is extracted, when it is extracted again with
        ``overwrite_existing=True``, and when the references of its items are
        added to those that the aspect already has.

        The aspect had all the sentences of each of its reference paragraphs
        instead, i.e. also those that were not extracted: five reference
        sentences for a paragraph of five sentences of which one was extracted.

        LLM API calls are stubbed, i.e. no cassette is required.
        """
        litellm = llms_module.litellm
        # The sentences of each paragraph of the document
        sentence_texts = [
            ["Services agreement"],
            [
                "The client shall pay a fee of 5,000 euros every month.",
                "The fee is paid in advance.",
                "Invoices are sent by email.",
                "Late payments bear interest.",
                "The supplier reports on the services every quarter.",
            ],
            [
                "Either party may terminate this agreement with a notice of 30 days.",
                "The notice shall be given in writing.",
                "Termination does not affect the accrued rights.",
            ],
            [
                "This agreement is governed by the laws of Norway.",
                "The courts of Oslo have jurisdiction.",
            ],
        ]
        responses: list[str] = []
        prompts: list[str] = []

        async def acompletion_stub(**kwargs: Any):
            """
            Simulates the LLM API: records the prompt, and returns the next
            response of the queue.
            """
            prompts.append(kwargs["messages"][-1]["content"])
            return types.SimpleNamespace(
                choices=[
                    types.SimpleNamespace(
                        message=types.SimpleNamespace(content=responses.pop(0))
                    )
                ],
                usage=types.SimpleNamespace(prompt_tokens=1, completion_tokens=1),
            )

        def create_document() -> Document:
            """
            Creates a document whose paragraphs have their sentences, up to
            five in a paragraph, and an aspect whose items are sentences, with
            a concept.
            """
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
                Aspect(
                    name="Duties",
                    description="Duties of the parties",
                    reference_depth="sentences",
                    concepts=[
                        StringConcept(
                            name="Notice period",
                            description="Length of the notice period",
                        )
                    ],
                )
            ]
            return document

        def get_aspect_response(sentence_positions: list[tuple[int, int]]) -> str:
            """
            Returns the response of the LLM with the given sentences extracted
            for the aspect, each given by the positions of its paragraph and of
            the sentence in it.
            """
            sentences_of_paragraphs: dict[str, list[dict[str, str]]] = {}
            for paragraph_position, sentence_position in sentence_positions:
                paragraph_id = f"P{paragraph_position}"
                sentences_of_paragraphs.setdefault(paragraph_id, []).append(
                    {"sentence_id": f"{paragraph_id}-S{sentence_position}"}
                )
            paragraphs_listed = [
                {"paragraph_id": paragraph_id, "sentences": sentences}
                for paragraph_id, sentences in sentences_of_paragraphs.items()
            ]
            return json.dumps([{"aspect_id": "A0", "paragraphs": paragraphs_listed}])

        def check_references(
            document: Document,
            paragraph_positions: list[int],
            sentence_positions: list[tuple[int, int]],
        ) -> None:
            """
            Checks that the references of the aspect of the document are
            the given paragraphs and the given sentences of the document,
            in the given order.
            """
            (aspect,) = document.aspects
            paragraphs = document.paragraphs
            assert [id(i) for i in aspect.reference_paragraphs] == [
                id(paragraphs[position]) for position in paragraph_positions
            ]
            assert [id(i) for i in aspect.reference_sentences] == [
                id(paragraphs[paragraph_position].sentences[sentence_position])
                for paragraph_position, sentence_position in sentence_positions
            ]

        llm = DocumentLLM(model="openai/gpt-6-luna", api_key="test_api_key")
        document = create_document()
        (aspect,) = document.aspects

        with patch.object(litellm, "acompletion", new=acompletion_stub):
            # === The first extraction ===
            # One of the five sentences of the second paragraph, and two of
            # the three sentences of the third one
            extracted_sentences = [(1, 0), (2, 0), (2, 2)]
            responses.append(get_aspect_response(extracted_sentences))
            llm.extract_aspects_from_document(document)
            assert [i.value for i in aspect.extracted_items] == [
                sentence_texts[paragraph_position][sentence_position]
                for paragraph_position, sentence_position in extracted_sentences
            ]
            # The reference sentences of the aspect are the three extracted
            # sentences, and not the eight sentences of its two reference
            # paragraphs. A sentence is a reference sentence also when its
            # paragraph is the one of a sentence extracted before it.
            check_references(document, [1, 2], extracted_sentences)
            # ... i.e. they are those of the items of the aspect
            assert [id(i) for i in aspect.reference_sentences] == [
                id(sentence)
                for item in aspect.extracted_items
                for sentence in item.reference_sentences
            ]
            # The concept of the aspect is extracted from the reference
            # paragraphs of the aspect, i.e. also from their sentences that
            # are not extracted for the aspect
            prompts.clear()
            responses.append('[{"concept_id": "C0", "extracted_items": ["30 days"]}]')
            llm.extract_concepts_from_aspect(aspect, document)
            (concept_prompt,) = prompts
            assert all(
                text in concept_prompt
                for text in [*sentence_texts[1], *sentence_texts[2]]
            )
            assert not any(
                text in concept_prompt
                for text in [*sentence_texts[0], *sentence_texts[3]]
            )

            # === The aspect is extracted again, with other sentences ===
            extracted_sentences = [(1, 4), (3, 1)]
            responses.append(get_aspect_response(extracted_sentences))
            llm.extract_aspects_from_document(document, overwrite_existing=True)
            assert [i.value for i in aspect.extracted_items] == [
                sentence_texts[paragraph_position][sentence_position]
                for paragraph_position, sentence_position in extracted_sentences
            ]
            # The references are those of the new items only: the sentence of
            # the second paragraph that was extracted before is not among them,
            # while its paragraph is a reference paragraph again
            check_references(document, [1, 3], extracted_sentences)

            # === Without overwriting ===
            # The references that an aspect has are kept, and those of its items
            # are added to them: a sentence that the aspect already has is not
            # added again, and a new sentence is added also when its paragraph
            # is a reference paragraph already
            document = create_document()
            (aspect,) = document.aspects
            paragraphs = document.paragraphs
            aspect.reference_paragraphs = [paragraphs[2]]
            aspect.reference_sentences = [paragraphs[2].sentences[1]]
            responses.append(get_aspect_response([(1, 3), (2, 1), (2, 2)]))
            llm.extract_aspects_from_document(document)
            assert len(aspect.extracted_items) == 3
            check_references(document, [2, 1], [(2, 1), (1, 3), (2, 2)])
        assert not responses

    def test_malformed_sentence_id_in_llm_output_is_invalid_data(self):
        """
        Tests that an ID of a sentence that is not a number, in the output of
        an LLM for an aspect with sentences as its items, is handled as any other
        invalid data returned by the LLM: the call is made again, up to
        ``max_retries_invalid_data`` times, and ``ModelExtractionError`` is
        raised, or a warning is issued, if the data stays invalid. Such output
        raised ``ValueError`` from the code that reads it, without the call being
        made again.

        LLM API calls are stubbed, i.e. no cassette is required.
        """
        litellm = llms_module.litellm
        sentence_texts = [
            ["The supplier delivers the goods.", "Delivery takes 30 days."],
            ["The buyer pays the price."],
        ]
        responses: list[str] = []

        async def acompletion_stub(**kwargs: Any):
            """
            Simulates the LLM API: returns the next response of the queue.
            """
            return types.SimpleNamespace(
                choices=[
                    types.SimpleNamespace(
                        message=types.SimpleNamespace(content=responses.pop(0))
                    )
                ],
                usage=types.SimpleNamespace(prompt_tokens=1, completion_tokens=1),
            )

        def get_response(sentence_id: str) -> str:
            """
            Returns the response of the LLM with a sentence of the first
            paragraph extracted for the aspect.
            """
            return json.dumps(
                [
                    {
                        "aspect_id": "A0",
                        "paragraphs": [
                            {
                                "paragraph_id": "P0",
                                "sentences": [{"sentence_id": sentence_id}],
                            }
                        ],
                    }
                ]
            )

        def create_document() -> Document:
            """
            Creates a document with an aspect with sentences as its items.
            """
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
                Aspect(
                    name="Delivery",
                    description="Clauses on the delivery",
                    reference_depth="sentences",
                )
            ]
            return document

        malformed_response = get_response("P0-Sx")
        with patch.object(litellm, "acompletion", new=acompletion_stub):
            # === The call is made again, and the valid data is extracted ===
            llm = DocumentLLM(model="openai/gpt-6-luna", api_key="test_api_key")
            assert llm.max_retries_invalid_data == 3
            document = create_document()
            responses.extend([malformed_response, get_response("P0-S1")])
            (aspect,) = llm.extract_aspects_from_document(document)
            assert not responses
            (item,) = aspect.extracted_items
            assert item.reference_sentences == [document.paragraphs[0].sentences[1]]
            assert len(llm.get_usage()[0].usage.calls) == 2

            # === Without retries, the extraction fails for invalid data ===
            llm = DocumentLLM(
                model="openai/gpt-6-luna",
                api_key="test_api_key",
                max_retries_invalid_data=0,
            )
            document = create_document()
            responses.append(malformed_response)
            with pytest.raises(ModelExtractionError, match="invalid data"):
                llm.extract_aspects_from_document(document)
            assert not responses

            # ... or a warning is logged, and nothing is extracted
            document = create_document()
            responses.append(malformed_response)
            with patch.object(logger, "warning", wraps=logger.warning) as log_warning:
                (aspect,) = llm.extract_aspects_from_document(
                    document, raise_exception_on_extraction_error=False
                )
            assert any(
                "invalid data" in str(call.args[0])
                for call in log_warning.call_args_list
            )
            assert not responses
            assert not aspect.extracted_items

    def test_ids_repeated_in_llm_output_are_used_once(self):
        """
        Tests that an ID of a paragraph or of a sentence that an LLM lists more
        than once, among those of an aspect or among the references of an item
        of a concept, is used once, as the LLM is instructed to list each ID
        once: an aspect gets one item for the paragraph or the sentence, and
        an item of a concept references it once. The output is taken as it is,
        i.e. the call is not made again. An aspect got an item for each time that
        the ID was listed, and for a concept ``ValueError`` was raised.

        LLM API calls are stubbed, i.e. no cassette is required.
        """
        litellm = llms_module.litellm
        sentence_texts = [
            ["The supplier delivers the goods.", "Delivery takes 30 days."],
            ["The buyer pays the price.", "Payment is due in 14 days."],
            ["This agreement is governed by the laws of Norway."],
        ]
        responses: list[str] = []

        async def acompletion_stub(**kwargs: Any):
            """
            Simulates the LLM API: returns the next response of the queue.
            """
            return types.SimpleNamespace(
                choices=[
                    types.SimpleNamespace(
                        message=types.SimpleNamespace(content=responses.pop(0))
                    )
                ],
                usage=types.SimpleNamespace(prompt_tokens=1, completion_tokens=1),
            )

        def create_document() -> Document:
            """
            Creates a document of three paragraphs with their sentences given.
            """
            return Document(
                paragraphs=[
                    Paragraph(
                        raw_text=" ".join(texts),
                        sentences=[Sentence(raw_text=text) for text in texts],
                    )
                    for texts in sentence_texts
                ]
            )

        def extract_aspect(response: list[dict[str, Any]], **aspect_kwargs: Any):
            """
            Extracts an aspect with the given response of the LLM, in one request,
            and returns the document and the aspect.
            """
            llm = DocumentLLM(model="openai/gpt-6-luna", api_key="test_api_key")
            document = create_document()
            document.aspects = [
                Aspect(
                    name="Deadlines",
                    description="Clauses on deadlines",
                    **aspect_kwargs,
                )
            ]
            responses.append(json.dumps(response))
            (aspect,) = llm.extract_aspects_from_document(document)
            assert not responses
            # The output is used as it is: the call is not made again
            assert len(llm.get_usage()[0].usage.calls) == 1
            return document, aspect

        def extract_concept(
            references: dict[str, Any],
            reference_depth: Literal["paragraphs", "sentences"],
        ):
            """
            Extracts a concept with references, with an item that has the given
            references in the response of the LLM, in one request, and returns
            the document and the item.
            """
            llm = DocumentLLM(model="openai/gpt-6-luna", api_key="test_api_key")
            document = create_document()
            document.concepts = [
                StringConcept(
                    name="Delivery time",
                    description="Time that the delivery takes",
                    add_references=True,
                    reference_depth=reference_depth,
                )
            ]
            responses.append(
                json.dumps(
                    [
                        {
                            "concept_id": "C0",
                            "extracted_items": [{"value": "30 days", **references}],
                        }
                    ]
                )
            )
            (concept,) = llm.extract_concepts_from_document(document)
            assert not responses
            assert len(llm.get_usage()[0].usage.calls) == 1
            (item,) = concept.extracted_items
            return document, item

        with patch.object(litellm, "acompletion", new=acompletion_stub):
            # === Aspect, paragraphs as items: a paragraph listed twice ===
            document, aspect = extract_aspect(
                [{"aspect_id": "A0", "paragraph_ids": ["P1", "P0", "P1", "P0"]}]
            )
            paragraphs = document.paragraphs
            assert [item.value for item in aspect.extracted_items] == [
                paragraphs[0].raw_text,
                paragraphs[1].raw_text,
            ]
            assert aspect.reference_paragraphs == paragraphs[:2]

            # ... also when the aspect itself is listed twice
            document, aspect = extract_aspect(
                [
                    {"aspect_id": "A0", "paragraph_ids": ["P0", "P1"]},
                    {"aspect_id": "A0", "paragraph_ids": ["P1", "P2"]},
                ]
            )
            assert [item.value for item in aspect.extracted_items] == [
                paragraph.raw_text for paragraph in document.paragraphs
            ]

            # ... and with justifications: that of the first listing is kept
            document, aspect = extract_aspect(
                [
                    {
                        "aspect_id": "A0",
                        "paragraphs": [
                            {"paragraph_id": "P0", "justification": "First"},
                            {"paragraph_id": "P0", "justification": "Second"},
                            {"paragraph_id": "P1", "justification": "Third"},
                        ],
                    }
                ],
                add_justifications=True,
            )
            assert [
                (item.value, item.justification) for item in aspect.extracted_items
            ] == [
                (document.paragraphs[0].raw_text, "First"),
                (document.paragraphs[1].raw_text, "Third"),
            ]

            # === Aspect, sentences as items: a sentence listed twice, for one
            # listing of its paragraph and for two ===
            document, aspect = extract_aspect(
                [
                    {
                        "aspect_id": "A0",
                        "paragraphs": [
                            {
                                "paragraph_id": "P0",
                                "sentences": [
                                    {"sentence_id": "P0-S1"},
                                    {"sentence_id": "P0-S1"},
                                ],
                            },
                            {
                                "paragraph_id": "P1",
                                "sentences": [{"sentence_id": "P1-S1"}],
                            },
                            {
                                "paragraph_id": "P1",
                                "sentences": [
                                    {"sentence_id": "P1-S1"},
                                    {"sentence_id": "P1-S0"},
                                ],
                            },
                        ],
                    }
                ],
                reference_depth="sentences",
            )
            paragraphs = document.paragraphs
            assert [item.value for item in aspect.extracted_items] == [
                sentence_texts[0][1],
                sentence_texts[1][1],
                sentence_texts[1][0],
            ]
            assert aspect.reference_paragraphs == paragraphs[:2]
            assert aspect.reference_sentences == [
                paragraphs[0].sentences[1],
                paragraphs[1].sentences[1],
                paragraphs[1].sentences[0],
            ]

            # === Concept, references to paragraphs: a paragraph listed twice ===
            document, item = extract_concept(
                {"reference_paragraph_ids": ["P0", "P1", "P0"]}, "paragraphs"
            )
            assert item.reference_paragraphs == document.paragraphs[:2]
            assert not item.reference_sentences

            # === Concept, references to sentences: a sentence listed twice, for
            # one listing of its paragraph and for two ===
            document, item = extract_concept(
                {
                    "reference_paragraphs": [
                        {
                            "reference_paragraph_id": "P0",
                            "reference_sentence_ids": ["P0-S1", "P0-S1"],
                        },
                        {
                            "reference_paragraph_id": "P1",
                            "reference_sentence_ids": ["P1-S0"],
                        },
                        {
                            "reference_paragraph_id": "P1",
                            "reference_sentence_ids": ["P1-S0", "P1-S1"],
                        },
                    ]
                },
                "sentences",
            )
            paragraphs = document.paragraphs
            assert item.reference_paragraphs == paragraphs[:2]
            assert item.reference_sentences == [
                paragraphs[0].sentences[1],
                paragraphs[1].sentences[0],
                paragraphs[1].sentences[1],
            ]

    @pytest.mark.parametrize(
        "flow",
        [
            "separate_methods",
            "extract_all",
            "overwrite_existing",
            "added_instances",
            "sentences_segmented_late",
            "decision_model",
        ],
    )
    @pytest.mark.parametrize("use_concurrency", [False, True])
    def test_references_are_paragraphs_and_sentences_of_document(
        self, flow: str, use_concurrency: bool
    ):
        """
        Tests that the reference paragraphs and reference sentences of the aspects
        of a document, of their sub-aspects, and of the extracted items of
        the aspects and of the concepts at both levels, are the paragraphs and
        sentences of the document itself, i.e. the same objects, after
        an extraction: by the separate methods and by ``extract_all()``, with and
        without concurrency, again with ``overwrite_existing=True``, of the aspects
        and concepts added to a processed document, and with the sentences
        segmented after the aspects were extracted. The same holds for the aspects
        extracted by a decision model, and in a clone of the document, for
        the paragraphs and sentences of the clone.

        The sub-aspects and the items of their concepts held equal copies of
        the paragraphs and sentences instead, with the same unique IDs, and so did
        the aspects and concepts that a processed document already had, once
        others were added to them.

        Model API calls are stubbed, i.e. no cassette is required.
        """
        from litellm.types import decisions as decision_types

        litellm = llms_module.litellm
        # The sentences of each paragraph of the document
        sentence_texts = [
            ["The supplier delivers the goods.", "Delivery takes 30 days."],
            ["The buyer pays the price.", "Payment is due in 14 days."],
            ["Either party may terminate.", "The notice period is 60 days."],
            ["This agreement is governed by the laws of Norway."],
        ]
        paragraph_texts = [" ".join(texts) for texts in sentence_texts]

        class SentenceSplitter:
            """
            Replaces the SaT model: splits a text after each full stop.
            """

            def split(self, texts: list[str], **kwargs: Any) -> list[list[str]]:
                """
                Splits each of the texts into sentences.

                :param texts: The texts of the paragraphs.
                :type texts: list[str]
                :param kwargs: The options of the segmentation, e.g. the batch
                    size, which the stub does not use.
                :type kwargs: Any
                :return: The sentences of each paragraph.
                :rtype: list[list[str]]
                """
                return [re.split(r"(?<=\.) ", text) for text in texts]

        async def acompletion_stub(**kwargs: Any):
            """
            Simulates the LLM API. An aspect gets two of the paragraphs that
            the prompt lists, starting with the one at the position of the aspect
            in the prompt, each with its first sentence if the prompt lists
            sentences. A concept gets one item, which references the first
            paragraph that the prompt lists, and its first sentence if
            the prompt lists sentences.
            """
            # As with a real request, the call waits for the response: the calls
            # made concurrently are all started before any of them is completed
            await asyncio.sleep(0)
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

        async def adecisions_stub(**kwargs: Any):
            """
            Simulates the API of the decision model, which answers "yes" to
            each question of a request: each paragraph, and each sentence,
            belongs to each aspect.
            """
            return decision_types.OpenAIDecisionResponse(
                model="jev-1.13.0",
                answers=tuple(
                    decision_types.OpenAIPredicateAnswer(
                        name=question["name"], probability=0.9
                    )
                    for question in kwargs["questions"]
                ),
                usage=decision_types.OpenAIDecisionUsage(
                    input_tokens=10,
                    output_tokens=0,
                    total_tokens=10,
                    input_tokens_details=decision_types.OpenAIDecisionInputTokensDetails(
                        cached_tokens=0, cache_write_tokens=0
                    ),
                ),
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
            name: str,
            reference_depth: Literal["paragraphs", "sentences"],
            with_concepts: bool = True,
        ) -> Aspect:
            """
            Creates an aspect with a sub-aspect, each with a concept, unless
            they are to be created without concepts.
            """
            return Aspect(
                name=name,
                description=f"Description of {name}",
                reference_depth=reference_depth,
                concepts=[create_concept(f"Concept of {name}", reference_depth)]
                if with_concepts
                else [],
                aspects=[
                    Aspect(
                        name=f"Sub-aspect of {name}",
                        description=f"Description of the sub-aspect of {name}",
                        reference_depth=reference_depth,
                        concepts=[
                            create_concept(
                                f"Concept of the sub-aspect of {name}", reference_depth
                            )
                        ]
                        if with_concepts
                        else [],
                    )
                ],
            )

        def create_document(
            reference_depth: Literal["paragraphs", "sentences"],
        ) -> Document:
            """
            Creates a document of four paragraphs with their sentences, with
            two aspects, each with a sub-aspect, and with a concept of
            the document, of each aspect and of each sub-aspect.
            """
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
            document.concepts = [create_concept("Document concept", reference_depth)]
            return document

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

        def check_clone(document: Document) -> None:
            """
            Checks that the references in a clone of the document are
            the paragraphs and sentences of the clone, and not of the document.
            """
            clone = document.clone()
            assert clone == document
            assert check_references(clone) == check_references(document)
            assert not any(
                paragraph is document_paragraph
                for paragraph, document_paragraph in zip(
                    clone.paragraphs, document.paragraphs, strict=True
                )
            )

        def create_llm() -> DocumentLLM:
            """
            Creates an LLM whose requests are not held back by the limiter.
            """
            llm = DocumentLLM(model="openai/gpt-6-luna", api_key="test_api_key")
            llm.async_limiter = AsyncLimiter(1000, 1)
            return llm

        def extract_by_separate_methods(
            llm: DocumentLLM, document: Document, **kwargs: Any
        ) -> None:
            """
            Extracts the aspects of the document, then the concepts of each
            aspect, then the concepts of the document.
            """
            llm.extract_aspects_from_document(document, **kwargs)
            for aspect in document.aspects:
                llm.extract_concepts_from_aspect(aspect, document, **kwargs)
            llm.extract_concepts_from_document(document, **kwargs)

        with (
            patch.object(litellm, "acompletion", new=acompletion_stub),
            patch.object(litellm, "adecisions", new=adecisions_stub),
            patch.object(
                documents_module,
                "_get_sat_model",
                new=lambda model_id: SentenceSplitter(),
            ),
        ):
            if flow == "sentences_segmented_late":
                # Nothing requires sentences when the aspects are extracted: they
                # are segmented when the concepts, attached afterwards, need them
                llm = create_llm()
                document = Document(raw_text="\n\n".join(paragraph_texts))
                document.aspects = [
                    create_aspect(f"Aspect {i}", "paragraphs", with_concepts=False)
                    for i in range(2)
                ]
                llm.extract_aspects_from_document(
                    document, use_concurrency=use_concurrency
                )
                assert not document.sentences
                # 2 aspects and 2 sub-aspects, each with 2 paragraphs as its items
                assert check_references(document) == (12, 16, 0)
                document.concepts = [create_concept("Document concept", "sentences")]
                for aspect in document.aspects:
                    for instance in (aspect, *aspect.aspects):
                        instance.concepts = [
                            create_concept(f"Concept of {instance.name}", "sentences")
                        ]
                for aspect in document.aspects:
                    llm.extract_concepts_from_aspect(
                        aspect, document, use_concurrency=use_concurrency
                    )
                llm.extract_concepts_from_document(
                    document, use_concurrency=use_concurrency
                )
                assert len(document.sentences) == 7
                # ... and 5 concepts, each with an item that references a sentence
                assert check_references(document) == (17, 21, 5)
                check_clone(document)
                return

            for reference_depth in ("paragraphs", "sentences"):
                # With sentences as the references, each item of an aspect and of
                # a concept references a sentence, and each aspect the sentences
                # of its two items
                with_sentences = reference_depth == "sentences"
                kwargs: dict[str, Any] = {"use_concurrency": use_concurrency}

                if flow == "decision_model":
                    # A decision model extracts the aspects and the sub-aspects:
                    # each of the 4 paragraphs, or of the 7 sentences, is an item
                    # of each of the 2 aspects and 2 sub-aspects
                    decision_model = DocumentDecisionModel(
                        model="typesafe/jev-latest", api_key="test_api_key"
                    )
                    decision_model.async_limiter = AsyncLimiter(1000, 1)
                    document = create_document(reference_depth)
                    document.remove_all_concepts()
                    document.aspects = [
                        create_aspect(
                            f"Aspect {i}", reference_depth, with_concepts=False
                        )
                        for i in range(2)
                    ]
                    expected = (32, 44, 56) if with_sentences else (20, 32, 0)
                    decision_model.extract_aspects_from_document(document, **kwargs)
                    assert check_references(document) == expected
                    decision_model.extract_aspects_from_document(
                        document, overwrite_existing=True, **kwargs
                    )
                    assert check_references(document) == expected
                    check_clone(document)
                    continue

                llm = create_llm()
                document = create_document(reference_depth)
                # 2 aspects and 2 sub-aspects, each with 2 items, and 5 concepts,
                # each with an item
                all_extracted = (17, 21, 21 if with_sentences else 0)

                if flow == "separate_methods":
                    llm.extract_aspects_from_document(document, **kwargs)
                    assert check_references(document) == (
                        12,
                        16,
                        16 if with_sentences else 0,
                    )
                    for aspect in document.aspects:
                        llm.extract_concepts_from_aspect(aspect, document, **kwargs)
                    llm.extract_concepts_from_document(document, **kwargs)
                    assert check_references(document) == all_extracted

                elif flow == "extract_all":
                    llm.extract_all(document, **kwargs)
                    assert check_references(document) == all_extracted

                elif flow == "overwrite_existing":
                    llm.extract_all(document, **kwargs)
                    extract_by_separate_methods(
                        llm, document, overwrite_existing=True, **kwargs
                    )
                    assert check_references(document) == all_extracted
                    llm.extract_all(document, overwrite_existing=True, **kwargs)
                    assert check_references(document) == all_extracted

                elif flow == "added_instances":
                    llm.extract_all(document, **kwargs)
                    # An aspect with a sub-aspect, and a concept at each level, are
                    # added to the processed document: the aspects and concepts
                    # that it already has are copied with those that are added
                    document.add_aspects(
                        [create_aspect("Added aspect", reference_depth)]
                    )
                    document.add_concepts(
                        [create_concept("Added document concept", reference_depth)]
                    )
                    for instance in (
                        document.aspects[0],
                        document.aspects[0].aspects[0],
                    ):
                        instance.add_concepts(
                            [
                                create_concept(
                                    f"Added concept of {instance.name}", reference_depth
                                )
                            ]
                        )
                    added_aspect = document.get_aspect_by_name("Added aspect")
                    llm.extract_aspects_from_document(
                        document, from_aspects=[added_aspect], **kwargs
                    )
                    llm.extract_concepts_from_aspect(added_aspect, document, **kwargs)
                    llm.extract_concepts_from_document(
                        document,
                        from_concepts=[
                            document.get_concept_by_name("Added document concept")
                        ],
                        **kwargs,
                    )
                    # The concepts of the first aspect and of its sub-aspect are
                    # extracted again, with those that are added to them
                    llm.extract_concepts_from_aspect(
                        document.aspects[0], document, overwrite_existing=True, **kwargs
                    )
                    # 3 aspects and 3 sub-aspects, each with 2 items, and
                    # 10 concepts, each with an item
                    assert check_references(document) == (
                        28,
                        34,
                        34 if with_sentences else 0,
                    )

                check_clone(document)

    def test_document_relinks_references_to_its_paragraphs_and_sentences(self):
        """
        Tests that a document replaces the copies of its paragraphs and sentences,
        among the references of its aspects and of the extracted items, with
        the paragraphs and sentences themselves: each copy is replaced with
        the one that has the same unique ID, in place, also when the copy has
        other content, e.g. no sentences; a reference that the document has no
        paragraph or sentence with the same unique ID for is left as it is; and
        the serialized document is the same before and after, when the copies are
        equal to what they are copies of.

        Such copies are made when sub-aspects and concepts are assigned to an aspect,
        as they are copied with what they reference, and are replaced when the next
        extraction starts: here, an extracted sub-aspect is assigned to the aspect of
        a document before the sentences are segmented for a concept of the sub-aspect.

        LLM API calls are stubbed, i.e. no cassette is required.
        """
        litellm = llms_module.litellm
        sentence_texts = [
            ["The supplier delivers the goods.", "Delivery takes 30 days."],
            ["The buyer pays the price.", "Payment is due in 14 days."],
            ["This agreement is governed by the laws of Norway."],
        ]

        def create_document(with_sentences: bool = True) -> Document:
            """
            Creates a document of three paragraphs, with their sentences unless
            it is to be created without them, with an aspect and a concept that
            have the references that an extraction gives them: the aspect has
            the first two paragraphs and the second sentence of each, and
            the item of the concept has the third paragraph and its sentence.
            """
            document = Document(
                paragraphs=[
                    Paragraph(
                        raw_text=" ".join(texts),
                        sentences=[Sentence(raw_text=text) for text in texts]
                        if with_sentences
                        else [],
                    )
                    for texts in sentence_texts
                ]
            )
            document.aspects = [
                Aspect(
                    name="Duties",
                    description="Duties of the parties",
                    reference_depth="sentences" if with_sentences else "paragraphs",
                )
            ]
            document.concepts = [
                StringConcept(
                    name="Governing law",
                    description="Law that governs the agreement",
                    add_references=True,
                    reference_depth="sentences" if with_sentences else "paragraphs",
                )
            ]
            (aspect,) = document.aspects
            (concept,) = document.concepts
            aspect_items = []
            for paragraph in document.paragraphs[:2]:
                item = aspect._item_class(value=paragraph.raw_text)
                item.reference_paragraphs = [paragraph]
                item.reference_sentences = paragraph.sentences[1:]
                aspect_items.append(item)
            aspect.extracted_items = aspect_items  # ty: ignore[invalid-assignment]
            aspect.reference_paragraphs = document.paragraphs[:2]
            aspect.reference_sentences = [
                sentence
                for item in aspect_items
                for sentence in item.reference_sentences
            ]
            concept_item = concept._item_class(value="Norway")
            concept_item.reference_paragraphs = document.paragraphs[2:]
            concept_item.reference_sentences = list(document.paragraphs[2].sentences)
            concept.extracted_items = [concept_item]
            for instance in (aspect, concept):
                instance._is_processed = True
            return document

        def get_holders(document: Document) -> list[Any]:
            """
            Returns the aspect of the document, its items and the item of
            the concept, i.e. what holds references.
            """
            (aspect,) = document.aspects
            (concept,) = document.concepts
            return [aspect, *aspect.extracted_items, *concept.extracted_items]

        def get_reference_lists(document: Document) -> list[list[Any]]:
            """
            Returns the lists of the reference paragraphs and of the reference
            sentences of the aspect and of the items of the document.
            """
            return [
                references
                for holder in get_holders(document)
                for references in (
                    holder.reference_paragraphs,
                    holder.reference_sentences,
                )
            ]

        def replace_references_with_copies(document: Document) -> None:
            """
            Replaces each reference of the document with a copy of it.
            """
            for holder in get_holders(document):
                holder.reference_paragraphs = [
                    paragraph.clone() for paragraph in holder.reference_paragraphs
                ]
                holder.reference_sentences = [
                    sentence.clone() for sentence in holder.reference_sentences
                ]

        def get_reference_positions(document: Document) -> list[Any]:
            """
            Checks that each reference of the document is a paragraph or
            a sentence of the document itself, i.e. the same object, and returns
            the positions of the references of each holder in the document.
            """
            positions = []
            for holder in get_holders(document):
                paragraph_positions = []
                for paragraph in holder.reference_paragraphs:
                    position = document.get_paragraph_index(paragraph)
                    assert paragraph is document.paragraphs[position]
                    paragraph_positions.append(position)
                sentence_positions = []
                for sentence in holder.reference_sentences:
                    paragraph_position, position = document.get_sentence_index(sentence)
                    document_paragraph = document.paragraphs[paragraph_position]
                    assert sentence is document_paragraph.sentences[position]
                    sentence_positions.append((paragraph_position, position))
                positions.append((paragraph_positions, sentence_positions))
            return positions

        expected_positions = [
            ([0, 1], [(0, 1), (1, 1)]),
            ([0], [(0, 1)]),
            ([1], [(1, 1)]),
            ([2], [(2, 0)]),
        ]

        # === Equal copies are replaced, in place ===
        document = create_document()
        assert get_reference_positions(document) == expected_positions
        serialized = document.to_dict()
        replace_references_with_copies(document)
        (aspect,) = document.aspects
        assert aspect.reference_paragraphs[0] is not document.paragraphs[0]
        assert aspect.reference_sentences[0] is not document.paragraphs[0].sentences[1]
        # Equal copies are serialized as what they are copies of
        assert document.to_dict() == serialized
        reference_lists = get_reference_lists(document)
        document._relink_references()
        assert get_reference_positions(document) == expected_positions
        assert document.to_dict() == serialized
        assert document.to_json() == json.dumps(serialized, ensure_ascii=False)
        # The copies are replaced in the lists that the aspect and the items have
        assert all(
            references is references_before
            for references, references_before in zip(
                get_reference_lists(document), reference_lists, strict=True
            )
        )
        # Nothing changes when there is nothing to replace
        document._relink_references()
        assert get_reference_positions(document) == expected_positions
        assert document.to_dict() == serialized

        # === A reference with no counterpart in the document is left as it is ===
        document = create_document()
        replace_references_with_copies(document)
        (aspect,) = document.aspects
        other_paragraph = Paragraph(
            raw_text="Another text. Of another document.",
            sentences=[
                Sentence(raw_text="Another text."),
                Sentence(raw_text="Of another document."),
            ],
        )
        aspect.reference_paragraphs = [
            aspect.reference_paragraphs[0],
            other_paragraph,
            aspect.reference_paragraphs[1],
        ]
        aspect.reference_sentences = [
            other_paragraph.sentences[1],
            *aspect.reference_sentences,
        ]
        document._relink_references()
        assert [id(paragraph) for paragraph in aspect.reference_paragraphs] == [
            id(document.paragraphs[0]),
            id(other_paragraph),
            id(document.paragraphs[1]),
        ]
        assert [id(sentence) for sentence in aspect.reference_sentences] == [
            id(other_paragraph.sentences[1]),
            id(document.paragraphs[0].sentences[1]),
            id(document.paragraphs[1].sentences[1]),
        ]

        # === A copy with other content is replaced as well ===
        # The copies have what the paragraphs and sentences of the document had
        # when they were copied, e.g. the custom data that is changed afterwards
        document = create_document()
        replace_references_with_copies(document)
        document.paragraphs[0].custom_data = {"page": 1}
        document.paragraphs[0].sentences[1].custom_data = {"page": 1}
        (aspect,) = document.aspects
        assert aspect.reference_paragraphs[0] != document.paragraphs[0]
        assert aspect.reference_paragraphs[0].custom_data == {}
        document._relink_references()
        assert get_reference_positions(document) == expected_positions
        assert aspect.reference_paragraphs[0].custom_data == {"page": 1}
        assert aspect.extracted_items[0].reference_sentences[0].custom_data == {
            "page": 1
        }

        # === Paragraphs without sentences, and a document without text ===
        document = create_document(with_sentences=False)
        serialized = document.to_dict()
        replace_references_with_copies(document)
        document._relink_references()
        assert get_reference_positions(document) == [
            ([0, 1], []),
            ([0], []),
            ([1], []),
            ([2], []),
        ]
        assert document.to_dict() == serialized
        image_document = Document(images=[self.test_img_png_invoice])
        image_document.concepts = [
            StringConcept(name="Title", description="Title of the document")
        ]
        image_document._relink_references()

        # === Copies made by an assignment are replaced by the next extraction ===
        # A sub-aspect is assigned to the aspect, i.e. copied with its reference
        # paragraphs, before the sentences are segmented: the copies would be left
        # without the sentences that the concept of the sub-aspect is extracted with
        prompts: list[str] = []

        class SentenceSplitter:
            """
            Replaces the SaT model: splits a text after each full stop.
            """

            def split(self, texts: list[str], **kwargs: Any) -> list[list[str]]:
                """
                Splits each of the texts into sentences.

                :param texts: The texts of the paragraphs.
                :type texts: list[str]
                :param kwargs: The options of the segmentation, e.g. the batch
                    size, which the stub does not use.
                :type kwargs: Any
                :return: The sentences of each paragraph.
                :rtype: list[list[str]]
                """
                return [re.split(r"(?<=\.) ", text) for text in texts]

        async def acompletion_stub(**kwargs: Any):
            """
            Simulates the LLM API: the concept gets an item that references
            the second sentence of the first paragraph that the prompt lists.
            """
            prompts.append(kwargs["messages"][-1]["content"])
            content = [
                {
                    "concept_id": "C0",
                    "extracted_items": [
                        {
                            "value": "30 days",
                            "reference_paragraphs": [
                                {
                                    "reference_paragraph_id": "P0",
                                    "reference_sentence_ids": ["P0-S1"],
                                }
                            ],
                        }
                    ],
                }
            ]
            return types.SimpleNamespace(
                choices=[
                    types.SimpleNamespace(
                        message=types.SimpleNamespace(content=json.dumps(content))
                    )
                ],
                usage=types.SimpleNamespace(prompt_tokens=1, completion_tokens=1),
            )

        document = create_document(with_sentences=False)
        document.remove_all_concepts()
        (aspect,) = document.aspects
        sub_aspect = Aspect(
            name="Deadlines",
            description="Deadlines of the duties",
            concepts=[
                StringConcept(
                    name="Delivery time",
                    description="Time that the delivery takes",
                    add_references=True,
                    reference_depth="sentences",
                )
            ],
        )
        sub_aspect.extracted_items = aspect.extracted_items
        sub_aspect.reference_paragraphs = aspect.reference_paragraphs
        sub_aspect._is_processed = True
        aspect.aspects = [sub_aspect]
        (sub_aspect,) = aspect.aspects
        assert sub_aspect.reference_paragraphs[0] is not document.paragraphs[0]
        llm = DocumentLLM(model="openai/gpt-6-luna", api_key="test_api_key")
        with (
            patch.object(litellm, "acompletion", new=acompletion_stub),
            patch.object(
                documents_module,
                "_get_sat_model",
                new=lambda model_id: SentenceSplitter(),
            ),
        ):
            llm.extract_concepts_from_aspect(aspect, document)
        # The prompt lists the sentences of the paragraphs of the sub-aspect
        (prompt,) = prompts
        assert all(text in prompt for text in [*sentence_texts[0], *sentence_texts[1]])
        (item,) = sub_aspect.concepts[0].extracted_items
        assert item.reference_paragraphs[0] is document.paragraphs[0]
        assert item.reference_sentences[0] is document.paragraphs[0].sentences[1]
        for extracted_aspect in (aspect, sub_aspect):
            assert [
                id(paragraph) for paragraph in extracted_aspect.reference_paragraphs
            ] == [id(paragraph) for paragraph in document.paragraphs[:2]]
            for aspect_item, paragraph in zip(
                extracted_aspect.extracted_items, document.paragraphs[:2], strict=True
            ):
                assert aspect_item.reference_paragraphs[0] is paragraph

    def test_aspect_references_are_told_apart_by_unique_id(self):
        """
        Tests that the references of the extracted items of an aspect are added
        to the references of the aspect by their unique IDs: a paragraph or
        a sentence that the aspect already has a copy of, with the same unique ID
        and other content, e.g. without the sentences of the original, is not
        added again.

        Such a copy is not equal to the original, so it was taken for another
        reference: the list of the references of the aspect was extended in place
        and then rejected, with ``ValueError`` for duplicates, and kept
        the duplicate.

        LLM API calls are stubbed, i.e. no cassette is required.
        """
        litellm = llms_module.litellm
        sentence_texts = [
            ["The supplier delivers the goods.", "Delivery takes 30 days."],
            ["The buyer pays the price.", "Payment is due in 14 days."],
        ]

        def create_document() -> Document:
            """
            Creates a document of two paragraphs with their sentences, with
            an aspect that has sentences as its items.
            """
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
                Aspect(
                    name="Deadlines",
                    description="Clauses on deadlines",
                    reference_depth="sentences",
                )
            ]
            return document

        def create_copies(document: Document) -> tuple[Any, Any]:
            """
            Returns a copy of the first paragraph of the document without its
            sentences, and a copy of its second sentence with other custom
            data: each has the unique ID of the original, and is not equal to it.
            """
            paragraph = document.paragraphs[0]
            paragraph_copy = Paragraph.from_dict(
                {**paragraph.to_dict(), "sentences": []}
            )
            sentence_copy = paragraph.sentences[1].clone()
            sentence_copy.custom_data = {"page": 1}
            for original, copy in (
                (paragraph, paragraph_copy),
                (paragraph.sentences[1], sentence_copy),
            ):
                assert copy.unique_id == original.unique_id
                assert copy != original
                assert copy not in [original]
            return paragraph_copy, sentence_copy

        # === An aspect that has the copies as its references is extracted ===
        # The references that an aspect has are kept, and those of its items
        # are added to them
        async def acompletion_stub(**kwargs: Any):
            """
            Simulates the LLM API: the second sentence of each paragraph is
            extracted for the aspect.
            """
            content = [
                {
                    "aspect_id": "A0",
                    "paragraphs": [
                        {
                            "paragraph_id": f"P{position}",
                            "sentences": [{"sentence_id": f"P{position}-S1"}],
                        }
                        for position in range(2)
                    ],
                }
            ]
            return types.SimpleNamespace(
                choices=[
                    types.SimpleNamespace(
                        message=types.SimpleNamespace(content=json.dumps(content))
                    )
                ],
                usage=types.SimpleNamespace(prompt_tokens=1, completion_tokens=1),
            )

        document = create_document()
        (aspect,) = document.aspects
        paragraphs = document.paragraphs
        paragraph_copy, sentence_copy = create_copies(document)
        aspect.reference_paragraphs = [paragraph_copy]
        aspect.reference_sentences = [sentence_copy]
        llm = DocumentLLM(model="openai/gpt-6-luna", api_key="test_api_key")
        with patch.object(litellm, "acompletion", new=acompletion_stub):
            llm.extract_aspects_from_document(document)
        assert [item.value for item in aspect.extracted_items] == [
            sentence_texts[0][1],
            sentence_texts[1][1],
        ]
        # Each paragraph and sentence is a reference of the aspect once: that
        # of the document, which replaces its copy when the extraction starts
        assert [id(paragraph) for paragraph in aspect.reference_paragraphs] == [
            id(paragraphs[0]),
            id(paragraphs[1]),
        ]
        assert [id(sentence) for sentence in aspect.reference_sentences] == [
            id(paragraphs[0].sentences[1]),
            id(paragraphs[1].sentences[1]),
        ]

        # === The references of the items are added to an aspect that has copies ===
        # Here, the copies are not replaced first, as they are when an extraction
        # starts: the references of the items, some of which several items have,
        # are added to those of the aspect as they are
        document = create_document()
        (aspect,) = document.aspects
        paragraphs = document.paragraphs
        paragraph_copy, sentence_copy = create_copies(document)
        aspect.reference_paragraphs = [paragraph_copy]
        aspect.reference_sentences = [sentence_copy]
        references_before = (aspect.reference_paragraphs, aspect.reference_sentences)
        items = []
        for paragraph_position, sentence_position in [(1, 0), (0, 1), (0, 0), (1, 0)]:
            sentence = paragraphs[paragraph_position].sentences[sentence_position]
            item = aspect._item_class(value=sentence.raw_text)
            item.reference_paragraphs = [paragraphs[paragraph_position]]
            item.reference_sentences = [sentence]
            items.append(item)
        aspect.extracted_items = items  # ty: ignore[invalid-assignment]
        aspect._add_references_of_extracted_items()
        # The copies that the aspect had are kept, and what they are copies of
        # is not added: the other references follow in the order of the items
        assert [id(paragraph) for paragraph in aspect.reference_paragraphs] == [
            id(paragraph_copy),
            id(paragraphs[1]),
        ]
        assert [id(sentence) for sentence in aspect.reference_sentences] == [
            id(sentence_copy),
            id(paragraphs[1].sentences[0]),
            id(paragraphs[0].sentences[0]),
        ]
        # The lists that the aspect had are not extended in place
        assert references_before == ([paragraph_copy], [sentence_copy])

    def test_concepts_of_aspects_that_reference_another_document(self):
        """
        Tests that concepts are extracted from an aspect and from its sub-aspect
        whose reference paragraphs are not paragraphs of the document, as when
        the aspects were extracted from another document and assigned to this
        one. Such references have no counterpart in the document and are left as
        they are, also when a reference of an item of the sub-aspect is not equal
        to the reference of the sub-aspect with the same unique ID. The items of
        the concepts reference the paragraphs of the aspect and of the sub-aspect.

        The concepts of a sub-aspect are extracted with a temporary document,
        built from the paragraphs of the sub-aspect, which holds a copy of
        the sub-aspect: the sub-aspect is to stay equal to that copy, so
        the references of the copy are not replaced with the paragraphs of
        the temporary document.

        LLM API calls are stubbed, i.e. no cassette is required.
        """
        litellm = llms_module.litellm

        async def acompletion_stub(**kwargs: Any):
            """
            Simulates the LLM API: each aspect gets the first two paragraphs that
            the prompt lists, and each concept an item that references the first
            one.
            """
            prompt = kwargs["messages"][-1]["content"]
            concept_ids = re.findall(r"<concept_id>(C\d+)</concept_id>", prompt)
            aspect_ids = re.findall(r"<aspect_id>(A\d+)</aspect_id>", prompt)
            content = [
                {
                    "concept_id": concept_id,
                    "extracted_items": [
                        {"value": "30 days", "reference_paragraph_ids": ["P0"]}
                    ],
                }
                for concept_id in concept_ids
            ] or [
                {"aspect_id": aspect_id, "paragraph_ids": ["P0", "P1"]}
                for aspect_id in aspect_ids
            ]
            return types.SimpleNamespace(
                choices=[
                    types.SimpleNamespace(
                        message=types.SimpleNamespace(content=json.dumps(content))
                    )
                ],
                usage=types.SimpleNamespace(prompt_tokens=1, completion_tokens=1),
            )

        with patch.object(litellm, "acompletion", new=acompletion_stub):
            for with_unequal_reference in (False, True):
                llm = DocumentLLM(model="openai/gpt-6-luna", api_key="test_api_key")
                source_document = Document(
                    raw_text="The supplier delivers the goods in 30 days.\n\n"
                    "The buyer pays the price in 14 days.\n\n"
                    "This agreement is governed by the laws of Norway."
                )
                source_document.aspects = [
                    Aspect(
                        name="Duties",
                        description="Duties of the parties",
                        aspects=[
                            Aspect(
                                name="Deadlines",
                                description="Deadlines of the duties",
                            )
                        ],
                    )
                ]
                llm.extract_aspects_from_document(source_document)

                # The aspects are assigned to a document with other paragraphs
                document = Document(raw_text="Another text.\n\nOf another document.")
                document.aspects = source_document.aspects
                (aspect,) = document.aspects
                (sub_aspect,) = aspect.aspects
                unequal_reference = None
                if with_unequal_reference:
                    # A reference of an item of the sub-aspect has other content
                    # than the reference of the sub-aspect with the same unique ID
                    item = sub_aspect.extracted_items[0]
                    unequal_reference = item.reference_paragraphs[0].clone()
                    unequal_reference.custom_data = {"page": 1}
                    item.reference_paragraphs = [unequal_reference]
                    assert unequal_reference != sub_aspect.reference_paragraphs[0]
                for instance in (aspect, sub_aspect):
                    instance.concepts = [
                        StringConcept(
                            name=f"Delivery time in {instance.name}",
                            description="Time that the delivery takes",
                            add_references=True,
                        )
                    ]
                references_before = [
                    [id(paragraph) for paragraph in instance.reference_paragraphs]
                    for instance in (aspect, sub_aspect)
                ]
                llm.extract_concepts_from_aspect(aspect, document)

                for instance, reference_ids in zip(
                    (aspect, sub_aspect), references_before, strict=True
                ):
                    # The references of the aspect are left as they are: none of
                    # them is a paragraph of the document
                    assert len(instance.reference_paragraphs) == 2
                    assert [
                        id(paragraph) for paragraph in instance.reference_paragraphs
                    ] == reference_ids
                    for paragraph in instance.reference_paragraphs:
                        with pytest.raises(ValueError, match="was not found"):
                            document.get_paragraph_index(paragraph)
                    # The item of the concept references the first of them
                    (concept,) = instance.concepts
                    (concept_item,) = concept.extracted_items
                    (reference_paragraph,) = concept_item.reference_paragraphs
                    assert reference_paragraph is instance.reference_paragraphs[0]
                if unequal_reference is not None:
                    (reference_paragraph,) = sub_aspect.extracted_items[
                        0
                    ].reference_paragraphs
                    assert reference_paragraph is unequal_reference

    def test_concepts_of_sub_aspect_extracted_in_several_calls(self):
        """
        Tests that the concepts of a sub-aspect are extracted also when it takes
        more than one call: a call per concept (``max_items_per_call=1``), a call
        for each group of concepts with the same extraction params, and a call
        that is made again after another call for the sub-aspect is completed.

        Each call checks that the aspect is assigned to the document. For
        a sub-aspect, the document is one built from the paragraphs of its parent
        aspect, which holds a copy of the sub-aspect made before the extraction.
        The sub-aspect is told from the other aspects by its unique ID. It was
        compared with the copy, which it was no longer equal to once a call had
        given a concept its items: ``ValueError`` was raised for the next call.

        LLM API calls are stubbed, i.e. no cassette is required.
        """
        litellm = llms_module.litellm
        justified_concept_name = "Notice period"
        # The names of the concepts that are extracted with justifications
        justified_concept_names: set[str] = set()
        # The names of the concepts of each request, and the names of the concepts
        # that the first response is invalid for
        requests: list[list[str]] = []
        invalid_first_response_for: set[str] = set()

        async def acompletion_stub(**kwargs: Any):
            """
            Simulates the LLM API: each aspect gets the paragraphs of the prompt,
            and each concept gets one item, with a justification for the concept
            that is extracted with justifications. As for a real request,
            the call is suspended until the response arrives.
            """
            await asyncio.sleep(0)
            prompt = kwargs["messages"][-1]["content"]
            concept_ids = re.findall(r"<concept_id>(C\d+)</concept_id>", prompt)
            concept_names = re.findall(r"<concept_name>(.+?)</concept_name>", prompt)
            if concept_ids:
                requests.append(concept_names)
                item: Any = "30 days"
                if justified_concept_names.intersection(concept_names):
                    item = {"value": "30 days", "justification": "Stated in the text."}
                content = json.dumps(
                    [
                        {"concept_id": concept_id, "extracted_items": [item]}
                        for concept_id in concept_ids
                    ]
                )
                invalid_names = invalid_first_response_for.intersection(concept_names)
                if invalid_names:
                    invalid_first_response_for.difference_update(invalid_names)
                    content = "<<<not-json>>>"
            else:
                content = json.dumps(
                    [
                        {"aspect_id": aspect_id, "paragraph_ids": ["P0", "P1"]}
                        for aspect_id in re.findall(
                            r"<aspect_id>(A\d+)</aspect_id>", prompt
                        )
                    ]
                )
            return types.SimpleNamespace(
                choices=[
                    types.SimpleNamespace(
                        message=types.SimpleNamespace(content=content)
                    )
                ],
                usage=types.SimpleNamespace(prompt_tokens=1, completion_tokens=1),
            )

        def create_document(with_justified_concept: bool = False) -> Document:
            """
            Creates a document with an aspect that has a concept and a sub-aspect
            with two concepts, the second of which is optionally extracted with
            justifications, i.e. in a call of its own.
            """
            justified_concept_names.clear()
            if with_justified_concept:
                justified_concept_names.add(justified_concept_name)
            document = Document(
                raw_text="The supplier delivers the goods in 30 days.\n\n"
                "Either party may terminate with a notice of 30 days."
            )
            document.aspects = [
                Aspect(
                    name="Duties",
                    description="Duties of the parties",
                    concepts=[
                        StringConcept(
                            name="Parties", description="Parties that have duties"
                        )
                    ],
                    aspects=[
                        Aspect(
                            name="Deadlines",
                            description="Deadlines of the duties",
                            concepts=[
                                StringConcept(
                                    name="Delivery time",
                                    description="Time that the delivery takes",
                                ),
                                StringConcept(
                                    name=justified_concept_name,
                                    description="Period of the notice of termination",
                                    add_justifications=with_justified_concept,
                                ),
                            ],
                        )
                    ],
                )
            ]
            return document

        def check_concepts_extracted(document: Document) -> None:
            """
            Checks that each concept of the aspect and of its sub-aspect has
            its item.
            """
            (aspect,) = document.aspects
            (sub_aspect,) = aspect.aspects
            for concept in [*aspect.concepts, *sub_aspect.concepts]:
                (item,) = concept.extracted_items
                assert item.value == "30 days", concept.name
                assert (item.justification is not None) == concept.add_justifications

        sub_aspect_requests = [["Delivery time"], [justified_concept_name]]
        with patch.object(litellm, "acompletion", new=acompletion_stub):
            for use_extract_all in (False, True):

                def extract(document: Document, **kwargs: Any) -> None:
                    """
                    Extracts the concepts of the aspect and of its sub-aspect,
                    after the aspects, with the methods of each step or with
                    the method that does all of them.
                    """
                    llm = DocumentLLM(model="openai/gpt-6-luna", api_key="test_api_key")
                    requests.clear()
                    if use_extract_all:  # noqa: B023
                        llm.extract_all(document, **kwargs)
                    else:
                        llm.extract_aspects_from_document(document, **kwargs)
                        llm.extract_concepts_from_aspect(
                            document.aspects[0], document, **kwargs
                        )

                # === A call per concept ===
                document = create_document()
                extract(document, max_items_per_call=1)
                check_concepts_extracted(document)
                assert requests == [["Parties"], *sub_aspect_requests]

                # === A call for each group of concepts with the same params ===
                document = create_document(with_justified_concept=True)
                extract(document)
                check_concepts_extracted(document)
                assert requests == [["Parties"], *sub_aspect_requests]

                # === A call that is made again when another call is completed ===
                # With concurrency, each concept is extracted in a call of its
                # own, and the calls with invalid data are made again when all
                # the calls are made
                document = create_document()
                invalid_first_response_for.add("Delivery time")
                extract(document, use_concurrency=True)
                assert not invalid_first_response_for
                check_concepts_extracted(document)
                assert sorted(requests) == sorted(
                    [["Parties"], *sub_aspect_requests, ["Delivery time"]]
                )

            # === An aspect that the document does not have is rejected, as before ===
            document = create_document()
            other_document = create_document()
            other_document.aspects[0].description = "Another description"
            llm = DocumentLLM(model="openai/gpt-6-luna", api_key="test_api_key")
            llm.extract_aspects_from_document(other_document)
            llm.extract_aspects_from_document(document)
            requests.clear()
            with pytest.raises(ValueError, match="must be assigned to the document"):
                llm.extract_concepts_from_aspect(other_document.aspects[0], document)
            assert not requests

    def test_call_made_again_continues_from_part_that_failed(self):
        """
        Tests that a call whose content is sent to an LLM in parts, i.e. with
        a max number of paragraphs per call, is continued from the part that
        the LLM returned invalid data for when the call is made again:
        the parts that were answered with valid data are not sent again, and what
        was extracted from them is kept. Nothing of the failed attempt for a part
        is kept. The retries are those of the call, not of each part, and
        a fallback LLM extracts from all the parts, with retries continued in
        the same way.

        Each time such a call was made again, all its parts were sent again.

        LLM API calls are stubbed, i.e. no cassette is required.
        """
        litellm = llms_module.litellm
        primary_model = "openai/gpt-6-luna"
        fallback_model = "openai/gpt-5.6-luna"
        n_parts = 4
        paragraph_texts = [
            f"Clause {number}: a duty of the parties." for number in range(1, 5)
        ]
        invalid = "<<<not-json>>>"
        # The responses to the requests of a model for an aspect or a concept and
        # a part, in turn, by the model, the name of the aspect or concept and
        # the number of the clause of the part: the invalid text, or a response
        # to give instead of the default one, with an item for the part
        responses: dict[tuple[str, str, int], list[Any]] = {}
        # The requests sent: the model, the name, and the number of the clause
        requests: list[tuple[str, str, int]] = []

        async def acompletion_stub(**kwargs: Any):
            """
            Simulates the LLM API, which is sent one paragraph in each request.
            """
            await asyncio.sleep(0)
            prompt = kwargs["messages"][-1]["content"]
            model = kwargs["model"]
            (clause,) = {int(number) for number in re.findall(r"Clause (\d)", prompt)}
            concept_names = re.findall(r"<concept_name>(.+?)</concept_name>", prompt)
            aspect_names = re.findall(r"<aspect_name>(.+?)</aspect_name>", prompt)
            (name,) = concept_names or aspect_names
            request = (model, name, clause)
            requests.append(request)
            content = responses[request].pop(0) if responses.get(request) else None
            if content is None:
                content = (
                    [{"concept_id": "C0", "extracted_items": [f"{model}: {clause}"]}]
                    if concept_names
                    else [{"aspect_id": "A0", "paragraph_ids": ["P0"]}]
                )
            if content != invalid:
                content = json.dumps(content)
            return types.SimpleNamespace(
                choices=[
                    types.SimpleNamespace(
                        message=types.SimpleNamespace(content=content)
                    )
                ],
                usage=types.SimpleNamespace(prompt_tokens=10, completion_tokens=5),
            )

        def create_llm(with_fallback: bool = False, **kwargs: Any) -> DocumentLLM:
            """
            Creates an LLM, optionally with a fallback LLM.
            """
            llm = DocumentLLM(model=primary_model, api_key="test_api_key", **kwargs)
            if with_fallback:
                llm.fallback_models = [
                    DocumentLLM(
                        model=fallback_model, api_key="test_api_key", is_fallback=True
                    )
                ]
            return llm

        def create_document(**concept_kwargs: Any) -> Document:
            """
            Creates a document of four paragraphs with a concept.
            """
            document = Document(raw_text="\n\n".join(paragraph_texts))
            document.concepts = [
                StringConcept(
                    name="Duty", description="Duty of the parties", **concept_kwargs
                )
            ]
            return document

        def set_responses(
            request_responses: dict[tuple[str, str, int], list[Any]],
        ) -> None:
            """
            Sets the responses to give instead of the default ones, and resets
            the record of the requests.
            """
            responses.clear()
            responses.update(request_responses)
            requests.clear()

        def sent_parts(model: str, name: str = "Duty") -> list[int]:
            """
            Returns the numbers of the clauses of the parts sent to the model
            for the aspect or concept, in the order of the requests.
            """
            return [
                clause
                for request_model, request_name, clause in requests
                if (request_model, request_name) == (model, name)
            ]

        with patch.object(litellm, "acompletion", new=acompletion_stub):
            # === Invalid data for a part: the call is continued from that part ===
            llm = create_llm()
            document = create_document()
            set_responses({(primary_model, "Duty", 3): [invalid]})
            (concept,) = llm.extract_concepts_from_document(
                document, max_paragraphs_to_analyze_per_call=1
            )
            assert sent_parts(primary_model) == [1, 2, 3, 3, 4]
            # An item from each part, in the order of the parts
            assert [item.value for item in concept.extracted_items] == [
                f"{primary_model}: {clause}" for clause in range(1, n_parts + 1)
            ]
            usage = llm.get_usage()[0].usage
            assert len(usage.calls) == 5
            assert (usage.input, usage.output) == (50, 25)

            # === Nothing of a failed attempt for a part is kept ===
            # The response for the second part gives an item, and is then found
            # invalid for a paragraph that the part does not have
            llm = create_llm()
            document = Document(raw_text="\n\n".join(paragraph_texts))
            document.aspects = [
                Aspect(
                    name="Duties",
                    description="Duties of the parties",
                    add_justifications=True,
                )
            ]

            def get_aspect_response(*paragraphs: tuple[str, str]) -> list[Any]:
                """
                Returns the response with the given paragraphs for the aspect,
                each as its ID and the justification.
                """
                return [
                    {
                        "aspect_id": "A0",
                        "paragraphs": [
                            {"paragraph_id": paragraph_id, "justification": text}
                            for paragraph_id, text in paragraphs
                        ],
                    }
                ]

            set_responses(
                {
                    (primary_model, "Duties", clause): [
                        get_aspect_response(("P0", f"Justification {clause}"))
                    ]
                    for clause in (1, 3, 4)
                }
                | {
                    (primary_model, "Duties", 2): [
                        get_aspect_response(("P0", "Failed attempt"), ("P7", "None")),
                        get_aspect_response(("P0", "Justification 2")),
                    ]
                }
            )
            (aspect,) = llm.extract_aspects_from_document(
                document, max_paragraphs_to_analyze_per_call=1
            )
            assert sent_parts(primary_model, "Duties") == [1, 2, 2, 3, 4]
            assert [
                (item.value, item.justification) for item in aspect.extracted_items
            ] == [
                (text, f"Justification {position + 1}")
                for position, text in enumerate(paragraph_texts)
            ]
            assert aspect.reference_paragraphs == document.paragraphs

            # === The retries are those of the call, not of each part ===
            llm = create_llm(max_retries_invalid_data=1)
            document = create_document()
            set_responses(
                {
                    (primary_model, "Duty", 2): [invalid],
                    (primary_model, "Duty", 3): [invalid],
                }
            )
            with pytest.raises(ModelExtractionError) as exc_info:
                llm.extract_concepts_from_document(
                    document, max_paragraphs_to_analyze_per_call=1
                )
            assert exc_info.value.retry_count == 1
            assert sent_parts(primary_model) == [1, 2, 2, 3]
            assert not document.concepts[0].extracted_items

            # === A concept with a single occurrence ===
            # The first part has no item; the parts after the one that gives
            # the item are not sent, as before
            llm = create_llm()
            document = create_document(singular_occurrence=True)
            set_responses(
                {
                    (primary_model, "Duty", 1): [
                        [{"concept_id": "C0", "extracted_items": []}]
                    ],
                    (primary_model, "Duty", 2): [invalid],
                }
            )
            (concept,) = llm.extract_concepts_from_document(
                document, max_paragraphs_to_analyze_per_call=1
            )
            assert sent_parts(primary_model) == [1, 2, 2]
            assert [item.value for item in concept.extracted_items] == [
                f"{primary_model}: 2"
            ]

            # === A fallback LLM extracts from all the parts ===
            # ... and is continued from the part that it fails for
            llm = create_llm(with_fallback=True, max_retries_invalid_data=0)
            document = create_document()
            set_responses(
                {
                    (primary_model, "Duty", 2): [invalid],
                    (fallback_model, "Duty", 3): [invalid],
                }
            )
            (concept,) = llm.extract_concepts_from_document(
                document, max_paragraphs_to_analyze_per_call=1
            )
            assert sent_parts(primary_model) == [1, 2]
            assert sent_parts(fallback_model) == [1, 2, 3, 3, 4]
            # The items are those of the fallback LLM only
            assert [item.value for item in concept.extracted_items] == [
                f"{fallback_model}: {clause}" for clause in range(1, n_parts + 1)
            ]

            # === With concurrency: each call is continued on its own ===
            llm = create_llm()
            document = Document(raw_text="\n\n".join(paragraph_texts))
            document.concepts = [
                StringConcept(name=name, description=f"{name} of the parties")
                for name in ("Duty", "Right")
            ]
            set_responses(
                {
                    (primary_model, "Duty", 2): [invalid],
                    (primary_model, "Right", 4): [invalid],
                }
            )
            llm.extract_concepts_from_document(
                document, max_paragraphs_to_analyze_per_call=1, use_concurrency=True
            )
            assert sent_parts(primary_model, "Duty") == [1, 2, 2, 3, 4]
            assert sent_parts(primary_model, "Right") == [1, 2, 3, 4, 4]
            for concept in document.concepts:
                assert [item.value for item in concept.extracted_items] == [
                    f"{primary_model}: {clause}" for clause in range(1, n_parts + 1)
                ]

    @pytest.mark.parametrize(
        "method_name",
        [
            "extract_all_async",
            "extract_aspects_from_document_async",
            "extract_concepts_from_aspect_async",
            "extract_concepts_from_document_async",
        ],
    )
    def test_sentences_segmented_without_blocking_event_loop(self, method_name: str):
        """
        Tests that the async extraction methods segment the sentences of a document
        in a worker thread: the other tasks of the event loop run while the SaT
        model segments them.

        No LLM API calls are made, i.e. no cassette is required.
        """
        litellm = llms_module.litellm
        segmentation_started = threading.Event()
        loop_ran_during_segmentation = threading.Event()

        class WaitingSentenceSplitter:
            """
            Replaces the SaT model: splits a text after each full stop once another
            task of the event loop has run, which it cannot while the segmentation
            blocks the event loop.
            """

            def split(self, texts: list[str], **kwargs: Any) -> list[list[str]]:
                """
                Splits each of the texts into sentences.

                :param texts: The texts of the paragraphs.
                :type texts: list[str]
                :param kwargs: The options of the segmentation, e.g. the batch
                    size, which the stub does not use.
                :type kwargs: Any
                :return: The sentences of each paragraph.
                :rtype: list[list[str]]
                """
                segmentation_started.set()
                assert loop_ran_during_segmentation.wait(timeout=10), (
                    "The event loop was blocked while the sentences were segmented"
                )
                return [re.split(r"(?<=\.) ", text) for text in texts]

        async def acompletion_stub(**kwargs: Any) -> Any:
            """
            Simulates the LLM API: the first paragraph is extracted for an aspect
            with paragraphs as its references, and nothing else is extracted.
            """
            prompt = kwargs["messages"][-1]["content"]
            concept_ids = re.findall(r"<concept_id>(C\d+)</concept_id>", prompt)
            aspect_ids = re.findall(r"<aspect_id>(A\d+)</aspect_id>", prompt)
            if concept_ids:
                content = [
                    {"concept_id": i, "extracted_items": []} for i in concept_ids
                ]
            elif "<sentence id=" in prompt:
                content = [{"aspect_id": i, "paragraphs": []} for i in aspect_ids]
            else:
                content = [
                    {"aspect_id": i, "paragraph_ids": ["P0"]} for i in aspect_ids
                ]
            return types.SimpleNamespace(
                choices=[
                    types.SimpleNamespace(
                        message=types.SimpleNamespace(content=json.dumps(content))
                    )
                ],
                usage=types.SimpleNamespace(prompt_tokens=1, completion_tokens=1),
            )

        async def run_during_segmentation() -> None:
            """
            Runs on the event loop once the segmentation has started.
            """
            while not segmentation_started.is_set():
                await asyncio.sleep(0.01)
            loop_ran_during_segmentation.set()

        def create_concept() -> StringConcept:
            """
            Creates a concept with references to sentences.
            """
            return StringConcept(
                name="Duty",
                description="A duty of a party",
                add_references=True,
                reference_depth="sentences",
            )

        async def run() -> Document:
            """
            Runs the extraction method, and the task that is to run meanwhile.
            """
            document = Document(raw_text="First duty. Second duty.\n\nThird duty.")
            llm = DocumentLLM(model="openai/gpt-6-luna", api_key="test_api_key")
            if method_name == "extract_concepts_from_aspect_async":
                # The aspect is extracted first, when nothing requires sentences:
                # they are segmented for the concept of the aspect, attached after
                document.aspects = [
                    Aspect(name="Duties", description="Duties of the parties")
                ]
                await llm.extract_aspects_from_document_async(document)
                assert not document.sentences
                (aspect,) = document.aspects
                aspect.concepts = [create_concept()]
                extraction = llm.extract_concepts_from_aspect_async(aspect, document)
            else:
                document.aspects = [
                    Aspect(
                        name="Duties",
                        description="Duties of the parties",
                        reference_depth="sentences",
                        concepts=[create_concept()],
                    )
                ]
                document.concepts = [create_concept()]
                extraction = getattr(llm, method_name)(document)
            await asyncio.gather(extraction, run_during_segmentation())
            return document

        with (
            patch.object(litellm, "acompletion", new=acompletion_stub),
            patch.object(
                documents_module,
                "_get_sat_model",
                new=lambda model_id: WaitingSentenceSplitter(),
            ),
        ):
            document = asyncio.run(run())
        assert [len(p.sentences) for p in document.paragraphs] == [2, 1]

    def test_llm_refusal_is_retried_and_falls_back(self):
        """
        Tests that an extraction that the LLM or its provider declines to answer
        is handled as invalid data is: the refused answer is not used, also if it is
        valid JSON, the request is sent again up to ``max_retries_invalid_data``
        times, as the verdict can differ on another request, and then to the fallback
        models. If none of them answers, ``ModelRefusalError``, a subclass of
        ``ModelExtractionError``, is raised, or a warning is logged instead, and each
        refused request is recorded in the usage with its refusal:

        - the ``content_filter`` finish reason, which litellm reports for
          a refusal of a model and for the content filter of a provider;
        - the refusal of OpenAI's ``refusal`` field of the message;
        - a request that the provider blocked, or whose answer it blocked, which
          litellm raises as ``ContentPolicyViolationError`` for both. It is a refusal
          without an answer, i.e. a finished call without tokens, and the error of
          litellm is the ``original_error`` of ``ModelRefusalError``.

        LLM API calls are stubbed, i.e. no cassette is required.
        """
        litellm = llms_module.litellm
        primary_model = "openai/gpt-6-luna"
        fallback_model = "openai/gpt-5.6-luna"

        def answer(value: str) -> str:
            """
            Returns an answer with one item for the concept of the prompt.
            """
            return json.dumps([{"concept_id": "C0", "extracted_items": [value]}])

        def create_completion(
            content: str | None,
            finish_reason: str = "stop",
            refusal: str | None = None,
        ) -> Any:
            """
            Creates a completion as litellm returns it, with the text, the finish
            reason, and OpenAI's refusal field, which litellm keeps in the refusal
            field of the message.
            """
            return types.SimpleNamespace(
                choices=[
                    types.SimpleNamespace(
                        message=types.SimpleNamespace(content=content, refusal=refusal),
                        finish_reason=finish_reason,
                    )
                ],
                usage=types.SimpleNamespace(prompt_tokens=10, completion_tokens=5),
            )

        refusals: list[tuple[str, str]] = [
            (
                "content_filter",
                (
                    f"The answer of LLM `{primary_model}` was stopped with "
                    f"the `content_filter` finish reason: the model refused to "
                    f"answer, or the content filter of its provider stopped "
                    f"the answer."
                ),
            ),
            ("refusal", f"LLM `{primary_model}` refused to answer."),
            (
                "blocked",
                (
                    f"The provider of LLM `{primary_model}` blocked the request, "
                    f"or the answer to it, for its content."
                ),
            ),
        ]

        def refused_outcome(refusal: str) -> Any:
            """
            Returns what the LLM API gives for a refusal of the kind: the answer
            stopped with the `content_filter` finish reason is valid JSON, which
            is not to be used.
            """
            if refusal == "content_filter":
                return create_completion(
                    answer("Refused value"), finish_reason="content_filter"
                )
            if refusal == "refusal":
                return create_completion(None, refusal="I can't help with that.")
            return blocked_error

        def create_stub(outcomes: list[Any], requested_models: list[str]) -> Any:
            """
            Creates a stub of the LLM API: the main LLM gives the outcomes in turn,
            the last one to each request after them, raised if it is an error, and
            the fallback LLM answers with an item of its own. The models of
            the requests are added to the list given.
            """
            queue = list(outcomes)

            async def acompletion_stub(**kwargs: Any) -> Any:
                """
                Simulates the LLM API.
                """
                requested_models.append(kwargs["model"])
                if kwargs["model"] == fallback_model:
                    return create_completion(answer("Fallback value"))
                outcome = queue.pop(0) if len(queue) > 1 else queue[0]
                if isinstance(outcome, Exception):
                    raise outcome
                return outcome

            return acompletion_stub

        def create_document() -> Document:
            """
            Creates a document with one concept.
            """
            document = Document(raw_text="Acme Ltd and Beta LLC agree as follows.")
            document.concepts = [
                StringConcept(name="Parties", description="Parties of the agreement")
            ]
            return document

        def create_llm(max_retries: int, with_fallback: bool) -> DocumentLLM:
            """
            Creates the main LLM, with a fallback LLM or without.
            """
            return DocumentLLM(
                model=primary_model,
                api_key="test_api_key",
                max_retries_invalid_data=max_retries,
                fallback_models=(
                    [
                        DocumentLLM(
                            model=fallback_model,
                            api_key="test_api_key",
                            is_fallback=True,
                        )
                    ]
                    if with_fallback
                    else []
                ),
            )

        blocked_error = litellm.ContentPolicyViolationError(
            message="The request was rejected by the safety system",
            model=primary_model,
            llm_provider="openai",
        )
        for refusal, refusal_sentence in refusals:
            # === A retry that is answered ===
            requested_models: list[str] = []
            llm = create_llm(max_retries=2, with_fallback=True)
            document = create_document()
            acompletion_stub = create_stub(
                [refused_outcome(refusal), create_completion(answer("Acme"))],
                requested_models,
            )
            with (
                patch.object(litellm, "acompletion", new=acompletion_stub),
                capture_logs() as messages,
            ):
                llm.extract_concepts_from_document(document)
            assert requested_models == [primary_model, primary_model]
            assert [item.value for item in document.concepts[0].extracted_items] == [
                "Acme"
            ]
            assert "Retrying concepts after a refusal (1/2)" in messages
            first_call, second_call = llm.get_usage()[0].usage.calls
            assert first_call._refusal == refusal
            assert second_call._refusal is None
            # A refused request is a finished call, also a blocked one
            assert first_call.timestamp_received is not None

            # === Refused on each retry, answered by the fallback LLM ===
            requested_models = []
            llm = create_llm(max_retries=2, with_fallback=True)
            document = create_document()
            acompletion_stub = create_stub([refused_outcome(refusal)], requested_models)
            with patch.object(litellm, "acompletion", new=acompletion_stub):
                llm.extract_concepts_from_document(document)
            assert requested_models == [primary_model] * 3 + [fallback_model]
            # The refused answer is not used, also when it is valid JSON
            assert [item.value for item in document.concepts[0].extracted_items] == [
                "Fallback value"
            ]
            primary_usage, fallback_usage = llm.get_usage()
            assert [call._refusal for call in primary_usage.usage.calls] == [
                refusal
            ] * 3
            assert len(fallback_usage.usage.calls) == 1
            # A blocked request has no response, and no tokens
            assert primary_usage.usage.input == (0 if refusal == "blocked" else 30)

            # === Refused on each retry, without a fallback LLM ===
            for n_retries in [1, 0]:
                expected_msg = f"{refusal_sentence} Failed concepts: ['Parties']"
                for raise_exception in [True, False]:
                    requested_models = []
                    llm = create_llm(max_retries=n_retries, with_fallback=False)
                    document = create_document()
                    acompletion_stub = create_stub(
                        [refused_outcome(refusal)], requested_models
                    )
                    with (
                        patch.object(litellm, "acompletion", new=acompletion_stub),
                        patch.object(
                            logger, "warning", wraps=logger.warning
                        ) as log_warning,
                    ):
                        if raise_exception:
                            # Caught as a ModelExtractionError, as before refusals
                            # had an error of their own
                            with pytest.raises(ModelExtractionError) as exc_info:
                                llm.extract_concepts_from_document(document)
                            assert isinstance(exc_info.value, ModelRefusalError)
                            assert exc_info.value.message == expected_msg
                            assert exc_info.value.retry_count == n_retries
                            # A blocked request keeps the error of litellm
                            assert exc_info.value.original_error is (
                                blocked_error if refusal == "blocked" else None
                            )
                        else:
                            llm.extract_concepts_from_document(
                                document, raise_exception_on_extraction_error=False
                            )
                            assert any(
                                str(call.args[0]).startswith(
                                    f"{expected_msg} ({n_retries} retries)."
                                )
                                for call in log_warning.call_args_list
                            ), log_warning.call_args_list
                    assert requested_models == [primary_model] * (1 + n_retries)
                    (concept,) = document.concepts
                    assert not concept._is_processed
                    assert not concept.extracted_items
                    assert [
                        call._refusal for call in llm.get_usage()[0].usage.calls
                    ] == [refusal] * (1 + n_retries)

        # With concurrency, a refusal without a retry or a fallback model stops
        # the extraction as other final errors do, and each request sent is in
        # the usage
        requested_models = []

        async def acompletion_stub_concurrent(**kwargs: Any) -> Any:
            """
            Simulates the LLM API: declines to answer the request for the first
            concept, and answers the others with an item.
            """
            requested_models.append(kwargs["model"])
            if "Parties" in kwargs["messages"][-1]["content"]:
                return create_completion(
                    answer("Refused value"), finish_reason="content_filter"
                )
            return create_completion(answer("Acme"))

        llm = DocumentLLM(
            model=primary_model, api_key="test_api_key", max_retries_invalid_data=0
        )
        document = Document(raw_text="Acme Ltd and Beta LLC agree as follows.")
        document.concepts = [
            StringConcept(name="Parties", description="Parties of the agreement"),
            StringConcept(name="Governing law", description="Law of the agreement"),
        ]
        with (
            patch.object(litellm, "acompletion", new=acompletion_stub_concurrent),
            pytest.raises(ModelRefusalError, match=r"Failed concepts: \['Parties'\]"),
        ):
            llm.extract_concepts_from_document(document, use_concurrency=True)
        assert set(requested_models) == {primary_model}
        assert len(llm.get_usage()[0].usage.calls) == len(requested_models)
        assert not document.concepts[0]._is_processed

    @staticmethod
    @contextmanager
    def _named_answers(
        answers: dict[str, list[str] | bool | Exception],
        on_request: Any = None,
    ):
        """
        Replaces the APIs of the LLMs and of the decision models with stand-ins
        that answer by the names of the aspects and concepts that a request is for,
        and gives the names that each request was for, in the order of the requests.

        :param answers: What to extract, by the name: the texts of the paragraphs
            of an aspect, the value of a boolean concept, or the exception to raise
            for a request for the aspect or concept. No name is a part of another
            one, or of a paragraph. It can be changed between the extractions.
        :type answers: dict[str, list[str] | bool | Exception]
        :param on_request: Called without arguments at each request, before it is
            answered. Defaults to None.
        :type on_request: Any
        """
        from litellm.types import decisions as decision_types

        requested_names: list[list[str]] = []

        def get_answers(names: list[str]) -> list[list[str] | bool]:
            """
            Records a request and returns the answers for the names it is for.
            """
            requested_names.append(names)
            if on_request is not None:
                on_request()
            answers_of_names: list[list[str] | bool] = []
            for name in names:
                answer = answers[name]
                if isinstance(answer, Exception):
                    raise answer
                answers_of_names.append(answer)
            return answers_of_names

        async def acompletion_stub(**kwargs: Any):
            """
            Simulates the LLM API.
            """
            prompt = kwargs["messages"][-1]["content"]
            names = sorted((i for i in answers if i in prompt), key=prompt.index)
            content = []
            for position, answer in enumerate(get_answers(names)):
                if isinstance(answer, bool):
                    content.append(
                        {"concept_id": f"C{position}", "extracted_items": [answer]}
                    )
                    continue
                # The paragraphs of the prompt, i.e. those of the parent aspect for
                # a sub-aspect, start with their IDs
                paragraph_ids = [
                    re.search(rf"(P\d+)\D*{re.escape(text)}", prompt) for text in answer
                ]
                content.append(
                    {
                        "aspect_id": f"A{position}",
                        "paragraph_ids": [i.group(1) for i in paragraph_ids if i],
                    }
                )
            return llms_module.litellm.mock_completion(
                **kwargs, mock_response=json.dumps(content)
            )

        async def adecisions_stub(**kwargs: Any):
            """
            Simulates the API of the decision models.
            """
            questions = kwargs["questions"]
            names = [
                next(i for i in answers if i in question["instructions"])
                for question in questions
            ]
            return decision_types.OpenAIDecisionResponse(
                model="jev-1.13.0",
                answers=tuple(
                    decision_types.OpenAIPredicateAnswer(
                        name=question["name"],
                        probability=0.9
                        if answer is True
                        or (
                            isinstance(answer, list)
                            and any(text in kwargs["input"] for text in answer)
                        )
                        else 0.1,
                    )
                    for question, answer in zip(
                        questions, get_answers(names), strict=True
                    )
                ),
                usage=decision_types.OpenAIDecisionUsage(
                    input_tokens=10,
                    output_tokens=0,
                    total_tokens=10,
                    input_tokens_details=decision_types.OpenAIDecisionInputTokensDetails(
                        cached_tokens=0, cache_write_tokens=0
                    ),
                ),
            )

        with (
            patch.object(llms_module.litellm, "acompletion", new=acompletion_stub),
            patch.object(llms_module.litellm, "adecisions", new=adecisions_stub),
        ):
            yield requested_names

    @pytest.mark.parametrize("model_kind", ["llm", "decision_model", "group"])
    @pytest.mark.parametrize("use_concurrency", [False, True])
    def test_overwrite_existing_resets_what_was_extracted(
        self, model_kind: str, use_concurrency: bool
    ):
        """
        Tests that with ``overwrite_existing=True`` each extraction method removes
        what was extracted before, for all that the call is to extract, before its
        first request: an aspect or a concept that is then not extracted, as its
        call fails or as its aspect has no paragraphs any more, has no items and is
        not processed, rather than having the earlier items. Extracting an aspect
        again also removes what was extracted from its earlier paragraphs, for its
        sub-aspects and its concepts, and what the call does not extract is left as
        it is. A call that its checks reject removes nothing.

        The APIs of the models are stubbed, i.e. no cassette is required.
        """
        litellm = llms_module.litellm
        fees_text = "The monthly charge is 100 euros."
        invoices_text = "The supplier bills by email."
        term_text = "This agreement lasts two years."
        first_answers: dict[str, list[str] | bool | Exception] = {
            "Aspect Fees": [fees_text, invoices_text],
            "Aspect Invoices": [invoices_text],
            "Aspect Term": [term_text],
            "Concept Agreed": True,
            "Concept Emailed": True,
            "Concept Fixed": True,
            "Concept Signed": True,
            "Concept Dated": True,
        }
        error = litellm.AuthenticationError(
            "Invalid key", llm_provider="openai", model="gpt-6-luna"
        )

        def create_concept(name: str, role: str | None = None) -> BooleanConcept:
            """
            Creates a concept, with the role of the second model in the group.
            """
            return BooleanConcept(
                name=name,
                description=f"Description of {name}",
                model_role=role if model_kind == "group" else None,
            )

        def create_processed_document() -> tuple[Document, dict[str, Any]]:
            """
            Creates a document and extracts all its aspects and concepts, which
            are returned with the document by their names.
            """
            document = Document(
                paragraphs=[
                    Paragraph(raw_text=text)
                    for text in (fees_text, invoices_text, term_text)
                ]
            )
            document.aspects = [
                Aspect(
                    name="Aspect Fees",
                    description="Description of Aspect Fees",
                    aspects=[
                        Aspect(
                            name="Aspect Invoices",
                            description="Description of Aspect Invoices",
                            concepts=[create_concept("Concept Emailed", "other")],
                        )
                    ],
                    concepts=[create_concept("Concept Agreed")],
                ),
                Aspect(
                    name="Aspect Term",
                    description="Description of Aspect Term",
                    concepts=[create_concept("Concept Fixed")],
                ),
            ]
            document.concepts = [
                create_concept("Concept Signed"),
                create_concept("Concept Dated", "other"),
            ]
            answers.update(first_answers)
            model.extract_all(document, use_concurrency=use_concurrency)
            instances = get_instances(document)
            assert set(instances) == set(first_answers)
            assert get_extracted(document) == set(first_answers)
            return document, instances

        def get_instances(document: Document) -> dict[str, Any]:
            """
            Returns the aspects and concepts of the document, at all levels, by
            their names.
            """
            instances: dict[str, Any] = {i.name: i for i in document.concepts}
            pending_aspects = list(document.aspects)
            while pending_aspects:
                aspect = pending_aspects.pop()
                instances[aspect.name] = aspect
                instances.update({i.name: i for i in aspect.concepts})
                pending_aspects.extend(aspect.aspects)
            return instances

        def get_extracted(document: Document) -> set[str]:
            """
            Returns the names of what is extracted, and checks that the others are
            as if they were never extracted.
            """
            extracted = set()
            for name, instance in get_instances(document).items():
                if instance._is_processed and instance.extracted_items:
                    extracted.add(name)
                    continue
                assert not instance.extracted_items
                if isinstance(instance, Aspect):
                    assert not instance.reference_paragraphs
                    assert not instance.reference_sentences
            return extracted

        def record_state() -> None:
            """
            Records what is extracted when a request is made.
            """
            if document is not None:
                extracted_at_requests.append(get_extracted(document))

        llm = DocumentLLM(
            model="openai/gpt-6-luna",
            api_key="test_api_key",
            max_retries_invalid_data=0,
            num_retries_failed_request=0,
        )
        decision_model = DocumentDecisionModel(
            model="typesafe/jev-latest",
            api_key="test_api_key",
            max_retries_invalid_data=0,
            num_retries_failed_request=0,
            role="other" if model_kind == "group" else None,
        )
        for i in (llm, decision_model):
            # Without waiting for the rate limit, as no request is sent
            i.async_limiter = AsyncLimiter(1000, 1)
        model: DocumentLLM | DocumentDecisionModel | DocumentModelGroup
        if model_kind == "group":
            model = DocumentModelGroup(models=[llm, decision_model])
        else:
            model = llm if model_kind == "llm" else decision_model
        answers: dict[str, list[str] | bool | Exception] = {}
        extracted_at_requests: list[set[str]] = []
        document: Document | None = None
        kwargs: dict[str, Any] = {
            "overwrite_existing": True,
            "use_concurrency": use_concurrency,
        }
        all_names = set(first_answers)
        names_of_fees = {
            "Aspect Fees",
            "Aspect Invoices",
            "Concept Agreed",
            "Concept Emailed",
        }

        with self._named_answers(answers, on_request=record_state) as requested_names:
            # === An aspect that nothing is extracted for any more ===
            document, instances = create_processed_document()
            fees = instances["Aspect Fees"]
            earlier_items = instances["Concept Agreed"].extracted_items
            answers["Aspect Fees"] = []
            extracted_at_requests.clear()
            model.extract_all(document, **kwargs)
            # Nothing was left of the first extraction at the first request
            assert extracted_at_requests[0] == set()
            assert get_extracted(document) == all_names - names_of_fees
            assert fees._is_processed
            for name in names_of_fees - {"Aspect Fees"}:
                assert not get_instances(document)[name]._is_processed
            # The items that the calling code holds are not changed
            assert [item.value for item in earlier_items] == [True]

            # === Some of the aspects are extracted again ===
            document, instances = create_processed_document()
            fees = instances["Aspect Fees"]
            others = {
                name: (instance, instance.extracted_items)
                for name, instance in instances.items()
                if name not in names_of_fees
            }
            answers["Aspect Fees"] = [invoices_text]
            answers["Concept Agreed"] = False
            extracted_at_requests.clear()
            requested_names.clear()
            (extracted_aspect,) = model.extract_aspects_from_document(
                document, from_aspects=[fees], **kwargs
            )
            assert extracted_aspect is fees
            assert extracted_at_requests[0] == all_names - names_of_fees
            # The sub-aspect is extracted again from the new paragraphs ...
            assert {i for names in requested_names for i in names} == {
                "Aspect Fees",
                "Aspect Invoices",
            }
            # ... and the concepts wait for their own extraction
            assert get_extracted(document) == all_names - {
                "Concept Agreed",
                "Concept Emailed",
            }
            for name, (instance, items) in others.items():
                assert get_instances(document)[name] is instance
                assert instance.extracted_items is items
            # ... for which nothing is to be overwritten any more
            model.extract_concepts_from_aspect(
                fees, document, use_concurrency=use_concurrency
            )
            assert get_extracted(document) == all_names
            assert fees.concepts[0].extracted_items[0].value is False

            # === Some of the concepts of a document ===
            document, instances = create_processed_document()
            other_items = instances["Concept Dated"].extracted_items
            extracted_at_requests.clear()
            model.extract_concepts_from_document(
                document, from_concepts=[instances["Concept Signed"]], **kwargs
            )
            assert extracted_at_requests == [all_names - {"Concept Signed"}]
            assert get_extracted(document) == all_names
            assert instances["Concept Dated"].extracted_items is other_items

            # === A call that fails, without an exception ===
            document, instances = create_processed_document()
            answers["Concept Signed"] = error
            model.extract_concepts_from_document(
                document,
                max_items_per_call=1,
                raise_exception_on_extraction_error=False,
                **kwargs,
            )
            assert get_extracted(document) == all_names - {"Concept Signed"}
            assert not instances["Concept Signed"]._is_processed

            document, instances = create_processed_document()
            answers["Concept Agreed"] = error
            model.extract_concepts_from_aspect(
                instances["Aspect Fees"],
                document,
                raise_exception_on_extraction_error=False,
                **kwargs,
            )
            assert get_extracted(document) == all_names - {"Concept Agreed"}

            # The concepts of an aspect that fails are not extracted from its
            # earlier paragraphs
            document, instances = create_processed_document()
            answers["Aspect Fees"] = error
            requested_names.clear()
            model.extract_all(
                document,
                max_items_per_call=1,
                raise_exception_on_extraction_error=False,
                **kwargs,
            )
            assert get_extracted(document) == all_names - names_of_fees
            assert not instances["Aspect Fees"]._is_processed
            assert not {i for names in requested_names for i in names} & {
                "Aspect Invoices",
                "Concept Agreed",
                "Concept Emailed",
            }

            # === A call that fails with an exception ===
            # What the calls after it were to extract has no earlier items either:
            # the concepts of the document, extracted after the aspects, and those of
            # the sub-aspect, extracted after those of the aspect
            document, instances = create_processed_document()
            for name in ("Aspect Fees", "Aspect Term"):
                answers[name] = error
            with pytest.raises(ModelAPIError):
                model.extract_all(document, **kwargs)
            assert get_extracted(document) == set()

            document, instances = create_processed_document()
            answers["Concept Agreed"] = error
            with pytest.raises(ModelAPIError):
                model.extract_concepts_from_aspect(
                    instances["Aspect Fees"], document, **kwargs
                )
            assert get_extracted(document) == all_names - {
                "Concept Agreed",
                "Concept Emailed",
            }

            # === Calls that are rejected before any request ===
            document, instances = create_processed_document()
            items = {
                name: instance.extracted_items for name, instance in instances.items()
            }
            requested_names.clear()
            with pytest.raises(ValueError, match="have already been processed"):
                model.extract_all(document)
            with pytest.raises(ValueError, match="cannot be negative"):
                model.extract_all(
                    document, max_paragraphs_to_analyze_per_call=-1, **kwargs
                )
            other_document = Document(raw_text="Another document.")
            with pytest.raises(ValueError, match="must be assigned to the document"):
                model.extract_concepts_from_aspect(
                    instances["Aspect Fees"], other_document, **kwargs
                )
            if model_kind == "llm":
                # A concept that the document lacks the content for
                document.concepts[1].modality = "image"
                for extract in (
                    model.extract_all,
                    model.extract_concepts_from_document,
                ):
                    with pytest.raises(ValueError, match="Document lacks images"):
                        extract(document, **kwargs)
            assert not requested_names
            for name, instance in get_instances(document).items():
                assert instance.extracted_items is items[name]
                assert instance._is_processed

    @pytest.mark.parametrize("model_kind", ["llm", "decision_model", "group"])
    def test_equal_instances_stand_for_those_of_the_document(self, model_kind: str):
        """
        Tests that the aspects and concepts given in `from_aspects` and
        `from_concepts` are matched to those of the document, or of the aspect, that
        are defined in the same way: these are extracted and returned, also when they
        are extracted already, and the objects given are left as they are, e.g. those
        that the document made its copies of.
        """
        fees_text = "The consultant charges a monthly fee."
        invoices_text = "The invoices are sent by email."
        answers: dict[str, list[str] | bool | Exception] = {
            "Aspect Fees": [fees_text, invoices_text],
            "Aspect Invoices": [invoices_text],
            "Concept Agreed": True,
            "Concept Dated": True,
            "Concept Signed": True,
        }
        llm = DocumentLLM(model="openai/gpt-6-luna", api_key="test_api_key")
        decision_model = DocumentDecisionModel(
            model="typesafe/jev-latest",
            api_key="test_api_key",
            role="other" if model_kind == "group" else None,
        )
        for i in (llm, decision_model):
            # Without waiting for the rate limit, as no request is sent
            i.async_limiter = AsyncLimiter(1000, 1)
        model: DocumentLLM | DocumentDecisionModel | DocumentModelGroup
        if model_kind == "group":
            model = DocumentModelGroup(models=[llm, decision_model])
        else:
            model = llm if model_kind == "llm" else decision_model

        given_concepts = {
            name: BooleanConcept(name=name, description=f"Whether it is so: {name}")
            for name in ("Concept Agreed", "Concept Dated", "Concept Signed")
        }
        if model_kind == "group":
            given_concepts["Concept Signed"].model_role = "other"
        given_aspect = Aspect(
            name="Aspect Fees",
            description="What is paid",
            aspects=[Aspect(name="Aspect Invoices", description="How it is billed")],
            concepts=[given_concepts["Concept Agreed"]],
        )
        document = Document(raw_text=f"{fees_text}\n\n{invoices_text}")
        document.add_aspects([given_aspect])
        document.add_concepts(
            [given_concepts["Concept Dated"], given_concepts["Concept Signed"]]
        )
        own_aspect = document.aspects[0]
        assert own_aspect == given_aspect and own_aspect is not given_aspect

        def assert_given_are_unchanged() -> None:
            """
            Checks that nothing was extracted for the objects of the calling code.
            """
            for instance in (
                given_aspect,
                given_aspect.aspects[0],
                *given_concepts.values(),
            ):
                assert not instance.extracted_items
                assert not instance._is_processed
            assert not given_aspect.reference_paragraphs

        with self._named_answers(answers) as requested_names:
            # Aspects, with the sub-aspects. The object that was given to the document
            # and the document's own aspect are the same aspect, extracted once.
            extracted_aspects = model.extract_aspects_from_document(
                document, from_aspects=[given_aspect, own_aspect]
            )
            assert len(extracted_aspects) == 1
            assert extracted_aspects[0] is own_aspect
            assert document.aspects[0] is own_aspect
            assert own_aspect._is_processed
            assert [item.value for item in own_aspect.extracted_items] == [
                fees_text,
                invoices_text,
            ]
            assert own_aspect.reference_paragraphs[0] is document.paragraphs[0]
            sub_aspect = own_aspect.aspects[0]
            assert [item.value for item in sub_aspect.extracted_items] == [
                invoices_text
            ]
            names = [name for names in requested_names for name in names]
            assert set(names) == {"Aspect Fees", "Aspect Invoices"}
            if model_kind != "decision_model":
                assert len(names) == 2
            assert_given_are_unchanged()

            # Concepts of an aspect
            extracted_concepts = model.extract_concepts_from_aspect(
                own_aspect, document, from_concepts=[given_concepts["Concept Agreed"]]
            )
            assert len(extracted_concepts) == 1
            assert extracted_concepts[0] is own_aspect.concepts[0]
            assert own_aspect.concepts[0].extracted_items[0].value is True
            assert_given_are_unchanged()

            # Concepts of a document, in the order in which they are given
            requested_names.clear()
            extracted_concepts = model.extract_concepts_from_document(
                document,
                from_concepts=[
                    given_concepts["Concept Signed"],
                    given_concepts["Concept Dated"],
                    document.concepts[1],
                ],
            )
            assert len(extracted_concepts) == 2
            assert extracted_concepts[0] is document.concepts[1]
            assert extracted_concepts[1] is document.concepts[0]
            for concept in document.concepts:
                assert [item.value for item in concept.extracted_items] == [True]
            names = [name for names in requested_names for name in names]
            assert sorted(names) == ["Concept Dated", "Concept Signed"]
            assert_given_are_unchanged()

            # The objects that were given to the document still stand for its own once
            # these are extracted: they are the ones found to be processed already,
            # and the ones that are extracted again
            requested_names.clear()
            signed = given_concepts["Concept Signed"]
            with pytest.raises(ValueError, match="aspects have already been processed"):
                model.extract_aspects_from_document(
                    document, from_aspects=[given_aspect]
                )
            with pytest.raises(ValueError, match="concepts have already been process"):
                model.extract_concepts_from_document(document, from_concepts=[signed])
            assert not requested_names
            (extracted_aspect,) = model.extract_aspects_from_document(
                document, from_aspects=[given_aspect], overwrite_existing=True
            )
            assert extracted_aspect is own_aspect
            (extracted_concept,) = model.extract_concepts_from_document(
                document, from_concepts=[signed], overwrite_existing=True
            )
            assert extracted_concept is document.concepts[1]
            assert requested_names
            assert_given_are_unchanged()

            # So does an extracted copy of the document's own concept
            copy_of_concept = document.concepts[0].clone()
            answers["Concept Dated"] = False
            extracted_concepts = model.extract_concepts_from_document(
                document, from_concepts=[copy_of_concept], overwrite_existing=True
            )
            assert extracted_concepts[0] is document.concepts[0]
            assert document.concepts[0].extracted_items[0].value is False
            assert copy_of_concept.extracted_items[0].value is True

    def test_document_references_its_own_objects_after_an_assignment(self):
        """
        Tests that the references of what is extracted from a document are still
        the document's own paragraphs and sentences after aspects or concepts are
        assigned to it, added or removed, although the assigned aspects and concepts
        are copied with what they reference; that those of an aspect are after others
        are added to it, which copies none that it has; that the copies made by
        an assignment to an aspect are replaced by the next assignment to
        the document; and that an assignment before the first extraction does not go
        through the paragraphs of the document.
        """
        fees_text = "The consultant charges a monthly fee."
        invoices_text = "The invoices are sent by email."
        answers: dict[str, list[str] | bool | Exception] = {
            "Aspect Fees": [fees_text, invoices_text],
            "Aspect Invoices": [invoices_text],
            "Concept Agreed": True,
            "Concept Dated": True,
        }
        llm = DocumentLLM(model="openai/gpt-6-luna", api_key="test_api_key")
        # Without waiting for the rate limit, as no request is sent
        llm.async_limiter = AsyncLimiter(1000, 1)

        def create_aspect(name: str) -> Aspect:
            """
            Creates an aspect that nothing is extracted for.
            """
            return Aspect(name=name, description=f"Description of {name}")

        def create_concept(name: str) -> BooleanConcept:
            """
            Creates a concept that nothing is extracted for.
            """
            return BooleanConcept(name=name, description=f"Description of {name}")

        def get_references(document: Document) -> dict[str, list[Any]]:
            """
            Returns the reference paragraphs and sentences of the extracted aspects
            and concepts of a document, and of their items, by the name.
            """
            fees = document.get_aspect_by_name("Aspect Fees")
            invoices = fees.get_aspect_by_name("Aspect Invoices")
            references: dict[str, list[Any]] = {}
            for instance in (
                fees,
                invoices,
                fees.get_concept_by_name("Concept Agreed"),
                document.get_concept_by_name("Concept Dated"),
            ):
                holders: list[Any] = list(instance.extracted_items)
                if isinstance(instance, Aspect):
                    holders.append(instance)
                references[instance.name] = [
                    reference
                    for holder in holders
                    for reference in (
                        *holder.reference_paragraphs,
                        *holder.reference_sentences,
                    )
                ]
            return references

        def get_names_with_copies(document: Document) -> set[str]:
            """
            Returns the names of the extracted aspects and concepts that reference
            a paragraph or a sentence that is not an object of the document.
            """
            own_ids = {id(i) for i in (*document.paragraphs, *document.sentences)}
            references = get_references(document)
            assert all(references.values())
            return {
                name
                for name, name_references in references.items()
                if any(id(i) not in own_ids for i in name_references)
            }

        document = Document(
            paragraphs=[
                Paragraph(raw_text=text, sentences=[Sentence(raw_text=text)])
                for text in (fees_text, invoices_text)
            ]
        )
        with patch.object(
            documents_module, "_replace_copies_with_originals"
        ) as replace_stub:
            fees = create_aspect("Aspect Fees")
            fees.add_aspects([create_aspect("Aspect Invoices")])
            fees.add_concepts([create_concept("Concept Agreed")])
            document.add_aspects([fees]).add_concepts([create_concept("Concept Dated")])
            replace_stub.assert_not_called()

        with self._named_answers(answers):
            llm.extract_all(document)
        for concept, paragraph in (
            (document.aspects[0].concepts[0], document.paragraphs[0]),
            (document.concepts[0], document.paragraphs[1]),
        ):
            # What the stand-in for the API does not give
            (item,) = concept.extracted_items
            item.reference_paragraphs = [paragraph]
            item.reference_sentences = list(paragraph.sentences)
        assert not get_names_with_copies(document)
        serialized = document.to_dict()

        # === Assignments to the document ===
        aspect_before, concept_before = document.aspects[0], document.concepts[0]
        document.aspects = document.aspects
        assert document.aspects[0] is not aspect_before
        assert not get_names_with_copies(document)
        document.concepts = document.concepts
        assert document.concepts[0] is not concept_before
        assert not get_names_with_copies(document)
        for change in (
            lambda: document.add_aspects([create_aspect("Another aspect")]),
            lambda: document.add_concepts([create_concept("Another concept")]),
            lambda: document.remove_aspect_by_name("Another aspect"),
            lambda: document.remove_concept_by_name("Another concept"),
        ):
            change()
            assert not get_names_with_copies(document)
        assert document.to_dict() == serialized
        # A change in a paragraph of the document is a change in the references
        document.paragraphs[1].custom_data = {"record": 1}
        invoices = document.aspects[0].aspects[0]
        assert invoices.reference_paragraphs[0].custom_data == {"record": 1}

        # === Assignments to an aspect of the document ===
        fees = document.aspects[0]
        fees.add_concepts([create_concept("Concept Signed")])
        fees.add_aspects([create_aspect("Aspect Refunds")])
        assert not get_names_with_copies(document)
        fees.concepts = fees.concepts
        assert get_names_with_copies(document) == {"Concept Agreed"}
        fees.aspects = fees.aspects
        assert get_names_with_copies(document) == {"Concept Agreed", "Aspect Invoices"}
        document.add_concepts([create_concept("Another concept")])
        assert not get_names_with_copies(document)

        # === The aspects and concepts of another document ===
        # The copy of a document has the unique IDs of the document, and the document
        # that is created from the same text has others
        document_copy = document.clone()
        document_copy.aspects = document.aspects
        document_copy.concepts = document.concepts
        assert not get_names_with_copies(document_copy)
        assert not get_names_with_copies(document)
        other_document = Document(raw_text=f"{fees_text}\n\n{invoices_text}")
        other_document.aspects = document.aspects
        other_document.concepts = document.concepts
        assert get_references(other_document) == get_references(document)
        assert get_names_with_copies(other_document) == {
            "Aspect Fees",
            "Aspect Invoices",
            "Concept Agreed",
            "Concept Dated",
        }

    @pytest.mark.parametrize(
        ("case", "error_class", "n_requests"),
        [
            ("parts", UnknownPricesWarning, 1),
            ("concurrent", UnknownPricesWarning, 3),
            ("cut_off", UnknownPricesWarning, 1),
            ("concurrent_invalid", ModelExtractionError, 3),
            ("processed_meanwhile", ValueError, 1),
        ],
    )
    def test_usage_is_recorded_once_if_unknown_prices_are_an_error(
        self, case: str, error_class: type[Exception], n_requests: int
    ):
        """
        Tests that the usage of each request that got a response is recorded once
        when a warning filter makes the warning on unknown prices an error, which
        updating the usage and cost of the LLM then raises: for a call that
        sends the content in parts, for calls made concurrently, and for a response
        that is cut off at the max output tokens. When the extraction fails with
        another error, the usage is recorded as well, and that error is raised.

        LLM API calls are stubbed, i.e. no cassette is required.
        """
        litellm = llms_module.litellm
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UnknownPricesWarning)
            # genai-prices has no prices for this model
            llm = DocumentLLM(
                model="openai/no-such-model",
                api_key="test_api_key",
                auto_pricing=True,
                max_retries_invalid_data=0,
            )
        # Without waiting for the rate limit, as no request is sent
        llm.async_limiter = AsyncLimiter(1000, 1)
        document = Document(raw_text="First text.\n\nSecond text.\n\nThird text.")
        names = ["Concept 1", "Concept 2", "Concept 3"]
        document.concepts = [
            BooleanConcept(name=name, description=f"Description of {name}")
            for name in (names if case.startswith("concurrent") else names[:1])
        ]
        n_requests_sent = 0

        async def acompletion_stub(**kwargs: Any):
            """
            Simulates the LLM API.
            """
            nonlocal n_requests_sent
            n_requests_sent += 1
            content = json.dumps([{"concept_id": "C0", "extracted_items": [True]}])
            finish_reason = "stop"
            if case == "cut_off":
                content, finish_reason = content[:20], "length"
            elif case == "concurrent_invalid":
                if names[2] in kwargs["messages"][-1]["content"]:
                    content = "no JSON"
            elif case == "processed_meanwhile":
                # By another extraction
                document.concepts[0]._is_processed = True
            return types.SimpleNamespace(
                choices=[
                    types.SimpleNamespace(
                        message=types.SimpleNamespace(content=content),
                        finish_reason=finish_reason,
                    )
                ],
                usage=types.SimpleNamespace(prompt_tokens=100, completion_tokens=10),
            )

        with (
            warnings.catch_warnings(),
            patch.object(litellm, "acompletion", new=acompletion_stub),
        ):
            warnings.simplefilter("error", UnknownPricesWarning)
            with pytest.raises(error_class):
                llm.extract_concepts_from_document(
                    document,
                    max_items_per_call=1,
                    max_paragraphs_to_analyze_per_call=1 if case == "parts" else 0,
                    use_concurrency=case.startswith("concurrent"),
                )
        assert n_requests_sent == n_requests
        usage = llm.get_usage()[0].usage
        assert len(usage.calls) == n_requests
        assert len({id(call) for call in usage.calls}) == n_requests
        assert usage.input == 100 * n_requests
        assert usage.output == 10 * n_requests

    def test_created_document_references_its_own_objects(self, tmp_path):
        """
        Tests that a document that is created with extracted aspects and concepts, and
        with the paragraphs that they reference, references its own paragraphs and
        sentences, although the aspects and concepts are copied with what they
        reference; that so does a document restored from its serialized form, and
        the clone of a document; that references to the paragraphs of another
        document are left as they are; and that the paragraphs of the document are not
        gone through when nothing is extracted.
        """
        document = Document(
            paragraphs=[
                Paragraph(raw_text=text, sentences=[Sentence(raw_text=text)])
                for text in ("The fee is due monthly.", "Invoices are emailed.")
            ]
        )
        fees = Aspect(name="Fees", description="What is paid")
        fees.add_aspects([Aspect(name="Invoices", description="How it is billed")])
        fees.add_concepts([BooleanConcept(name="Monthly", description="Paid monthly")])
        dated = BooleanConcept(name="Dated", description="Whether it has a date")

        def get_instances(created: Document) -> list[Any]:
            """
            Returns the aspects and concepts of a document, at all levels.
            """
            (aspect,) = created.aspects
            return [aspect, *aspect.aspects, *aspect.concepts, *created.concepts]

        def get_references(created: Document) -> list[Any]:
            """
            Returns the reference paragraphs and sentences of the aspects of
            a document and of the extracted items.
            """
            return [
                reference
                for instance in get_instances(created)
                for holder in (
                    *([instance] if isinstance(instance, Aspect) else []),
                    *instance.extracted_items,
                )
                for reference in (
                    *holder.reference_paragraphs,
                    *holder.reference_sentences,
                )
            ]

        def references_own_objects(created: Document) -> bool:
            """
            Returns whether each reference is an object of the document.
            """
            own_ids = {id(i) for i in (*created.paragraphs, *created.sentences)}
            return all(id(i) in own_ids for i in get_references(created))

        # === Nothing is extracted ===
        with patch.object(
            documents_module, "_replace_copies_with_originals"
        ) as replace_stub:
            Document(paragraphs=document.paragraphs, aspects=[fees], concepts=[dated])
            replace_stub.assert_not_called()

        # === Extracted aspects and concepts, with the references of an extraction ===
        document.add_aspects([fees]).add_concepts([dated])
        for position, instance in enumerate(get_instances(document)):
            paragraph = document.paragraphs[position % 2]
            is_aspect = isinstance(instance, Aspect)
            item = instance._item_class(value=paragraph.raw_text if is_aspect else True)
            for holder in (item, instance) if is_aspect else (item,):
                holder.reference_paragraphs = [paragraph]
                holder.reference_sentences = list(paragraph.sentences)
            instance.extracted_items = [item]
            instance._is_processed = True
        n_references = len(get_references(document))
        assert n_references == 12
        assert references_own_objects(document)

        instances: dict[str, Any] = {
            "aspects": document.aspects,
            "concepts": document.concepts,
        }
        path = str(tmp_path / "document.json")
        document.to_disk(path)
        for created in (
            Document(paragraphs=document.paragraphs, **instances),
            Document(
                raw_text=document.raw_text, paragraphs=document.paragraphs, **instances
            ),
            Document.from_dict(document.to_dict()),
            Document.from_json(document.to_json()),
            Document.from_disk(path),
            document.clone(),
        ):
            assert created.aspects[0] is not document.aspects[0]
            assert created.aspects == document.aspects
            assert created.concepts == document.concepts
            assert len(get_references(created)) == n_references
            assert references_own_objects(created)
        # The document that the aspects and concepts come from is left as it is
        assert references_own_objects(document)

        # A document that is created from the text has paragraphs of its own, which
        # are not those that the aspects and concepts were extracted from
        created = Document(raw_text=document.raw_text, **instances)
        assert not references_own_objects(created)
        assert get_references(created) == get_references(document)

    @pytest.mark.parametrize("model_kind", ["llm", "decision_model", "group"])
    @pytest.mark.parametrize("use_concurrency", [False, True])
    def test_selected_concepts_of_an_aspect_leave_its_sub_aspects_alone(
        self, model_kind: str, use_concurrency: bool
    ):
        """
        Tests that a call for some of the concepts of an aspect, given in
        `from_concepts`, extracts these only: the concepts of the sub-aspects are
        not extracted, not removed with `overwrite_existing=True`, not checked to be
        unprocessed, and not checked to be extractable by the models. A call without
        a selection extracts them, after the same checks.

        The APIs of the models are stubbed, i.e. no cassette is required.
        """
        fees_text = "The monthly charge is 100 euros."
        invoices_text = "The supplier bills by email."
        answers: dict[str, list[str] | bool | Exception] = {
            "Aspect Fees": [fees_text, invoices_text],
            "Aspect Invoices": [invoices_text],
            "Concept Agreed": True,
            "Concept Dated": True,
            "Concept Emailed": True,
        }
        llm = DocumentLLM(model="openai/gpt-6-luna", api_key="test_api_key")
        decision_model = DocumentDecisionModel(
            model="typesafe/jev-latest",
            api_key="test_api_key",
            role="other" if model_kind == "group" else None,
        )
        for i in (llm, decision_model):
            # Without waiting for the rate limit, as no request is sent
            i.async_limiter = AsyncLimiter(1000, 1)
        model: DocumentLLM | DocumentDecisionModel | DocumentModelGroup
        if model_kind == "group":
            model = DocumentModelGroup(models=[llm, decision_model])
        else:
            model = llm if model_kind == "llm" else decision_model

        document = Document(raw_text=f"{fees_text}\n\n{invoices_text}")
        document.aspects = [
            Aspect(
                name="Aspect Fees",
                description="What is paid",
                aspects=[
                    Aspect(
                        name="Aspect Invoices",
                        description="How it is billed",
                        concepts=[
                            BooleanConcept(
                                name="Concept Emailed", description="Sent by email"
                            )
                        ],
                    )
                ],
                concepts=[
                    BooleanConcept(name="Concept Agreed", description="Agreed on"),
                    BooleanConcept(
                        name="Concept Dated",
                        description="With a date",
                        model_role="other" if model_kind == "group" else None,
                    ),
                ],
            )
        ]
        (aspect,) = document.aspects
        agreed, dated = aspect.concepts
        kwargs: dict[str, Any] = {"use_concurrency": use_concurrency}

        with self._named_answers(answers) as requested_names:
            model.extract_aspects_from_document(document, **kwargs)
            (emailed,) = aspect.aspects[0].concepts
            requested_names.clear()

            # === One call after another, each for some of the concepts ===
            for concept in (agreed, dated):
                (extracted_concept,) = model.extract_concepts_from_aspect(
                    aspect, document, from_concepts=[concept], **kwargs
                )
                assert extracted_concept is concept
                assert concept.extracted_items[0].value is True
                assert requested_names == [[concept.name]]
                assert not emailed._is_processed
                assert not emailed.extracted_items
                requested_names.clear()

            # === All concepts, those of the sub-aspect included ===
            extracted_concepts = model.extract_concepts_from_aspect(
                aspect, document, overwrite_existing=True, **kwargs
            )
            assert [i.name for i in extracted_concepts] == [agreed.name, dated.name]
            assert {name for names in requested_names for name in names} == {
                agreed.name,
                dated.name,
                emailed.name,
            }
            assert emailed.extracted_items[0].value is True
            requested_names.clear()

            # === Selected concepts that are extracted again ===
            other_items = {i.name: i.extracted_items for i in (dated, emailed)}
            answers["Concept Agreed"] = answers["Concept Emailed"] = False
            model.extract_concepts_from_aspect(
                aspect,
                document,
                from_concepts=[agreed],
                overwrite_existing=True,
                **kwargs,
            )
            assert requested_names == [[agreed.name]]
            assert agreed.extracted_items[0].value is False
            for concept in (dated, emailed):
                assert concept._is_processed
                assert concept.extracted_items is other_items[concept.name]
            requested_names.clear()

            # === A concept of the sub-aspect that no model can extract ===
            if model_kind == "llm":
                return
            if model_kind == "group":
                emailed.model_role = "missing"
                error = "`missing`"
            else:
                aspect.aspects[0].concepts = [
                    StringConcept(name="Concept Address", description="The address")
                ]
                error = "Concept Address"
            with pytest.raises(ValueError, match=error):
                model.extract_concepts_from_aspect(
                    aspect, document, overwrite_existing=True, **kwargs
                )
            assert not requested_names
            assert agreed.extracted_items[0].value is False
            model.extract_concepts_from_aspect(
                aspect,
                document,
                from_concepts=[agreed],
                overwrite_existing=True,
                **kwargs,
            )
            assert requested_names == [[agreed.name]]

    @pytest.mark.parametrize("model_kind", ["llm", "decision_model", "group"])
    @pytest.mark.parametrize("use_concurrency", [False, True])
    def test_equal_aspect_stands_for_that_of_the_document(
        self, model_kind: str, use_concurrency: bool
    ):
        """
        Tests that the aspect given to extract concepts from is matched to the aspect
        of the document that is defined in the same way, e.g. for a copy of
        the document's own, whatever is extracted for either: the concepts of
        the document's own aspect, and of its sub-aspects, are extracted and
        returned, and the aspect given is left as it is; and that an aspect or
        a sub-aspect that is defined as none of the document is, is rejected before
        any request.

        The APIs of the models are stubbed, i.e. no cassette is required.
        """
        fees_text = "The monthly charge is 100 euros."
        invoices_text = "The supplier bills by email."
        answers: dict[str, list[str] | bool | Exception] = {
            "Aspect Fees": [fees_text, invoices_text],
            "Aspect Invoices": [invoices_text],
            "Concept Agreed": True,
            "Concept Dated": True,
            "Concept Emailed": True,
        }
        llm = DocumentLLM(model="openai/gpt-6-luna", api_key="test_api_key")
        decision_model = DocumentDecisionModel(
            model="typesafe/jev-latest",
            api_key="test_api_key",
            role="other" if model_kind == "group" else None,
        )
        for i in (llm, decision_model):
            # Without waiting for the rate limit, as no request is sent
            i.async_limiter = AsyncLimiter(1000, 1)
        model: DocumentLLM | DocumentDecisionModel | DocumentModelGroup
        if model_kind == "group":
            model = DocumentModelGroup(models=[llm, decision_model])
        else:
            model = llm if model_kind == "llm" else decision_model
        kwargs: dict[str, Any] = {"use_concurrency": use_concurrency}

        added_aspect = Aspect(
            name="Aspect Fees",
            description="What is paid",
            aspects=[
                Aspect(
                    name="Aspect Invoices",
                    description="How it is billed",
                    concepts=[
                        BooleanConcept(
                            name="Concept Emailed",
                            description="Sent by email",
                            model_role="other" if model_kind == "group" else None,
                        )
                    ],
                )
            ],
            concepts=[
                BooleanConcept(name="Concept Agreed", description="Agreed on"),
                BooleanConcept(name="Concept Dated", description="With a date"),
            ],
        )

        def get_concepts(aspect: Any) -> list[Any]:
            """
            Returns the concepts of the aspect and of its sub-aspect.
            """
            return [*aspect.concepts, *aspect.aspects[0].concepts]

        with self._named_answers(answers) as requested_names:
            document = Document(raw_text=f"{fees_text}\n\n{invoices_text}")
            document.add_aspects([added_aspect])
            model.extract_aspects_from_document(document, **kwargs)
            serialized_document = document.to_json()

            # === A copy, and the same aspect of another copy of the document ===
            for given_aspect in (
                document.aspects[0].clone(),
                Document.from_json(serialized_document).aspects[0],
            ):
                document = Document.from_json(serialized_document)
                (own_aspect,) = document.aspects
                assert given_aspect == own_aspect and given_aspect is not own_aspect
                extracted_concepts = model.extract_concepts_from_aspect(
                    given_aspect, document, **kwargs
                )
                assert document.aspects[0] is own_aspect
                assert len(extracted_concepts) == 2
                for extracted_concept, own_concept in zip(
                    extracted_concepts, own_aspect.concepts, strict=True
                ):
                    assert extracted_concept is own_concept
                for concept in get_concepts(own_aspect):
                    assert [item.value for item in concept.extracted_items] == [True]
                for concept in get_concepts(given_aspect):
                    assert not concept.extracted_items
                    assert not concept._is_processed

            # === Selected concepts of a copy ===
            document = Document.from_json(serialized_document)
            (own_aspect,) = document.aspects
            given_aspect = own_aspect.clone()
            (extracted_concept,) = model.extract_concepts_from_aspect(
                given_aspect,
                document,
                from_concepts=[given_aspect.concepts[1]],
                **kwargs,
            )
            assert extracted_concept is own_aspect.concepts[1]
            assert [i._is_processed for i in get_concepts(own_aspect)] == [
                False,
                True,
                False,
            ]
            assert not any(i._is_processed for i in get_concepts(given_aspect))

            # === Aspects for which other things are extracted ===
            other_document = Document.from_json(serialized_document)
            (other_aspect,) = other_document.aspects
            for given, given_document, own in (
                # The one that was added, for which nothing is extracted
                (added_aspect, document, own_aspect),
                # The copy, as a concept of the document's own is extracted since
                (given_aspect, document, own_aspect),
                (added_aspect.aspects[0], document, own_aspect.aspects[0]),
                (own_aspect, other_document, other_aspect),
            ):
                given_before = given.to_dict()
                extracted_concepts = model.extract_concepts_from_aspect(
                    given, given_document, overwrite_existing=True, **kwargs
                )
                assert len(extracted_concepts) == len(own.concepts)
                for extracted_concept, own_concept in zip(
                    extracted_concepts, own.concepts, strict=True
                ):
                    assert extracted_concept is own_concept
                    assert own_concept.is_processed
                assert given.to_dict() == given_before
            with pytest.raises(ValueError, match="have already been processed"):
                model.extract_concepts_from_aspect(added_aspect, document, **kwargs)

            # === Aspects that are defined as none of the document is ===
            requested_names.clear()
            before = document.to_dict()
            other_description = own_aspect.clone()
            other_description.description = "What is not paid"
            other_concepts = own_aspect.clone()
            other_concepts.remove_concept_by_name("Concept Dated")
            other_sub_aspect = own_aspect.aspects[0].clone()
            other_sub_aspect.reference_depth = "sentences"
            for rejected_aspect, error in (
                (other_description, "`Aspect Fees` must be assigned to the document"),
                (other_concepts, "`Aspect Fees` must be assigned to the document"),
                (other_sub_aspect, "`Aspect Invoices` must be assigned to the doc"),
            ):
                for overwrite_existing in (False, True):
                    with pytest.raises(ValueError, match=error):
                        model.extract_concepts_from_aspect(
                            rejected_aspect,
                            document,
                            overwrite_existing=overwrite_existing,
                            **kwargs,
                        )
            assert not requested_names
            assert document.to_dict() == before

    def test_selected_instances_that_are_not_assigned_are_named(self):
        """
        Tests that the error for aspects or concepts that are selected for
        an extraction, and are equal to none of those of the document, or of
        the aspect, names them, and the aspect, and says how to get the assigned
        ones. Those that are assigned are not named.
        """
        llm = DocumentLLM(model="openai/gpt-6-luna", api_key="test_api_key")
        document = Document(raw_text="The monthly charge is 100 euros.")
        document.aspects = [
            Aspect(
                name="Fees",
                description="What is paid",
                concepts=[BooleanConcept(name="Monthly", description="Paid monthly")],
            )
        ]
        document.concepts = [BooleanConcept(name="Dated", description="With a date")]
        (aspect,) = document.aspects
        # Created again, with another param than the document's own
        dated = BooleanConcept(name="Dated", description="With a day")
        signed = BooleanConcept(name="Signed", description="Is signed")

        with pytest.raises(ValueError) as exc_info:
            llm.extract_concepts_from_document(document, from_concepts=[dated])
        assert str(exc_info.value) == (
            "Concept `Dated` must be assigned to the document, i.e. must be one of "
            "its concepts, or have the same definition as one of them, i.e. the same "
            "parameters: get the document's own with `get_concept_by_name()`."
        )
        with pytest.raises(ValueError) as exc_info:
            llm.extract_concepts_from_document(
                document, from_concepts=[dated, document.concepts[0], signed]
            )
        assert "Concepts `Dated`, `Signed` must be assigned to the document, " in str(
            exc_info.value
        )
        with pytest.raises(ValueError) as exc_info:
            llm.extract_aspects_from_document(
                document, from_aspects=[Aspect(name="Term", description="How long")]
            )
        message = str(exc_info.value)
        assert "Aspect `Term` must be assigned to the document" in message
        assert "`get_aspect_by_name()`" in message
        with pytest.raises(ValueError) as exc_info:
            llm.extract_concepts_from_aspect(
                aspect, document, from_concepts=[signed, aspect.concepts[0]]
            )
        message = str(exc_info.value)
        assert "Concept `Signed` must be assigned to aspect `Fees`" in message
        assert "get the aspect's own with `get_concept_by_name()`" in message

    @pytest.mark.parametrize(
        ("instance", "answer", "logged_error"),
        [
            pytest.param(
                {"type": "aspect"},
                {"aspect_id": "A1", "paragraph_ids": []},
                "Aspect ID returned by LLM is invalid: got `A1`, expected `A0`, "
                "the only valid ID",
                id="aspect",
            ),
            pytest.param(
                {"type": "aspect"},
                {"aspect_id": "A0", "paragraph_ids": ["P0", "P2"]},
                "Paragraph ID returned by LLM for aspect `Fees` is invalid: got `P2`, "
                "expected an ID from `P0` to `P1`",
                id="aspect_paragraph",
            ),
            pytest.param(
                {"type": "aspect", "add_justifications": True},
                {
                    "aspect_id": "A0",
                    "paragraphs": [{"paragraph_id": "p1", "justification": "Why"}],
                },
                "Paragraph ID returned by LLM for aspect `Fees` is invalid: got `p1`, "
                "expected an ID from `P0` to `P1`",
                id="aspect_paragraph_with_justification",
            ),
            pytest.param(
                {"type": "aspect", "reference_depth": "sentences"},
                {
                    "aspect_id": "A0",
                    "paragraphs": [
                        {"paragraph_id": "P1", "sentences": [{"sentence_id": "P1-S3"}]}
                    ],
                },
                "Sentence ID returned by LLM for aspect `Fees` is invalid: got "
                "`P1-S3`, expected an ID from `P1-S0` to `P1-S1`",
                id="aspect_sentence",
            ),
            pytest.param(
                {"type": "concept"},
                {"concept_id": "C7", "extracted_items": [True]},
                "Concept ID returned by LLM is invalid: got `C7`, expected `C0`, "
                "the only valid ID",
                id="concept",
            ),
            pytest.param(
                {"type": "concept", "add_references": True},
                {
                    "concept_id": "C0",
                    "extracted_items": [
                        {"value": True, "reference_paragraph_ids": ["P99"]}
                    ],
                },
                "Reference paragraph ID returned by LLM for concept `Fees` is invalid: "
                "got `P99`, expected an ID from `P0` to `P1`",
                id="concept_paragraph",
            ),
            pytest.param(
                {"type": "concept", "add_references": True},
                {
                    "concept_id": "C0",
                    "extracted_items": [
                        {
                            "value": True,
                            "reference_paragraph_ids": ["The monthly charge is 100."],
                        }
                    ],
                },
                "Reference paragraph ID returned by LLM for concept `Fees` is invalid: "
                "got a text of 26 characters that is not an ID, expected an ID from "
                "`P0` to `P1`",
                id="concept_paragraph_text",
            ),
            pytest.param(
                {
                    "type": "concept",
                    "add_references": True,
                    "reference_depth": "sentences",
                },
                {
                    "concept_id": "C0",
                    "extracted_items": [
                        {
                            "value": True,
                            "reference_paragraphs": [
                                {
                                    "reference_paragraph_id": "P2",
                                    "reference_sentence_ids": ["P2-S0"],
                                }
                            ],
                        }
                    ],
                },
                "Reference paragraph ID returned by LLM for concept `Fees` is invalid: "
                "got `P2`, expected an ID from `P0` to `P1`",
                id="concept_paragraph_with_sentences",
            ),
            pytest.param(
                {
                    "type": "concept",
                    "add_references": True,
                    "reference_depth": "sentences",
                },
                {
                    "concept_id": "C0",
                    "extracted_items": [
                        {
                            "value": True,
                            "reference_paragraphs": [
                                {
                                    "reference_paragraph_id": "P0",
                                    "reference_sentence_ids": ["P1-S0"],
                                }
                            ],
                        }
                    ],
                },
                "Reference sentence ID returned by LLM for concept `Fees` is invalid: "
                "got `P1-S0`, expected `P0-S0`, the only valid ID",
                id="concept_sentence",
            ),
        ],
    )
    def test_invalid_ids_of_an_answer_are_logged_with_the_valid_ones(
        self, instance: dict[str, Any], answer: dict[str, Any], logged_error: str
    ):
        """
        Tests that an ID in the answer of an LLM that is not one of the IDs of
        the prompt is logged with what it was returned for and with the valid IDs,
        and that a text returned in place of an ID, which can be text of
        the document, is not logged. The answer is handled as invalid data: the same
        request is sent again, and the message of the error ends with what is logged.

        The LLM API is stubbed, i.e. no cassette is required.
        """
        document = Document(
            paragraphs=[
                Paragraph(
                    raw_text=" ".join(texts),
                    sentences=[Sentence(raw_text=text) for text in texts],
                )
                for texts in (
                    ["The fee is due monthly."],
                    ["Invoices are emailed.", "They are numbered."],
                )
            ]
        )
        params: dict[str, Any] = {
            "name": "Fees",
            "description": "What is paid",
            **instance,
        }
        is_aspect = params.pop("type") == "aspect"
        if is_aspect:
            document.aspects = [Aspect(**params)]
        else:
            document.concepts = [BooleanConcept(**params)]
        llm = DocumentLLM(
            model="openai/gpt-6-luna",
            api_key="test_api_key",
            max_retries_invalid_data=1,
        )
        requests: list[Any] = []

        async def acompletion_stub(**kwargs: Any):
            """
            Simulates the LLM API.
            """
            requests.append(kwargs["messages"])
            return llms_module.litellm.mock_completion(
                **kwargs, mock_response=json.dumps([answer])
            )

        with (
            patch.object(llms_module.litellm, "acompletion", new=acompletion_stub),
            patch.object(logger, "error") as log_error,
            pytest.raises(ModelExtractionError) as exc_info,
        ):
            if is_aspect:
                llm.extract_aspects_from_document(document)
            else:
                llm.extract_concepts_from_document(document)
        logged_errors = [call.args[0] for call in log_error.call_args_list]
        assert logged_errors.count(logged_error) == 2
        assert not any("monthly" in error for error in logged_errors)
        instance_type = "aspect" if is_aspect else "concept"
        assert exc_info.value.message == (
            f"Some {instance_type}s could not be processed due to invalid data "
            f"returned by LLM. Failed {instance_type}s: ['Fees']. "
            f"LLM `openai/gpt-6-luna` returned invalid data: {logged_error}"
        )
        assert len(requests) == 2
        assert requests[0] == requests[1]

    @pytest.mark.parametrize("failure", ["api_error", "unsupported_params", "cut_off"])
    def test_failed_request_names_what_is_not_extracted(self, failure: str):
        """
        Tests that the error for a request that failed at the API of an LLM, or whose
        response was cut off at the max output tokens, has one note that names
        the aspects or concepts of the call that failed, and that the warning logged
        instead of it names them too, in one line for each call that failed: in
        a single call, in several calls, with and without concurrency, and with
        a fallback LLM that fails as well. Nothing is said of a failure that
        the fallback LLM repaired, and the error of a chat has no note.

        The LLM API is stubbed, i.e. no cassette is required.
        """
        litellm = llms_module.litellm
        primary_model = "openai/gpt-6-luna"
        fallback_model = "openai/gpt-5.6-luna"
        # The aspects and concepts whose requests fail, and the models that fail
        failing_names: set[str] = set()
        failing_models: set[str] = set()

        async def acompletion_stub(**kwargs: Any):
            """
            Simulates the LLM API, which fails for the calls with an aspect or
            a concept that is to fail, and for a chat.
            """
            prompt = kwargs["messages"][-1]["content"]
            names = re.findall(r"<(?:aspect|concept)_name>([^<]+)</", prompt)
            fails = kwargs["model"] in failing_models and (
                not names or bool(failing_names & set(names))
            )
            if fails and failure != "cut_off":
                error_class = (
                    litellm.AuthenticationError
                    if failure == "api_error"
                    else litellm.UnsupportedParamsError
                )
                raise error_class(
                    message="Simulated error",
                    model=kwargs["model"],
                    llm_provider="openai",
                )
            answer = [
                {"aspect_id": f"A{i}", "paragraph_ids": ["P0"]}
                if "<aspect_name>" in prompt
                else {"concept_id": f"C{i}", "extracted_items": [True]}
                for i, _ in enumerate(names)
            ]
            text = json.dumps(answer)
            response = litellm.mock_completion(
                **kwargs, mock_response="" if fails and not names else text
            )
            if fails:
                response.choices[0].message.content = text[:-5] if names else ""
                response.choices[0].finish_reason = "length"
            return response

        def run(
            call: Any = None, *, with_fallback: bool = False, **kwargs: Any
        ) -> tuple[Exception | None, list[str]]:
            """
            Extracts the concepts of a document, or makes the call given with
            an LLM and a document. Returns the error raised, if any, and
            the warnings logged on what failed.
            """
            params: dict[str, Any] = {"api_key": "test_api_key", "system_message": ""}
            llm = DocumentLLM(model=primary_model, **params)
            if with_fallback:
                llm.fallback_models = [
                    DocumentLLM(model=fallback_model, is_fallback=True, **params)
                ]
            document = Document(raw_text="The fee is due monthly in Oslo.")
            document.aspects = [Aspect(name="Fees", description="What is paid")]
            document.concepts = [
                BooleanConcept(name=name, description=f"{name} is stated")
                for name in ("Location", "Amount", "Date")
            ]
            error = None
            with (
                patch.object(litellm, "acompletion", new=acompletion_stub),
                patch.object(logger, "warning", wraps=logger.warning) as log_warning,
            ):
                try:
                    if call is None:
                        llm.extract_concepts_from_document(document, **kwargs)
                    else:
                        call(llm, document, **kwargs)
                except ModelAPIError as e:
                    error = e
            failure_warnings = [
                warning
                for warning in (str(i.args[0]) for i in log_warning.call_args_list)
                if "Failed" in warning
                or "Exception occurred" in warning
                or "cut off" in warning
            ]
            return error, failure_warnings

        def check_error(error: Exception | None, note: str) -> None:
            """
            Checks that the error has the note, once, and that its message does not
            have the text of the note.
            """
            assert isinstance(error, ModelAPIError)
            assert getattr(error, "__notes__", None) == [note]
            assert "Failed" not in str(error)
            assert "".join(traceback.format_exception(error)).endswith(f"\n{note}\n")

        def check_warnings(failure_warnings: list[str], notes: list[str]) -> None:
            """
            Checks that a warning is logged for each call that failed, with
            the aspects or concepts of that call at the end of what it says on
            the failure.
            """
            for warning, note in zip(failure_warnings, notes, strict=True):
                if failure == "cut_off":
                    assert warning.startswith("The response of LLM `")
                    assert f"/optimization_long_docs/ {note}. If you want" in warning
                else:
                    assert warning.startswith("Exception occurred while calling LLM")
                    assert warning.endswith(f"Simulated error (0 retries). {note}")

        all_concepts = "Failed concepts: ['Location', 'Amount', 'Date']"
        amount = "Failed concepts: ['Amount']"

        # === A single call, for all the concepts, or for the aspect ===
        failing_names.update(("Amount", "Fees"))
        failing_models.add(primary_model)
        extract_aspects = DocumentLLM.extract_aspects_from_document
        for call, note in (
            (None, all_concepts),
            (extract_aspects, "Failed aspects: ['Fees']"),
        ):
            error, failure_warnings = run(call)
            check_error(error, note)
            assert not failure_warnings
            error, failure_warnings = run(
                call, raise_exception_on_extraction_error=False
            )
            assert error is None
            check_warnings(failure_warnings, [note])

        # === Several calls, one of which fails ===
        # Also with content sent in parts, and with a fallback LLM that fails too,
        # whose call gives the error
        for params in (
            {"max_items_per_call": 1},
            {"use_concurrency": True},
            {"max_items_per_call": 1, "max_paragraphs_to_analyze_per_call": 1},
        ):
            for with_fallback in (False, True):
                failing_models.update(
                    [primary_model, fallback_model]
                    if with_fallback
                    else [primary_model]
                )
                error, failure_warnings = run(with_fallback=with_fallback, **params)
                check_error(error, amount)
                assert not failure_warnings
                error, failure_warnings = run(
                    with_fallback=with_fallback,
                    raise_exception_on_extraction_error=False,
                    **params,
                )
                assert error is None
                check_warnings(failure_warnings, [amount])

                # The fallback LLM extracts what the LLM failed to
                failing_models.discard(fallback_model)
                if with_fallback:
                    for raise_exception in (True, False):
                        assert run(
                            with_fallback=True,
                            raise_exception_on_extraction_error=raise_exception,
                            **params,
                        ) == (None, [])

        # === Several calls that fail ===
        failing_names.add("Location")
        for use_concurrency in (False, True):
            error, failure_warnings = run(
                max_items_per_call=1,
                use_concurrency=use_concurrency,
                raise_exception_on_extraction_error=False,
            )
            assert error is None
            check_warnings(
                sorted(failure_warnings, key=lambda i: "Location" in i),
                [amount, "Failed concepts: ['Location']"],
            )

        # === A chat ===
        error, failure_warnings = run(lambda llm, _: llm.chat("When is the fee due?"))
        assert isinstance(error, ModelAPIError)
        assert not hasattr(error, "__notes__")
        assert not failure_warnings

    @pytest.mark.parametrize(
        ("instances", "answer", "reason", "logged_error"),
        [
            pytest.param(
                [StringConcept(name="Debt", description="What is owed")],
                "Jane Roe owes 48213",
                "LLM output is not JSON: it cannot be parsed as a JSON array or object",
                None,
                id="not_json",
            ),
            pytest.param(
                [StringConcept(name="Debt", description="What is owed")],
                [{"concept_id": "C0", "extracted_items": "Jane Roe owes 48213"}],
                "LLM output does not match the answer format: `0.extracted_items`: "
                "Input should be a valid list",
                None,
                id="answer_format",
            ),
            pytest.param(
                [StringConcept(name="Debt", description="What is owed")],
                [
                    {
                        "concept_id": "C0",
                        "extracted_items": [],
                        "Jane Roe owes 48213": True,
                    }
                ],
                "LLM output does not match the answer format: `0.*`: Extra inputs are "
                "not permitted",
                None,
                id="answer_format_unexpected_key",
            ),
            pytest.param(
                [DateConcept(name="Debt", description="When it is due")],
                [{"concept_id": "C0", "extracted_items": ["Jane Roe owes 48213"]}],
                "Error processing extracted item value of concept `Debt`: Failed to "
                "parse a date string of concept `Debt` with format 'DD-MM-YYYY'",
                None,
                id="date",
            ),
            pytest.param(
                [
                    RatingConcept(
                        name="Debt",
                        description="How large it is",
                        rating_scale=(1, 5),
                        add_justifications=True,
                    )
                ],
                [
                    {
                        "concept_id": "C0",
                        "extracted_items": [
                            {"value": 48213, "justification": "Jane Roe owes it"}
                        ],
                    }
                ],
                "Error processing extracted item value of concept `Debt`: Invalid "
                "value for rating concept `Debt`: a value is outside of the scale "
                "range 1 to 5",
                None,
                id="rating_with_justification",
            ),
            pytest.param(
                [
                    LabelConcept(
                        name="Debt", description="Its size", labels=["Small", "Large"]
                    )
                ],
                [
                    {
                        "concept_id": "C0",
                        "extracted_items": [{"labels": ["Jane Roe owes 48213"]}],
                    }
                ],
                "Error processing extracted item value of concept `Debt`: Invalid "
                "labels for concept `Debt`: 1 of 1 labels are not among the "
                "predefined labels ['Small', 'Large']",
                None,
                id="label",
            ),
            pytest.param(
                [
                    LabelConcept(
                        name="Debt", description="Its size", labels=["Small", "Large"]
                    )
                ],
                [
                    {
                        "concept_id": "C0",
                        "extracted_items": [
                            {"labels": ["Small"], "Jane Roe owes 48213": True}
                        ],
                    }
                ],
                "Error processing extracted item value of concept `Debt`: `*`: Extra "
                "inputs are not permitted",
                None,
                id="label_unexpected_key",
            ),
            pytest.param(
                [
                    JsonObjectConcept(
                        name="Debt",
                        description="Who owes what",
                        structure={
                            "currency code": str | int,
                            "debts": [{"amount": int}],
                            "amounts": dict[str, int],
                        },
                    )
                ],
                [
                    {
                        "concept_id": "C0",
                        "extracted_items": [
                            {
                                "currency code": None,
                                "debts": [{"amount": "Jane Roe owes 48213"}],
                                "amounts": {"Jane Roe owes 48213": "a lot"},
                            }
                        ],
                    }
                ],
                "Error processing extracted item value of concept `Debt`: "
                "`currency code.str`: Input should be a valid string; "
                "`currency code.int`: Input should be a valid integer; "
                "`debts.0.amount`: Input should be a valid integer; "
                "`amounts.*`: Input should be a valid integer",
                None,
                id="json_object",
            ),
            pytest.param(
                [NumericalConcept(name="Debt", description="How much is owed")],
                [{"concept_id": "C0", "extracted_items": ["Jane Roe owes 48213"]}],
                "Error creating _IntegerOrFloatItem for concept `Debt`: `value.int`: "
                "Input should be a valid integer; `value.float`: Input should be "
                "a valid number",
                None,
                id="item",
            ),
            pytest.param(
                [
                    BooleanConcept(
                        name="Debt",
                        description="Whether money is owed",
                        add_justifications=True,
                    )
                ],
                [
                    {
                        "concept_id": "C0",
                        "extracted_items": [
                            {"value": "48213", "justification": "Jane Roe owes it"}
                        ],
                    }
                ],
                "Error creating _BooleanItem for concept `Debt`: `value`: Input should "
                "be a valid boolean",
                None,
                id="item_with_justification",
            ),
            pytest.param(
                [
                    StringConcept(name="Debt", description="What is owed"),
                    StringConcept(name="Debtor", description="Who owes it"),
                ],
                [{"concept_id": "C0", "extracted_items": ["Jane Roe owes 48213"]}],
                "LLM returned no entry for the concepts ['Debtor']",
                None,
                id="no_entry",
            ),
            pytest.param(
                [
                    StringConcept(
                        name="Debt",
                        description="What is owed",
                        singular_occurrence=True,
                    )
                ],
                [{"concept_id": "C0", "extracted_items": ["Jane Roe", "48213"]}],
                "LLM returned more than one item for the concepts ['Debt'], which have "
                "a singular occurrence",
                None,
                id="more_than_one_item",
            ),
            pytest.param(
                [Aspect(name="Debt", description="What is owed")],
                [{"aspect_id": "A0", "paragraph_ids": [48213]}],
                "LLM output does not match the answer format: `0.paragraph_ids.0`: "
                "Input should be a valid string",
                None,
                id="aspect_answer_format",
            ),
            pytest.param(
                [
                    Aspect(name="Debt", description="What is owed"),
                    Aspect(name="Debtor", description="Who owes it"),
                ],
                [{"aspect_id": "A1", "paragraph_ids": ["P0"]}],
                "LLM returned no entry for the aspects ['Debt']",
                None,
                id="aspect_no_entry",
            ),
        ],
    )
    def test_extraction_error_says_what_is_wrong_with_the_answer(
        self,
        instances: list[Any],
        answer: Any,
        reason: str,
        logged_error: str | None,
    ):
        """
        Tests that the error for an answer of an LLM that cannot be used names
        the LLM and says what is wrong with the last answer, as it is logged, at
        the end of its message, and that the warning logged instead of the error
        does too. None of them has a value of the answer, or a key of it that is not
        the name of a field. The IDs that are not valid are
        covered by the test of what is logged on them.

        The LLM API is stubbed, i.e. no cassette is required.
        """
        instance_type = "aspect" if isinstance(instances[0], Aspect) else "concept"
        # What is wrong with the first answer is another matter
        first_answer = [{f"{instance_type}_id": "X1"}]
        answers: list[Any] = []

        async def acompletion_stub(**kwargs: Any):
            """
            Simulates the LLM API.
            """
            text = answers.pop(0)
            return llms_module.litellm.mock_completion(
                **kwargs,
                mock_response=text if isinstance(text, str) else json.dumps(text),
            )

        def extract(**kwargs: Any) -> None:
            """
            Extracts the aspects or concepts with an LLM that gives the two answers.
            """
            answers[:] = [first_answer, answer]
            document = Document(raw_text="Jane Roe owes 48213 euros.")
            llm = DocumentLLM(
                model="openai/gpt-6-luna",
                api_key="test_api_key",
                max_retries_invalid_data=1,
            )
            if instance_type == "aspect":
                document.aspects = [i.clone() for i in instances]
                llm.extract_aspects_from_document(document, **kwargs)
            else:
                document.concepts = [i.clone() for i in instances]
                llm.extract_concepts_from_document(document, **kwargs)

        message = (
            f"Some {instance_type}s could not be processed due to invalid data "
            f"returned by LLM. Failed {instance_type}s: {[i.name for i in instances]}. "
            f"LLM `openai/gpt-6-luna` returned invalid data: {reason}"
        )
        assert not any(value in message for value in ("Jane", "Roe", "48213"))
        with (
            patch.object(llms_module.litellm, "acompletion", new=acompletion_stub),
            patch.object(logger, "error") as log_error,
            patch.object(logger, "warning") as log_warning,
        ):
            with pytest.raises(ModelExtractionError) as exc_info:
                extract()
            assert exc_info.value.message == message
            assert str(exc_info.value) == f"{message} (after 1 retries)"
            assert not answers
            logged_errors = [call.args[0] for call in log_error.call_args_list]
            assert logged_errors.count(logged_error or reason) == 1
            assert not any(
                value in error
                for error in logged_errors
                for value in ("Jane", "Roe", "48213")
            )

            log_warning.reset_mock()
            extract(raise_exception_on_extraction_error=False)
            assert not answers
            assert [
                warning
                for warning in (call.args[0] for call in log_warning.call_args_list)
                if "invalid data" in warning
            ] == [
                (
                    f"{message} (1 retries). If you want to raise an exception "
                    f"instead, set `raise_exception_on_extraction_error` to True."
                )
            ]

    @pytest.mark.parametrize("use_concurrency", [False, True])
    def test_extraction_error_says_what_is_wrong_with_the_last_answer_only(
        self, use_concurrency: bool
    ):
        """
        Tests that what the error says is wrong with an answer of an LLM is about
        the last answer to the call that failed, of the last model tried: with
        a fallback LLM, with another failed call, and with an answer before or after
        that was refused, or was good. A long text is cut off.

        The LLM API is stubbed, i.e. no cassette is required.
        """
        litellm = llms_module.litellm
        primary_model = "openai/gpt-6-luna"
        fallback_model = "openai/gpt-5.6-luna"
        # The answers of a model to the requests for a concept, the last of which is
        # repeated
        answers: dict[tuple[str, str], list[Any]] = {}
        good: list[Any] = [{"concept_id": "C0", "extracted_items": [True]}]
        wrong_id: list[Any] = [{"concept_id": "C5", "extracted_items": [True]}]
        no_entry: list[Any] = []
        not_json = "The answer"
        refused = None

        async def acompletion_stub(**kwargs: Any):
            """
            Simulates the LLM API, with an answer by the model and the concept.
            """
            prompt = kwargs["messages"][-1]["content"]
            (name,) = re.findall(r"<concept_name>([^<]+)</", prompt)
            model_answers = answers.get((kwargs["model"], name), [good])
            answer = (
                model_answers.pop(0) if len(model_answers) > 1 else model_answers[0]
            )
            response = litellm.mock_completion(
                **kwargs,
                mock_response=answer if isinstance(answer, str) else json.dumps(answer),
            )
            if answer is refused:
                response.choices[0].finish_reason = "content_filter"
            return response

        def run(
            model_answers: dict[tuple[str, str], list[Any]], **kwargs: Any
        ) -> tuple[Exception | None, list[str]]:
            """
            Extracts two concepts in a call each, with an LLM and a fallback LLM
            that give the answers. Returns the error raised, if any, and the warnings
            logged on what failed.
            """
            answers.clear()
            answers.update({key: list(value) for key, value in model_answers.items()})
            params: dict[str, Any] = {
                "api_key": "test_api_key",
                "system_message": "",
                "max_retries_invalid_data": 1,
            }
            llm = DocumentLLM(model=primary_model, **params)
            llm.fallback_models = [
                DocumentLLM(model=fallback_model, is_fallback=True, **params)
            ]
            document = Document(raw_text="The fee is due monthly in Oslo.")
            document.concepts = [
                BooleanConcept(name=name, description=f"{name} is stated")
                for name in ("Amount", "Location")
            ]
            error = None
            with (
                patch.object(litellm, "acompletion", new=acompletion_stub),
                patch.object(logger, "warning") as log_warning,
            ):
                try:
                    llm.extract_concepts_from_document(
                        document,
                        max_items_per_call=1,
                        use_concurrency=use_concurrency,
                        **kwargs,
                    )
                except ModelExtractionError as e:
                    error = e
            logged = [call.args[0] for call in log_warning.call_args_list]
            return error, sorted(i for i in logged if "Failed concepts" in i)

        def get_message(name: str, reason: str, model: str = fallback_model) -> str:
            """
            Returns the message for a concept that failed.
            """
            return (
                f"Some concepts could not be processed due to invalid data returned "
                f"by LLM. Failed concepts: ['{name}']. LLM `{model}` returned "
                f"invalid data: {reason}"
            )

        no_entry_reason = "LLM returned no entry for the concepts ['Amount']"
        not_json_reason = (
            "LLM output is not JSON: it cannot be parsed as a JSON array or object"
        )
        wrong_id_reason = (
            "Concept ID returned by LLM is invalid: got `C5`, expected `C0`, "
            "the only valid ID"
        )

        # === The last answer of the fallback LLM ===
        for last_answers, reason in (
            ([not_json, no_entry], no_entry_reason),
            ([no_entry, not_json], not_json_reason),
            ([refused, wrong_id], wrong_id_reason),
        ):
            error, _ = run(
                {
                    (primary_model, "Amount"): [wrong_id, not_json],
                    (fallback_model, "Amount"): last_answers,
                }
            )
            assert type(error) is ModelExtractionError
            assert error.message == get_message("Amount", reason)

        # === A refusal in the last answer ===
        error, _ = run(
            {
                (primary_model, "Amount"): [not_json],
                (fallback_model, "Amount"): [not_json, refused],
            }
        )
        assert isinstance(error, ModelRefusalError)
        assert error.message.endswith(" Failed concepts: ['Amount']")
        assert "invalid data" not in error.message
        assert "not JSON" not in error.message

        # === A good answer in the end ===
        for good_model in (primary_model, fallback_model):
            assert run(
                {
                    (primary_model, "Amount"): [
                        not_json,
                        good if good_model == primary_model else not_json,
                    ],
                    (fallback_model, "Amount"): [wrong_id, good],
                },
                raise_exception_on_extraction_error=False,
            ) == (None, [])

        # === Two calls that fail, each for a reason of its own ===
        error, failure_warnings = run(
            {
                (model, name): [answer]
                for model in (primary_model, fallback_model)
                for name, answer in (("Amount", not_json), ("Location", wrong_id))
            },
            raise_exception_on_extraction_error=False,
        )
        assert error is None
        assert [
            warning.partition(" (1 retries). ")[0] for warning in failure_warnings
        ] == [
            get_message("Amount", not_json_reason),
            get_message("Location", wrong_id_reason),
        ]

        # === A long text ===
        # An entry for each of many items that are not valid
        long_answer = [
            {
                "concept_id": "C0",
                "extracted_items": [],
                **{f"key {i}": "The fee" for i in range(100)},
            }
        ]
        error, _ = run(
            {
                (model, "Amount"): [long_answer]
                for model in (primary_model, fallback_model)
            }
        )
        assert type(error) is ModelExtractionError
        reason = "LLM output does not match the answer format: " + "; ".join(
            ["`0.*`: Extra inputs are not permitted"] * 100
        )
        assert error.message == get_message("Amount", f"{reason[:1000]}...")

    def test_wrong_selection_arguments_say_what_is_wrong(self):
        """
        Tests that the errors for a wrong value of ``aspect``, ``from_aspects`` or
        ``from_concepts`` name the parameter and say what is wrong with its value:
        a value that is not a list, an empty list, an item of another type, and
        an aspect or a concept that is assigned further down, i.e. a sub-aspect,
        or a concept of an aspect or of a sub-aspect. No request is sent.
        """
        llm = DocumentLLM(model="openai/gpt-6-luna", api_key="test_api_key")
        document = Document(raw_text="The monthly charge is 100 euros.")
        document.aspects = [
            Aspect(
                name="Fees",
                description="What is paid",
                concepts=[BooleanConcept(name="Monthly", description="Paid monthly")],
                aspects=[
                    Aspect(
                        name="Late fees",
                        description="What is paid for a late payment",
                        concepts=[
                            BooleanConcept(name="Capped", description="Has a cap")
                        ],
                    )
                ],
            )
        ]
        document.concepts = [BooleanConcept(name="Dated", description="With a date")]
        (aspect,) = document.aspects
        (sub_aspect,) = aspect.aspects
        (monthly,) = aspect.concepts
        (capped,) = sub_aspect.concepts
        (dated,) = document.concepts
        before = document.to_dict()

        def get_error(call, *args, error=ValueError, **kwargs) -> str:
            """
            Returns the message of the error that the call raises.
            """
            with pytest.raises(error) as exc_info:
                call(*args, **kwargs)
            return str(exc_info.value)

        # Not a list
        assert (
            get_error(llm.extract_aspects_from_document, document, from_aspects=aspect)
            == "`from_aspects` must be a list, not `Aspect`"
        )
        assert (
            get_error(
                llm.extract_concepts_from_document, document, from_concepts=(dated,)
            )
            == "`from_concepts` must be a list, not `tuple`"
        )
        assert (
            get_error(
                llm.extract_concepts_from_aspect,
                aspect,
                document,
                from_concepts=monthly,
            )
            == "`from_concepts` must be a list, not `BooleanConcept`"
        )

        # An empty list
        assert get_error(
            llm.extract_aspects_from_document, document, from_aspects=[]
        ) == (
            "`from_aspects` is an empty list: give the aspects to extract, or None "
            "to extract all of them."
        )
        for call, args in (
            (llm.extract_concepts_from_document, (document,)),
            (llm.extract_concepts_from_aspect, (aspect, document)),
        ):
            assert get_error(call, *args, from_concepts=[]) == (
                "`from_concepts` is an empty list: give the concepts to extract, or "
                "None to extract all of them."
            )

        # Items of another type
        assert get_error(
            llm.extract_aspects_from_document, document, from_aspects=["Fees", dated]
        ) == (
            "`from_aspects` must be a list of aspects: it has `BooleanConcept`, `str`. "
            "Get the aspects with `get_aspect_by_name()` or `get_aspects_by_names()`."
        )
        assert get_error(
            llm.extract_concepts_from_aspect,
            aspect,
            document,
            from_concepts=["Monthly"],
        ) == (
            "`from_concepts` must be a list of concepts: it has `str`. Get the "
            "concepts with `get_concept_by_name()` or `get_concepts_by_names()`."
        )

        # Not an aspect
        assert get_error(
            llm.extract_concepts_from_aspect, "Fees", document, error=TypeError
        ) == (
            "`aspect` must be an aspect of the document, or a sub-aspect of one, "
            "not `str`: get it with `get_aspect_by_name()` of the document, or of "
            "the aspect."
        )

        # Assigned further down
        assert get_error(
            llm.extract_aspects_from_document, document, from_aspects=[sub_aspect]
        ) == (
            "Aspect `Late fees` is a sub-aspect of aspect `Fees`. Sub-aspects cannot "
            "be selected: they are extracted together with their aspect, so give "
            "the aspect of the document that it belongs to."
        )
        assert get_error(
            llm.extract_concepts_from_document, document, from_concepts=[monthly]
        ) == (
            "Concept `Monthly` is a concept of aspect `Fees`, not of the document: "
            "extract it with `extract_concepts_from_aspect()`."
        )
        for call, args, owner in (
            (llm.extract_concepts_from_document, (document,), "the document"),
            (llm.extract_concepts_from_aspect, (aspect, document), "aspect `Fees`"),
        ):
            assert get_error(call, *args, from_concepts=[capped]) == (
                f"Concept `Capped` is a concept of sub-aspect `Late fees`, not of "
                f"{owner}: extract it with `extract_concepts_from_aspect()`, with "
                f"that sub-aspect as `aspect`."
            )

        assert document.to_dict() == before

    @staticmethod
    def _create_model_of_kind(
        model_kind: str,
    ) -> DocumentLLM | DocumentDecisionModel | DocumentModelGroup:
        """
        Creates an LLM, a decision model, or a group of both, in which the decision
        model has the role "other", without waiting for the rate limits, for tests
        whose requests are answered by a stub.
        """
        llm = DocumentLLM(model="openai/gpt-6-luna", api_key="test_api_key")
        decision_model = DocumentDecisionModel(
            model="typesafe/jev-latest",
            api_key="test_api_key",
            role="other" if model_kind == "group" else None,
        )
        for model in (llm, decision_model):
            model.async_limiter = AsyncLimiter(1000, 1)
        if model_kind == "group":
            return DocumentModelGroup(models=[llm, decision_model])
        return llm if model_kind == "llm" else decision_model

    @pytest.mark.parametrize("model_kind", ["llm", "decision_model", "group"])
    @pytest.mark.parametrize("use_concurrency", [False, True])
    def test_concepts_of_a_sub_aspect_are_extracted_by_themselves(
        self, model_kind: str, use_concurrency: bool
    ):
        """
        Tests that a sub-aspect can be given to extract concepts from, as an aspect
        of the document can: all its concepts are extracted, or the selected ones,
        e.g. only the one that could not be extracted before; with
        ``overwrite_existing=True``, only these are extracted again; and the
        concepts of its aspect and of the other sub-aspect are left as they are.
        A copy of the sub-aspect stands for the document's own. A call for
        the aspect that would extract a concept of the sub-aspect again is
        rejected before its first request.

        The APIs of the models are stubbed, i.e. no cassette is required.
        """
        fees_text = "The monthly charge is 100 euros."
        invoices_text = "The supplier bills by email."
        answers: dict[str, list[str] | bool | Exception] = {
            "Aspect Fees": [fees_text, invoices_text],
            "Aspect Invoices": [invoices_text],
            "Aspect Charges": [fees_text],
            "Concept Agreed": True,
            "Concept Emailed": True,
            "Concept Itemized": True,
            "Concept Fixed": True,
        }
        model = self._create_model_of_kind(model_kind)
        kwargs: dict[str, Any] = {"use_concurrency": use_concurrency}
        document = Document(raw_text=f"{fees_text}\n\n{invoices_text}")
        document.aspects = [
            Aspect(
                name="Aspect Fees",
                description="What is paid",
                concepts=[
                    BooleanConcept(name="Concept Agreed", description="Agreed on")
                ],
                aspects=[
                    Aspect(
                        name="Aspect Invoices",
                        description="How it is billed",
                        concepts=[
                            BooleanConcept(
                                name="Concept Emailed", description="Sent by email"
                            ),
                            BooleanConcept(
                                name="Concept Itemized",
                                description="With a line for each item",
                                model_role="other" if model_kind == "group" else None,
                            ),
                        ],
                    ),
                    Aspect(
                        name="Aspect Charges",
                        description="What is charged",
                        concepts=[
                            BooleanConcept(name="Concept Fixed", description="Is fixed")
                        ],
                    ),
                ],
            )
        ]

        with self._named_answers(answers) as requested_names:

            def extract(*args: Any, **call_kwargs: Any) -> tuple[list[Any], list[str]]:
                """
                Extracts the concepts of the aspect given, and returns them with
                the names that the requests of the call were for.
                """
                requested_names.clear()
                extracted = model.extract_concepts_from_aspect(
                    *args, document, **kwargs, **call_kwargs
                )
                return extracted, sorted(
                    name for names in requested_names for name in names
                )

            model.extract_aspects_from_document(document, **kwargs)
            aspect = document.get_aspect_by_name("Aspect Fees")
            invoices, charges = aspect.aspects
            (agreed,) = aspect.concepts
            emailed, itemized = invoices.concepts
            (fixed,) = charges.concepts

            # === One concept, then the rest ===
            extracted, requested = extract(invoices, from_concepts=[emailed])
            assert len(extracted) == 1 and extracted[0] is emailed
            assert requested == ["Concept Emailed"]
            assert [i.value for i in emailed.extracted_items] == [True]
            assert [i for i in invoices.concepts if not i.is_processed] == [itemized]
            extracted, requested = extract(invoices, from_concepts=[itemized])
            assert len(extracted) == 1 and extracted[0] is itemized
            assert requested == ["Concept Itemized"]
            assert itemized.is_processed
            assert not agreed.is_processed and not fixed.is_processed

            # === All concepts of the sub-aspect, extracted again ===
            for selection in (None, [itemized]):
                with pytest.raises(ValueError, match="already been processed"):
                    extract(invoices, from_concepts=selection)
                assert not requested_names
            answers["Concept Emailed"] = False
            extracted, requested = extract(invoices, overwrite_existing=True)
            assert len(extracted) == 2
            assert extracted[0] is emailed and extracted[1] is itemized
            assert requested == ["Concept Emailed", "Concept Itemized"]
            assert [i.value for i in emailed.extracted_items] == [False]
            assert not agreed.is_processed and not fixed.is_processed

            # === Only the concept that could not be extracted ===
            extract(aspect, from_concepts=[agreed])
            extract(charges)
            others = {i.name: i.extracted_items for i in (agreed, fixed)}
            answers["Concept Emailed"] = llms_module.litellm.AuthenticationError(
                "Invalid key", llm_provider="openai", model="gpt-6-luna"
            )
            extract(
                invoices,
                overwrite_existing=True,
                max_items_per_call=1,
                raise_exception_on_extraction_error=False,
            )
            assert not emailed.is_processed and not emailed.extracted_items
            assert itemized.is_processed and itemized.extracted_items
            others[itemized.name] = itemized.extracted_items
            answers["Concept Emailed"] = True
            failed = [i for i in invoices.concepts if not i.is_processed]
            extracted, requested = extract(invoices, from_concepts=failed)
            assert len(extracted) == 1 and extracted[0] is emailed
            assert requested == ["Concept Emailed"]
            assert [i.value for i in emailed.extracted_items] == [True]
            for concept in (agreed, itemized, fixed):
                assert concept.is_processed
                assert concept.extracted_items is others[concept.name]

            # === A copy of the sub-aspect, and of its concept ===
            for copy_document in (
                Document.clone,
                lambda original: Document.from_json(original.to_json()),
            ):
                given = copy_document(document).aspects[0].aspects[0]
                assert given == invoices and given is not invoices
                before = given.to_dict()
                extracted, requested = extract(
                    given, from_concepts=[given.concepts[0]], overwrite_existing=True
                )
                assert len(extracted) == 1 and extracted[0] is emailed
                assert requested == ["Concept Emailed"]
                assert given.to_dict() == before
                for concept in (agreed, itemized, fixed):
                    assert concept.extracted_items is others[concept.name]

            # === The aspect, after its sub-aspects ===
            agreed._reset_extraction()
            before = document.to_dict()
            with pytest.raises(ValueError, match="Concept Emailed.*Concept Fixed"):
                extract(aspect)
            assert not requested_names
            assert document.to_dict() == before
            assert extract(aspect, from_concepts=[agreed])[1] == ["Concept Agreed"]
            assert extract(aspect, overwrite_existing=True)[1] == [
                "Concept Agreed",
                "Concept Emailed",
                "Concept Fixed",
                "Concept Itemized",
            ]

    @pytest.mark.parametrize("model_kind", ["llm", "decision_model"])
    @pytest.mark.parametrize("max_paragraphs_to_analyze_per_call", [0, 1])
    def test_sub_aspect_gets_the_requests_of_the_extraction_from_its_aspect(
        self, model_kind: str, max_paragraphs_to_analyze_per_call: int
    ):
        """
        Tests that the concepts of a sub-aspect are extracted with the same requests
        when the sub-aspect is given as when its aspect is: the requests have
        the paragraphs of the sub-aspect only, numbered from the first of them.
        What is extracted references the paragraphs and the sentences of
        the document itself, also when the call segments the sentences, which it
        does for the whole document, with the SaT model of the document. The call
        records its usage and logs its duration once.

        The APIs of the models and the SaT model are stubbed, i.e. no cassette is
        required.
        """
        litellm = llms_module.litellm
        paragraph_texts = [
            "The monthly charge is 100 euros. It is due on the first day.",
            "The supplier bills by email. Each bill lists the items.",
            "A bill is paid within 30 days. Late payments bear interest.",
        ]
        answers: dict[str, list[str] | bool | Exception] = {
            "Aspect Fees": paragraph_texts,
            "Aspect Invoices": paragraph_texts[1:],
            "Concept Agreed": True,
            "Concept Emailed": True,
            "Concept Itemized": True,
            "Concept Timely": True,
        }
        with_references = model_kind == "llm"
        kwargs: dict[str, Any] = {
            "max_paragraphs_to_analyze_per_call": max_paragraphs_to_analyze_per_call
        }
        requests: list[dict[str, Any]] = []
        sat_model_ids: list[str] = []

        class SentenceSplitter:
            """
            Stands for the SaT model: splits the texts after each full stop.
            """

            def split(self, texts: list[str], **_kwargs: Any) -> list[list[str]]:
                """
                Splits each of the texts into sentences.
                """
                return [re.split(r"(?<=\.) ", text) for text in texts]

        def get_sat_model(model_id: str) -> SentenceSplitter:
            """
            Returns the stand-in for the SaT model, and records which one is used.
            """
            sat_model_ids.append(model_id)
            return SentenceSplitter()

        async def acompletion_stub(**request: Any):
            """
            Simulates the LLM API for concepts: each gets an item, which references
            the first paragraph that the prompt lists, or the first sentence of it,
            if the prompt asks for references.
            """
            requests.append(json.loads(json.dumps(request, default=str)))
            prompt = request["messages"][-1]["content"]
            item: Any = True
            if '<sentence id="P0-S0">' in prompt:
                item = {
                    "value": True,
                    "reference_paragraphs": [
                        {
                            "reference_paragraph_id": "P0",
                            "reference_sentence_ids": ["P0-S0"],
                        }
                    ],
                }
            elif '<paragraph id="P0">' in prompt:
                item = {"value": True, "reference_paragraph_ids": ["P0"]}
            content = [
                {"concept_id": concept_id, "extracted_items": [item]}
                for concept_id in re.findall(r"<concept_id>(C\d+)</concept_id>", prompt)
            ]
            return litellm.mock_completion(**request, mock_response=json.dumps(content))

        document = Document(
            raw_text="\n\n".join(paragraph_texts), sat_model_id="sat-6l-sm"
        )
        document.aspects = [
            Aspect(
                name="Aspect Fees",
                description="What is paid",
                aspects=[
                    Aspect(name="Aspect Invoices", description="How it is billed")
                ],
            )
        ]
        with self._named_answers(answers):
            self._create_model_of_kind(model_kind).extract_aspects_from_document(
                document
            )
            adecisions = litellm.adecisions

            async def adecisions_stub(**request: Any):
                """
                Records a request to the decision model, which is then answered.
                """
                requests.append(json.loads(json.dumps(request, default=str)))
                return await adecisions(**request)

            (aspect,) = document.aspects
            aspect.concepts = [
                BooleanConcept(name="Concept Agreed", description="Agreed on")
            ]
            aspect.aspects[0].concepts = [
                BooleanConcept(name="Concept Emailed", description="Sent by email"),
                BooleanConcept(
                    name="Concept Itemized",
                    description="Lists the items",
                    add_references=with_references,
                ),
                BooleanConcept(
                    name="Concept Timely",
                    description="Paid in time",
                    add_references=with_references,
                    reference_depth="sentences",
                ),
            ]

            with (
                patch.object(litellm, "acompletion", new=acompletion_stub),
                patch.object(litellm, "adecisions", new=adecisions_stub),
                patch.object(documents_module, "_get_sat_model", new=get_sat_model),
            ):
                # === From the aspect ===
                expected_document = document.clone()
                model = self._create_model_of_kind(model_kind)
                model.extract_concepts_from_aspect(
                    expected_document.aspects[0], expected_document, **kwargs
                )
                requests_from_aspect = list(requests)

                # === From the sub-aspect, then the concepts of the aspect only ===
                model = self._create_model_of_kind(model_kind)
                requests.clear()
                sat_model_ids.clear()
                (own_aspect,) = document.aspects
                (own_sub_aspect,) = own_aspect.aspects
                with capture_logs() as logs:
                    extracted = model.extract_concepts_from_aspect(
                        own_sub_aspect, document, **kwargs
                    )
                sub_aspect_requests = list(requests)
                requests.clear()
                (usage,) = model.get_usage()
                assert len(usage.usage.calls) == len(sub_aspect_requests)
                assert (
                    len([i for i in logs if "Concept extraction from aspect" in i]) == 1
                )
                model.extract_concepts_from_aspect(
                    own_aspect, document, from_concepts=own_aspect.concepts, **kwargs
                )

        # A request for each group of concepts with the same params, or for
        # each paragraph of the sub-aspect
        n_groups = 3 if with_references else 1
        n_parts = 2 if max_paragraphs_to_analyze_per_call else 1
        assert len(sub_aspect_requests) == n_groups * n_parts
        assert requests + sub_aspect_requests == requests_from_aspect
        for request in sub_aspect_requests:
            assert paragraph_texts[0] not in json.dumps(request)

        assert extracted == own_sub_aspect.concepts
        for concept, expected_concept in zip(
            extracted, expected_document.aspects[0].aspects[0].concepts, strict=True
        ):
            assert len(concept.extracted_items) == n_parts
            assert [i.value for i in concept.extracted_items] == [
                i.value for i in expected_concept.extracted_items
            ]
        if not with_references:
            assert not sat_model_ids
            return
        assert sat_model_ids == ["sat-6l-sm"]
        assert all(len(paragraph.sentences) == 2 for paragraph in document.paragraphs)
        for concept in extracted[1:]:
            for item, paragraph in zip(
                concept.extracted_items, document.paragraphs[1:], strict=False
            ):
                (reference_paragraph,) = item.reference_paragraphs
                assert reference_paragraph is paragraph
        for item, paragraph in zip(
            extracted[2].extracted_items, document.paragraphs[1:], strict=False
        ):
            (reference_sentence,) = item.reference_sentences
            assert reference_sentence is paragraph.sentences[0]

    @pytest.mark.parametrize("model_kind", ["llm", "decision_model"])
    def test_sub_aspect_without_text_and_wrong_concepts_of_a_sub_aspect(
        self, model_kind: str
    ):
        """
        Tests that the concepts of a sub-aspect are not extracted without a text:
        a sub-aspect that could not be extracted, or whose aspect is not extracted
        yet, is rejected, and for a sub-aspect in which nothing was found, or
        which is not processed as nothing was found for its aspect, the concepts
        are returned unprocessed without a request, as for an aspect of
        the document; and that a concept of the aspect or of another sub-aspect,
        and a sub-aspect defined as none of the document is, are rejected.
        No request is sent in any of these cases.
        """
        text = "The monthly charge is 100 euros."
        answers: dict[str, list[str] | bool | Exception] = {
            "Aspect Fees": [text],
            "Aspect Charges": [text],
            "Aspect Invoices": [],
            "Aspect Term": [],
            "Aspect Renewal": [],
        }
        model = self._create_model_of_kind(model_kind)

        def create_aspect(name: str, *sub_aspects: Aspect) -> Aspect:
            """
            Creates an aspect with a concept, named after the aspect.
            """
            return Aspect(
                name=f"Aspect {name}",
                description=f"What is agreed on {name}",
                concepts=[BooleanConcept(name=f"Agreed {name}", description="Agreed")],
                aspects=list(sub_aspects),
            )

        document = Document(raw_text=text)
        document.aspects = [
            create_aspect("Fees", create_aspect("Charges"), create_aspect("Invoices")),
            create_aspect("Term", create_aspect("Renewal")),
        ]
        not_extracted_document = document.clone()

        with self._named_answers(answers) as requested_names:
            model.extract_aspects_from_document(document)
            requested_names.clear()
            before = document.to_dict()
            fees, term = document.aspects
            charges, invoices = fees.aspects
            (renewal,) = term.aspects

            # === Not processed ===
            # The error says what to do: extract the aspects first; or extract
            # only the sub-aspect, if it was not extracted with its aspect
            failed_document = document.clone()
            failed_document.aspects[0].aspects[0]._reset_extraction()
            for given, given_document, error in (
                (
                    not_extracted_document.aspects[0].aspects[0],
                    not_extracted_document,
                    (
                        "Aspect `Aspect Charges` is not yet processed. "
                        "Use `extract_aspects_from_document` first."
                    ),
                ),
                (
                    failed_document.aspects[0].aspects[0],
                    failed_document,
                    (
                        "Sub-aspect `Aspect Charges` is not yet processed, although "
                        "its aspect `Aspect Fees` is: it could not be extracted, or "
                        "was added to the aspect afterwards. A sub-aspect is "
                        "extracted together with its aspect: use "
                        "`extract_aspects_from_document` with the aspect in "
                        "`from_aspects` and `skip_processed=True`, which leaves "
                        "the aspect as it is."
                    ),
                ),
            ):
                with pytest.raises(ValueError, match=f"^{re.escape(error)}$"):
                    model.extract_concepts_from_aspect(given, given_document)

            # === Nothing was found ===
            # ... for the aspect given, or for the aspect of the sub-aspect given,
            # which is then not processed itself. What is logged says which.
            assert not renewal.is_processed
            for given, message in (
                (
                    invoices,
                    (
                        "Sub-aspect `Aspect Invoices` has no paragraphs. "
                        "Concepts will not be extracted."
                    ),
                ),
                (
                    term,
                    (
                        "Aspect `Aspect Term` does not have any extracted items to "
                        "extract concepts from"
                    ),
                ),
                (
                    renewal,
                    (
                        "Sub-aspect `Aspect Renewal` is not processed, as nothing "
                        "was found in the document for its aspect `Aspect Term`. "
                        "Concepts will not be extracted."
                    ),
                ),
            ):
                assert given is renewal or given.is_processed
                (concept,) = given.concepts
                for selection in (None, [concept]):
                    for overwrite_existing in (False, True):
                        with patch.object(logger, "info") as log_info:
                            (extracted,) = model.extract_concepts_from_aspect(
                                given,
                                document,
                                from_concepts=selection,
                                overwrite_existing=overwrite_existing,
                            )
                        assert extracted is concept
                        assert not concept.is_processed
                        assert not concept.extracted_items
                        logged = [call.args[0] for call in log_info.call_args_list]
                        assert logged.count(message) == 1

            # === Concepts of the aspect and of the other sub-aspect ===
            for concept in (fees.concepts[0], invoices.concepts[0]):
                with pytest.raises(
                    ValueError,
                    match=f"Concept `{concept.name}` must be assigned to aspect "
                    f"`Aspect Charges`",
                ):
                    model.extract_concepts_from_aspect(
                        charges, document, from_concepts=[concept]
                    )

            # === A sub-aspect that is defined as none of the document is ===
            other_charges = charges.clone()
            other_charges.description = "Another description"
            with pytest.raises(
                ValueError, match="`Aspect Charges` must be assigned to the document"
            ):
                model.extract_concepts_from_aspect(other_charges, document)

            assert not requested_names
            assert document.to_dict() == before

    @pytest.mark.parametrize("model_kind", ["decision_model", "group"])
    def test_only_what_is_extracted_from_a_sub_aspect_is_checked(self, model_kind: str):
        """
        Tests that a call for a sub-aspect checks whether the models can extract
        the concepts of the call, before any request, and not the other concepts
        of the sub-aspect, or those of its aspect.
        """
        text = "The monthly charge is 100 euros."
        answers: dict[str, list[str] | bool | Exception] = {
            "Aspect Fees": [text],
            "Aspect Charges": [text],
            "Concept Fixed": True,
        }
        model = self._create_model_of_kind(model_kind)

        def create_wrong_concept(name: str) -> StringConcept | BooleanConcept:
            """
            Creates a concept that the decision model does not support, or that no
            model of the group has the role of.
            """
            if model_kind == "decision_model":
                return StringConcept(name=name, description="The amount")
            return BooleanConcept(
                name=name, description="Has an amount", model_role="missing"
            )

        document = Document(raw_text=text)
        document.aspects = [
            Aspect(
                name="Aspect Fees",
                description="What is paid",
                concepts=[create_wrong_concept("Concept Amount")],
                aspects=[
                    Aspect(
                        name="Aspect Charges",
                        description="What is charged",
                        concepts=[
                            BooleanConcept(
                                name="Concept Fixed", description="Is fixed"
                            ),
                            create_wrong_concept("Concept Sum"),
                        ],
                    )
                ],
            )
        ]
        with self._named_answers(answers) as requested_names:
            model.extract_aspects_from_document(document)
            requested_names.clear()
            (sub_aspect,) = document.aspects[0].aspects
            fixed, wrong_concept = sub_aspect.concepts
            error = "Concept Sum" if model_kind == "decision_model" else "`missing`"
            for selection in (None, [wrong_concept], [fixed, wrong_concept]):
                with pytest.raises(ValueError, match=error):
                    model.extract_concepts_from_aspect(
                        sub_aspect, document, from_concepts=selection
                    )
            assert not requested_names
            model.extract_concepts_from_aspect(
                sub_aspect, document, from_concepts=[fixed]
            )
            assert requested_names == [["Concept Fixed"]]
            assert [i.value for i in fixed.extracted_items] == [True]

    @pytest.mark.parametrize("model_kind", ["llm", "decision_model"])
    def test_concepts_of_sub_aspects_at_any_level(self, model_kind: str):
        """
        Tests that the concepts can be extracted from a sub-aspect at any level of
        nesting, with those of its own sub-aspects, as from an aspect of
        the document; and that the sub-aspect given is the one extracted from when
        the same one is assigned to several aspects, whose copies of it have
        the same unique ID.

        The max nesting level, which is 1, is raised for the test. The APIs of
        the models are stubbed, i.e. no cassette is required.
        """
        texts = [
            "The monthly charge is 100 euros.",
            "The supplier bills by email.",
            "A bill is paid within 30 days.",
        ]
        answers: dict[str, list[str] | bool | Exception] = {
            "Aspect Fees": texts,
            "Aspect Work": texts[:1],
            "Aspect Invoices": texts,
            "Aspect Payments": texts[2:],
            "Concept Agreed": True,
            "Concept Emailed": True,
            "Concept Timely": True,
        }
        model = self._create_model_of_kind(model_kind)

        with (
            patch.object(aspects_module, "_MAX_NESTING_LEVEL", new=2),
            self._named_answers(answers) as requested_names,
        ):
            invoices_to_add = Aspect(
                name="Aspect Invoices",
                description="How it is billed",
                concepts=[
                    BooleanConcept(name="Concept Emailed", description="Sent by email")
                ],
                aspects=[
                    Aspect(
                        name="Aspect Payments",
                        description="When a bill is paid",
                        concepts=[
                            BooleanConcept(
                                name="Concept Timely", description="Paid in time"
                            )
                        ],
                    )
                ],
            )
            document = Document(raw_text="\n\n".join(texts))
            document.aspects = [
                Aspect(
                    name=name,
                    description=f"What is agreed on: {name}",
                    concepts=[
                        BooleanConcept(name="Concept Agreed", description="Agreed on")
                    ],
                    aspects=[invoices_to_add],
                )
                for name in ("Aspect Fees", "Aspect Work")
            ]
            model.extract_aspects_from_document(document)
            requested_names.clear()
            fees, work = document.aspects
            (fees_invoices,), (work_invoices,) = fees.aspects, work.aspects
            (payments,) = fees_invoices.aspects
            assert payments._nesting_level == 2
            assert fees_invoices.unique_id == work_invoices.unique_id

            def get_processed() -> list[Any]:
                """
                Returns the concepts of all the aspects that are extracted.
                """
                return [
                    concept
                    for aspect in (fees, work)
                    for invoices in aspect.aspects
                    for owner in (aspect, invoices, *invoices.aspects)
                    for concept in owner.concepts
                    if concept.is_processed
                ]

            def check_extracted(given: Any, *owners: Any, **kwargs: Any) -> None:
                """
                Checks that a call for the aspect given extracts the concepts of
                these owners, and only these, which are then reset.
                """
                (extracted,) = model.extract_concepts_from_aspect(
                    given, document, **kwargs
                )
                assert extracted is owners[0].concepts[0]
                processed = get_processed()
                assert len(processed) == len(owners)
                for concept, owner in zip(processed, owners, strict=True):
                    assert concept is owner.concepts[0]
                    assert [i.value for i in concept.extracted_items] == [True]
                    concept._reset_extraction()
                assert requested_names == [[i.concepts[0].name] for i in owners]
                requested_names.clear()

            # === The deepest level ===
            check_extracted(payments, payments)
            check_extracted(payments, payments, from_concepts=payments.concepts)

            # === A sub-aspect with a sub-aspect of its own ===
            check_extracted(fees_invoices, fees_invoices, payments)
            check_extracted(
                fees_invoices, fees_invoices, from_concepts=fees_invoices.concepts
            )

            # === The same sub-aspect of another aspect, without its sub-aspect ===
            assert not work_invoices.aspects[0].reference_paragraphs
            check_extracted(work_invoices, work_invoices)

            # === One that is not the document's own stands for both, i.e. for none ===
            for given in (payments.clone(), work_invoices.clone(), invoices_to_add):
                with pytest.raises(
                    ValueError,
                    match=f"Aspect `{given.name}` is ambiguous: 2 aspects are defined",
                ):
                    model.extract_concepts_from_aspect(given, document)
            assert not requested_names

    @staticmethod
    def _get_instances_by_name(document: Document) -> dict[str, Any]:
        """
        Returns the aspects and concepts of the document, at all levels, by their
        names.
        """
        instances: dict[str, Any] = {}
        pending_aspects = list(document.aspects)
        while pending_aspects:
            aspect = pending_aspects.pop(0)
            instances[aspect.name] = aspect
            instances.update({concept.name: concept for concept in aspect.concepts})
            pending_aspects.extend(aspect.aspects)
        return instances | {concept.name: concept for concept in document.concepts}

    @pytest.mark.parametrize("model_kind", ["llm", "decision_model", "group"])
    @pytest.mark.parametrize(
        ("failed_run", "use_concurrency"),
        [("error", False), ("error", True), ("warning", True), ("overwriting", False)],
    )
    @pytest.mark.parametrize(
        "failed_name",
        [
            "Aspect Fees",
            "Aspect Charges",
            "Aspect Penalties",
            "Concept Agreed",
            "Concept Emailed",
            "Concept Dated",
        ],
    )
    def test_skip_processed_resumes_a_failed_extraction(
        self, model_kind: str, failed_run: str, use_concurrency: bool, failed_name: str
    ):
        """
        Tests that ``extract_all()`` with ``skip_processed=True`` completes
        an extraction in which the requests for an aspect, a sub-aspect or a concept
        failed, with an exception or with a warning, also when it was to extract
        again what was already extracted, and also after the document is saved and
        loaded: it sends requests only for what is not processed and has text to
        be extracted from, and leaves the rest as it is, and the document then has
        what an extraction that does not fail gives. A call after that sends no
        request, and says so in one line.

        The APIs of the models are stubbed, i.e. no cassette is required.
        """
        texts = [
            "The monthly charge is 100 euros.",
            "The supplier bills by email.",
            "This agreement is signed in Oslo.",
        ]
        all_answers: dict[str, list[str] | bool | Exception] = {
            "Aspect Fees": texts[:2],
            "Aspect Invoices": texts[1:2],
            "Aspect Charges": texts[:1],
            "Aspect Penalties": [],
            "Aspect Damages": [],
            "Concept Agreed": True,
            "Concept Monthly": False,
            "Concept Emailed": True,
            "Concept Fixed": True,
            "Concept Capped": True,
            "Concept Signed": True,
            "Concept Dated": False,
        }
        # Nothing is found for the aspect that these are extracted from
        without_text = {"Aspect Damages", "Concept Capped"}
        kwargs: dict[str, Any] = {
            "use_concurrency": use_concurrency,
            "max_items_per_call": 1,
        }
        model = self._create_model_of_kind(model_kind)

        def get_params(name: str, role: str | None = None) -> dict[str, Any]:
            """
            Returns the params of an aspect or a concept, with the role of the second
            model in the group.
            """
            return {
                "name": name,
                "description": f"Description of {name}",
                "model_role": role if model_kind == "group" else None,
            }

        def get_results(document: Document) -> dict[str, Any]:
            """
            Returns what is extracted for each aspect and concept, with the indexes
            of the paragraphs of the document itself that are referenced.
            """
            indexes = {id(p): index for index, p in enumerate(document.paragraphs)}
            return {
                name: (
                    instance.is_processed,
                    [
                        (
                            item.value,
                            [indexes[id(p)] for p in item.reference_paragraphs],
                        )
                        for item in instance.extracted_items
                    ],
                    [indexes[id(p)] for p in instance.reference_paragraphs]
                    if isinstance(instance, Aspect)
                    else None,
                )
                for name, instance in self._get_instances_by_name(document).items()
            }

        def get_unprocessed(document: Document) -> set[str]:
            """
            Returns the names of what is not processed, which has no items.
            """
            unprocessed = {
                name: instance
                for name, instance in self._get_instances_by_name(document).items()
                if not instance.is_processed
            }
            assert not any(i.extracted_items for i in unprocessed.values())
            return set(unprocessed)

        document = Document(paragraphs=[Paragraph(raw_text=text) for text in texts])
        document.aspects = [
            Aspect(
                **get_params("Aspect Fees"),
                concepts=[
                    BooleanConcept(**get_params("Concept Agreed")),
                    BooleanConcept(**get_params("Concept Monthly", "other")),
                ],
                aspects=[
                    Aspect(
                        **get_params("Aspect Invoices"),
                        concepts=[BooleanConcept(**get_params("Concept Emailed"))],
                    ),
                    Aspect(
                        **get_params("Aspect Charges", "other"),
                        concepts=[BooleanConcept(**get_params("Concept Fixed"))],
                    ),
                ],
            ),
            Aspect(
                **get_params("Aspect Penalties", "other"),
                aspects=[
                    Aspect(
                        **get_params("Aspect Damages"),
                        concepts=[BooleanConcept(**get_params("Concept Capped"))],
                    )
                ],
            ),
        ]
        document.concepts = [
            BooleanConcept(**get_params("Concept Signed")),
            BooleanConcept(**get_params("Concept Dated", "other")),
        ]
        expected_document = document.clone()
        answers = dict(all_answers)
        with self._named_answers(answers) as requested_names:
            model.extract_all(expected_document, **kwargs)
            expected_results = get_results(expected_document)
            assert get_unprocessed(expected_document) == without_text

            # === The extraction that fails ===
            if failed_run == "overwriting":
                model.extract_all(document, **kwargs)
            answers[failed_name] = llms_module.litellm.AuthenticationError(
                "Invalid key", llm_provider="openai", model="gpt-6-luna"
            )
            if failed_run == "error":
                with pytest.raises(ModelAPIError):
                    model.extract_all(document, **kwargs)
            else:
                model.extract_all(
                    document,
                    overwrite_existing=failed_run == "overwriting",
                    raise_exception_on_extraction_error=False,
                    **kwargs,
                )
            answers.update(all_answers)
            left = get_unprocessed(document) - without_text
            assert failed_name in left
            if failed_run != "error":
                # Only what failed, and what was to be extracted from its paragraphs
                left_with_aspect = {
                    "Aspect Fees": {
                        "Aspect Invoices",
                        "Aspect Charges",
                        "Concept Agreed",
                        "Concept Monthly",
                        "Concept Emailed",
                        "Concept Fixed",
                    },
                    "Aspect Charges": {"Concept Fixed"},
                }
                assert left == {failed_name} | left_with_aspect.get(failed_name, set())
            document = Document.from_json(document.to_json())
            kept_concepts = {
                name: instance.to_dict()
                for name, instance in self._get_instances_by_name(document).items()
                if instance.is_processed and not isinstance(instance, Aspect)
            }

            # === Resumed ===
            requested_names.clear()
            assert (
                model.extract_all(document, skip_processed=True, **kwargs) is document
            )
            assert {name for names in requested_names for name in names} == left
            assert get_results(document) == expected_results
            instances = self._get_instances_by_name(document)
            for name, concept_dict in kept_concepts.items():
                assert instances[name].to_dict() == concept_dict

            # === Nothing is left ===
            requested_names.clear()
            before = document.to_dict()
            with patch.object(logger, "info") as log_info:
                model.extract_all(document, skip_processed=True, **kwargs)
            assert not requested_names
            assert document.to_dict() == before
            (logged,) = [call.args[0] for call in log_info.call_args_list]
            assert logged == (
                "No aspects and concepts of the document are left to extract: those "
                "that are already processed are skipped, as `skip_processed` is True."
            )

    @pytest.mark.parametrize("model_kind", ["llm", "decision_model", "group"])
    @pytest.mark.parametrize(
        "kwargs",
        [
            {},
            {"max_items_per_call": 1},
            {"max_items_per_call": 2, "max_paragraphs_to_analyze_per_call": 1},
            {"use_concurrency": True},
        ],
    )
    def test_skip_processed_sends_the_requests_of_the_selected_instances(
        self, model_kind: str, kwargs: dict[str, Any]
    ):
        """
        Tests that an extraction with ``skip_processed=True`` sends the requests that
        the extraction of the unprocessed aspects or concepts alone sends, selected
        with ``from_aspects`` or ``from_concepts``: with the same content and params,
        grouped for the calls in the same way and in the same order. All the aspects
        or concepts of the call are returned. The requests for the sub-aspects that
        are left are those for an aspect that has only these.

        The APIs of the models are stubbed, i.e. no cassette is required.
        """
        litellm = llms_module.litellm
        texts = [
            "The monthly charge is 100 euros.",
            "The supplier bills by email.",
        ]
        letters = "ABCDE"
        left_positions = [1, 2, 4]
        answers: dict[str, list[str] | bool | Exception] = {
            "Aspect Parent": texts,
            **{f"Aspect {letter}": texts for letter in letters},
            **{f"Concept {letter}": True for letter in letters},
        }
        requests: list[dict[str, Any]] = []

        def create_recorder(api: Any) -> Any:
            """
            Creates the stand-in for an API that records the requests to it.
            """

            async def record_and_answer(**request: Any) -> Any:
                """
                Records a request, which is then answered.
                """
                requests.append(json.loads(json.dumps(request, default=str)))
                return await api(**request)

            return record_and_answer

        def create_instances(
            instance_class: Any, positions: Any = (0, 1, 2, 3, 4)
        ) -> list[Any]:
            """
            Creates aspects or concepts, of which some are for the second model of
            the group, and one is extracted apart from the others for a param.
            """
            return [
                instance_class(
                    name=f"{instance_class.__name__.removeprefix('Boolean')} "
                    f"{letters[position]}",
                    description=f"Description {letters[position]}",
                    model_role=(
                        "other" if model_kind == "group" and position % 2 else None
                    ),
                    justification_depth="balanced" if position == 2 else "brief",
                )
                for position in positions
            ]

        def create_document(aspects: list[Aspect]) -> Document:
            """
            Creates a document with the given aspects, and with concepts.
            """
            document = Document(paragraphs=[Paragraph(raw_text=text) for text in texts])
            document.aspects = aspects
            document.concepts = create_instances(BooleanConcept)
            return document

        def extract(method: str, *args: Any, **call_kwargs: Any) -> tuple[Any, Any]:
            """
            Calls an extraction method of a new model. Returns what it returns, and
            its requests, in the order in which they are sent, unless they are sent
            concurrently.
            """
            requests.clear()
            model = self._create_model_of_kind(model_kind)
            extracted = getattr(model, method)(*args, **call_kwargs)
            assert requests
            if call_kwargs.get("use_concurrency"):
                requests.sort(key=lambda request: json.dumps(request, sort_keys=True))
            return extracted, list(requests)

        with (
            self._named_answers(answers),
            patch.object(
                litellm, "acompletion", new=create_recorder(litellm.acompletion)
            ),
            patch.object(
                litellm, "adecisions", new=create_recorder(litellm.adecisions)
            ),
        ):
            # === Aspects, and concepts of a document and of an aspect ===
            document = create_document(
                [
                    *create_instances(Aspect),
                    Aspect(
                        name="Aspect Parent",
                        description="Description",
                        concepts=create_instances(BooleanConcept),
                    ),
                ]
            )
            # The method, its arguments, the param that selects what it extracts,
            # and what it is selected from
            get_calls: list[Any] = [
                lambda d: (
                    "extract_concepts_from_document",
                    [d],
                    "from_concepts",
                    d.concepts,
                ),
                lambda d: (
                    "extract_aspects_from_document",
                    [d],
                    "from_aspects",
                    d.aspects,
                ),
                lambda d: (
                    "extract_concepts_from_aspect",
                    [d.aspects[-1], d],
                    "from_concepts",
                    d.aspects[-1].concepts,
                ),
            ]
            for get_call in get_calls:
                method, args, param, instances = get_call(document)
                already_processed = [
                    i for p, i in enumerate(instances) if p not in left_positions
                ]
                extract(method, *args, **{param: already_processed})

                def extract_from_copy(
                    positions: list[int] | None,
                    get_call: Any = get_call,
                    **options: Any,
                ) -> list[dict[str, Any]]:
                    """
                    Extracts from a copy of the document what is at the given
                    positions, or everything, and returns the requests.
                    """
                    copy = document.clone()
                    method, args, param, instances = get_call(copy)
                    selected = positions and [instances[p] for p in positions]
                    extracted, sent = extract(
                        method, *args, **{param: selected}, **options, **kwargs
                    )
                    expected = selected or instances
                    assert len(extracted) == len(expected)
                    for instance, expected_instance in zip(
                        extracted, expected, strict=True
                    ):
                        assert instance is expected_instance
                        assert instance.is_processed
                    return sent

                expected_requests = extract_from_copy(left_positions)
                for positions in (None, [0, 1, 2, 3, 4], left_positions):
                    assert (
                        extract_from_copy(positions, skip_processed=True)
                        == expected_requests
                    )
                assert extract_from_copy([4, 0, 2], skip_processed=True) == (
                    extract_from_copy([4, 2])
                )

            # === Sub-aspects ===
            document, expected_document = (
                create_document(
                    [
                        Aspect(
                            name="Aspect Parent",
                            description="Description",
                            aspects=create_instances(Aspect, positions),
                        )
                    ]
                )
                for positions in (range(len(letters)), left_positions)
            )
            for position in left_positions:
                answers[f"Aspect {letters[position]}"] = litellm.AuthenticationError(
                    "Invalid key", llm_provider="openai", model="gpt-6-luna"
                )
            extract(
                "extract_aspects_from_document",
                document,
                max_items_per_call=1,
                raise_exception_on_extraction_error=False,
            )
            answers.update({f"Aspect {letter}": texts for letter in letters})
            (parent,) = document.aspects
            assert [i.is_processed for i in parent.aspects] == [
                position not in left_positions for position in range(len(letters))
            ]
            (extracted,), sent = extract(
                "extract_aspects_from_document", document, skip_processed=True, **kwargs
            )
            assert extracted is parent
            assert all(i.extracted_items for i in parent.aspects)
            _, expected_requests = extract(
                "extract_aspects_from_document", expected_document, **kwargs
            )
            # ... without those for the aspect itself
            assert sent == [
                request
                for request in expected_requests
                if "Aspect Parent" not in json.dumps(request)
            ]

    def test_skip_processed_extracts_a_sub_aspect_added_later(self):
        """
        Tests that a sub-aspect that is added to an extracted aspect is extracted by
        itself with ``skip_processed=True``, as the error for its concepts says,
        and that what was extracted for the aspect, for its other sub-aspect and for
        their concepts is kept.

        The LLM API is stubbed, i.e. no cassette is required.
        """
        text = "The monthly charge is 100 euros."
        answers: dict[str, list[str] | bool | Exception] = {
            "Aspect Fees": [text],
            "Aspect Charges": [text],
            "Aspect Currency": [text],
            "Concept Agreed": True,
            "Concept Fixed": True,
            "Concept Euros": True,
        }
        llm = self._create_model_of_kind("llm")
        document = Document(raw_text=text)
        document.aspects = [
            Aspect(
                name="Aspect Fees",
                description="What is paid",
                concepts=[BooleanConcept(name="Concept Agreed", description="Agreed")],
                aspects=[
                    Aspect(
                        name="Aspect Charges",
                        description="What is charged",
                        concepts=[
                            BooleanConcept(name="Concept Fixed", description="Fixed")
                        ],
                    )
                ],
            )
        ]
        with self._named_answers(answers) as requested_names:
            llm.extract_all(document)
            (fees,) = document.aspects
            fees.add_aspects(
                [
                    Aspect(
                        name="Aspect Currency",
                        description="The currency",
                        concepts=[
                            BooleanConcept(name="Concept Euros", description="In euros")
                        ],
                    )
                ]
            )
            with pytest.raises(ValueError, match="and `skip_processed=True`, which"):
                llm.extract_concepts_from_aspect(fees.aspects[1], document)
            requested_names.clear()
            kept = [
                i.to_dict()
                for i in (fees.concepts[0], fees.aspects[0], fees.extracted_items[0])
            ]
            assert llm.extract_aspects_from_document(
                document, from_aspects=[fees], skip_processed=True
            ) == [fees]
            assert requested_names == [["Aspect Currency"]]
            assert kept == [
                i.to_dict()
                for i in (fees.concepts[0], fees.aspects[0], fees.extracted_items[0])
            ]
            (item,) = fees.aspects[1].extracted_items
            assert item.reference_paragraphs[0] is document.paragraphs[0]

            # The concepts that are left are only those of the new sub-aspect
            requested_names.clear()
            with patch.object(logger, "info") as log_info:
                assert (
                    llm.extract_concepts_from_aspect(
                        fees, document, skip_processed=True
                    )
                    == fees.concepts
                )
            assert requested_names == [["Concept Euros"]]
            # ... i.e. there is something left to extract
            assert not any(
                "left to extract" in call.args[0] for call in log_info.call_args_list
            )
            assert fees.aspects[1].concepts[0].is_processed

    @pytest.mark.parametrize("model_kind", ["llm", "decision_model", "group"])
    def test_skip_processed_without_anything_to_extract(self, model_kind: str):
        """
        Tests that each extraction method with ``skip_processed=True`` returns what
        it returns otherwise, logs one line and sends no request if everything that
        it is to extract is already processed, and that with
        ``overwrite_existing=True`` as well it raises an error. An empty selection,
        and an aspect that is not extracted yet, are errors as they are without it.

        The APIs of the models are stubbed, i.e. no cassette is required.
        """
        text = "The monthly charge is 100 euros."
        answers: dict[str, list[str] | bool | Exception] = {
            "Aspect Fees": [text],
            "Aspect Term": [],
            "Concept Agreed": True,
            "Concept Signed": True,
        }
        model = self._create_model_of_kind(model_kind)
        document = Document(raw_text=text)
        document.aspects = [
            Aspect(
                name="Aspect Fees",
                description="What is paid",
                concepts=[BooleanConcept(name="Concept Agreed", description="Agreed")],
            ),
            Aspect(name="Aspect Term", description="The duration"),
        ]
        document.concepts = [
            BooleanConcept(name="Concept Signed", description="Is signed")
        ]
        not_extracted_document = document.clone()
        with self._named_answers(answers) as requested_names:
            model.extract_all(document)
            requested_names.clear()
            before = document.to_dict()
            fees = document.aspects[0]
            for method, args, selection, instances_desc in (
                ("extract_all", [document], {}, "aspects and concepts of the document"),
                (
                    "extract_aspects_from_document",
                    [document],
                    {"from_aspects": [fees]},
                    "aspects of the document",
                ),
                (
                    "extract_concepts_from_document",
                    [document],
                    {"from_concepts": document.concepts},
                    "concepts of the document",
                ),
                (
                    "extract_concepts_from_aspect",
                    [fees, document],
                    {"from_concepts": fees.concepts},
                    "concepts of aspect `Aspect Fees`",
                ),
            ):
                extract = getattr(model, method)
                extract_async = getattr(model, f"{method}_async")

                # === Nothing is left ===
                for call_kwargs in ({}, selection):
                    with patch.object(logger, "info") as log_info:
                        results = [
                            extract(*args, skip_processed=True, **call_kwargs),
                            asyncio.run(
                                extract_async(*args, skip_processed=True, **call_kwargs)
                            ),
                        ]
                    for result in results:
                        if method == "extract_all":
                            assert result is document
                            continue
                        expected = next(iter(call_kwargs.values()), None) or (
                            document.aspects
                            if method == "extract_aspects_from_document"
                            else args[0].concepts
                        )
                        assert [id(i) for i in result] == [id(i) for i in expected]
                    message = (
                        f"No {instances_desc} are left to extract: those that are "
                        f"already processed are skipped, as `skip_processed` is True."
                    )
                    logged = [call.args[0] for call in log_info.call_args_list]
                    assert logged == [message] * 2

                # === The two params contradict each other ===
                for given in (document, not_extracted_document):
                    given_args = [
                        given if arg is document else given.aspects[0] for arg in args
                    ]
                    error = "^`overwrite_existing=True` and `skip_processed=True` "
                    both = {"overwrite_existing": True, "skip_processed": True}
                    with pytest.raises(ValueError, match=error):
                        extract(*given_args, **both)
                    with pytest.raises(ValueError, match=error):
                        asyncio.run(extract_async(*given_args, **both))

                # === An empty selection ===
                for param in selection:
                    with pytest.raises(ValueError, match=f"`{param}` is an empty list"):
                        extract(*args, skip_processed=True, **{param: []})

            # === An aspect that is not extracted yet ===
            with pytest.raises(ValueError, match="is not yet processed"):
                model.extract_concepts_from_aspect(
                    not_extracted_document.aspects[0],
                    not_extracted_document,
                    skip_processed=True,
                )
            assert not requested_names
            assert document.to_dict() == before

    @pytest.mark.parametrize("model_kind", ["decision_model", "group"])
    def test_skip_processed_checks_only_what_is_left(self, model_kind: str):
        """
        Tests that with ``skip_processed=True`` a model has to be able to extract
        only what is left to extract: not what is already processed, e.g. by another
        model, and not what an aspect in which nothing was found has. What is left
        and cannot be extracted is an error before the first request.

        The APIs of the models are stubbed, i.e. no cassette is required.
        """
        text = "The monthly charge is 100 euros."
        answers: dict[str, list[str] | bool | Exception] = {
            "Concept Agreed": True,
            "Concept Fixed": True,
            "Concept Signed": True,
        }
        model = self._create_model_of_kind(model_kind)

        def create_wrong_concept(name: str) -> StringConcept | BooleanConcept:
            """
            Creates a concept that the decision model does not support, or that no
            model of the group has the role of.
            """
            if model_kind == "decision_model":
                return StringConcept(name=name, description="The amount")
            return BooleanConcept(
                name=name, description="Has an amount", model_role="missing"
            )

        document = Document(raw_text=text)
        document.aspects = [
            Aspect(
                name="Aspect Fees",
                description="What is paid",
                concepts=[
                    create_wrong_concept("Amount"),
                    BooleanConcept(name="Concept Agreed", description="Agreed"),
                ],
                aspects=[
                    Aspect(
                        name="Aspect Charges",
                        description="What is charged",
                        concepts=[
                            create_wrong_concept("Sum"),
                            BooleanConcept(name="Concept Fixed", description="Fixed"),
                        ],
                    )
                ],
            ),
            Aspect(
                name="Aspect Term",
                description="The duration",
                concepts=[create_wrong_concept("Years")],
            ),
        ]
        document.concepts = [
            create_wrong_concept("Total"),
            BooleanConcept(name="Concept Signed", description="Is signed"),
        ]
        with self._named_answers(
            {"Aspect Fees": [text], "Aspect Charges": [text], "Aspect Term": []}
        ):
            model.extract_aspects_from_document(document)
        # Extracted with another model
        instances = self._get_instances_by_name(document)
        for name in ("Amount", "Sum", "Total"):
            instances[name]._is_processed = True

        with self._named_answers(answers) as requested_names:
            # === A concept that is left cannot be extracted ===
            for name in ("Amount", "Sum", "Total"):
                instances[name]._is_processed = False
                error = name if model_kind == "decision_model" else "`missing`"
                with pytest.raises(ValueError, match=error):
                    model.extract_all(document, skip_processed=True)
                instances[name]._is_processed = True
            assert not requested_names

            # === All that is left can be extracted ===
            copy = document.clone()
            model.extract_all(document, skip_processed=True)
            model.extract_concepts_from_document(copy, skip_processed=True)
            model.extract_concepts_from_aspect(
                copy.aspects[0], copy, skip_processed=True
            )
            for extracted_document in (document, copy):
                assert {
                    name
                    for name, instance in self._get_instances_by_name(
                        extracted_document
                    ).items()
                    if not instance.is_processed
                } == {"Years"}
            assert sorted(name for names in requested_names for name in names) == (
                sorted([*answers] * 2)
            )
