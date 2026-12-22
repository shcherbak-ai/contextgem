# SPDX-FileCopyrightText: Shcherbak AI AS
# SPDX-License-Identifier: Apache-2.0

"""
Module defining the base classes for models and the model group.

This module provides the processing logic that single models and model groups share
(``_GenericModelProcessor``), the base class of single models of any kind
(``_DocumentModel``), on top of which a specific kind of model, such as an LLM,
is defined in a module of its own, and the group of models with different roles
(``_DocumentModelGroup``).
"""

from __future__ import annotations

import asyncio
import contextlib
import threading
from collections.abc import Sequence
from copy import deepcopy
from decimal import ROUND_HALF_UP, Decimal
from typing import TYPE_CHECKING, Any, Literal, Self, cast

from aiolimiter import AsyncLimiter
from genai_prices import UpdatePrices as _GPUpdatePrices
from genai_prices import Usage as _GPUsage
from genai_prices import calc_price as _calc_auto_price
from pydantic import (
    ConfigDict,
    Field,
    PrivateAttr,
    StrictBool,
    StrictInt,
    field_validator,
    model_validator,
)

from contextgem.internal.base.abstract import _AbstractGenericModelProcessor
from contextgem.internal.base.aspects import _Aspect
from contextgem.internal.base.concepts import _Concept
from contextgem.internal.base.data_models import _ModelPricing
from contextgem.internal.base.documents import _Document
from contextgem.internal.base.images import _Image
from contextgem.internal.base.instances import (
    _have_same_definition,
    _keeping_instances,
)
from contextgem.internal.base.paras_and_sents import _Paragraph
from contextgem.internal.base.serialization import _is_deserialization_in_progress
from contextgem.internal.data_models import (
    _Message,
    _ModelCall,
    _ModelCost,
    _ModelCostOutputContainer,
    _ModelUsage,
    _ModelUsageOutputContainer,
)
from contextgem.internal.decorators import (
    _disable_direct_initialization,
    _post_init_method,
    _timer_decorator,
)
from contextgem.internal.exceptions import (
    ModelAPIError,
    ModelExtractionError,
    ModelRefusalError,
    UnknownPricesWarning,
)
from contextgem.internal.items import _ExtractedItem, _StringItem
from contextgem.internal.llm_output_structs.strict_structured_output import (
    _build_strict_extraction_response_format,
    _strict_value_type,
    _unwrap_strict_extraction_response,
)
from contextgem.internal.loggers import logger
from contextgem.internal.registry import _publicize
from contextgem.internal.typings.types import (
    AsyncCalsAndKwargs,
    ExtractedInstanceType,
    JustificationDepth,
    LanguageRequirement,
    Modality,
    ModelRole,
    NonEmptyStr,
    ReferenceDepth,
)
from contextgem.internal.typings.validators import (
    _validate_model_role,
    _validate_sequence_is_list,
)
from contextgem.internal.utils import (
    InstanceT,
    _async_multi_executor,
    _chunk_list,
    _clean_text_for_llm_prompt,
    _get_distinct_instances,
    _get_failed_instances_msg,
    _get_model_call_result_refused_call,
    _get_model_refusal_msg,
    _get_position_from_prompt_id,
    _get_sentence_position_from_prompt_id,
    _group_instances_by_fields,
    _model_call_result_is_api_failure,
    _model_call_result_is_output_truncated,
    _model_call_result_is_refused,
    _model_call_result_is_valid,
    _parse_llm_output_as_json,
    _remove_thinking_content_from_llm_output,
    _report_unusable_llm_answer,
    _run_async_calls,
    _run_sync,
    _validate_parsed_llm_output,
    _warn_from_caller_code,
)


if TYPE_CHECKING:
    # `_DocumentLLM` is defined in `llms.py`, which imports this module, so that
    # this module cannot import it at runtime. Here, it is used only in annotations
    # and `cast(...)` calls.
    from contextgem.internal.base.llms import _DocumentLLM

    # Used only in annotations
    from contextgem.internal.decisions import _DecisionAnswer


# Local model providers supported via liteLLM
_LOCAL_MODEL_PROVIDERS = [
    "ollama/",
    "ollama_chat/",
    "lm_studio/",
]

# Rounding precision for reporting model costs (quantize on access only)
_COST_QUANT = Decimal("0.00001")

# Name of the kind of the models in the messages on the models of different kinds
_ANY_KIND_NAME = "model"


class _PartialExtraction:
    """
    Keeps what an LLM extracted from the first parts of the content of a call,
    for the call to be continued from the part that failed when it is made again.

    The content that a call extracts from is sent to an LLM in parts when a max
    number of paragraphs or of images per call is set: a request for each part.
    When the LLM returns invalid data for one of the parts, the call fails, and it
    is made again if the LLM has retries for invalid data. The parts that were
    answered with valid data are not sent again then: the call is continued from
    the part that failed, with what was extracted from the parts before it.

    A decision model sends a request for each text of the call, e.g. for each
    paragraph for aspects, and the call fails when the answers of one of them cannot
    be used. When the call is made again, the requests whose answers were usable
    are not sent again: their answers are kept here. The answers of a request that
    has a refused answer, which is accepted for aspects, are not kept, i.e. such
    a request is sent again with the call, as the model may answer it then.

    This applies to a call that is made again with the same model. A fallback model
    is given no such state, i.e. it extracts from all the parts.

    :ivar n_parts_processed: The number of the parts, counted from the first one,
        that are processed, i.e. the position of the part to continue from.
    :vartype n_parts_processed: int
    :ivar decision_answers: The usable answers of the requests of a decision model,
        by the request, as recorded in its call (the model, the text and
        the questions as JSON), each by the names of the questions.
    :vartype decision_answers: dict[str, dict[str, _DecisionAnswer]]
    """

    def __init__(self) -> None:
        self.n_parts_processed: int = 0
        self.decision_answers: dict[str, dict[str, _DecisionAnswer]] = {}
        self._sources_mapper: dict[
            str, dict[str, _Aspect | _Concept | list[_ExtractedItem]]
        ] = {}
        self._aspect_reference_ids: dict[str, set[str]] = {}

    @staticmethod
    def _copy_sources_mapper(
        sources_mapper: dict[str, dict[str, _Aspect | _Concept | list[_ExtractedItem]]],
    ) -> dict[str, dict[str, _Aspect | _Concept | list[_ExtractedItem]]]:
        """
        Copies the items gathered for each aspect or concept: the lists of the items
        are copied, and not the items, nor the aspects and concepts.

        :param sources_mapper: The aspect or concept and the items gathered for it,
            by the unique ID of the aspect or concept.
        :type sources_mapper: dict[str, dict[str, _Aspect | _Concept |
            list[_ExtractedItem]]]
        :return: The copy.
        :rtype: dict[str, dict[str, _Aspect | _Concept | list[_ExtractedItem]]]
        """
        return {
            unique_id: {
                key: list(value) if isinstance(value, list) else value
                for key, value in source_data.items()
            }
            for unique_id, source_data in sources_mapper.items()
        }

    def save(
        self,
        n_parts_processed: int,
        sources_mapper: dict[str, dict[str, _Aspect | _Concept | list[_ExtractedItem]]],
        aspect_reference_ids: dict[str, set[str]],
    ) -> None:
        """
        Saves what is extracted from the parts that are processed. Copies are
        saved, as the processing of the next part adds to what is given, also when
        that part turns out to be answered with invalid data.

        :param n_parts_processed: The number of the parts that are processed.
        :type n_parts_processed: int
        :param sources_mapper: The aspect or concept and the items gathered for it
            from these parts, by the unique ID of the aspect or concept.
        :type sources_mapper: dict[str, dict[str, _Aspect | _Concept |
            list[_ExtractedItem]]]
        :param aspect_reference_ids: The unique IDs of the paragraphs or sentences
            extracted from these parts for each aspect, by the unique ID of the aspect.
        :type aspect_reference_ids: dict[str, set[str]]
        :return: None
        :rtype: None
        """
        self.n_parts_processed = n_parts_processed
        self._sources_mapper = self._copy_sources_mapper(sources_mapper)
        self._aspect_reference_ids = {
            unique_id: set(reference_ids)
            for unique_id, reference_ids in aspect_reference_ids.items()
        }

    def load(
        self,
    ) -> tuple[
        dict[str, dict[str, _Aspect | _Concept | list[_ExtractedItem]]],
        dict[str, set[str]],
    ]:
        """
        Returns what is extracted from the parts that are processed, as copies to
        go on with: nothing for a call that is made for the first time.

        :return: The aspect or concept and the items gathered for it, by the unique
            ID of the aspect or concept, and the unique IDs of the paragraphs or
            sentences extracted for each aspect, by the unique ID of the aspect.
        :rtype: tuple[dict[str, dict[str, _Aspect | _Concept |
            list[_ExtractedItem]]], dict[str, set[str]]]
        """
        return (
            self._copy_sources_mapper(self._sources_mapper),
            {
                unique_id: set(reference_ids)
                for unique_id, reference_ids in self._aspect_reference_ids.items()
            },
        )


class _StateLock:
    """
    Guards the state that the calls of a model share: its usage and cost, and
    the check and the assignment of the results of an extraction.

    The lock is that of threads, not of an event loop: the sync methods of a model
    run each call in an event loop of its own, so a model that is used in several
    threads is used in several event loops at the same time, and a lock of asyncio
    is bound to the first event loop that waits for it. The lock is held only in
    code that does not await, so it never keeps an event loop waiting for a task of
    its own.

    A copy of an instance is a new lock: a lock cannot be copied.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()

    def __deepcopy__(self, memo: dict[int, Any]) -> _StateLock:
        """
        Returns a new lock, as the lock of threads cannot be copied.

        :param memo: Objects already copied (unused).
        :type memo: dict[int, Any]
        :return: A new lock.
        :rtype: _StateLock
        """
        return type(self)()

    def __enter__(self) -> None:
        """
        Acquires the lock, waiting for the thread that holds it.

        :return: None
        :rtype: None
        """
        self._lock.acquire()

    def __exit__(self, *exc_info: object) -> None:
        """
        Releases the lock.

        :param exc_info: The exception raised in the block, if any (unused).
        :type exc_info: object
        :return: None
        :rtype: None
        """
        self._lock.release()


class _LoopAsyncLimiters:
    """
    Keeps the limiters that pace the requests to a model: one limiter for each
    event loop in which requests are sent to the model.

    A limiter is bound to the event loop that it is first used in, so the limiter
    that is set for a model is not used for the requests itself: it gives the rate,
    and a limiter with this rate is created for each event loop. All the requests
    to the model that are sent in the same event loop are paced by the same limiter,
    i.e. they share the rate of the model, whichever extraction calls they belong
    to and however many of the calls run concurrently.

    A copy of an instance has no limiters: they are not copied with the model.
    """

    def __init__(self) -> None:
        # The limiters by their event loops
        self._limiters: dict[asyncio.AbstractEventLoop, AsyncLimiter] = {}
        # Event loops may run in different threads
        self._lock = threading.Lock()

    def __deepcopy__(self, memo: dict[int, Any]) -> _LoopAsyncLimiters:
        """
        Returns a new instance without limiters: a limiter cannot be copied
        together with the event loop that it is bound to.

        :param memo: Objects already copied (unused).
        :type memo: dict[int, Any]
        :return: A new instance without limiters.
        :rtype: _LoopAsyncLimiters
        """
        return type(self)()

    def get(self, max_rate: float, time_period: float) -> AsyncLimiter:
        """
        Returns the limiter of the running event loop, created on the first call
        in the event loop, and again when the rate changes.

        :param max_rate: The maximum number of requests in the time period.
        :type max_rate: float
        :param time_period: The time period, in seconds.
        :type time_period: float
        :return: The limiter of the running event loop, with the given rate.
        :rtype: AsyncLimiter
        :raises RuntimeError: If no event loop is running.
        """
        loop = asyncio.get_running_loop()
        with self._lock:
            # The limiters of the event loops that are closed are no longer needed
            for closed_loop in [i for i in self._limiters if i.is_closed()]:
                del self._limiters[closed_loop]
            limiter = self._limiters.get(loop)
            if (
                limiter is None
                or limiter.max_rate != max_rate
                or limiter.time_period != time_period
            ):
                limiter = AsyncLimiter(max_rate=max_rate, time_period=time_period)
                self._limiters[loop] = limiter
            return limiter


def _get_common_kind_name(models: Sequence[_DocumentModel]) -> str:
    """
    Returns the name of the kind of the given models for the messages that apply
    to all of them, e.g. to the models of a group.

    :param models: The models that a message applies to.
    :type models: Sequence[_DocumentModel]
    :return: The name of the kind that all the models are of, e.g. "LLM", or "model"
        if the models are of different kinds.
    :rtype: str
    """
    kind_names = {model._kind_name for model in models}
    return kind_names.pop() if len(kind_names) == 1 else _ANY_KIND_NAME


def _with_indefinite_article(kind_name: str) -> str:
    """
    Returns the name of a kind of models with the indefinite article.

    :param kind_name: The name of the kind of models, e.g. "LLM".
    :type kind_name: str
    :return: The name with its article, e.g. "an LLM" or "a decision model".
    :rtype: str
    """
    # "LLM" is spelled out, i.e. it starts with a vowel sound
    return f"an {kind_name}" if kind_name == "LLM" else f"a {kind_name}"


def _get_non_unique_model_roles_msg(kind_name: str) -> str:
    """
    Returns the error message for the models that have the same role in a model group.

    :param kind_name: The name of the kind of the models in the group, e.g. "LLM".
    :type kind_name: str
    :return: The error message.
    :rtype: str
    """
    msg = (
        f"{kind_name}s in a group must have different roles, "
        f"and only one {kind_name} in a group can have no role."
    )
    return msg[0].upper() + msg[1:]


class _GenericModelProcessor(_AbstractGenericModelProcessor):
    """
    Base class that handles processing logic using models.

    This class provides the foundation for implementing model-based processing
    operations within the ContextGem framework. It defines the core interface and shared
    functionality for document analysis, information extraction, and content processing
    using various model backends.
    """

    def extract_all(
        self,
        document: _Document,
        *,
        overwrite_existing: bool = False,
        skip_processed: bool = False,
        max_items_per_call: int = 0,
        use_concurrency: bool = False,
        max_paragraphs_to_analyze_per_call: int = 0,
        max_images_to_analyze_per_call: int = 0,
        raise_exception_on_extraction_error: bool = True,
    ) -> _Document:
        """
        Extracts all aspects and concepts from a document and its aspects.

        This method performs comprehensive extraction by processing the document for aspects
        and concepts, then extracting concepts from each aspect. The operation can be
        configured for concurrent processing and customized extraction parameters.

        This is the synchronous version of `extract_all_async()`.

        :param document: The document to analyze.
        :type document: _Document
        :param overwrite_existing: Whether to extract already processed aspects and concepts again.
            With True, what was extracted for all the aspects and concepts of the document is
            removed before the first request, i.e. an aspect or a concept that is then not
            extracted, e.g. as its call fails, has no items, and not the earlier ones. With
            False, instances that were already processed raise ValueError, unless
            `skip_processed` is True. Defaults to False.
        :type overwrite_existing: bool, optional
        :param skip_processed: Whether to leave the aspects and concepts that are already processed
            as they are, and to extract only the others, e.g. to resume an extraction that failed
            half way. An aspect or a concept is processed once an extraction assigned its results
            to it, also if nothing was found; one whose extraction failed is not (see its
            ``is_processed``). The sub-aspects and the concepts of a processed aspect are
            extracted if they are not processed themselves, unless nothing was found for the
            aspect, i.e. there is no text to extract them from. If nothing is left to extract, no
            request is sent. ValueError is raised if `overwrite_existing` is True as well.
            Defaults to False.
        :type skip_processed: bool, optional
        :param max_items_per_call: Maximum number of items with the same extraction params to process
            in each call. Defaults to 0 (all items in one call). If concurrency is enabled, defaults to 1.
            For complex tasks, you should not set a high value, in order to avoid prompt overloading.
        :type max_items_per_call: int, optional
        :param use_concurrency: If True, enables concurrent processing of multiple items.
            Concurrency can considerably reduce processing time, but may cause rate limit errors
            with model providers. Use this option when API rate limits allow for multiple concurrent
            requests. Defaults to False.
        :type use_concurrency: bool, optional
        :param max_paragraphs_to_analyze_per_call: Maximum paragraphs to include in a
            single LLM prompt. A decision model is sent each paragraph in a request of
            its own for aspects, whatever the value. For concepts, it is sent a text
            with more paragraphs in parts of at most that many paragraphs, each in
            a request of its own: a concept then gets an extracted item for each part,
            and a concept with ``singular_occurrence=True`` is rejected with
            ``ValueError``. Defaults to 0 (all paragraphs). Cannot be negative.
        :type max_paragraphs_to_analyze_per_call: int, optional
        :param max_images_to_analyze_per_call: Maximum images to include in a single LLM prompt.
            Defaults to 0 (all images). Cannot be negative. Relevant only for document-level
            concepts.
        :type max_images_to_analyze_per_call: int, optional
        :param raise_exception_on_extraction_error: Whether to raise an exception if the extraction fails
            due to invalid data returned by a model or an error in the model API. If False, a warning is
            logged instead: the aspects or concepts of the call that failed get no items,
            and the others are extracted. The concepts of an aspect that could not be
            extracted are then not extracted either, with a warning, and the other
            concepts are. ``is_processed`` is False for those not extracted, and True for
            the extracted ones, also if nothing was found. Defaults to True.
        :type raise_exception_on_extraction_error: bool, optional
        :return: The document with extracted aspects and concepts.
        :rtype: _Document
        """
        return _run_sync(
            self.extract_all_async(
                document=document,
                overwrite_existing=overwrite_existing,
                skip_processed=skip_processed,
                max_items_per_call=max_items_per_call,
                use_concurrency=use_concurrency,
                max_paragraphs_to_analyze_per_call=max_paragraphs_to_analyze_per_call,
                max_images_to_analyze_per_call=max_images_to_analyze_per_call,
                raise_exception_on_extraction_error=raise_exception_on_extraction_error,
            )
        )

    @_timer_decorator(process_name="All aspects and concepts extraction")
    async def extract_all_async(
        self,
        document: _Document,
        *,
        overwrite_existing: bool = False,
        skip_processed: bool = False,
        max_items_per_call: int = 0,
        use_concurrency: bool = False,
        max_paragraphs_to_analyze_per_call: int = 0,
        max_images_to_analyze_per_call: int = 0,
        raise_exception_on_extraction_error: bool = True,
    ) -> _Document:
        """
        Asynchronously extracts all aspects and concepts from a document and its aspects.

        This method performs comprehensive extraction by processing the document for aspects
        and concepts, then extracting concepts from each aspect. The operation can be
        configured for concurrent processing and customized extraction parameters.

        :param document: The document to analyze.
        :type document: _Document
        :param overwrite_existing: Whether to extract already processed aspects and concepts again.
            With True, what was extracted for all the aspects and concepts of the document is
            removed before the first request, i.e. an aspect or a concept that is then not
            extracted, e.g. as its call fails, has no items, and not the earlier ones. With
            False, instances that were already processed raise ValueError, unless
            `skip_processed` is True. Defaults to False.
        :type overwrite_existing: bool, optional
        :param skip_processed: Whether to leave the aspects and concepts that are already processed
            as they are, and to extract only the others, e.g. to resume an extraction that failed
            half way. An aspect or a concept is processed once an extraction assigned its results
            to it, also if nothing was found; one whose extraction failed is not (see its
            ``is_processed``). The sub-aspects and the concepts of a processed aspect are
            extracted if they are not processed themselves, unless nothing was found for the
            aspect, i.e. there is no text to extract them from. If nothing is left to extract, no
            request is sent. ValueError is raised if `overwrite_existing` is True as well.
            Defaults to False.
        :type skip_processed: bool, optional
        :param max_items_per_call: Maximum number of items with the same extraction params to process
            in each call. Defaults to 0 (all items in one call). If concurrency is enabled,
            defaults to 1. For complex tasks, you should not set a high value, in order to avoid
            prompt overloading.
        :type max_items_per_call: int, optional
        :param use_concurrency: If True, enables concurrent processing of multiple items.
            Concurrency can considerably reduce processing time, but may cause rate limit errors
            with model providers. Use this option when API rate limits allow for multiple concurrent
            requests. Defaults to False.
        :type use_concurrency: bool, optional
        :param max_paragraphs_to_analyze_per_call: Maximum paragraphs to include in a
            single LLM prompt. A decision model is sent each paragraph in a request of
            its own for aspects, whatever the value. For concepts, it is sent a text
            with more paragraphs in parts of at most that many paragraphs, each in
            a request of its own: a concept then gets an extracted item for each part,
            and a concept with ``singular_occurrence=True`` is rejected with
            ``ValueError``. Defaults to 0 (all paragraphs). Cannot be negative.
        :type max_paragraphs_to_analyze_per_call: int, optional
        :param max_images_to_analyze_per_call: Maximum images to include in a single LLM prompt.
            Defaults to 0 (all images). Cannot be negative. Relevant only for document-level
            concepts.
        :type max_images_to_analyze_per_call: int, optional
        :param raise_exception_on_extraction_error: Whether to raise an exception if the extraction fails
            due to invalid data returned by a model or an error in the model API. If False, a warning is
            logged instead: the aspects or concepts of the call that failed get no items,
            and the others are extracted. The concepts of an aspect that could not be
            extracted are then not extracted either, with a warning, and the other
            concepts are. ``is_processed`` is False for those not extracted, and True for
            the extracted ones, also if nothing was found. Defaults to True.
        :type raise_exception_on_extraction_error: bool, optional
        :return: The document with extracted aspects and concepts.
        :rtype: _Document
        """

        self._check_overwrite_and_skip_params(overwrite_existing, skip_processed)
        self._check_max_per_call_params(
            max_paragraphs_to_analyze_per_call=max_paragraphs_to_analyze_per_call,
            max_images_to_analyze_per_call=max_images_to_analyze_per_call,
        )
        # A list of the document can have been changed in place, without validation
        document._check_lists_changed_in_place()
        # What the call is to extract. What is skipped is not checked below, as when
        # only the other aspects and concepts are selected: e.g. the model does not
        # have to be able to extract it.
        instances_to_extract = self._get_all_instances_of_document(
            document, skip_processed=skip_processed
        )
        document_aspects = document.aspects
        document_concepts = document.concepts
        if skip_processed:
            if not instances_to_extract:
                document._relink_references()
                self._log_nothing_left_to_extract(
                    "aspects and concepts of the document"
                )
                return document
            document_aspects = self._get_unprocessed_instances(document_aspects)
            document_concepts = self._get_unprocessed_instances(document_concepts)
        self._check_model_roles_before_extract_all(instances_to_extract)
        self._check_vision_support_for_concepts(
            document=document, concepts=document_concepts
        )
        # All aspects and concepts of the document are checked here, as the concepts
        # of the aspects are extracted only after the requests for the aspects are sent
        self._check_models_can_serve_instances(
            instances_to_extract,
            max_paragraphs_to_analyze_per_call=max_paragraphs_to_analyze_per_call,
        )
        # What stops the extraction of the concepts of the document is found here
        # too, as they are extracted only after the requests for the aspects are
        # sent: a concept that has already been processed, and a concept
        # extracted from images in a document without images
        self._check_instances_already_processed(
            "concept", list(document_concepts), overwrite_existing
        )
        self._check_document_content(document, [*document_aspects, *document_concepts])

        # Check if sentence segmentation is required for some aspects or concepts
        if document._requires_sentence_segmentation():
            await document._segment_sents_async()

        # Tools are not used in extraction workflows
        self._warn_tools_ignored_if_enabled()

        if overwrite_existing:
            # Everything is extracted again: also the concepts, which are extracted
            # only after the requests for the aspects are sent, have no earlier
            # items left if one of these requests fails
            for instance in (*document.aspects, *document.concepts):
                instance._reset_extraction()

        # Extract all aspects in the document
        if not skip_processed or any(
            isinstance(instance, _Aspect) for instance in instances_to_extract
        ):
            await self.extract_aspects_from_document_async(
                document=document,
                overwrite_existing=overwrite_existing,
                skip_processed=skip_processed,
                max_items_per_call=max_items_per_call,
                use_concurrency=use_concurrency,
                max_paragraphs_to_analyze_per_call=max_paragraphs_to_analyze_per_call,
                raise_exception_on_extraction_error=raise_exception_on_extraction_error,
            )

        extract_concepts_kwargs = {
            "document": document,
            "overwrite_existing": overwrite_existing,
            "skip_processed": skip_processed,
            "max_items_per_call": max_items_per_call,
            "use_concurrency": use_concurrency,
            "max_paragraphs_to_analyze_per_call": max_paragraphs_to_analyze_per_call,
            "raise_exception_on_extraction_error": raise_exception_on_extraction_error,
        }
        # An aspect that is not processed could not be extracted, which is reported
        # as `raise_exception_on_extraction_error` is False: its concepts, and those
        # of its sub-aspects, have no paragraphs to be extracted from
        aspect_kwargs_list = []
        for aspect in document.aspects:
            if aspect._is_processed:
                if skip_processed and (
                    # Its concepts are not checked above, as they are not extracted
                    self._is_processed_without_text(aspect)
                    or not self._get_instances_in_scope(
                        target=aspect, instance_type="concept", skip_processed=True
                    )
                ):
                    continue
                aspect_kwargs_list.append({**extract_concepts_kwargs, "aspect": aspect})
            elif aspect.concepts or aspect.aspects:
                logger.warning(
                    f"Concepts of aspect `{aspect.name}` and of its sub-aspects are "
                    f"not extracted, as the aspect could not be extracted. Concepts "
                    f"of the aspect: {[concept.name for concept in aspect.concepts]}"
                )

        aspect_cals_and_kwargs = [
            (self.extract_concepts_from_aspect_async, i) for i in aspect_kwargs_list
        ]
        doc_concepts_cals_and_kwargs = (
            [
                (
                    self.extract_concepts_from_document_async,
                    {
                        **extract_concepts_kwargs,
                        "max_images_to_analyze_per_call": max_images_to_analyze_per_call,
                    },
                )
            ]
            if not skip_processed or document_concepts
            else []
        )
        # Safe cast: Concatenating two lists of (async_callable, kwargs) tuples
        # Type checker needs help to understand the result is still AsyncCalsAndKwargs
        cals_and_kwargs = cast(
            AsyncCalsAndKwargs, aspect_cals_and_kwargs + doc_concepts_cals_and_kwargs
        )
        await _run_async_calls(
            cals_and_kwargs=cals_and_kwargs, use_concurrency=use_concurrency
        )

        return document

    def extract_aspects_from_document(
        self,
        document: _Document,
        *,
        from_aspects: Sequence[_Aspect]
        | None = None,  # using Sequence type with list validator for type checking
        overwrite_existing: bool = False,
        skip_processed: bool = False,
        max_items_per_call: int = 0,
        use_concurrency: bool = False,
        max_paragraphs_to_analyze_per_call: int = 0,
        raise_exception_on_extraction_error: bool = True,
    ) -> list[_Aspect]:
        """
        Extracts aspects from the provided document using predefined models.

        If an aspect instance has ``extracted_items`` populated, the ``reference_paragraphs`` field will be
        automatically populated from these items. For an aspect with the "sentences" reference depth,
        the ``reference_sentences`` field is populated from them as well: with the extracted sentences,
        and not with the other sentences of the reference paragraphs.

        This is the synchronous version of `extract_aspects_from_document_async()`.

        :param document: The document from which aspects are to be extracted.
        :type document: _Document
        :param from_aspects: The aspects of the document to extract. If None, all of them are
            extracted. Each aspect given stands for the aspect of the document that it is, or
            else for the one with the same definition, i.e. with the same params, `custom_data`
            left out, e.g. for the copy that the document made of it when it was added, whatever
            is extracted for either. The document's own aspect is extracted and returned, and
            the one given is not changed. ValueError is raised for an aspect that stands for
            none. An aspect that is given more than once is extracted once.
        :type from_aspects: list[_Aspect] | None
        :param overwrite_existing: Whether to extract already processed aspects again. With True,
            what was extracted for the aspects of the call is removed before its first
            request, i.e. an aspect that is then not extracted, e.g. as its call fails, has
            no items, and not the earlier ones. What was extracted from the earlier paragraphs
            of these aspects is removed as well: for their sub-aspects, which the call
            extracts again, and for the concepts of both, which it does not extract. They
            have no items until they are extracted again, e.g. with
            `extract_concepts_from_aspect()`. With False, instances that were already
            processed raise ValueError, unless `skip_processed` is True. Defaults to False.
        :type overwrite_existing: bool
        :param skip_processed: Whether to leave the aspects that are already processed as they
            are, and to extract only the others of the aspects of the call, e.g. to resume an
            extraction that failed half way. An aspect is processed once an extraction assigned
            its results to it, also if nothing was found; one whose extraction failed is not (see
            its ``is_processed``). The sub-aspects of a processed aspect are extracted if they
            are not processed themselves, unless nothing was found for the aspect, i.e. there is
            no text to extract them from. If nothing is left to extract, no request is sent.
            All the aspects of the call are returned. ValueError is raised if
            `overwrite_existing` is True as well. Defaults to False.
        :type skip_processed: bool
        :param max_items_per_call: Maximum items with the same extraction params to process per call.
            Defaults to 0 (all items in single call). For complex tasks, you should not set a high value, to avoid
            prompt overloading. If concurrency is enabled, defaults to 1 (each item processed separately).
        :type max_items_per_call: int
        :param use_concurrency: If True, enables concurrent processing of multiple items.
            Concurrency can considerably reduce processing time, but may cause rate limit errors
            with model providers. Use this option when API rate limits allow for multiple concurrent
            requests. Defaults to False.
        :type use_concurrency: bool
        :param max_paragraphs_to_analyze_per_call: Maximum paragraphs to analyze in a single LLM
            prompt. Changes nothing for a decision model, which is sent each paragraph in
            a request of its own. Defaults to 0 (all paragraphs). Cannot be negative.
        :type max_paragraphs_to_analyze_per_call: int
        :param raise_exception_on_extraction_error: Whether to raise an exception if the extraction fails
            due to invalid data returned by a model or an error in the model API. If False, a warning is
            logged instead: the instances of the call that failed get no items, and the
            others are extracted. ``is_processed`` is False for those that failed, and True
            for the extracted ones, also if nothing was found. Defaults to True.
        :type raise_exception_on_extraction_error: bool, optional
        :return: The document's own aspects that were to be extracted, with their
            extracted items.
        :rtype: list[_Aspect]
        """
        return _run_sync(
            self.extract_aspects_from_document_async(
                document=document,
                from_aspects=from_aspects,
                overwrite_existing=overwrite_existing,
                skip_processed=skip_processed,
                max_items_per_call=max_items_per_call,
                use_concurrency=use_concurrency,
                max_paragraphs_to_analyze_per_call=max_paragraphs_to_analyze_per_call,
                raise_exception_on_extraction_error=raise_exception_on_extraction_error,
            )
        )

    @_timer_decorator(process_name="Aspects extraction from document")
    async def extract_aspects_from_document_async(
        self,
        document: _Document,
        *,
        from_aspects: Sequence[_Aspect]
        | None = None,  # using Sequence type with list validator for type checking
        overwrite_existing: bool = False,
        skip_processed: bool = False,
        max_items_per_call: int = 0,
        use_concurrency: bool = False,
        max_paragraphs_to_analyze_per_call: int = 0,
        raise_exception_on_extraction_error: bool = True,
    ) -> list[_Aspect]:
        """
        Extracts aspects from the provided document using predefined models asynchronously.

        If an aspect instance has ``extracted_items`` populated, the ``reference_paragraphs`` field will be
        automatically populated from these items. For an aspect with the "sentences" reference depth,
        the ``reference_sentences`` field is populated from them as well: with the extracted sentences,
        and not with the other sentences of the reference paragraphs.

        :param document: The document from which aspects are to be extracted.
        :type document: _Document
        :param from_aspects: The aspects of the document to extract. If None, all of them are
            extracted. Each aspect given stands for the aspect of the document that it is, or
            else for the one with the same definition, i.e. with the same params, `custom_data`
            left out, e.g. for the copy that the document made of it when it was added, whatever
            is extracted for either. The document's own aspect is extracted and returned, and
            the one given is not changed. ValueError is raised for an aspect that stands for
            none. An aspect that is given more than once is extracted once.
        :type from_aspects: list[_Aspect] | None
        :param overwrite_existing: Whether to extract already processed aspects again. With True,
            what was extracted for the aspects of the call is removed before its first
            request, i.e. an aspect that is then not extracted, e.g. as its call fails, has
            no items, and not the earlier ones. What was extracted from the earlier paragraphs
            of these aspects is removed as well: for their sub-aspects, which the call
            extracts again, and for the concepts of both, which it does not extract. They
            have no items until they are extracted again, e.g. with
            `extract_concepts_from_aspect()`. With False, instances that were already
            processed raise ValueError, unless `skip_processed` is True. Defaults to False.
        :type overwrite_existing: bool
        :param skip_processed: Whether to leave the aspects that are already processed as they
            are, and to extract only the others of the aspects of the call, e.g. to resume an
            extraction that failed half way. An aspect is processed once an extraction assigned
            its results to it, also if nothing was found; one whose extraction failed is not (see
            its ``is_processed``). The sub-aspects of a processed aspect are extracted if they
            are not processed themselves, unless nothing was found for the aspect, i.e. there is
            no text to extract them from. If nothing is left to extract, no request is sent.
            All the aspects of the call are returned. ValueError is raised if
            `overwrite_existing` is True as well. Defaults to False.
        :type skip_processed: bool
        :param max_items_per_call: Maximum number of items with the same extraction params to process
            per call. Defaults to 0 (all items in one call). If concurrency is enabled,
            defaults to 1. For complex tasks, you should not set a high value, in order to avoid
            prompt overloading.
        :type max_items_per_call: int
        :param use_concurrency: If True, enables concurrent processing of multiple items.
            Concurrency can considerably reduce processing time, but may cause rate limit errors
            with model providers. Use this option when API rate limits allow for multiple concurrent
            requests. Defaults to False.
        :type use_concurrency: bool
        :param max_paragraphs_to_analyze_per_call: Maximum paragraphs to analyze in a single LLM
            prompt. Changes nothing for a decision model, which is sent each paragraph in
            a request of its own. Defaults to 0 (all paragraphs). Cannot be negative.
        :type max_paragraphs_to_analyze_per_call: int
        :param raise_exception_on_extraction_error: Whether to raise an exception if the extraction fails
            due to invalid data returned by a model or an error in the model API. If False, a warning is
            logged instead: the instances of the call that failed get no items, and the
            others are extracted. ``is_processed`` is False for those that failed, and True
            for the extracted ones, also if nothing was found. Defaults to True.
        :type raise_exception_on_extraction_error: bool, optional
        :return: The document's own aspects that were to be extracted, with their
            extracted items.
        :rtype: list[_Aspect]
        """

        self._check_overwrite_and_skip_params(overwrite_existing, skip_processed)
        self._check_max_per_call_params(
            max_paragraphs_to_analyze_per_call=max_paragraphs_to_analyze_per_call,
        )

        if from_aspects is not None:
            from_aspects = _validate_sequence_is_list(from_aspects, "from_aspects")

        # A list of the document can have been changed in place, without validation
        document._check_lists_changed_in_place()

        # Sub-aspects and concepts are copied when they are assigned to an aspect,
        # together with the paragraphs and sentences that they reference: whatever was
        # assigned to an aspect since the last extraction is to reference those of
        # the document again
        document._relink_references()

        self._check_instances_and_llm_params(
            target=document,
            llm_or_group=self,
            instances_to_process=from_aspects,
            instance_type="aspect",
            overwrite_existing=overwrite_existing,
            skip_processed=skip_processed,
            max_paragraphs_to_analyze_per_call=max_paragraphs_to_analyze_per_call,
        )
        if from_aspects is not None:
            from_aspects = self._get_assigned_instances(
                from_aspects, assigned_instances=document.aspects
            )
        document_aspects = document.aspects if from_aspects is None else from_aspects
        aspects_to_extract = from_aspects
        if skip_processed:
            if not self._get_instances_in_scope(
                target=document,
                instance_type="aspect",
                instances=from_aspects,
                skip_processed=True,
            ):
                self._log_nothing_left_to_extract("aspects of the document")
                return document_aspects  # ty: ignore[invalid-explicit-return]
            # None is left if only sub-aspects are to be extracted
            aspects_to_extract = self._get_unprocessed_instances(document_aspects)

        # Check if sentence segmentation is required for some aspects or concepts
        if document._requires_sentence_segmentation():
            await document._segment_sents_async()

        # Tools are not used in extraction workflows
        self._warn_tools_ignored_if_enabled()

        if overwrite_existing:
            # An aspect that is not extracted this time, e.g. as its call fails, has
            # no earlier items left. Its sub-aspects and its concepts were extracted
            # from its earlier paragraphs: the sub-aspects are extracted again below
            # if the aspect has paragraphs, and the concepts when they are asked for.
            for aspect in document_aspects:
                aspect._reset_extraction()

        extract_instances_kwargs = {
            "context": document,
            "instance_type": "aspect",
            "document": document,
            "from_instances": aspects_to_extract,
            "overwrite_existing": overwrite_existing,
            "max_items_per_call": max_items_per_call,
            "use_concurrency": use_concurrency,
            "max_paragraphs_to_analyze_per_call": max_paragraphs_to_analyze_per_call,
            "raise_exception_on_extraction_error": raise_exception_on_extraction_error,
        }

        if self.is_group:
            # Safe cast: self is a _DocumentModelGroup because `is_group` is True
            cals_and_kwargs = [
                (self._extract_instances, {**extract_instances_kwargs, "llm": llm})
                for llm in cast("_DocumentModelGroup", self).models
            ]
            # Safe cast: List comprehension creates tuples of (async_method, kwargs)
            # Type checker needs help to recognize this matches AsyncCalsAndKwargs format
            cals_and_kwargs = cast(AsyncCalsAndKwargs, cals_and_kwargs)
            await _run_async_calls(
                cals_and_kwargs=cals_and_kwargs, use_concurrency=use_concurrency
            )
        else:
            # Safe cast: self is a single model because `is_group` is False
            await self._extract_instances(
                **extract_instances_kwargs,  # ty: ignore[invalid-argument-type]
                llm=cast("_DocumentModel", self),
            )

        # Extract sub-aspects
        extract_sub_aspects_kwargs = {
            "overwrite_existing": overwrite_existing,
            "skip_processed": skip_processed,
            "max_items_per_call": max_items_per_call,
            "use_concurrency": use_concurrency,
            "max_paragraphs_to_analyze_per_call": max_paragraphs_to_analyze_per_call,
            "raise_exception_on_extraction_error": raise_exception_on_extraction_error,
        }
        # Build per-aspect sub-aspect documents up front; validation and
        # skip-logging stay deterministic before any concurrent work starts.
        sub_aspect_documents: list[_Document] = []
        for aspect in document_aspects:
            if not aspect.aspects:
                continue
            if skip_processed and not self._get_instances_in_scope(
                target=aspect, instance_type="aspect", skip_processed=True
            ):
                continue
            # Validate proper nesting level of sub-aspects
            self._validate_sub_aspects_nesting_level(aspect)
            logger.info(f"Extracting sub-aspects for aspect `{aspect.name}`")
            if not aspect.reference_paragraphs:
                logger.info(
                    f"Aspect `{aspect.name}` has no extracted paragraphs. "
                    f"Sub-aspects will not be extracted."
                )
                continue
            # Treat an aspect as a document containing sub-aspects: the sub-aspects
            # themselves, which are extracted in place, so that one that the calling
            # code holds has what is extracted for it
            aspect_document = self._create_aspect_document(
                aspect, aspects=aspect.aspects, keep_aspects=True
            )
            sub_aspect_documents.append(aspect_document)

        if sub_aspect_documents:
            # When the call for the sub-aspects of one aspect fails, the sub-aspects
            # that the other calls extracted are kept, as the aspects are that were
            # extracted before them: each is extracted in place
            cals_and_kwargs = [
                (
                    self.extract_aspects_from_document_async,
                    {**extract_sub_aspects_kwargs, "document": doc},
                )
                for doc in sub_aspect_documents
            ]
            cals_and_kwargs = cast(AsyncCalsAndKwargs, cals_and_kwargs)
            await _run_async_calls(
                cals_and_kwargs=cals_and_kwargs, use_concurrency=use_concurrency
            )

        return document_aspects  # ty: ignore[invalid-explicit-return]

    def extract_concepts_from_aspect(
        self,
        aspect: _Aspect,
        document: _Document,
        *,
        from_concepts: Sequence[_Concept]
        | None = None,  # using Sequence type with list validator for type checking
        overwrite_existing: bool = False,
        skip_processed: bool = False,
        max_items_per_call: int = 0,
        use_concurrency: bool = False,
        max_paragraphs_to_analyze_per_call: int = 0,
        raise_exception_on_extraction_error: bool = True,
    ) -> list[_Concept]:
        """
        Extracts concepts associated with a given aspect in a document.

        This method processes an aspect to extract related concepts using models.
        If the aspect has not been previously processed, a ValueError is raised, unless
        it is a sub-aspect of an aspect in which nothing was found: there is no text to
        extract from, so the concepts are returned not processed, without a request, as
        for an aspect that is processed and in which nothing was found.

        The concepts of the sub-aspects of the aspect are extracted by the same call, from
        the paragraphs of each sub-aspect, unless `from_concepts` is given. The concepts of one
        sub-aspect are extracted by a call with that sub-aspect as `aspect`.

        This is the synchronous version of `extract_concepts_from_aspect_async()`.

        :param aspect: The aspect from which to extract concepts: an aspect of the document, or
            a sub-aspect, whose concepts are extracted in the same way, from its own paragraphs.
            It stands for the aspect or sub-aspect of the document that it is, or else for
            the one with the same definition, i.e. with the same params, `custom_data` left out,
            e.g. for a copy of the document's own aspect: the concepts of the document's own
            aspect are extracted, and the aspect given is not changed. ValueError is raised for
            an aspect that stands for none, or, if it is not the document's own, for several,
            e.g. for a sub-aspect that was added to more than one aspect.
        :type aspect: _Aspect
        :param document: The document that contains the aspect.
        :type document: _Document
        :param from_concepts: The concepts of the aspect to extract. If None, all of them are
            extracted. Each concept given stands for the concept of the aspect that it is, or else
            for the one with the same definition, i.e. of the same type and with the same params,
            `custom_data` left out, e.g. for the copy that the aspect made of it when it was
            added, whatever is extracted for either. The aspect's own concept is extracted and
            returned, and the one given is not changed. ValueError is raised for a concept that
            stands for none. A concept that is given more than once is extracted
            once. Only the concepts given are extracted: those of the sub-aspects of
            the aspect are left as they are. To select concepts of a sub-aspect, give
            the sub-aspect as `aspect`.
        :type from_concepts: list[_Concept] | None
        :param overwrite_existing: Whether to extract already processed concepts again. With True,
            what was extracted for the concepts of the call, which include those of
            the sub-aspects unless `from_concepts` is given, is removed before its first
            request, i.e. a concept that is then not extracted, e.g. as its call fails, has
            no items, and not the earlier ones. With False, a concept of the call that was
            already processed raises ValueError, unless `skip_processed` is True. Defaults to
            False.
        :type overwrite_existing: bool
        :param skip_processed: Whether to leave the concepts that are already processed as they
            are, and to extract only the others of the concepts of the call, which include those
            of the sub-aspects unless `from_concepts` is given, e.g. to resume an extraction that
            failed half way. A concept is processed once an extraction assigned its results to it,
            also if nothing was found; one whose extraction failed is not (see its
            ``is_processed``). If nothing is left to extract, no request is sent. All the
            concepts of the aspect that the call is for are returned. ValueError is raised if
            `overwrite_existing` is True as well. Defaults to False.
        :type skip_processed: bool
        :param max_items_per_call: Maximum number of items with the same extraction params to process
            in each call. Defaults to 0 (all items in one call). If concurrency is enabled,
            defaults to 1. For complex tasks, you should not set a high value, in order to avoid
            prompt overloading.
        :type max_items_per_call: int
        :param use_concurrency: If True, enables concurrent processing of multiple items.
            Concurrency can considerably reduce processing time, but may cause rate limit errors
            with model providers. Use this option when API rate limits allow for multiple concurrent
            requests. Defaults to False.
        :type use_concurrency: bool
        :param max_paragraphs_to_analyze_per_call: Maximum paragraphs to include in a
            single LLM prompt. A decision model is sent a text with more
            paragraphs in parts of at most that many paragraphs, each in a request of
            its own: a concept then gets an extracted item for each part, and
            a concept with ``singular_occurrence=True`` is rejected with ``ValueError``.
            Defaults to 0 (all paragraphs). Cannot be negative.
        :type max_paragraphs_to_analyze_per_call: int
        :param raise_exception_on_extraction_error: Whether to raise an exception if the extraction fails
            due to invalid data returned by a model or an error in the model API. If False, a warning is
            logged instead: the instances of the call that failed get no items, and the
            others are extracted. ``is_processed`` is False for those that failed, and True
            for the extracted ones, also if nothing was found. Defaults to True.
        :type raise_exception_on_extraction_error: bool, optional
        :return: The concepts of the document's own aspect that were to be extracted, with
            their extracted items, without the concepts of its sub-aspects.
        :rtype: list[_Concept]
        """
        return _run_sync(
            self.extract_concepts_from_aspect_async(
                aspect=aspect,
                document=document,
                from_concepts=from_concepts,
                overwrite_existing=overwrite_existing,
                skip_processed=skip_processed,
                max_items_per_call=max_items_per_call,
                use_concurrency=use_concurrency,
                max_paragraphs_to_analyze_per_call=max_paragraphs_to_analyze_per_call,
                raise_exception_on_extraction_error=raise_exception_on_extraction_error,
            )
        )

    async def extract_concepts_from_aspect_async(
        self,
        aspect: _Aspect,
        document: _Document,
        *,
        from_concepts: Sequence[_Concept]
        | None = None,  # using Sequence type with list validator for type checking
        overwrite_existing: bool = False,
        skip_processed: bool = False,
        max_items_per_call: int = 0,
        use_concurrency: bool = False,
        max_paragraphs_to_analyze_per_call: int = 0,
        raise_exception_on_extraction_error: bool = True,
    ) -> list[_Concept]:
        """
        Asynchronously extracts concepts from a specified aspect using models.

        This method processes an aspect to extract related concepts using models.
        If the aspect has not been previously processed, a ValueError is raised, unless
        it is a sub-aspect of an aspect in which nothing was found: there is no text to
        extract from, so the concepts are returned not processed, without a request, as
        for an aspect that is processed and in which nothing was found.

        The concepts of the sub-aspects of the aspect are extracted by the same call, from
        the paragraphs of each sub-aspect, unless `from_concepts` is given. The concepts of one
        sub-aspect are extracted by a call with that sub-aspect as `aspect`.

        :param aspect: The aspect from which to extract concepts: an aspect of the document, or
            a sub-aspect, whose concepts are extracted in the same way, from its own paragraphs.
            It stands for the aspect or sub-aspect of the document that it is, or else for
            the one with the same definition, i.e. with the same params, `custom_data` left out,
            e.g. for a copy of the document's own aspect: the concepts of the document's own
            aspect are extracted, and the aspect given is not changed. ValueError is raised for
            an aspect that stands for none, or, if it is not the document's own, for several,
            e.g. for a sub-aspect that was added to more than one aspect.
        :type aspect: _Aspect
        :param document: The document that contains the aspect.
        :type document: _Document
        :param from_concepts: The concepts of the aspect to extract. If None, all of them are
            extracted. Each concept given stands for the concept of the aspect that it is, or else
            for the one with the same definition, i.e. of the same type and with the same params,
            `custom_data` left out, e.g. for the copy that the aspect made of it when it was
            added, whatever is extracted for either. The aspect's own concept is extracted and
            returned, and the one given is not changed. ValueError is raised for a concept that
            stands for none. A concept that is given more than once is extracted
            once. Only the concepts given are extracted: those of the sub-aspects of
            the aspect are left as they are. To select concepts of a sub-aspect, give
            the sub-aspect as `aspect`.
        :type from_concepts: list[_Concept] | None
        :param overwrite_existing: Whether to extract already processed concepts again. With True,
            what was extracted for the concepts of the call, which include those of
            the sub-aspects unless `from_concepts` is given, is removed before its first
            request, i.e. a concept that is then not extracted, e.g. as its call fails, has
            no items, and not the earlier ones. With False, a concept of the call that was
            already processed raises ValueError, unless `skip_processed` is True. Defaults to
            False.
        :type overwrite_existing: bool
        :param skip_processed: Whether to leave the concepts that are already processed as they
            are, and to extract only the others of the concepts of the call, which include those
            of the sub-aspects unless `from_concepts` is given, e.g. to resume an extraction that
            failed half way. A concept is processed once an extraction assigned its results to it,
            also if nothing was found; one whose extraction failed is not (see its
            ``is_processed``). If nothing is left to extract, no request is sent. All the
            concepts of the aspect that the call is for are returned. ValueError is raised if
            `overwrite_existing` is True as well. Defaults to False.
        :type skip_processed: bool
        :param max_items_per_call: Maximum number of items with the same extraction params to process
            in each call. Defaults to 0 (all items in one call). If concurrency is enabled,
            defaults to 1. For complex tasks, you should not set a high value, in order to avoid
            prompt overloading.
        :type max_items_per_call: int
        :param use_concurrency: If True, enables concurrent processing of multiple items.
            Concurrency can considerably reduce processing time, but may cause rate limit errors
            with model providers. Use this option when API rate limits allow for multiple concurrent
            requests. Defaults to False.
        :type use_concurrency: bool
        :param max_paragraphs_to_analyze_per_call: Maximum paragraphs to include in a
            single LLM prompt. A decision model is sent a text with more
            paragraphs in parts of at most that many paragraphs, each in a request of
            its own: a concept then gets an extracted item for each part, and
            a concept with ``singular_occurrence=True`` is rejected with ``ValueError``.
            Defaults to 0 (all paragraphs). Cannot be negative.
        :type max_paragraphs_to_analyze_per_call: int
        :param raise_exception_on_extraction_error: Whether to raise an exception if the extraction fails
            due to invalid data returned by a model or an error in the model API. If False, a warning is
            logged instead: the instances of the call that failed get no items, and the
            others are extracted. ``is_processed`` is False for those that failed, and True
            for the extracted ones, also if nothing was found. Defaults to True.
        :type raise_exception_on_extraction_error: bool, optional
        :return: The concepts of the document's own aspect that were to be extracted, with
            their extracted items, without the concepts of its sub-aspects.
        :rtype: list[_Concept]
        """

        self._check_overwrite_and_skip_params(overwrite_existing, skip_processed)
        self._check_max_per_call_params(
            max_paragraphs_to_analyze_per_call=max_paragraphs_to_analyze_per_call,
        )

        if from_concepts is not None:
            from_concepts = _validate_sequence_is_list(from_concepts, "from_concepts")

        # A list of the document can have been changed in place, without validation
        document._check_lists_changed_in_place()

        # Sub-aspects and concepts are copied when they are assigned to an aspect,
        # together with the paragraphs and sentences that they reference: whatever was
        # assigned to an aspect since the last extraction is to reference those of
        # the document again. The paragraphs of the aspect and of its sub-aspects then get
        # the sentences that are segmented for the paragraphs of the document,
        # also when they are segmented after the aspect was extracted.
        document._relink_references()

        if not isinstance(aspect, _Aspect):
            raise TypeError(
                f"`aspect` must be an aspect of the document, or a sub-aspect of "
                f"one, not `{type(aspect).__name__}`: get it with "
                f"`get_aspect_by_name()` of the document, or of the aspect."
            )
        # The calling code can give a copy of the document's own aspect
        assigned_aspect = self._get_assigned_aspect(aspect, document=document)
        if assigned_aspect is None:
            raise ValueError(
                self._get_not_assigned_msg("aspect", [aspect.name], target=document)
            )

        return await self._extract_concepts_from_assigned_aspect(
            aspect=assigned_aspect,
            document=document,
            from_concepts=from_concepts,
            overwrite_existing=overwrite_existing,
            skip_processed=skip_processed,
            max_items_per_call=max_items_per_call,
            use_concurrency=use_concurrency,
            max_paragraphs_to_analyze_per_call=max_paragraphs_to_analyze_per_call,
            raise_exception_on_extraction_error=raise_exception_on_extraction_error,
        )

    @_timer_decorator(process_name="Concept extraction from aspect")
    async def _extract_concepts_from_assigned_aspect(
        self,
        aspect: _Aspect,
        document: _Document,
        from_concepts: list[_Concept] | None = None,
        overwrite_existing: bool = False,
        skip_processed: bool = False,
        max_items_per_call: int = 0,
        use_concurrency: bool = False,
        max_paragraphs_to_analyze_per_call: int = 0,
        raise_exception_on_extraction_error: bool = True,
    ) -> list[_Concept]:
        """
        Extracts the concepts of the aspect given, and of its sub-aspects, in place:
        the implementation of `extract_concepts_from_aspect_async()`, which first
        replaces the aspect of the calling code with the document's own.

        The method is the single way to the concepts of a sub-aspect: the calling
        code can give the sub-aspect itself, and the extraction from its parent
        aspect calls the method for each sub-aspect. Both send the same requests.

        :param aspect: The aspect from which to extract concepts, whose concepts get
            the extracted items: an aspect or a sub-aspect of the document itself,
            not a copy.
        :type aspect: _Aspect
        :param document: The document that the aspect belongs to, also for
            a sub-aspect.
        :type document: _Document
        :param from_concepts: The concepts of the aspect to extract. Defaults to None,
            i.e. all of them, and those of the sub-aspects.
        :type from_concepts: list[_Concept] | None
        :param overwrite_existing: Whether to extract already processed concepts again.
            Defaults to False.
        :type overwrite_existing: bool
        :param skip_processed: Whether to extract only the concepts that are not
            processed yet. Defaults to False.
        :type skip_processed: bool
        :param max_items_per_call: Maximum number of items with the same extraction
            params to process in each call. Defaults to 0 (all items in one call).
        :type max_items_per_call: int
        :param use_concurrency: If True, enables concurrent processing of multiple items.
            Defaults to False.
        :type use_concurrency: bool
        :param max_paragraphs_to_analyze_per_call: Maximum paragraphs to analyze per
            call. Defaults to 0 (all paragraphs).
        :type max_paragraphs_to_analyze_per_call: int
        :param raise_exception_on_extraction_error: Whether to raise an exception if
            the extraction fails, or to log a warning. Defaults to True.
        :type raise_exception_on_extraction_error: bool
        :return: The concepts of the aspect that were to be extracted.
        :rtype: list[_Concept]
        """

        self._check_instances_and_llm_params(
            target=aspect,
            llm_or_group=self,
            instances_to_process=from_concepts,
            instance_type="concept",
            overwrite_existing=overwrite_existing,
            skip_processed=skip_processed,
            max_paragraphs_to_analyze_per_call=max_paragraphs_to_analyze_per_call,
        )
        if from_concepts is not None:
            from_concepts = self._get_assigned_instances(
                from_concepts, assigned_instances=aspect.concepts
            )
        concepts_to_extract = from_concepts
        if skip_processed:
            aspect_concepts = (
                aspect.concepts if from_concepts is None else from_concepts
            )
            # An aspect that is not processed is an error also without concepts, as
            # it is with skip_processed=False (see below)
            if aspect._is_processed and not self._get_instances_in_scope(
                target=aspect,
                instance_type="concept",
                instances=from_concepts,
                skip_processed=True,
            ):
                self._log_nothing_left_to_extract(f"concepts of aspect `{aspect.name}`")
                return list(aspect_concepts)
            # None is left if only concepts of the sub-aspects are to be extracted
            concepts_to_extract = self._get_unprocessed_instances(aspect_concepts)

        # Check if sentence segmentation is required for some aspects or concepts
        if document._requires_sentence_segmentation():
            await document._segment_sents_async()

        # Tools are not used in extraction workflows
        self._warn_tools_ignored_if_enabled()

        no_text_msg = f"Sub-aspect `{aspect.name}` has no paragraphs."
        if not aspect._is_processed:
            if aspect.extracted_items:
                raise RuntimeError(
                    "Aspect is not marked as processed, yet it has extracted items."
                )
            parent_aspect = self._get_parent_aspect(aspect, document)
            if parent_aspect is None or not self._is_processed_without_text(
                parent_aspect
            ):
                raise ValueError(
                    self._get_aspect_not_processed_msg(aspect, parent_aspect)
                )
            # Nothing was found for the aspect of the sub-aspect, i.e. no extraction
            # can process the sub-aspect: the document lacks what it is about, which
            # is no error of the calling code
            no_text_msg = (
                f"Sub-aspect `{aspect.name}` is not processed, as nothing was found in "
                f"the document for its aspect `{parent_aspect.name}`."
            )

        if overwrite_existing:
            # A concept that is not extracted this time, e.g. as its call fails, has
            # no earlier items left. The concepts of the sub-aspects are extracted
            # below, unless concepts of the aspect are selected.
            for concept in aspect.concepts if from_concepts is None else from_concepts:
                concept._reset_extraction()
            if from_concepts is None:
                for sub_aspect in aspect.aspects:
                    sub_aspect._reset_extraction_of_concepts()

        aspect_document = document
        if aspect._nesting_level > 0:
            if not aspect.reference_paragraphs:
                # As for an aspect of the document in which nothing was found: there
                # is no text to extract the concepts from, i.e. no model is asked
                # about them, and they stay unprocessed
                logger.info(f"{no_text_msg} Concepts will not be extracted.")
                return list(aspect.concepts if from_concepts is None else from_concepts)
            # The extraction engine extracts from an aspect that is assigned to
            # the document it is given: for a sub-aspect, that is a document of its
            # paragraphs. The concepts are extracted in place: the engine is given
            # the sub-aspect itself, and the copy of it in this document only stands
            # for it there. They are not assigned to the sub-aspect again, which
            # would replace them by deep copies, with copies of the paragraphs and
            # sentences that their items reference.
            aspect_document = self._create_aspect_document(aspect, aspects=[aspect])

        extract_instances_kwargs = {
            "context": aspect,
            "instance_type": "concept",
            "document": aspect_document,
            "from_instances": concepts_to_extract,
            "overwrite_existing": overwrite_existing,
            "max_items_per_call": max_items_per_call,
            "use_concurrency": use_concurrency,
            "max_paragraphs_to_analyze_per_call": max_paragraphs_to_analyze_per_call,
            "raise_exception_on_extraction_error": raise_exception_on_extraction_error,
        }

        if self.is_group:
            # Safe cast: self is a _DocumentModelGroup because `is_group` is True
            cals_and_kwargs = [
                (self._extract_instances, {**extract_instances_kwargs, "llm": llm})
                for llm in cast("_DocumentModelGroup", self).models
            ]
            # Safe cast: List comprehension creates tuples of (async_method, kwargs)
            # Type checker needs help to recognize this matches AsyncCalsAndKwargs format
            cals_and_kwargs = cast(AsyncCalsAndKwargs, cals_and_kwargs)
            await _run_async_calls(
                cals_and_kwargs=cals_and_kwargs, use_concurrency=use_concurrency
            )
        else:
            # Safe cast: self is a single model because `is_group` is False
            await self._extract_instances(
                **extract_instances_kwargs,  # ty: ignore[invalid-argument-type]
                llm=cast("_DocumentModel", self),
            )

        # Explicitly return lists of concepts for type checking
        if from_concepts is not None:
            # Only the selected concepts of the aspect are extracted
            return list(from_concepts)

        # Extract concepts from sub-aspects
        extract_concepts_from_sub_aspects_kwargs = {
            "document": document,
            "overwrite_existing": overwrite_existing,
            "skip_processed": skip_processed,
            "max_items_per_call": max_items_per_call,
            "use_concurrency": use_concurrency,
            "max_paragraphs_to_analyze_per_call": max_paragraphs_to_analyze_per_call,
            "raise_exception_on_extraction_error": raise_exception_on_extraction_error,
        }
        if aspect.aspects:
            # Validate proper nesting level of sub-aspects
            self._validate_sub_aspects_nesting_level(aspect)
            logger.info(
                f"Extracting concepts from sub-aspects for aspect `{aspect.name}`"
            )
            sub_aspects_with_paragraphs: list[_Aspect] = []
            for sub_aspect in aspect.aspects:
                # Also a sub-aspect that is not processed, as nothing was found for
                # the aspect or as the call for the sub-aspect failed
                if not sub_aspect.reference_paragraphs:
                    logger.info(
                        f"Sub-aspect `{sub_aspect.name}` has no paragraphs. "
                        f"Concepts will not be extracted."
                    )
                    continue
                if skip_processed and not self._get_instances_in_scope(
                    target=sub_aspect, instance_type="concept", skip_processed=True
                ):
                    continue
                sub_aspects_with_paragraphs.append(sub_aspect)

            if sub_aspects_with_paragraphs:
                cals_and_kwargs = [
                    (
                        self._extract_concepts_from_assigned_aspect,
                        {
                            **extract_concepts_from_sub_aspects_kwargs,
                            "aspect": sub_aspect,
                        },
                    )
                    for sub_aspect in sub_aspects_with_paragraphs
                ]
                cals_and_kwargs = cast(AsyncCalsAndKwargs, cals_and_kwargs)
                await _run_async_calls(
                    cals_and_kwargs=cals_and_kwargs, use_concurrency=use_concurrency
                )

        return list(aspect.concepts)

    def extract_concepts_from_document(
        self,
        document: _Document,
        *,
        from_concepts: Sequence[_Concept]
        | None = None,  # using Sequence type with list validator for type checking
        overwrite_existing: bool = False,
        skip_processed: bool = False,
        max_items_per_call: int = 0,
        use_concurrency: bool = False,
        max_paragraphs_to_analyze_per_call: int = 0,
        max_images_to_analyze_per_call: int = 0,
        raise_exception_on_extraction_error: bool = True,
    ) -> list[_Concept]:
        """
        Extracts concepts from the provided document using predefined models.

        This is the synchronous version of `extract_concepts_from_document_async()`.

        :param document: The document from which concepts are to be extracted.
        :type document: _Document
        :param from_concepts: The concepts of the document to extract. If None, all of them are
            extracted. Each concept given stands for the concept of the document that it is, or
            else for the one with the same definition, i.e. of the same type and with the same
            params, `custom_data` left out, e.g. for the copy that the document made of it when it
            was added, whatever is extracted for either. The document's own concept is extracted
            and returned, and the one given is not changed. ValueError is raised for a concept
            that stands for none. A concept that is given more than once is extracted once.
        :type from_concepts: list[_Concept] | None
        :param overwrite_existing: Whether to extract already processed concepts again. With True,
            what was extracted for the concepts of the call is removed before its first
            request, i.e. a concept that is then not extracted, e.g. as its call fails,
            has no items, and not the earlier ones. With False, instances that were already
            processed raise ValueError, unless `skip_processed` is True. Defaults to False.
        :type overwrite_existing: bool
        :param skip_processed: Whether to leave the concepts that are already processed as they
            are, and to extract only the others of the concepts of the call, e.g. to resume an
            extraction that failed half way. A concept is processed once an extraction assigned
            its results to it, also if nothing was found; one whose extraction failed is not (see
            its ``is_processed``). If nothing is left to extract, no request is sent. All the
            concepts of the call are returned. ValueError is raised if `overwrite_existing` is
            True as well. Defaults to False.
        :type skip_processed: bool
        :param max_items_per_call: Maximum items with the same extraction params to process per call.
            Defaults to 0 (all items in single call). For complex tasks, you should not set a high value, to avoid
            prompt overloading. If concurrency is enabled, defaults to 1 (each item processed separately).
        :type max_items_per_call: int
        :param use_concurrency: If True, enables concurrent processing of multiple items.
            Concurrency can considerably reduce processing time, but may cause rate limit errors
            with model providers. Use this option when API rate limits allow for multiple concurrent
            requests. Defaults to False.
        :type use_concurrency: bool
        :param max_paragraphs_to_analyze_per_call: Maximum paragraphs to analyze in a single LLM
            prompt. A decision model is sent a text with more
            paragraphs in parts of at most that many paragraphs, each in a request of
            its own: a concept then gets an extracted item for each part, and
            a concept with ``singular_occurrence=True`` is rejected with ``ValueError``.
            Defaults to 0 (all paragraphs). Cannot be negative.
        :type max_paragraphs_to_analyze_per_call: int
        :param max_images_to_analyze_per_call: Maximum images to include in a single LLM prompt.
            Defaults to 0 (all images). Cannot be negative.
        :type max_images_to_analyze_per_call: int, optional
        :param raise_exception_on_extraction_error: Whether to raise an exception if the extraction fails
            due to invalid data returned by a model or an error in the model API. If False, a warning is
            logged instead: the instances of the call that failed get no items, and the
            others are extracted. ``is_processed`` is False for those that failed, and True
            for the extracted ones, also if nothing was found. Defaults to True.
        :type raise_exception_on_extraction_error: bool, optional
        :return: The document's own concepts that were to be extracted, with their
            extracted items.
        :rtype: list[_Concept]
        """
        return _run_sync(
            self.extract_concepts_from_document_async(
                document=document,
                from_concepts=from_concepts,
                overwrite_existing=overwrite_existing,
                skip_processed=skip_processed,
                max_items_per_call=max_items_per_call,
                use_concurrency=use_concurrency,
                max_paragraphs_to_analyze_per_call=max_paragraphs_to_analyze_per_call,
                max_images_to_analyze_per_call=max_images_to_analyze_per_call,
                raise_exception_on_extraction_error=raise_exception_on_extraction_error,
            )
        )

    @_timer_decorator(process_name="Concepts extraction from document")
    async def extract_concepts_from_document_async(
        self,
        document: _Document,
        *,
        from_concepts: Sequence[_Concept]
        | None = None,  # using Sequence type with list validator for type checking
        overwrite_existing: bool = False,
        skip_processed: bool = False,
        max_items_per_call: int = 0,
        use_concurrency: bool = False,
        max_paragraphs_to_analyze_per_call: int = 0,
        max_images_to_analyze_per_call: int = 0,
        raise_exception_on_extraction_error: bool = True,
    ) -> list[_Concept]:
        """
        Extracts concepts from the provided document using predefined models asynchronously.

        This method processes a document to extract concepts using configured models.

        :param document: The document from which concepts are to be extracted.
        :type document: _Document
        :param from_concepts: The concepts of the document to extract. If None, all of them are
            extracted. Each concept given stands for the concept of the document that it is, or
            else for the one with the same definition, i.e. of the same type and with the same
            params, `custom_data` left out, e.g. for the copy that the document made of it when it
            was added, whatever is extracted for either. The document's own concept is extracted
            and returned, and the one given is not changed. ValueError is raised for a concept
            that stands for none. A concept that is given more than once is extracted once.
        :type from_concepts: list[_Concept] | None
        :param overwrite_existing: Whether to extract already processed concepts again. With True,
            what was extracted for the concepts of the call is removed before its first
            request, i.e. a concept that is then not extracted, e.g. as its call fails,
            has no items, and not the earlier ones. With False, instances that were already
            processed raise ValueError, unless `skip_processed` is True. Defaults to False.
        :type overwrite_existing: bool
        :param skip_processed: Whether to leave the concepts that are already processed as they
            are, and to extract only the others of the concepts of the call, e.g. to resume an
            extraction that failed half way. A concept is processed once an extraction assigned
            its results to it, also if nothing was found; one whose extraction failed is not (see
            its ``is_processed``). If nothing is left to extract, no request is sent. All the
            concepts of the call are returned. ValueError is raised if `overwrite_existing` is
            True as well. Defaults to False.
        :type skip_processed: bool
        :param max_items_per_call: Maximum number of items with the same extraction params to process
            per call. Defaults to 0 (all items in one call). If concurrency is enabled,
            defaults to 1. For complex tasks, you should not set a high value, in order to avoid
            prompt overloading.
        :type max_items_per_call: int
        :param use_concurrency: If True, enables concurrent processing of multiple items.
            Concurrency can considerably reduce processing time, but may cause rate limit errors
            with model providers. Use this option when API rate limits allow for multiple concurrent
            requests. Defaults to False.
        :type use_concurrency: bool
        :param max_paragraphs_to_analyze_per_call: Maximum paragraphs to analyze in a single LLM
            prompt. A decision model is sent a text with more
            paragraphs in parts of at most that many paragraphs, each in a request of
            its own: a concept then gets an extracted item for each part, and
            a concept with ``singular_occurrence=True`` is rejected with ``ValueError``.
            Defaults to 0 (all paragraphs). Cannot be negative.
        :type max_paragraphs_to_analyze_per_call: int
        :param max_images_to_analyze_per_call: Maximum images to include in a single LLM prompt.
            Defaults to 0 (all images). Cannot be negative.
        :type max_images_to_analyze_per_call: int, optional
        :param raise_exception_on_extraction_error: Whether to raise an exception if the extraction fails
            due to invalid data returned by a model or an error in the model API. If False, a warning is
            logged instead: the instances of the call that failed get no items, and the
            others are extracted. ``is_processed`` is False for those that failed, and True
            for the extracted ones, also if nothing was found. Defaults to True.
        :type raise_exception_on_extraction_error: bool, optional
        :return: The document's own concepts that were to be extracted, with their
            extracted items.
        :rtype: list[_Concept]
        """

        self._check_overwrite_and_skip_params(overwrite_existing, skip_processed)
        self._check_max_per_call_params(
            max_paragraphs_to_analyze_per_call=max_paragraphs_to_analyze_per_call,
            max_images_to_analyze_per_call=max_images_to_analyze_per_call,
        )

        if from_concepts is not None:
            from_concepts = _validate_sequence_is_list(from_concepts, "from_concepts")

        # A list of the document can have been changed in place, without validation
        document._check_lists_changed_in_place()

        # Sub-aspects and concepts are copied when they are assigned to an aspect,
        # together with the paragraphs and sentences that they reference: whatever was
        # assigned to an aspect since the last extraction is to reference those of
        # the document again
        document._relink_references()

        self._check_instances_and_llm_params(
            target=document,
            llm_or_group=self,
            instances_to_process=from_concepts,
            instance_type="concept",
            overwrite_existing=overwrite_existing,
            skip_processed=skip_processed,
            max_paragraphs_to_analyze_per_call=max_paragraphs_to_analyze_per_call,
        )
        if from_concepts is not None:
            from_concepts = self._get_assigned_instances(
                from_concepts, assigned_instances=document.concepts
            )
        document_concepts = (
            document.concepts if from_concepts is None else from_concepts
        )
        concepts_to_extract = from_concepts
        if skip_processed:
            concepts_to_extract = self._get_unprocessed_instances(document_concepts)
            if not concepts_to_extract:
                self._log_nothing_left_to_extract("concepts of the document")
                return list(document_concepts)

        # Check if sentence segmentation is required for some aspects or concepts
        if document._requires_sentence_segmentation():
            await document._segment_sents_async()

        # Tools are not used in extraction workflows
        self._warn_tools_ignored_if_enabled()

        if overwrite_existing:
            # A concept that is not extracted this time, e.g. as its call fails, has
            # no earlier items left
            for concept in document_concepts:
                concept._reset_extraction()

        extract_instances_kwargs = {
            "context": document,
            "instance_type": "concept",
            "document": document,
            "from_instances": concepts_to_extract,
            "overwrite_existing": overwrite_existing,
            "max_items_per_call": max_items_per_call,
            "use_concurrency": use_concurrency,
            "max_paragraphs_to_analyze_per_call": max_paragraphs_to_analyze_per_call,
            "max_images_to_analyze_per_call": max_images_to_analyze_per_call,
            "raise_exception_on_extraction_error": raise_exception_on_extraction_error,
        }

        if self.is_group:
            # Safe cast: self is a _DocumentModelGroup because `is_group` is True
            cals_and_kwargs = [
                (self._extract_instances, {**extract_instances_kwargs, "llm": llm})
                for llm in cast("_DocumentModelGroup", self).models
            ]
            # Safe cast: List comprehension creates tuples of (async_method, kwargs)
            # Type checker needs help to recognize this matches AsyncCalsAndKwargs format
            cals_and_kwargs = cast(AsyncCalsAndKwargs, cals_and_kwargs)
            await _run_async_calls(
                cals_and_kwargs=cals_and_kwargs, use_concurrency=use_concurrency
            )
        else:
            # Safe cast: self is a single model because `is_group` is False
            await self._extract_instances(
                **extract_instances_kwargs, llm=cast("_DocumentModel", self)
            )

        # Explicitly return list of concepts for type checking
        return list(document_concepts)

    def _check_model_roles_before_extract_all(
        self,
        instances: Sequence[_Aspect | _Concept],
    ) -> None:
        """
        Checks, before the full extraction method extract_all() is run with a model group,
        that all aspects and concepts that it is to extract, including sub-aspects
        and aspect-level concepts, can be routed to the models in the group. This ensures
        that no model calls are made for the extraction that cannot be completed.

        The check does not apply to a standalone model, which extracts all aspects
        and concepts, regardless of their model roles.

        :param instances: The aspects and concepts to be extracted, at all levels of
            the document.
        :type instances: Sequence[_Aspect | _Concept]
        :return: None
        :rtype: None
        :raises ValueError: If there are aspects or concepts with model roles that no
            model in the group has.
        """

        if self.is_group:
            self._check_model_roles_are_routable({i.model_role for i in instances})

    def _check_model_roles_are_routable(self, model_roles: set[str | None]) -> None:
        """
        Checks that each of the given model roles, assigned to aspects or concepts,
        is the role of exactly one model in the current model group. An aspect or concept
        is routed to the model in the group with the same role, and an aspect or concept
        without a role (None) is routed to the model without a role.

        :param model_roles: Model roles assigned to the aspects or concepts to be extracted.
        :type model_roles: set[str | None]
        :return: None
        :rtype: None
        :raises ValueError: If several models in the group have the same role, or if any
            of the given model roles is not the role of a model in the group.
        """

        def format_roles(roles: set[str | None]) -> str:
            """
            Formats model roles for an error message.

            :param roles: Model roles to format.
            :type roles: set[str | None]
            :return: Comma-separated model roles, with None described as no role.
            :rtype: str
            """
            return ", ".join(
                "None (no role)" if role is None else f"`{role}`"
                for role in sorted(roles, key=lambda role: (role is not None, role))
            )

        # The models are named in the messages by their kind, e.g. as LLMs, unless
        # the group has models of different kinds.
        # Safe cast: the roles are routed only in a model group
        kind = _get_common_kind_name(cast("_DocumentModelGroup", self).models)

        # The roles of the models are validated to be unique when a group is created
        # or its models are reassigned. However, the role of a model can be changed after
        # the model is added to a group, which the group is not notified of.
        roles_of_llms = self.list_roles
        duplicate_roles = {
            role for role in roles_of_llms if roles_of_llms.count(role) > 1
        }
        if duplicate_roles:
            raise ValueError(
                f"{_get_non_unique_model_roles_msg(kind)} "
                f"Roles assigned to several {kind}s: {format_roles(duplicate_roles)}."
            )

        group_roles = set(roles_of_llms)
        missing_model_roles = model_roles.difference(group_roles)
        if missing_model_roles:
            raise ValueError(
                f"Some aspects/concepts cannot be routed to "
                f"{_with_indefinite_article(kind)} in the group, "
                f"as no {kind} in the group has the role: {format_roles(missing_model_roles)}. "
                f"Roles of the {kind}s in the group: {format_roles(group_roles)}. "
                f"An aspect/concept is extracted by the {kind} with the `role` equal to "
                f"the `model_role` of the aspect/concept. An aspect/concept without `model_role` "
                f"is extracted by the {kind} without `role`."
            )

    def _check_vision_support_for_concepts(
        self,
        document: _Document,
        concepts: Sequence[_Concept],
    ) -> None:
        """
        Checks, before any requests are sent, that each LLM that is to extract the given
        document-level concepts from the images of the document supports vision.
        The same is required of the fallback LLMs of such LLM, as a fallback LLM is sent
        the same content as the LLM it replaces. Otherwise, a fallback LLM that does not
        support vision would fail only when it is needed, i.e. after the requests
        to the primary LLM are sent.

        If the document has images, the concepts with the "image" and "multimodal"
        modalities are extracted from them. In a model group, each concept is extracted
        by the model that the concept is routed to by the role, i.e. the roles must be
        checked to be routable before this check.

        :param document: The document that the concepts are extracted from.
        :type document: _Document
        :param concepts: The document-level concepts to be extracted.
        :type concepts: Sequence[_Concept]
        :return: None
        :rtype: None
        :raises ValueError: If an LLM that is to extract concepts from images, or any
            of its fallback LLMs, does not support vision.
        """

        if not document.images:
            # No images are sent to the LLMs. Extraction of the concepts with the "image"
            # modality from such document fails for the lack of images.
            return

        image_concepts = [i for i in concepts if i.modality != "text"]
        if not image_concepts:
            return

        # Imported here, as the module that defines LLMs imports this module
        from contextgem.internal.base.llms import _DocumentLLM

        if self.is_group:
            # Safe cast: self is a _DocumentModelGroup because `is_group` is True
            llms = cast("_DocumentModelGroup", self).models
        else:
            # Safe cast: self is a single model because `is_group` is False
            llms = [cast("_DocumentModel", self)]

        for llm in llms:
            # In a model group, a concept is extracted by the model with the same role.
            # A standalone model extracts all the concepts, regardless of their roles.
            llm_image_concepts = [
                i
                for i in image_concepts
                if not self.is_group or i.model_role == llm.role
            ]
            if not llm_image_concepts:
                continue
            concept_names = ", ".join(f"`{i.name}`" for i in llm_image_concepts)
            for llm_instance in [llm, *llm.fallback_models]:
                if not isinstance(llm_instance, _DocumentLLM):
                    # Vision is a capability of LLMs. Whether a model of another
                    # kind can extract the concepts routed to it, e.g. from images,
                    # is checked separately (see `_check_models_can_serve_instances`).
                    continue
                if llm_instance._supports_vision:
                    continue
                if llm_instance.is_fallback:
                    subject = "Fallback model"
                    condition = ", if the model it is a fallback for fails"
                else:
                    subject = "Model"
                    condition = ""
                source, advice = llm_instance._get_missing_capability_msgs(
                    "supports_vision"
                )
                raise ValueError(
                    f"{subject} `{llm_instance.model}` does not support vision "
                    f"{source}, but it is to extract the following concepts from "
                    f"images{condition}: {concept_names}. {advice}".rstrip()
                )

    @staticmethod
    def _check_overwrite_and_skip_params(
        overwrite_existing: bool, skip_processed: bool
    ) -> None:
        """
        Checks that an extraction method is not called both to extract again what
        is already processed and to skip it.

        :param overwrite_existing: Whether the already processed instances are to be
            extracted again.
        :type overwrite_existing: bool
        :param skip_processed: Whether the already processed instances are to be left
            as they are.
        :type skip_processed: bool
        :return: None
        :rtype: None
        :raises ValueError: If both are True.
        """
        if overwrite_existing and skip_processed:
            raise ValueError(
                "`overwrite_existing=True` and `skip_processed=True` contradict each "
                "other: the first extracts again what is already processed, and "
                "the second leaves it as it is. Set only one of them."
            )

    @staticmethod
    def _check_max_per_call_params(
        max_paragraphs_to_analyze_per_call: int = 0,
        max_images_to_analyze_per_call: int = 0,
    ) -> None:
        """
        Checks the max numbers of paragraphs and of images to analyze per call that
        an extraction method is called with. With a negative number, no paragraphs
        or images would be left to send to an LLM, i.e. nothing would be extracted,
        without an error.

        :param max_paragraphs_to_analyze_per_call: The max number of paragraphs to
            analyze per call. Defaults to 0 (all paragraphs).
        :type max_paragraphs_to_analyze_per_call: int
        :param max_images_to_analyze_per_call: The max number of images to analyze
            per call. Defaults to 0 (all images).
        :type max_images_to_analyze_per_call: int
        :return: None
        :rtype: None
        :raises ValueError: If any of the numbers is negative.
        """
        for param_name, value in (
            ("max_paragraphs_to_analyze_per_call", max_paragraphs_to_analyze_per_call),
            ("max_images_to_analyze_per_call", max_images_to_analyze_per_call),
        ):
            if value < 0:
                raise ValueError(
                    f"`{param_name}` cannot be negative: got {value}. "
                    f"Use 0, the default, to set no limit."
                )

    def _check_instances_and_llm_params(
        self,
        target: _Document | _Aspect,
        llm_or_group: _GenericModelProcessor,
        instances_to_process: Sequence[_Aspect]
        | Sequence[_Concept]
        | None,  # using Sequence type with list validator for type checking
        instance_type: ExtractedInstanceType,
        overwrite_existing: bool = False,
        skip_processed: bool = False,
        max_paragraphs_to_analyze_per_call: int = 0,
    ) -> None:
        """
        Validates instances and model parameters, ensuring compatibility with the target
        and configurations provided. For a model group, validates the roles of all
        descendants that this extraction will process before any requests are sent.
        Aspect extraction checks aspect roles only; concept extraction from an aspect
        checks concept roles in the aspect and its non-empty descendants, or only those
        of the concepts to process, if they are given. The same concepts are checked
        to be unprocessed, unless they are to be overwritten.
        The same instances are checked to be extractable by the models that are
        to extract them, where a model extracts only some aspects/concepts,
        as a decision model does, with the given max number of paragraphs to
        analyze per call.
        A document must have the text or the images that the instances are extracted
        from.
        Instances that are skipped, as they are already processed, are checked only to be
        assigned to the target.

        :param target: The target object, which should have an attribute corresponding
            to `instance_type` (e.g., 'aspects' for 'aspect', etc.). Expected to be an
            instance of either _Document or _Aspect.
        :type target: _Document | _Aspect
        :param llm_or_group: The model or a model group to be validated. This may either
            be a standalone model, e.g. a DocumentLLM, or a DocumentModelGroup.
        :type llm_or_group: _GenericModelProcessor
        :param instances_to_process: A list of instances to process, which must match
            the specified instance-type (`aspect` or `concept`). If not provided,
            defaults to instances present in the target attribute.
        :type instances_to_process: Sequence[_Aspect] | Sequence[_Concept] | None
        :param instance_type: Specifies the type of instances to validate ('aspect' or
            'concept'). This determines the expected type for validation.
        :type instance_type: ExtractedInstanceType
        :param overwrite_existing: A flag indicating whether to overwrite the states of
            the existing processed instances. Defaults to False.
        :type overwrite_existing: bool
        :param skip_processed: Whether the instances that are already processed are not
            extracted. Defaults to False.
        :type skip_processed: bool
        :param max_paragraphs_to_analyze_per_call: The max number of paragraphs to
            analyze per call that the extraction is run with. What a model can
            extract may depend on it. Defaults to 0 (all paragraphs).
        :type max_paragraphs_to_analyze_per_call: int
        :return: None. The function performs validation and raises errors in case of
            mismatches or invalid configurations.
        :rtype: None
        """

        param_name = f"from_{instance_type}s"
        if instances_to_process is not None:
            instances_to_process = _validate_sequence_is_list(
                instances_to_process, param_name
            )
            if not instances_to_process:
                raise ValueError(
                    f"`{param_name}` is an empty list: give the {instance_type}s to "
                    f"extract, or None to extract all of them."
                )

        # Check instances
        instance_class_map = {
            "aspect": _Aspect,
            "concept": _Concept,
        }
        # Retrieve class or raise error
        instance_class = instance_class_map.get(instance_type)
        if not instance_class:
            raise ValueError(f"Unsupported instance_type '{instance_type}'.")
        # Check the target attribute
        if not hasattr(target, f"{instance_type}s"):
            raise AttributeError(
                f"Target object must have an attribute named '{instance_type}s'."
            )
        # Get instances to process, defaulting to target
        check_instances = (
            instances_to_process
            if instances_to_process is not None
            else getattr(target, f"{instance_type}s")
        )
        # Validate retrieved instances
        other_types = sorted(
            {
                type(i).__name__
                for i in check_instances
                if not isinstance(i, instance_class)
            }
        )
        if other_types:
            raise ValueError(
                f"`{param_name}` must be a list of {instance_type}s: it has "
                f"{', '.join(f'`{name}`' for name in other_types)}. Get the "
                f"{instance_type}s with `get_{instance_type}_by_name()` or "
                f"`get_{instance_type}s_by_names()`."
            )
        assigned_instances = getattr(target, f"{instance_type}s")
        not_assigned = [
            i
            for i in check_instances
            if self._find_assigned_instance(i, assigned_instances) is None
        ]
        if not_assigned:
            raise ValueError(
                self._get_assigned_elsewhere_msg(
                    instance_type, not_assigned[0], target=target
                )
                or self._get_not_assigned_msg(
                    instance_type, [i.name for i in not_assigned], target=target
                )
            )
        # What is checked below is what is extracted, e.g. whether it is processed:
        # the instances of the target, which those given by the calling code stand for
        check_instances = self._get_assigned_instances(
            check_instances, assigned_instances=assigned_instances
        )
        if instances_to_process is not None:
            instances_to_process = check_instances

        # Include the descendants that the public extraction method processes
        # recursively, respecting the selection of top-level instances.
        instances_in_scope = self._get_instances_in_scope(
            target=target,
            instance_type=instance_type,
            instances=instances_to_process,
            skip_processed=skip_processed,
        )
        if skip_processed:
            check_instances = self._get_unprocessed_instances(check_instances)

        # The concepts of a sub-aspect can be extracted before those of its aspect:
        # one that is already processed is reported before the requests for
        # the concepts of the aspect are sent, and not after them
        self._check_instances_already_processed(
            instance_type=instance_type,
            instances=(
                # Safe cast: only concepts are in scope of a concept extraction
                cast(list[_Concept], instances_in_scope)
                if instance_type == "concept"
                else check_instances
            ),
            overwrite_existing=overwrite_existing,
        )

        # Check DocumentModelGroup. A standalone model extracts all the instances,
        # regardless of their model roles, i.e. requires no check of the model roles.
        if llm_or_group.is_group:
            # Safe cast: llm_or_group is a _DocumentModelGroup because `is_group` is True
            model_group = cast("_DocumentModelGroup", llm_or_group)
            if not model_group.models:
                raise ValueError(
                    "The provided DocumentModelGroup does not contain any defined models."
                )
            model_group._check_model_roles_are_routable(
                {i.model_role for i in instances_in_scope}
            )

        # Concepts can be extracted from images only at the document level
        if instance_type == "concept" and isinstance(target, _Document):
            llm_or_group._check_vision_support_for_concepts(
                document=target,
                # Safe cast: check_instances contains only _Concept instances
                # because `instance_type` is "concept"
                concepts=cast(Sequence[_Concept], check_instances),
            )

        # A model of a kind that extracts only some aspects/concepts, e.g. a decision
        # model, must be able to extract what this extraction routes to it
        llm_or_group._check_models_can_serve_instances(
            instances_in_scope,
            max_paragraphs_to_analyze_per_call=max_paragraphs_to_analyze_per_call,
        )

        # The document must have what the instances are extracted from
        if isinstance(target, _Document):
            self._check_document_content(target, check_instances)

    def _check_models_can_serve_instances(
        self,
        instances: Sequence[_Aspect | _Concept],
        max_paragraphs_to_analyze_per_call: int = 0,
    ) -> None:
        """
        Checks, before any requests are sent, that each model can extract the aspects
        and concepts that are to be extracted by it. The same is required of
        the fallback models of such model, as a fallback model is to extract what
        the model it replaces fails to extract. Otherwise, a fallback model that
        cannot extract an aspect or a concept would fail only when it is needed,
        i.e. after the requests to the primary model are sent.

        What a model can extract depends on its kind (see
        ``_DocumentModel._check_instances_servable``): an LLM extracts any aspect
        or concept, while a decision model extracts only some of them, which
        also depends on the max number of paragraphs to analyze per call.

        In a model group, each aspect or concept is extracted by the model that it
        is routed to by the role, i.e. the roles must be checked to be routable
        before this check. A standalone model extracts all the aspects and concepts,
        regardless of their roles.

        :param instances: The aspects and concepts to be extracted, including those
            extracted from the aspects that the extraction goes through.
        :type instances: Sequence[_Aspect | _Concept]
        :param max_paragraphs_to_analyze_per_call: The max number of paragraphs to
            analyze per call that the extraction is run with. Defaults to 0
            (all paragraphs).
        :type max_paragraphs_to_analyze_per_call: int
        :return: None
        :rtype: None
        :raises ValueError: If a model that is to extract some of the aspects or
            concepts, or any of its fallback models, cannot extract them.
        """

        if self.is_group:
            # Safe cast: self is a _DocumentModelGroup because `is_group` is True
            models = cast("_DocumentModelGroup", self).models
        else:
            # Safe cast: self is a single model because `is_group` is False
            models = [cast("_DocumentModel", self)]

        for model in models:
            routed_instances = [
                i for i in instances if not self.is_group or i.model_role == model.role
            ]
            if not routed_instances:
                continue
            for model_instance in [model, *model.fallback_models]:
                model_instance._check_instances_servable(
                    routed_instances,
                    routed_in_group=self.is_group,
                    max_paragraphs_to_analyze_per_call=max_paragraphs_to_analyze_per_call,
                )
            # A fallback model is used only if the model it is a fallback for fails,
            # i.e. an invalid param of the requests of a fallback model would otherwise
            # go unnoticed until then, after the requests to that model are sent, as
            # before a chat. The request params of the model itself are checked when
            # its first request is built.
            for fallback_model in model.fallback_models:
                fallback_model._check_request_params()

    @staticmethod
    def _check_document_content(
        document: _Document, instances: Sequence[_Aspect | _Concept]
    ) -> None:
        """
        Checks, before any requests are sent, that the document has the content that
        the given aspects and document-level concepts are extracted from: the text
        for the aspects and for the concepts with the "text" modality, and the images
        for the concepts with the "image" modality, which have no references. For
        the concepts with the "multimodal" modality, either is enough, which each
        document has.

        :param document: The document that the instances are extracted from.
        :type document: _Document
        :param instances: The aspects and the document-level concepts to extract.
        :type instances: Sequence[_Aspect | _Concept]
        :return: None
        :rtype: None
        :raises ValueError: If the document lacks the content for some of
            the instances, or if a concept that is extracted from images only is to
            have references.
        """
        has_text = bool(document.raw_text or document.paragraphs)
        for instance in instances:
            if isinstance(instance, _Aspect):
                if not has_text:
                    raise ValueError(
                        "Document lacks text or paragraphs for aspect extraction."
                    )
            elif instance.modality == "text":
                if not has_text:
                    raise ValueError(
                        "Document lacks text or paragraphs for concept extraction."
                    )
            elif instance.modality == "image":
                if not document.images:
                    raise ValueError(
                        "Document lacks images to extract vision concepts from."
                    )
                if instance.add_references:
                    raise ValueError(
                        "References are not supported for vision concepts."
                    )

    @staticmethod
    def _check_source_in_document(
        source: _Document | _Aspect, document: _Document
    ) -> None:
        """
        Checks that the source that is extracted from, if it is an aspect, is
        assigned to the given document.

        The aspect is told from the other aspects by its unique ID, and not
        by equality. This check is made for each call, and the aspect changes
        while its concepts are extracted: a call gives the concepts of
        the call their items. For a sub-aspect, the document is the one that
        is built from its paragraphs (see ``_create_aspect_document()``), which
        holds a copy of the sub-aspect made before the extraction: after
        the first call, the sub-aspect is no longer equal to that copy, while it
        has the unique ID of the copy throughout.

        :param source: The source to check (_Document or _Aspect)
        :type source: _Document | _Aspect
        :param document: The document containing the source.
        :type document: _Document
        :return: None
        :rtype: None
        :raises ValueError: If the source is an aspect that is not assigned to
            the document.
        """
        if isinstance(source, _Aspect) and not any(
            aspect.unique_id == source.unique_id for aspect in document.aspects
        ):
            raise ValueError(f"Aspect `{source.name}` must be assigned to the document")

    @staticmethod
    def _create_aspect_document(
        aspect: _Aspect, aspects: Sequence[_Aspect], keep_aspects: bool = False
    ) -> _Document:
        """
        Creates the document that the extraction engine is given in place of
        the document of an aspect, to extract from the paragraphs of the aspect
        only: its sub-aspects, or the concepts of a sub-aspect.

        The document is a throwaway one. Its paragraphs are the reference paragraphs
        of the aspect, i.e. the paragraphs of the document of the aspect themselves,
        which what is extracted then references. It holds copies of the given
        aspects, which are to stay equal to them, or the aspects themselves, which
        are then extracted in place.

        :param aspect: The aspect whose reference paragraphs, one at least, are
            the text to extract from.
        :type aspect: _Aspect
        :param aspects: The aspects to assign to the document: the sub-aspects of
            the aspect, to extract them, or the aspect itself, if it is
            a sub-aspect, to extract its concepts.
        :type aspects: Sequence[_Aspect]
        :param keep_aspects: Whether the document holds the given aspects themselves,
            where it otherwise holds copies of them. Defaults to False.
        :type keep_aspects: bool
        :return: The document of the paragraphs of the aspect.
        :rtype: _Document
        """
        aspect_document = _publicize(_Document, paragraphs=aspect.reference_paragraphs)
        # Keep the nesting levels of the aspects intact: the extraction engine
        # checks that an aspect is assigned to the document via instance equality
        # (which includes `_nesting_level`), so the aspects added must stay equal to
        # the instances being processed rather than be normalized to 0.
        aspect_document._suppress_aspect_nesting_normalization = True
        if keep_aspects:
            with _keeping_instances():
                aspect_document.aspects = list(aspects)
        else:
            aspect_document.add_aspects(list(aspects))
        return aspect_document

    @staticmethod
    def _get_unprocessed_instances(instances: Sequence[InstanceT]) -> list[InstanceT]:
        """
        Returns the given aspects or concepts that no extraction assigned its
        results to: those not extracted yet, and those whose extraction failed.

        :param instances: The aspects or concepts of the document itself, not copies
            of them that the calling code holds.
        :type instances: Sequence[_Aspect] | Sequence[_Concept]
        :return: Those that are not processed, in the same order.
        :rtype: list[_Aspect] | list[_Concept]
        """
        return [i for i in instances if not i._is_processed]

    @staticmethod
    def _log_nothing_left_to_extract(instances_desc: str) -> None:
        """
        Logs that a call that skips what is already processed has nothing to extract,
        i.e. sends no request.

        :param instances_desc: What the call is for, e.g. "aspects of the document".
        :type instances_desc: str
        :return: None
        :rtype: None
        """
        logger.info(
            f"No {instances_desc} are left to extract: those that are already processed "
            f"are skipped, as `skip_processed` is True."
        )

    @classmethod
    def _get_instances_in_scope(
        cls,
        target: _Document | _Aspect,
        instance_type: ExtractedInstanceType,
        instances: Sequence[_Aspect] | Sequence[_Concept] | None = None,
        skip_processed: bool = False,
    ) -> list[_Aspect | _Concept]:
        """
        Returns the aspects or concepts that a call of an extraction method is to
        extract: those of the document or of the aspect that the call is for, or
        the selected ones, and those further down that are extracted with them, i.e.
        the sub-aspects of the aspects, or the concepts of the sub-aspects of
        the aspect that have paragraphs.

        :param target: The document or the aspect that the call is for.
        :type target: _Document | _Aspect
        :param instance_type: Whether aspects or concepts are to be extracted.
        :type instance_type: ExtractedInstanceType
        :param instances: The aspects or concepts of the target that are selected.
            Defaults to None, i.e. all of them.
        :type instances: Sequence[_Aspect] | Sequence[_Concept] | None
        :param skip_processed: Whether to leave out those that are already processed,
            and the sub-aspects of a processed aspect in which nothing was found,
            which there is no text for. Defaults to False.
        :type skip_processed: bool
        :return: The aspects or concepts to extract.
        :rtype: list[_Aspect | _Concept]
        """
        selected_instances: Sequence[_Aspect | _Concept] = (
            getattr(target, f"{instance_type}s") if instances is None else instances
        )
        instances_in_scope = list(selected_instances)
        if instance_type == "aspect":
            pending_aspects = list(cast(Sequence[_Aspect], selected_instances))
        elif isinstance(target, _Aspect) and instances is None:
            pending_aspects = list(target.aspects)
        else:
            # The concepts of a document, or the selected concepts of an aspect:
            # the concepts of the sub-aspects are not extracted with the latter
            pending_aspects = []
        while pending_aspects:
            aspect = pending_aspects.pop(0)
            if instance_type == "aspect":
                if skip_processed and cls._is_processed_without_text(aspect):
                    continue
                instances_in_scope.extend(aspect.aspects)
            else:
                # Concept extraction skips this whole subtree when the aspect
                # has no extracted paragraphs to provide as context.
                if not aspect.reference_paragraphs:
                    continue
                instances_in_scope.extend(aspect.concepts)
            pending_aspects.extend(aspect.aspects)
        if skip_processed:
            return cls._get_unprocessed_instances(instances_in_scope)
        return instances_in_scope

    @staticmethod
    def _is_processed_without_text(aspect: _Aspect) -> bool:
        """
        Checks whether nothing was found for the aspect, i.e. whether no request is
        ever sent for its sub-aspects and its concepts, which stay not processed.

        :param aspect: The aspect or sub-aspect to check.
        :type aspect: _Aspect
        :return: True if the aspect is processed and has no paragraphs, False
            otherwise.
        :rtype: bool
        """
        return aspect._is_processed and not aspect.reference_paragraphs

    @classmethod
    def _get_all_instances_of_document(
        cls, document: _Document, skip_processed: bool = False
    ) -> list[_Aspect | _Concept]:
        """
        Returns all aspects and concepts assigned to the document, including
        the sub-aspects and the concepts of the aspects at any level of nesting,
        i.e. everything that the full extraction method extract_all() is to extract.

        :param document: The document to get the aspects and concepts of.
        :type document: _Document
        :param skip_processed: Whether to leave out those that are already processed,
            and what is below an aspect in which nothing was found, which there is
            no text for. Defaults to False.
        :type skip_processed: bool
        :return: The concepts of the document, followed by each aspect with its
            concepts, the aspects of a level before their sub-aspects.
        :rtype: list[_Aspect | _Concept]
        """
        instances: list[_Aspect | _Concept] = list(document.concepts)
        pending_aspects = list(document.aspects)
        while pending_aspects:
            aspect = pending_aspects.pop(0)
            instances.append(aspect)
            if skip_processed and cls._is_processed_without_text(aspect):
                continue
            instances.extend(aspect.concepts)
            pending_aspects.extend(aspect.aspects)
        if skip_processed:
            return cls._get_unprocessed_instances(instances)
        return instances

    @staticmethod
    def _find_assigned_instance(
        instance: InstanceT, assigned_instances: Sequence[InstanceT]
    ) -> InstanceT | None:
        """
        Returns the assigned aspect or concept that the given one stands for: the same
        object, or else the one with the same definition, i.e. with the same class and
        the same params (see ``_have_same_definition()``).

        A document holds copies of the aspects and concepts that it is given, and
        so does an aspect. The calling code can select what is to be extracted
        with the objects that it passed to the document, with copies of the document's
        own, or with objects created again with the same params. What was extracted for
        either of them makes no difference.

        :param instance: The aspect or concept given by the calling code.
        :type instance: _Aspect | _Concept
        :param assigned_instances: The aspects or concepts to look for it in.
        :type assigned_instances: Sequence[_Aspect] | Sequence[_Concept]
        :return: The assigned aspect or concept, or None if the given one stands for
            none of them.
        :rtype: _Aspect | _Concept | None
        :raises ValueError: If the given one is none of the assigned ones itself, and
            several of them have its definition. The names in a list are unique when
            it is assigned, but the same aspect can be a sub-aspect of several
            aspects, and an aspect or a concept can be renamed afterwards.
        """
        for assigned_instance in assigned_instances:
            if assigned_instance is instance:
                return assigned_instance
        same_instances = [
            assigned_instance
            for assigned_instance in assigned_instances
            if _have_same_definition(assigned_instance, instance)
        ]
        if len(same_instances) > 1:
            kind = "aspect" if isinstance(instance, _Aspect) else "concept"
            raise ValueError(
                f"{kind.capitalize()} `{instance.name}` is ambiguous: "
                f"{len(same_instances)} {kind}s are defined in the same way. Pass "
                f"the one that you mean itself, from the `{kind}s` of the document or "
                f"of the aspect that it belongs to."
            )
        return same_instances[0] if same_instances else None

    @classmethod
    def _get_assigned_instances(
        cls, instances: Sequence[InstanceT], assigned_instances: Sequence[InstanceT]
    ) -> list[InstanceT]:
        """
        Returns the aspects or concepts of a document, or the concepts of an aspect,
        that the given ones stand for (see ``_find_assigned_instance()``), each once,
        in the order in which they are first given.

        What is extracted is then a part of the document, and the objects of
        the calling code that are not are left as they are.

        :param instances: The aspects or concepts selected by the calling code,
            checked to stand for assigned ones.
        :type instances: Sequence[_Aspect] | Sequence[_Concept]
        :param assigned_instances: The aspects or concepts of the document, or
            the concepts of the aspect.
        :type assigned_instances: Sequence[_Aspect] | Sequence[_Concept]
        :return: The assigned aspects or concepts to extract.
        :rtype: list[_Aspect] | list[_Concept]
        """
        found_instances = [
            cls._find_assigned_instance(i, assigned_instances) for i in instances
        ]
        return _get_distinct_instances([i for i in found_instances if i is not None])

    @classmethod
    def _get_assigned_aspect(
        cls, aspect: _Aspect, document: _Document
    ) -> _Aspect | None:
        """
        Returns the aspect of the document, or the sub-aspect at any level of
        nesting, that the given one stands for (see ``_find_assigned_instance()``).

        The same aspect can be added as a sub-aspect to several aspects, whose
        copies of it have the same definition: only the document's own object tells
        which of them is meant, and any other one is rejected.

        :param aspect: The aspect or sub-aspect given by the calling code.
        :type aspect: _Aspect
        :param document: The document to look for it in.
        :type document: _Document
        :return: The document's own aspect or sub-aspect, or None if the given one
            stands for none of them.
        :rtype: _Aspect | None
        :raises ValueError: If the given one stands for several of them.
        """
        assigned_aspects = [
            instance
            for instance in cls._get_all_instances_of_document(document)
            if isinstance(instance, _Aspect)
        ]
        return cls._find_assigned_instance(aspect, assigned_aspects)

    @classmethod
    def _get_parent_aspect(cls, aspect: _Aspect, document: _Document) -> _Aspect | None:
        """
        Returns the aspect that the given one is a sub-aspect of.

        :param aspect: The aspect or sub-aspect of the document itself, not a copy.
        :type aspect: _Aspect
        :param document: The document that the aspect belongs to.
        :type document: _Document
        :return: The aspect of the document that holds the sub-aspect, or None for
            an aspect that is not a sub-aspect.
        :rtype: _Aspect | None
        """
        return next(
            (
                instance
                for instance in cls._get_all_instances_of_document(document)
                if isinstance(instance, _Aspect)
                and any(sub_aspect is aspect for sub_aspect in instance.aspects)
            ),
            None,
        )

    @staticmethod
    def _get_aspect_not_processed_msg(
        aspect: _Aspect, parent_aspect: _Aspect | None
    ) -> str:
        """
        Returns the error message for an aspect or a sub-aspect of the document
        whose concepts cannot be extracted, as it is not processed, with what
        the calling code can do about it.

        A sub-aspect is extracted together with its aspect. If the aspect is
        processed, extracting the aspects of the document does not extract
        the sub-aspect, which could not be extracted, or was added to the aspect
        afterwards. A sub-aspect of an aspect in which nothing was found is no
        error, and is not given here.

        :param aspect: The aspect or sub-aspect of the document, not processed.
        :type aspect: _Aspect
        :param parent_aspect: The aspect that it is a sub-aspect of, or None for
            an aspect that is not a sub-aspect.
        :type parent_aspect: _Aspect | None
        :return: The error message.
        :rtype: str
        """
        if parent_aspect is None or not parent_aspect._is_processed:
            return (
                f"Aspect `{aspect.name}` is not yet processed. "
                f"Use `extract_aspects_from_document` first."
            )
        return (
            f"Sub-aspect `{aspect.name}` is not yet processed, although its aspect "
            f"`{parent_aspect.name}` is: it could not be extracted, or was added to "
            f"the aspect afterwards. A sub-aspect is extracted together with its "
            f"aspect: use `extract_aspects_from_document` with the aspect in "
            f"`from_aspects` and `skip_processed=True`, which leaves the aspect as it is."
        )

    @staticmethod
    def _get_assigned_elsewhere_msg(
        instance_type: ExtractedInstanceType,
        instance: _Aspect | _Concept,
        target: _Document | _Aspect,
    ) -> str | None:
        """
        Returns the error message for an aspect or a concept given by the calling
        code that is not assigned to the document, or to the aspect, itself, but
        to an aspect further down: a sub-aspect, or a concept of an aspect or of
        a sub-aspect, which are not selected where the calling code gave them.

        :param instance_type: The type of the instance given.
        :type instance_type: ExtractedInstanceType
        :param instance: The instance that is not assigned to the target itself.
        :type instance: _Aspect | _Concept
        :param target: The document or the aspect that the instance must be
            assigned to.
        :type target: _Document | _Aspect
        :return: The error message, or None if the instance is equal to none of
            those further down.
        :rtype: str | None
        """
        target_desc = (
            f"aspect `{target.name}`" if isinstance(target, _Aspect) else "the document"
        )
        pending_aspects = list(target.aspects)
        while pending_aspects:
            aspect = pending_aspects.pop(0)
            is_sub_aspect = aspect._nesting_level > 0
            if instance_type == "aspect" and instance in aspect.aspects:
                return (
                    f"Aspect `{instance.name}` is a sub-aspect of aspect "
                    f"`{aspect.name}`. Sub-aspects cannot be selected: they are "
                    f"extracted together with their aspect, so give the aspect of "
                    f"the document that it belongs to."
                )
            if instance_type == "concept" and instance in aspect.concepts:
                if is_sub_aspect:
                    return (
                        f"Concept `{instance.name}` is a concept of sub-aspect "
                        f"`{aspect.name}`, not of {target_desc}: extract it with "
                        f"`extract_concepts_from_aspect()`, with that sub-aspect as "
                        f"`aspect`."
                    )
                return (
                    f"Concept `{instance.name}` is a concept of aspect "
                    f"`{aspect.name}`, not of {target_desc}: extract it with "
                    f"`extract_concepts_from_aspect()`."
                )
            pending_aspects.extend(aspect.aspects)
        return None

    @staticmethod
    def _get_not_assigned_msg(
        instance_type: ExtractedInstanceType,
        names: list[str],
        target: _Document | _Aspect,
    ) -> str:
        """
        Returns the error message for the aspects or concepts given by the calling
        code that are equal to none of those of the document, or of the aspect.

        :param instance_type: The type of the instances given.
        :type instance_type: ExtractedInstanceType
        :param names: The names of the instances that are not assigned.
        :type names: list[str]
        :param target: The document or the aspect that the instances must be
            assigned to.
        :type target: _Document | _Aspect
        :return: The error message.
        :rtype: str
        """
        if isinstance(target, _Aspect):
            owner, owner_kind = f"aspect `{target.name}`", "aspect"
        else:
            owner, owner_kind = "the document", "document"
        is_plural = len(names) > 1
        return (
            f"{instance_type.capitalize()}{'s' if is_plural else ''} "
            f"{', '.join(f'`{name}`' for name in names)} must be assigned to {owner}, "
            f"i.e. {'each ' if is_plural else ''}must be one of its {instance_type}s, or "
            f"have the same definition as one of them, i.e. the same parameters: get "
            f"the {owner_kind}'s own with `get_{instance_type}_by_name()`."
        )

    @staticmethod
    def _check_instances_already_processed(
        instance_type: ExtractedInstanceType,
        instances: list[_Aspect] | list[_Concept],
        overwrite_existing: bool,
    ) -> None:
        """
        Checks whether the given instances of a specified type have already been processed.

        :param instance_type: The type of instances being checked.
        :type instance_type: ExtractedInstanceType
        :param instances: A list of instances to be evaluated for processing status.
        :type instances: list[_Aspect] | list[_Concept]
        :param overwrite_existing: Specifies whether to overwrite already processed instances.
        :type overwrite_existing: bool
        :return: None
        :raises ValueError: If `overwrite_existing` is False and one or more instances
            have already been processed.
        """
        if not overwrite_existing:
            already_processed_names = []
            for i in instances:
                if i._is_processed:
                    already_processed_names.append(i.name)
            if already_processed_names:
                raise ValueError(
                    f"Some {instance_type}s have already been processed: {already_processed_names}. "
                    "Set `overwrite_existing=True` to overwrite them, or "
                    "`skip_processed=True` to leave them as they are and extract only "
                    "the others."
                )

    @staticmethod
    def _shows_additional_context(
        paragraphs: list[_Paragraph], reference_depth: ReferenceDepth
    ) -> bool:
        """
        Checks whether the prompt of an LLM that lists the given paragraphs shows
        the additional context of any of them or of their sentences, as
        the prompt templates render it: the additional context is cleaned as
        the texts are, and is shown if anything is left of it, for a paragraph
        that has text to show, and, with the "sentences" reference depth, for
        a sentence of such a paragraph that has text to show, unless it is that
        of the paragraph, e.g. inherited when the sentence was segmented, which
        is shown once, with the paragraph. The prompt then tells the LLM what
        the additional context is.

        :param paragraphs: The paragraphs that the prompt lists.
        :type paragraphs: list[_Paragraph]
        :param reference_depth: The reference depth, by which the prompt lists
            the sentences of the paragraphs, or not.
        :type reference_depth: ReferenceDepth
        :return: True if the prompt shows additional context, False otherwise.
        :rtype: bool
        """

        def is_shown(text: str | None) -> bool:
            """
            Checks whether anything is left of a text once it is cleaned for
            the prompt.
            """
            return bool(
                text
                and _clean_text_for_llm_prompt(
                    text, preserve_linebreaks=False, strip_text=True
                )
            )

        for paragraph in paragraphs:
            if not is_shown(paragraph.raw_text):
                continue
            if is_shown(paragraph.additional_context):
                return True
            if reference_depth == "sentences" and any(
                is_shown(sentence.raw_text) and is_shown(sentence.additional_context)
                for sentence in paragraph.sentences
            ):
                return True
        return False

    @staticmethod
    def _get_text_for_concept_extraction(
        source: _Document | _Aspect,
        paragraphs_chunk: list[_Paragraph],
    ) -> str:
        """
        Returns the text that concepts are extracted from, when it is sent to a model
        as a raw text, i.e. not as the paragraphs to be referenced.

        :param source: The source that the concepts are extracted from.
        :type source: _Document | _Aspect
        :param paragraphs_chunk: The paragraphs of the source to be sent in one
            call: all the paragraphs of the document or of the aspect, or a part
            of them if the source is processed in chunks.
        :type paragraphs_chunk: list[_Paragraph]
        :return: The raw text of the document, cleaned with its linebreaks preserved,
            if the document is processed as a whole; otherwise, the cleaned raw texts
            of the paragraphs, separated by a blank line.
        :rtype: str
        :raises ValueError: If the document is processed as a whole and has no text.
        """
        if isinstance(source, _Document) and len(paragraphs_chunk) == len(
            source.paragraphs
        ):
            # If the document is being processed as a whole,
            # use raw_text of the document.
            text = source.raw_text
            if text is None:
                raise ValueError("Document lacks text for concept extraction.")
            return _clean_text_for_llm_prompt(
                text,
                preserve_linebreaks=True,
                strip_text=True,
            )  # raw text of the document
        # If an aspect is being processed, or if the document is being
        # processed in chunks, use raw_text of the paragraphs.
        return "\n\n".join(
            [
                _clean_text_for_llm_prompt(
                    p.raw_text,
                    preserve_linebreaks=False,
                    strip_text=True,
                )
                for p in paragraphs_chunk
            ]
        )

    @staticmethod
    def _prepare_message_kwargs_list(
        extracted_instance_type: ExtractedInstanceType,
        source: _Document | _Aspect,
        llm: _DocumentLLM,
        instances_to_process: list[_Aspect] | list[_Concept],
        document: _Document,
        add_justifications: bool = False,
        justification_depth: JustificationDepth = "brief",
        justification_max_sents: int = 2,
        add_references: bool = False,
        reference_depth: ReferenceDepth = "paragraphs",
        modality: Modality = "text",
        max_paragraphs_to_analyze_per_call: int = 0,
        max_images_to_analyze_per_call: int = 0,
    ) -> list[dict[str, Any]]:
        """
        Prepares the list of the message kwargs required for querying an LLM to extract aspects or concepts
        from a document or its associated entities like aspects.

        Each item on the list is a kwargs dict for each extraction, based on specific context chunks.
        E.g. if the text has 60 paragraphs, and `max_paragraphs_to_analyze_per_call` is set to 15, then
        each extraction type that uses all document paragraphs as context will have 4 items of kwargs
        dicts in the list, and the context of each message will include 15 paragraphs.

        :param extracted_instance_type: A string literal indicating the type of extracted instance.
            Accepted values are "aspect" and "concept".
        :type extracted_instance_type: ExtractedInstanceType
        :param source: The input source, which can either be a `_Document` or an `_Aspect`
            instance, from which aspects or concepts are extracted.
        :type source: _Document | _Aspect
        :param llm: The LLM instance used for extraction.
        :type llm: _DocumentLLM
        :param instances_to_process: A list of instances (either `_Aspect` or `_Concept` instances)
            to process for extraction tasks.
        :type instances_to_process: list[_Aspect] | list[_Concept]
        :param document: An instance of `_Document` containing paragraphs or text or images,
            which is used to provide additional context for the extraction process.
        :type document: _Document
        :param add_justifications: A boolean flag. When set to `True`,
            justification for the extracted items is included in extraction result.
        :type add_justifications: bool
        :param justification_depth: The level of detail of justifications. Defaults to "brief".
        :type justification_depth: JustificationDepth
        :param justification_max_sents: The maximum number of sentences in a justification.
            Defaults to 2.
        :type justification_max_sents: int
        :param add_references: A boolean flag. When `True`, and if applicable,
            references aiding the extraction task are included in the extraction result.
        :type add_references: bool
        :param reference_depth: The structural depth of the references, i.e. whether to provide
            paragraphs as references or sentences as references. Defaults to "paragraphs".
            ``extracted_items`` will have values based on this parameter.
        :type reference_depth: ReferenceDepth
        :param modality: The document content the concepts are extracted from: "text", "image",
            or "multimodal" (text and/or images, whichever the document has). Relevant only for
            document-level concepts, as aspects and aspect-level concepts are always extracted
            from text. Defaults to "text".
        :type modality: Modality
        :param max_paragraphs_to_analyze_per_call: The maximum number of paragraphs to analyze in a single
            LLM call (prompt). Defaults to 0, in which case all the paragraphs are analyzed.
        :type max_paragraphs_to_analyze_per_call: int
        :param max_images_to_analyze_per_call: The maximum number of images to analyze in a single
            LLM call (prompt). Defaults to 0, in which case all the images are analyzed.
        :type max_images_to_analyze_per_call: int
        :return: A list of dictionaries containing prompt kwargs and context chunks for LLM queries.
        :rtype: list[dict[str, Any]]
        """

        # Validate source data for extraction and set the extraction level
        def validate_source_and_get_extraction_level() -> str:
            """
            Validates the source based on the extracted instance type.

            :return: A string indicating the extraction level or type.
            :rtype: str

            :raises ValueError: If the source is invalid for the given extraction type or
                required content (text, paragraphs, images) is missing.
            """

            # Aspect (document-level)
            if extracted_instance_type == "aspect":
                if not isinstance(source, _Document):
                    raise ValueError(
                        "Aspect extraction is only supported for Document sources."
                    )
                if not (source.raw_text or source.paragraphs):
                    raise ValueError(
                        "Document lacks text or paragraphs for aspect extraction."
                    )
                return "aspect_document_text"

            # Concept (document- and aspect-levels)
            if extracted_instance_type == "concept":
                # Concept (document-level)
                if isinstance(source, _Document):
                    has_text = bool(source.raw_text or source.paragraphs)
                    has_images = bool(source.images)

                    # Multimodal concepts can be extracted from text or images or both
                    if modality == "multimodal":
                        if not has_text and not has_images:
                            raise ValueError(
                                "Document lacks text/paragraphs or images for multimodal concept extraction."
                            )
                        # Multimodal concepts are flexible - they are extracted from whatever
                        # content is available, leveraging the existing text/vision paths
                        return "concept_document_multimodal"

                    # Concepts extracted from text
                    elif modality == "text":
                        if not has_text:
                            raise ValueError(
                                "Document lacks text or paragraphs for concept extraction."
                            )
                        return "concept_document_text"

                    # Concepts extracted from images
                    elif modality == "image":
                        if not has_images:
                            raise ValueError(
                                "Document lacks images to extract vision concepts from."
                            )
                        if add_references:
                            raise ValueError(
                                "References are not supported for vision concepts."
                            )
                        return "concept_document_vision"

                    raise ValueError(f"Unsupported modality: `{modality}`")

                # Concept (aspect-level)
                if isinstance(source, _Aspect):
                    return "concept_aspect_text"

            raise ValueError(
                f"Unsupported extracted item type: `{extracted_instance_type}`"
            )

        extraction_level = validate_source_and_get_extraction_level()
        message_kwargs_list = []

        # Text-based or multimodal extraction
        if extraction_level.endswith("_text") or (
            extraction_level.endswith("_multimodal")
            and isinstance(source, _Document)
            and bool(source.raw_text or source.paragraphs)
        ):
            # Safe cast: source for the other extraction level is Aspect
            paragraphs = (
                document.paragraphs
                if extraction_level
                in {
                    "aspect_document_text",
                    "concept_document_text",
                    "concept_document_multimodal",
                }
                else cast(_Aspect, source).reference_paragraphs
            )
            if not paragraphs:
                raise ValueError("Context lacks paragraphs for text-based extraction.")
            max_paras_per_call = (
                min(len(paragraphs), max_paragraphs_to_analyze_per_call)
                if max_paragraphs_to_analyze_per_call
                else len(paragraphs)
            )
            paragraphs_chunks: list[list[_Paragraph]] = _chunk_list(
                paragraphs, max_paras_per_call
            )
            logger.debug(f"Processing {max_paras_per_call} paragraphs per LLM call.")

            for paragraphs_chunk in paragraphs_chunks:
                if not paragraphs_chunk:
                    raise RuntimeError("Paragraphs chunk cannot be empty.")

                # Aspect (document-level)
                if extraction_level == "aspect_document_text":
                    prompt_kwargs = {
                        "paragraphs": paragraphs_chunk,
                        "aspects": instances_to_process,
                        "add_justifications": add_justifications,
                        "justification_depth": justification_depth,
                        "justification_max_sents": justification_max_sents,
                        # For aspects, references will be populated from extracted items automatically
                        "reference_depth": reference_depth,
                        "output_language": llm.output_language,
                        "supports_reasoning": llm._supports_reasoning,
                    }
                    if _GenericModelProcessor._shows_additional_context(
                        paragraphs_chunk, reference_depth
                    ):
                        # Add guidance that the paragraphs or sentences have additional context,
                        # such as formatting, list context, or table position.
                        prompt_kwargs["additional_context_for_paras_or_sents"] = True

                # Concept (document- and aspect-levels)
                elif extraction_level in {
                    "concept_document_text",
                    "concept_aspect_text",
                    "concept_document_multimodal",
                }:
                    prompt_kwargs = {
                        "concepts": instances_to_process,
                        "add_justifications": add_justifications,
                        "justification_depth": justification_depth,
                        "justification_max_sents": justification_max_sents,
                        "data_type": "text",
                        "add_references": add_references,
                        "reference_depth": reference_depth,
                        "output_language": llm.output_language,
                        "supports_reasoning": llm._supports_reasoning,
                    }
                    if add_references:
                        # List of document/aspect paragraphs used for concept extraction with references
                        prompt_kwargs["paragraphs"] = paragraphs_chunk
                        if _GenericModelProcessor._shows_additional_context(
                            paragraphs_chunk, reference_depth
                        ):
                            # Add guidance that the paragraphs or sentences have additional context,
                            # such as formatting, list context, or table position.
                            prompt_kwargs["additional_context_for_paras_or_sents"] = (
                                True
                            )
                    else:
                        # Raw text of document/aspect used for concept extraction
                        prompt_kwargs["text"] = (
                            _GenericModelProcessor._get_text_for_concept_extraction(
                                source=source, paragraphs_chunk=paragraphs_chunk
                            )
                        )

                else:
                    raise ValueError(
                        f"Unsupported extraction level for text-based extraction: `{extraction_level}`"
                    )

                message_kwargs = {
                    "prompt_kwargs": prompt_kwargs,
                    "paragraphs_chunk": paragraphs_chunk,
                    "references_apply": add_references,
                }
                message_kwargs_list.append(message_kwargs)

        # Images-based or multimodal extraction
        if extraction_level.endswith("_vision") or (
            extraction_level.endswith("_multimodal")
            and isinstance(source, _Document)
            and bool(source.images)
        ):
            # Safe cast: source for extracting data from images is always a _Document
            source = cast(_Document, source)
            max_images_per_call = (
                min(len(source.images), max_images_to_analyze_per_call)
                if max_images_to_analyze_per_call
                else len(source.images)
            )
            images_chunks = _chunk_list(source.images, max_images_per_call)
            logger.debug(f"Processing {max_images_per_call} images per LLM call.")

            for images_chunk in images_chunks:
                if not images_chunk:
                    raise RuntimeError("Images chunk cannot be empty.")

                # Concept (from images)
                if extraction_level == "concept_document_vision" or (
                    extraction_level == "concept_document_multimodal"
                ):
                    prompt_kwargs = {
                        "concepts": instances_to_process,
                        "add_justifications": add_justifications,
                        "justification_depth": justification_depth,
                        "justification_max_sents": justification_max_sents,
                        "data_type": "image",
                        "output_language": llm.output_language,
                        "supports_reasoning": llm._supports_reasoning,
                    }
                    message_kwargs = {
                        "prompt_kwargs": prompt_kwargs,
                        "images": images_chunk,
                        "references_apply": False,
                        # references are not supported for vision concepts,
                        # and will not be added for multimodal concepts when extracting
                        # from images only
                    }

                else:
                    raise ValueError(
                        f"Unsupported extraction level for vision/multimodal extraction: "
                        f"`{extraction_level}`"
                    )

                message_kwargs_list.append(message_kwargs)

        return message_kwargs_list

    async def _extract_items_from_instances(
        self,
        extracted_item_type: ExtractedInstanceType,
        source: _Document | _Aspect,
        llm: _DocumentModel,
        instances_to_process: list[_Aspect] | list[_Concept],
        document: _Document,
        overwrite_existing: bool = False,
        add_justifications: bool = False,
        justification_depth: JustificationDepth = "brief",
        justification_max_sents: int = 2,
        add_references: bool = False,
        reference_depth: ReferenceDepth = "paragraphs",
        modality: Modality = "text",
        max_paragraphs_to_analyze_per_call: int = 0,
        max_images_to_analyze_per_call: int = 0,
        num_retries_failed_request: int = 3,
        max_retries_failed_request: int = 0,
        async_limiter: AsyncLimiter | None = None,
        raise_exception_on_extraction_error: bool = True,
        has_fallback_pending: bool = False,
        unrecorded_usage: list[_ModelUsage] | None = None,
        partial_extraction: _PartialExtraction | None = None,
    ) -> tuple[list[_Aspect] | list[_Concept] | None, _ModelUsage]:
        """
        Extracts items from either aspects or concepts using a specified model.
        This unified method handles extraction from both documents and aspects,
        supporting both text and images as the content to extract from.

        The method is the single entry point of the extraction with a model of
        any kind. After the checks that apply to any model, the extraction with
        a decision model is passed to the implementation of that model, which
        returns the result under the same contract, while the extraction with
        an LLM is performed here.

        :param extracted_item_type: Type of the item(s) being extracted ("aspect" or "concept")
        :type extracted_item_type: ExtractedInstanceType
        :param source: The source to extract from (_Document or _Aspect)
        :type source: _Document | _Aspect
        :param llm: The model used for extraction: an LLM or a decision model
        :type llm: _DocumentModel
        :param instances_to_process: List of aspects or concepts to process
        :type instances_to_process: list[_Aspect] | list[_Concept]
        :param document: The document containing the source.
        :type document: _Document | None
        :param add_justifications: Whether to include justification for extracted items.
            Defaults to False.
        :type add_justifications: bool
        :param justification_depth: The level of detail of justifications. Defaults to "brief".
        :type justification_depth: JustificationDepth
        :param justification_max_sents: The maximum number of sentences in a justification.
            Defaults to 2.
        :type justification_max_sents: int
        :param add_references: Whether to include references for extracted items.
            Defaults to False.
        :type add_references: bool
        :param reference_depth: The structural depth of the references, i.e. whether to provide
            paragraphs as references or sentences as references. Defaults to "paragraphs".
            ``extracted_items`` will have values based on this parameter.
        :type reference_depth: ReferenceDepth
        :param modality: The document content the concepts are extracted from: "text", "image",
            or "multimodal" (text and/or images, whichever the document has). Relevant only for
            document-level concepts, as aspects and aspect-level concepts are always extracted
            from text. Defaults to "text".
        :type modality: Modality
        :param max_paragraphs_to_analyze_per_call: The maximum number of paragraphs to analyze in a single
            LLM call (prompt), or whose text is sent to a decision model in one request for concepts.
            Defaults to 0, in which case all the paragraphs are analyzed.
        :type max_paragraphs_to_analyze_per_call: int
        :param max_images_to_analyze_per_call: The maximum number of images to analyze in a single
            LLM call (prompt). Defaults to 0, in which case all the images are analyzed.
        :type max_images_to_analyze_per_call: int
        :param num_retries_failed_request: Optional number of retries when model request fails. Defaults to 3.
        :type num_retries_failed_request: int
        :param max_retries_failed_request: Specific to certain provider APIs (e.g. OpenAI). Optional number of
            retries when LLM request fails. Defaults to 0.
        :type max_retries_failed_request: int
        :param async_limiter: An optional aiolimiter.AsyncLimiter instance that controls the frequency of
            async model API requests, when concurrency is enabled for certain tasks. If not provided,
            such requests will be sent synchronously.
        :type async_limiter: AsyncLimiter | None
        :param raise_exception_on_extraction_error: Whether to raise an exception if the extraction fails
            due to invalid data returned by a model or an error in the model API. If False, a warning is
            logged instead: the instances of the call that failed get no items, and the
            others are extracted. Defaults to True.
        :type raise_exception_on_extraction_error: bool, optional
        :param has_fallback_pending: Whether a fallback model will be tried if the call to the
            specified model fails. If True, a model API error is logged without being raised or
            warned about, as it is not final. The same applies to a response cut off at
            the max output tokens. Defaults to False.
        :type has_fallback_pending: bool
        :param unrecorded_usage: An optional list for the calling code to read if an error
            is raised, in which case no usage is returned. It has the usage of the response
            of an LLM that is being processed, i.e. the usage that the usage and cost of
            the LLM are not updated with yet, and is empty otherwise. If an error other
            than a model API error is raised, the calling code is to update the usage and
            cost of the LLM with the usage on the list, which would be lost otherwise.
            A model API error is raised when they are already updated. The list stays
            empty for a decision model, which updates its usage and cost itself before
            any error is raised.
        :type unrecorded_usage: list[_ModelUsage] | None
        :param partial_extraction: An optional state for a call that an LLM makes
            in several requests, i.e. whose content is sent in parts. The call keeps
            in it what is extracted from the parts that are answered with valid data.
            If the same state is given when the call is made again, for invalid
            data returned for one of the parts, the call is continued from that
            part: the parts before it are not sent again. For a decision model,
            it keeps the answers of the requests whose answers were usable, which
            are not sent again either (see ``_PartialExtraction``).
        :type partial_extraction: _PartialExtraction | None

        :return: A tuple containing:
            (0) List of processed instances with extracted items, or None if model processing fails
            (1) _ModelUsage instance with the model usage information that the usage and
                cost of the LLM are yet to be updated with, i.e. with the usage of
                the last LLM call made. If the context is processed in several LLM calls,
                the usage and cost of the LLM are updated with each of the previous calls
                before the next one is made.
        :rtype: tuple[list[_Aspect] | list[_Concept] | None, _ModelUsage]
        """

        def validate_image_or_multimodal_extraction(
            extracted_item_type: ExtractedInstanceType,
            modality: Modality,
            source: _Document | _Aspect,
            add_references: bool,
        ) -> None:
            """
            Validates usage constraints for the extraction from images, i.e. for
            the "image" and "multimodal" modalities.

            - For the "image" and "multimodal" modalities, only document-level concept
              extraction is allowed.
            - Raises ValueError when attempting aspect extraction, or concept extraction
              from an Aspect, with the "image" or "multimodal" modality.
            - For concept extraction with ``add_references=True``:
              - "multimodal": references are permitted only when the Document has text.
                Emits warnings when both text and images are present (references will be
                added only for text) or when text is absent (no references will be added).
              - "image": references are not supported and a ValueError is raised.

            :param extracted_item_type: Target extraction type ("aspect" or "concept").
            :type extracted_item_type: ExtractedInstanceType
            :param modality: The document content to extract from.
            :type modality: Modality
            :param source: The extraction source (Document or Aspect).
            :type source: _Document | _Aspect
            :param add_references: Whether to add references for extracted concepts.
            :type add_references: bool
            :return: None
            :rtype: None
            """

            if modality != "text":
                # Image/multimodal extraction: only document-level concept extraction is valid
                if extracted_item_type == "aspect" or (
                    extracted_item_type == "concept" and isinstance(source, _Aspect)
                ):
                    raise ValueError(
                        "Extraction from images is supported only for document-level "
                        "concepts, i.e. the `image` and `multimodal` modalities cannot be "
                        "used for aspects and aspect-level concepts."
                    )
                if extracted_item_type == "concept" and add_references:
                    # Allow references for multimodal only when text is present
                    if modality == "multimodal":
                        has_text = isinstance(source, _Document) and bool(
                            source.raw_text or source.paragraphs
                        )
                        has_images = isinstance(source, _Document) and bool(
                            source.images
                        )
                        if has_text and has_images:
                            _warn_from_caller_code(
                                "For multimodal concepts, references will only be added "
                                "when extracting from text. When extracting from images, "
                                "references will not be added, as there is no text content "
                                "to reference."
                            )
                        elif has_images and not has_text:
                            _warn_from_caller_code(
                                "References will not be added for multimodal concepts "
                                "when extracting from images only, as there is no text "
                                "content to reference."
                            )
                    else:
                        # Vision-only concepts never support references
                        raise ValueError(
                            "References are not supported for vision concepts."
                        )

        def validate_aspect_for_concept_extraction(
            extracted_item_type: ExtractedInstanceType,
            source: _Document | _Aspect,
        ) -> None:
            """
            If extracting concepts from an Aspect, validates that the aspect's extracted items have
            references.

            :param extracted_item_type: Target extraction type ("aspect" or "concept").
            :type extracted_item_type: ExtractedInstanceType
            :param source: The extraction source (Document or Aspect).
            :type source: _Document | _Aspect
            :return: None
            :rtype: None
            :raises ValueError: If the aspect has extracted items but no references.
            """

            if (
                extracted_item_type == "concept"
                and isinstance(source, _Aspect)
                and (
                    source.extracted_items
                    and (
                        not source.reference_paragraphs
                        or (
                            source.reference_depth
                            == "sentences"  # aspects do not have "add_references" attr
                            and not all(
                                p.sentences for p in source.reference_paragraphs
                            )
                        )
                    )
                )
            ):
                raise ValueError(
                    f"Aspect `{source.name}` has extracted items but no references"
                )

        # Perform validations
        self._check_source_in_document(source=source, document=document)
        validate_image_or_multimodal_extraction(
            extracted_item_type=extracted_item_type,
            modality=modality,
            source=source,
            add_references=add_references,
        )
        validate_aspect_for_concept_extraction(
            extracted_item_type=extracted_item_type, source=source
        )

        # Skip processing if the aspect context is empty for aspect concept extraction
        if (
            extracted_item_type == "concept"
            and isinstance(source, _Aspect)
            and not source.extracted_items
        ):
            logger.info(
                f"Aspect `{source.name}` does not have any extracted items to extract concepts from"
            )
            return [], _ModelUsage()

        # Handle empty instances list
        if not instances_to_process:
            logger.info(
                f"No {extracted_item_type}s to process with {llm._kind_name} "
                f"`{llm.model}`"
            )
            return [], _ModelUsage()

        # A decision model is sent no prompt: it answers typed questions on the text
        # of the source, i.e. it builds its requests and the items from its answers
        # itself. The checks of the source above apply to a model of any kind.
        # Imported here, as the module that defines decision models imports this module.
        from contextgem.internal.base.decision_models import _DocumentDecisionModel

        if isinstance(llm, _DocumentDecisionModel):
            return await llm._extract_items_from_decisions(
                extracted_item_type=extracted_item_type,
                source=source,
                instances_to_process=instances_to_process,
                document=document,
                overwrite_existing=overwrite_existing,
                max_paragraphs_to_analyze_per_call=max_paragraphs_to_analyze_per_call,
                num_retries_failed_request=num_retries_failed_request,
                async_limiter=async_limiter,
                raise_exception_on_extraction_error=raise_exception_on_extraction_error,
                has_fallback_pending=has_fallback_pending,
                answers_cache=(
                    partial_extraction.decision_answers
                    if partial_extraction is not None
                    else None
                ),
            )

        # Safe cast: a model that is not a decision model is an LLM
        llm = cast("_DocumentLLM", llm)

        # Prepare message kwargs list based on extraction params
        message_kwargs_list = self._prepare_message_kwargs_list(
            extracted_instance_type=extracted_item_type,
            source=source,
            llm=llm,
            instances_to_process=instances_to_process,
            document=document,
            add_justifications=add_justifications,
            justification_depth=justification_depth,
            justification_max_sents=justification_max_sents,
            add_references=add_references,
            reference_depth=reference_depth,
            modality=modality,
            max_paragraphs_to_analyze_per_call=max_paragraphs_to_analyze_per_call,
            max_images_to_analyze_per_call=max_images_to_analyze_per_call,
        )

        all_usage_data: _ModelUsage | None = None
        if unrecorded_usage is None:
            unrecorded_usage = []
        if partial_extraction is None:
            partial_extraction = _PartialExtraction()
        # The items gathered for each aspect or concept, and the paragraphs, or
        # the sentences, that are already extracted for each aspect, by their unique
        # IDs: the LLM is instructed to list each ID once, and one that it lists
        # more than once for an aspect gives one item. If the call is made again,
        # these are what the call extracted before from the parts of the content
        # that were answered with valid data.
        sources_mapper, aspect_reference_ids = partial_extraction.load()
        instances_enumerated = dict(enumerate(instances_to_process))
        # What is not extracted if one of the requests fails: also what the parts
        # of the content already answered gave is not used then
        failed_instances_msg = _get_failed_instances_msg(
            extracted_item_type, instances_to_process
        )

        # Each item on the list is a message kwargs dict for each extraction, based on specific context chunks.
        for idx, message_kwargs in enumerate(message_kwargs_list):
            if idx < partial_extraction.n_parts_processed:
                # The call is made again, for invalid data returned for a later
                # chunk: this chunk was answered with valid data, and is not sent again
                logger.debug(
                    f"Skipping messages chunk {idx + 1}/{len(message_kwargs_list)}, "
                    f"which is already processed"
                )
                continue
            # The chunks before this one are processed: what they gave is kept,
            # for the call to be continued from this chunk if it is made again
            partial_extraction.save(idx, sources_mapper, aspect_reference_ids)
            logger.debug(
                f"Processing messages chunk {idx + 1}/{len(message_kwargs_list)}"
            )

            # Safe cast: message_kwargs is always a dict
            message_kwargs = cast(dict, message_kwargs)

            # Extract prompt_kwargs and remove it from message_kwargs
            # Safe cast: prompt_kwargs key always contains a dict
            prompt_kwargs = cast(dict, message_kwargs.pop("prompt_kwargs"))
            prompt_kwargs["strict_structured_output"] = llm.strict_structured_output
            prompt_kwargs["structured_output_prefix"] = (
                '{"items": [' if llm.strict_structured_output else "["
            )
            prompt_kwargs["structured_output_suffix"] = (
                "]}" if llm.strict_structured_output else "]"
            )

            # Extract paragraphs and remove them from message_kwargs
            # Safe cast: "paragraphs_chunk" key, when present, always contains list[_Paragraph]
            paragraphs_chunk = cast(
                list["_Paragraph"] | None, message_kwargs.pop("paragraphs_chunk", None)
            )
            if paragraphs_chunk is not None:
                paragraphs_enumerated = dict(enumerate(paragraphs_chunk))
            else:
                paragraphs_enumerated = {}

            # Safe cast: references_apply key always contains a bool
            # Use `references_apply` instead of `add_references` since we may have the
            # `add_references` param set to True but for multimodal data extraction
            # such references only apply when text is present.
            references_apply = cast(bool, message_kwargs.pop("references_apply"))

            # Skip instances that have a single occurrence and already have extracted items
            discarded_instances = []
            if extracted_item_type == "concept":
                filtered_instances_to_process = []
                for i in instances_to_process:
                    i_in_source_mapper = sources_mapper.get(i.unique_id)
                    if (
                        i_in_source_mapper
                        # Safe cast: i is always a Concept because extracted_item_type is "concept"
                        and cast(_Concept, i).singular_occurrence
                        and i_in_source_mapper["extracted_items"]
                    ):
                        discarded_instances.append(i)
                        logger.debug(
                            f"Skipping {extracted_item_type} `{i.name}` because it has "
                            "singular occurrence enforced and already has extracted items"
                        )
                        continue
                    filtered_instances_to_process.append(i)
                if not filtered_instances_to_process:
                    logger.debug(
                        f"No {extracted_item_type}s left to process with LLM `{llm.model}`"
                    )
                    continue
                # Do not include instances with a single occurrence that already have extracted items
                # in the prompt kwargs
                prompt_kwargs["concepts"] = filtered_instances_to_process
                logger.debug(
                    f"Total {extracted_item_type}s discarded: {len(discarded_instances)}"
                )
                # Re-enumerate the new instances to process, to match them against the indices in LLM responses
                instances_enumerated = dict(enumerate(filtered_instances_to_process))
                # Do not overwrite instances_to_process as we need to return all of the originally passed instances
                # even if they are discarded during one of the loop iterations

            # Construct a prompt from the message kwargs
            if extracted_item_type == "aspect":
                rendered_prompt = llm._extract_aspect_items_prompt.render(
                    **prompt_kwargs
                )
            elif extracted_item_type == "concept":
                rendered_prompt = llm._extract_concept_items_prompt.render(
                    **prompt_kwargs
                )
            else:
                raise ValueError(
                    f"Unsupported extracted item type: `{extracted_item_type}`"
                )

            # Build messages to send (system + user, with optional images)
            images: list[_Image] | None = message_kwargs.pop("images", None)
            messages: list[_Message] = []
            system_msg = llm._check_and_build_system_message()
            if system_msg is not None:
                messages.append(system_msg)
            messages.append(
                llm._build_user_message(message_text=rendered_prompt, images=images)
            )

            # Initialize the model call object to pass to the LLM query method
            model_call_obj = _ModelCall(
                prompt_kwargs=prompt_kwargs,
                prompt=rendered_prompt,
            )

            response_format = None
            if llm.strict_structured_output:
                response_format = _build_strict_extraction_response_format(
                    extracted_item_type=extracted_item_type,
                    concepts=(
                        cast(list[_Concept], prompt_kwargs.get("concepts", []))
                        if extracted_item_type == "concept"
                        else []
                    ),
                    identifiers=[
                        f"{'A' if extracted_item_type == 'aspect' else 'C'}{index}"
                        for index, _ in enumerate(
                            prompt_kwargs.get(
                                "aspects"
                                if extracted_item_type == "aspect"
                                else "concepts",
                                [],
                            )
                        )
                    ],
                    add_justifications=add_justifications,
                    add_references=references_apply,
                    reference_depth=reference_depth,
                )

            # Update the usage and cost of the LLM with the calls made for the previous
            # chunks before the next call. No usage data is returned if an exception is
            # raised later on, i.e. the usage of these calls would be lost otherwise.
            if all_usage_data is not None:
                # The usage is recorded also if the update raises an error, i.e. is
                # not left for the calling code to record again (see
                # `_update_usage_and_cost`)
                recorded_usage = all_usage_data
                all_usage_data = None
                unrecorded_usage.clear()
                await llm._update_usage_and_cost((None, recorded_usage))

            # Query LLM, process and validate results
            query_kwargs: dict[str, Any] = {
                "messages": messages,
                "model_call_obj": model_call_obj,
                "num_retries_failed_request": num_retries_failed_request,
                "max_retries_failed_request": max_retries_failed_request,
                "async_limiter": async_limiter,
                "raise_exception_on_model_api_error": raise_exception_on_extraction_error,
                "has_fallback_pending": has_fallback_pending,
                "failed_instances_msg": f" {failed_instances_msg}",
            }
            if response_format is not None:
                query_kwargs["response_format"] = response_format
            extracted_data, usage_data = await llm._query_llm(**query_kwargs)
            # The usage of the response is kept for the calling code as well, which
            # updates the usage and cost of the LLM with it if an exception is raised
            # while the response is processed, or before the next call is made
            unrecorded_usage.append(usage_data)
            all_usage_data = usage_data
            if _model_call_result_is_api_failure((extracted_data, usage_data)):
                # The LLM returned nothing: its API request failed, or was not
                # sent, as the prompt exceeds its context window. This is reported
                # by the LLM when it occurs (see `_query_llm`), and is returned as
                # a result only when it is not final, i.e. a fallback model is yet
                # to be tried, or when a warning is logged for it instead of
                # an exception. There is no response to process, and the failure
                # is not to be reported as invalid data returned by the LLM as well.
                return None, all_usage_data
            if model_call_obj._refusal is not None:
                # The LLM or its provider declined to answer, also by blocking
                # the request or its answer. The answer is not used, also if it is
                # valid JSON.
                # As for invalid data, the call is made again, as the verdict can
                # differ on another request, and then with the fallback models; the
                # refusal is raised (or warned about) if none of them answers.
                logger.error(
                    _get_model_refusal_msg(
                        kind_name=llm._kind_name,
                        model=llm.model,
                        refusal=model_call_obj._refusal,
                    )
                    + f" {extracted_item_type.capitalize()}s of the call: "
                    + f"{[instance.name for instance in instances_to_process]}"
                )
                return None, all_usage_data
            parsed_data = _parse_llm_output_as_json(
                _remove_thinking_content_from_llm_output(extracted_data)
            )
            # Whether the output is JSON, but not the object of a strict response
            # format, e.g. the array that the object holds
            is_not_strict_object = False
            if llm.strict_structured_output:
                unwrapped_data = _unwrap_strict_extraction_response(parsed_data)
                is_not_strict_object = (
                    parsed_data is not None and unwrapped_data is None
                )
                parsed_data = unwrapped_data
            if parsed_data is None and model_call_obj._output_truncated:
                # A response cut off at the max output tokens is not a valid JSON
                # as a rule. It is reported as cut off below, and not as a JSON
                # that failed the validation as well.
                extracted_data = None
            elif is_not_strict_object:
                _report_unusable_llm_answer(
                    llm.model,
                    all_usage_data,
                    "LLM output does not match the answer format: it is not a JSON "
                    "object whose only key is `items`, with the array of the answers",
                )
                extracted_data = None
            else:
                extracted_data = _validate_parsed_llm_output(
                    parsed_json=parsed_data,
                    extracted_item_type=extracted_item_type,
                    justification_provided=add_justifications,
                    references_provided=references_apply,
                    reference_depth=reference_depth,
                    model=llm.model,
                    usage=all_usage_data,
                )
            if extracted_data is None:
                if model_call_obj._output_truncated:
                    # The response was cut off at the max output tokens, i.e. the same
                    # request to the same LLM would be cut off again. As a failed LLM
                    # API request, it is not requested again, and is not final while
                    # a fallback model, e.g. an LLM with a higher limit, is yet to be
                    # tried.
                    error_msg = (
                        f"{llm._get_output_truncated_msg()} "
                        f"To get less output per LLM call, consider setting "
                        f"`max_items_per_call`, `max_paragraphs_to_analyze_per_call` "
                        f"(for text) or `max_images_to_analyze_per_call` (for images). "
                        f"See the optimization guide for long documents: "
                        f"https://contextgem.shcherbak.ai/optimizations/optimization_long_docs/"
                    )
                    logger.error(error_msg)
                    if has_fallback_pending:
                        # The fallback model that is tried next is not
                        # necessarily an LLM
                        logger.info("The call will be retried with a fallback model.")
                    elif raise_exception_on_extraction_error:
                        # As above, not left for the calling code to record again
                        unrecorded_usage.clear()
                        await llm._update_usage_and_cost((None, all_usage_data))
                        raise ModelAPIError(error_msg, model=llm.model)
                    else:
                        # The call fails without an exception, as other failed
                        # calls do
                        logger.warning(
                            f"{error_msg} {failed_instances_msg}. "
                            f"If you want to raise an exception instead, "
                            f"set `raise_exception_on_extraction_error` to True."
                        )
                else:
                    logger.error(
                        f"LLM returned invalid data for {extracted_item_type}s"
                    )
                return None, all_usage_data

            # The unique IDs of the aspects or concepts that the output has an entry
            # for, which it must have for each of the prompt
            listed_instance_ids: set[str] = set()

            # Aspect (document-level)
            if extracted_item_type == "aspect":
                for aspect_dict in extracted_data:
                    try:
                        relevant_aspect = instances_enumerated[
                            _get_position_from_prompt_id(
                                aspect_dict["aspect_id"], "A", len(instances_enumerated)
                            )
                        ]
                    except ValueError as e:
                        _report_unusable_llm_answer(
                            llm.model,
                            all_usage_data,
                            "Aspect ID returned by LLM is invalid",
                            e,
                        )
                        return None, all_usage_data
                    listed_instance_ids.add(relevant_aspect.unique_id)
                    self._check_instances_already_processed(
                        instance_type=extracted_item_type,
                        # Safe cast: relevant_aspect is always an _Aspect instance
                        # because extracted_item_type is "aspect"
                        instances=[cast(_Aspect, relevant_aspect)],
                        overwrite_existing=overwrite_existing,
                    )
                    if relevant_aspect.unique_id not in sources_mapper:
                        sources_mapper[relevant_aspect.unique_id] = {
                            "source": relevant_aspect,
                            "extracted_items": [],
                        }
                    extracted_reference_ids = aspect_reference_ids.setdefault(
                        relevant_aspect.unique_id, set()
                    )
                    if add_justifications or reference_depth == "sentences":
                        # References are automatically included for aspects, as paragraphs/sents'
                        # texts are the values of extracted items for the aspects
                        try:
                            for para_dict in aspect_dict["paragraphs"]:
                                para_dict["paragraph_id"] = (
                                    _get_position_from_prompt_id(
                                        para_dict["paragraph_id"],
                                        "P",
                                        len(paragraphs_enumerated),
                                    )
                                )
                        except ValueError as e:
                            _report_unusable_llm_answer(
                                llm.model,
                                all_usage_data,
                                f"Paragraph ID returned by LLM for aspect "
                                f"`{relevant_aspect.name}` is invalid",
                                e,
                            )
                            return None, all_usage_data
                        for para_dict in sorted(
                            aspect_dict["paragraphs"],
                            key=lambda x: x["paragraph_id"],
                        ):
                            para_id = para_dict["paragraph_id"]
                            ref_para = paragraphs_enumerated[para_id]
                            # Reference depth - sentence
                            # Each extracted item will have the reference sentence text as value,
                            # reference paragraph in the list of reference paragraphs, and reference sentence
                            # in the list of reference sentences
                            if reference_depth == "sentences":
                                para_sents_enumerated = dict(
                                    enumerate(ref_para.sentences)
                                )
                                try:
                                    for sent_dict in para_dict["sentences"]:
                                        sent_dict["sentence_id"] = (
                                            _get_sentence_position_from_prompt_id(
                                                sent_dict["sentence_id"],
                                                para_id,
                                                len(para_sents_enumerated),
                                            )
                                        )
                                except ValueError as e:
                                    _report_unusable_llm_answer(
                                        llm.model,
                                        all_usage_data,
                                        f"Sentence ID returned by LLM for aspect "
                                        f"`{relevant_aspect.name}` is invalid",
                                        e,
                                    )
                                    return None, all_usage_data
                                for sent_dict in sorted(
                                    para_dict["sentences"],
                                    key=lambda x: x["sentence_id"],
                                ):
                                    ref_sent = para_sents_enumerated[
                                        sent_dict["sentence_id"]
                                    ]
                                    if ref_sent.unique_id in extracted_reference_ids:
                                        # The sentence is listed more than once
                                        continue
                                    extracted_reference_ids.add(ref_sent.unique_id)
                                    extracted_item_kwargs = {
                                        "value": ref_sent.raw_text,
                                        # A copy of the custom data of the sentence,
                                        # whose nested values the item does not share
                                        "custom_data": deepcopy(ref_sent.custom_data),
                                    }
                                    if add_justifications:
                                        extracted_item_kwargs["justification"] = (
                                            sent_dict["justification"]
                                        )
                                    extracted_item = _StringItem(
                                        **extracted_item_kwargs  # ty: ignore[invalid-argument-type]
                                    )
                                    extracted_item.reference_paragraphs = [ref_para]
                                    extracted_item.reference_sentences = [ref_sent]
                                    # Safe cast: "extracted_items" key always contains a list
                                    cast(
                                        list,
                                        sources_mapper[relevant_aspect.unique_id][
                                            "extracted_items"
                                        ],
                                    ).append(extracted_item)
                            # Reference depth - paragraph
                            # Each extracted item will have the reference paragraph text as value,
                            # reference paragraph in the list of reference paragraphs, and no reference sentences
                            else:
                                if ref_para.unique_id in extracted_reference_ids:
                                    # The paragraph is listed more than once
                                    continue
                                extracted_reference_ids.add(ref_para.unique_id)
                                extracted_item = _StringItem(
                                    value=ref_para.raw_text,
                                    justification=para_dict["justification"],
                                    # A copy of the custom data of the paragraph, whose
                                    # nested values the item does not share
                                    custom_data=deepcopy(ref_para.custom_data),
                                )
                                extracted_item.reference_paragraphs = [ref_para]
                                # Safe cast: "extracted_items" key always contains a list
                                cast(
                                    list,
                                    sources_mapper[relevant_aspect.unique_id][
                                        "extracted_items"
                                    ],
                                ).append(extracted_item)
                    else:
                        # Reference depth - paragraph
                        # Each extracted item will have the reference paragraph text as value,
                        # reference paragraph in the list of reference paragraphs, and no reference sentences
                        try:
                            aspect_dict["paragraph_ids"] = [
                                _get_position_from_prompt_id(
                                    para_id, "P", len(paragraphs_enumerated)
                                )
                                for para_id in aspect_dict["paragraph_ids"]
                            ]
                        except ValueError as e:
                            _report_unusable_llm_answer(
                                llm.model,
                                all_usage_data,
                                f"Paragraph ID returned by LLM for aspect "
                                f"`{relevant_aspect.name}` is invalid",
                                e,
                            )
                            return None, all_usage_data
                        for para_id in sorted(aspect_dict["paragraph_ids"]):
                            ref_para = paragraphs_enumerated[para_id]
                            if ref_para.unique_id in extracted_reference_ids:
                                # The paragraph is listed more than once
                                continue
                            extracted_reference_ids.add(ref_para.unique_id)
                            extracted_item = _StringItem(
                                value=ref_para.raw_text,
                                # A copy of the custom data of the paragraph, whose
                                # nested values the item does not share
                                custom_data=deepcopy(ref_para.custom_data),
                            )
                            extracted_item.reference_paragraphs = [ref_para]
                            # Safe cast: "extracted_items" key always contains a list
                            cast(
                                list,
                                sources_mapper[relevant_aspect.unique_id][
                                    "extracted_items"
                                ],
                            ).append(extracted_item)

            # Concept (document- and aspect-levels)
            elif extracted_item_type == "concept":
                for concept_dict in extracted_data:
                    try:
                        relevant_concept = instances_enumerated[
                            _get_position_from_prompt_id(
                                concept_dict["concept_id"],
                                "C",
                                len(instances_enumerated),
                            )
                        ]
                    except ValueError as e:
                        _report_unusable_llm_answer(
                            llm.model,
                            all_usage_data,
                            "Concept ID returned by LLM is invalid",
                            e,
                        )
                        return None, all_usage_data
                    listed_instance_ids.add(relevant_concept.unique_id)
                    self._check_instances_already_processed(
                        instance_type=extracted_item_type,
                        # Safe cast: relevant_concept is always a _Concept
                        # because extracted_item_type is "concept"
                        instances=[cast(_Concept, relevant_concept)],
                        overwrite_existing=overwrite_existing,
                    )
                    if relevant_concept.unique_id not in sources_mapper:
                        sources_mapper[relevant_concept.unique_id] = {
                            "source": relevant_concept,
                            "extracted_items": [],
                        }

                    if add_justifications or references_apply:
                        for i in concept_dict["extracted_items"]:
                            # Process the item value with a custom function on the concept
                            try:
                                # Safe cast: relevant_concept is always a _Concept
                                # because extracted_item_type is "concept"
                                i["value"] = cast(
                                    _Concept, relevant_concept
                                )._process_item_value(i["value"])
                            except ValueError as e:
                                _report_unusable_llm_answer(
                                    llm.model,
                                    all_usage_data,
                                    f"Error processing extracted item value of "
                                    f"concept `{relevant_concept.name}`",
                                    e,
                                    _strict_value_type(
                                        cast(_Concept, relevant_concept)
                                    ),
                                )
                                return None, all_usage_data
                            concept_extracted_item_kwargs: dict[str, Any] = {
                                "value": i["value"]
                            }
                            if add_justifications:
                                concept_extracted_item_kwargs["justification"] = i[
                                    "justification"
                                ]
                            if references_apply:
                                concept_extracted_item_kwargs[
                                    "reference_paragraphs"
                                ] = []
                                concept_extracted_item_kwargs[
                                    "reference_sentences"
                                ] = []
                                # The paragraphs and the sentences that the item
                                # already references, by their unique IDs, which
                                # is what the references are validated by
                                item_paragraph_ids: set[str] = set()
                                item_sentence_ids: set[str] = set()
                                # Reference depth - sentence
                                # Each extracted item will have reference paragraph in the list of
                                # reference paragraphs, and reference sentence in the list of reference sentences
                                if reference_depth == "sentences":
                                    reference_paragraphs_list = i[
                                        "reference_paragraphs"
                                    ]
                                    for para_dict in reference_paragraphs_list:
                                        try:
                                            para_id = _get_position_from_prompt_id(
                                                para_dict["reference_paragraph_id"],
                                                "P",
                                                len(paragraphs_enumerated),
                                            )
                                        except ValueError as e:
                                            _report_unusable_llm_answer(
                                                llm.model,
                                                all_usage_data,
                                                f"Reference paragraph ID returned by "
                                                f"LLM for concept "
                                                f"`{relevant_concept.name}` is "
                                                f"invalid",
                                                e,
                                            )
                                            return None, all_usage_data
                                        para_dict["reference_paragraph_id"] = para_id
                                        n_sents = len(
                                            paragraphs_enumerated[para_id].sentences
                                        )
                                        try:
                                            para_dict["reference_sentence_ids"] = [
                                                _get_sentence_position_from_prompt_id(
                                                    sentence_id, para_id, n_sents
                                                )
                                                for sentence_id in para_dict[
                                                    "reference_sentence_ids"
                                                ]
                                            ]
                                        except ValueError as e:
                                            _report_unusable_llm_answer(
                                                llm.model,
                                                all_usage_data,
                                                f"Reference sentence ID returned by "
                                                f"LLM for concept "
                                                f"`{relevant_concept.name}` is "
                                                f"invalid",
                                                e,
                                            )
                                            return None, all_usage_data
                                    reference_paragraphs_list = sorted(
                                        reference_paragraphs_list,
                                        key=lambda x: x["reference_paragraph_id"],
                                    )
                                # Reference depth - paragraph
                                # Each extracted item will have reference paragraph in the list of
                                # reference paragraphs, and no reference sentences
                                else:
                                    try:
                                        reference_paragraphs_list = sorted(
                                            [
                                                _get_position_from_prompt_id(
                                                    para_id,
                                                    "P",
                                                    len(paragraphs_enumerated),
                                                )
                                                for para_id in i[
                                                    "reference_paragraph_ids"
                                                ]
                                            ]
                                        )
                                    except ValueError as e:
                                        _report_unusable_llm_answer(
                                            llm.model,
                                            all_usage_data,
                                            f"Reference paragraph ID returned by LLM "
                                            f"for concept `{relevant_concept.name}` "
                                            f"is invalid",
                                            e,
                                        )
                                        return None, all_usage_data
                                # Reference depth - paragraph or sentence
                                for para_obj_or_id in reference_paragraphs_list:
                                    if reference_depth == "sentences":
                                        # Safe cast: para_obj_or_id is always a dict
                                        # when reference_depth is "sentences"
                                        para_id = cast(dict, para_obj_or_id)[
                                            "reference_paragraph_id"
                                        ]
                                    else:
                                        para_id = para_obj_or_id
                                    ref_para = paragraphs_enumerated[para_id]
                                    # A paragraph or a sentence that is listed more
                                    # than once for the item is referenced once
                                    if ref_para.unique_id not in item_paragraph_ids:
                                        item_paragraph_ids.add(ref_para.unique_id)
                                        concept_extracted_item_kwargs[
                                            "reference_paragraphs"
                                        ].append(ref_para)
                                    # Reference depth - sentence
                                    if reference_depth == "sentences":
                                        para_sents_enumerated = dict(
                                            enumerate(ref_para.sentences)
                                        )
                                        # Safe cast: para_obj_or_id is always a dict
                                        # when reference_depth is "sentences"
                                        reference_sentence_ids = sorted(
                                            cast(dict, para_obj_or_id)[
                                                "reference_sentence_ids"
                                            ]
                                        )
                                        for sent_id in reference_sentence_ids:
                                            ref_sent = para_sents_enumerated[sent_id]
                                            if (
                                                ref_sent.unique_id
                                                not in item_sentence_ids
                                            ):
                                                item_sentence_ids.add(
                                                    ref_sent.unique_id
                                                )
                                                concept_extracted_item_kwargs[
                                                    "reference_sentences"
                                                ].append(ref_sent)

                            reference_paragraphs = concept_extracted_item_kwargs.pop(
                                "reference_paragraphs", []
                            )
                            reference_sentences = concept_extracted_item_kwargs.pop(
                                "reference_sentences", []
                            )
                            try:
                                extracted_item = relevant_concept._item_class(
                                    **concept_extracted_item_kwargs
                                )
                            except ValueError as e:
                                _report_unusable_llm_answer(
                                    llm.model,
                                    all_usage_data,
                                    f"Error creating "
                                    f"{relevant_concept._item_class.__name__} for "
                                    f"concept `{relevant_concept.name}`",
                                    e,
                                    relevant_concept._item_class,
                                )
                                return None, all_usage_data
                            extracted_item.reference_paragraphs = reference_paragraphs
                            extracted_item.reference_sentences = reference_sentences
                            # Safe cast: "extracted_items" key always contains a list
                            cast(
                                list,
                                sources_mapper[relevant_concept.unique_id][
                                    "extracted_items"
                                ],
                            ).append(extracted_item)
                    else:
                        for i in concept_dict["extracted_items"]:
                            # Process the item value with a custom function on the concept
                            try:
                                # Safe cast: relevant_concept is always a _Concept
                                # because extracted_item_type is "concept"
                                i = cast(
                                    _Concept, relevant_concept
                                )._process_item_value(i)
                            except ValueError as e:
                                _report_unusable_llm_answer(
                                    llm.model,
                                    all_usage_data,
                                    f"Error processing extracted item value of "
                                    f"concept `{relevant_concept.name}`",
                                    e,
                                    _strict_value_type(
                                        cast(_Concept, relevant_concept)
                                    ),
                                )
                                return None, all_usage_data
                            try:
                                extracted_item = relevant_concept._item_class(value=i)
                            except ValueError as e:
                                _report_unusable_llm_answer(
                                    llm.model,
                                    all_usage_data,
                                    f"Error creating "
                                    f"{relevant_concept._item_class.__name__} for "
                                    f"concept `{relevant_concept.name}`",
                                    e,
                                    relevant_concept._item_class,
                                )
                                return None, all_usage_data
                            # Safe cast: "extracted_items" key always contains a list
                            cast(
                                list,
                                sources_mapper[relevant_concept.unique_id][
                                    "extracted_items"
                                ],
                            ).append(extracted_item)

            else:
                raise ValueError(
                    f"Unsupported extracted item type: `{extracted_item_type}`"
                )

            # The LLM is instructed to return an entry for each aspect or concept
            # of the prompt, with no items if there are none: an aspect or a concept
            # that the output leaves out is not answered for, i.e. the output is
            # invalid data
            missing_instance_names = [
                instance.name
                for instance in instances_enumerated.values()
                if instance.unique_id not in listed_instance_ids
            ]
            if missing_instance_names:
                _report_unusable_llm_answer(
                    llm.model,
                    all_usage_data,
                    f"LLM returned no entry for the {extracted_item_type}s "
                    f"{missing_instance_names}",
                )
                return None, all_usage_data
            # A concept with a singular occurrence has one item at most. Its items
            # are those of this output, as the concept is not in the prompt once
            # an earlier part of the content gave it an item.
            if extracted_item_type == "concept":
                singular_concept_names = [
                    instance.name
                    for instance in instances_enumerated.values()
                    if cast(_Concept, instance).singular_occurrence
                    and len(
                        cast(
                            list,
                            sources_mapper[instance.unique_id]["extracted_items"],
                        )
                    )
                    > 1
                ]
                if singular_concept_names:
                    _report_unusable_llm_answer(
                        llm.model,
                        all_usage_data,
                        f"LLM returned more than one item for the concepts "
                        f"{singular_concept_names}, which have a singular occurrence",
                    )
                    return None, all_usage_data

        # Process all gathered results for all processed instances
        with (
            llm._state_lock
        ):  # ensure atomicity of the instances' state check and modification
            for source_data in sources_mapper.values():
                # Safe cast: "source" key always contains _Aspect or _Concept
                source_instance = cast(_Aspect | _Concept, source_data["source"])
                self._check_instances_already_processed(
                    instance_type=extracted_item_type,
                    instances=[source_instance],  # type: ignore
                    overwrite_existing=overwrite_existing,
                )
                # Safe cast: "extracted_items" key always contains a list
                # of _ExtractedItem instances
                source_instance.extracted_items = cast(
                    list["_ExtractedItem"], source_data["extracted_items"]
                )
                if extracted_item_type == "aspect":
                    # Safe cast: source_instance is always an _Aspect instance
                    # because extracted_item_type is "aspect"
                    source_instance = cast(_Aspect, source_instance)
                    if overwrite_existing:
                        # The references of an aspect that is extracted again are
                        # those of its new items only: the sub-aspects and the concepts
                        # of the aspect are extracted from its reference paragraphs.
                        source_instance.reference_paragraphs = []
                        source_instance.reference_sentences = []
                    # References are automatically included for aspects, as paragraphs/sents'
                    # texts are the values of extracted items for the aspects.
                    # Extracted items might have overlapping references. The reference
                    # sentences of the aspect are those of its items, i.e.
                    # the extracted sentences, and not all the sentences of its
                    # reference paragraphs.
                    source_instance._add_references_of_extracted_items()
                source_instance._is_processed = True

        return instances_to_process, all_usage_data or _ModelUsage()

    async def _extract_instances(
        self,
        context: _Document | _Aspect,
        llm: _DocumentModel,
        instance_type: ExtractedInstanceType,
        document: _Document,
        from_instances: list[_Aspect] | list[_Concept] | None = None,
        overwrite_existing: bool = False,
        max_items_per_call: int = 0,
        use_concurrency: bool = False,
        max_paragraphs_to_analyze_per_call: int = 0,
        max_images_to_analyze_per_call: int = 0,
        raise_exception_on_extraction_error: bool = True,
    ) -> None:
        """
        Extracts aspects or concepts from a context (document or aspect) using a specified model.

        :param context: The context (document or aspect) from which to extract instances
        :type context: _Document | _Aspect
        :param llm: The model used for extraction: an LLM or a decision model
        :type llm: _DocumentModel
        :param instance_type: Type of instance to extract ("aspect" or "concept")
        :type instance_type: ExtractedInstanceType
        :param document: The document object associated with the context.
        :type document: _Document
        :param from_instances: List of specific instances to process. If None, all instances are processed.
            If empty, none is: the instances selected by the calling code are already processed, and
            only what is further down, e.g. their sub-aspects, is left to extract.
        :type from_instances: list[_Aspect] | list[_Concept] | None
        :param overwrite_existing: If True, overwrites existing instances with newly extracted information
        :type overwrite_existing: bool
        :param max_items_per_call: Maximum number of items with the same extraction params to process per
            call. Defaults to 0, in which case all the items are processed in a single call.
            (If concurrency is enabled, defaults to 1, i.e. each item is processed in a separate call.)
            For complex tasks, you should not set a high value, in order to avoid prompt overloading.
        :type max_items_per_call: int
        :param use_concurrency: If True, enables concurrent processing of multiple items.
            Concurrency can considerably reduce processing time, but may cause rate limit errors
            with model providers. Use this option when API rate limits allow for multiple concurrent
            requests. Defaults to False.
        :type use_concurrency: bool
        :param max_paragraphs_to_analyze_per_call: The maximum number of paragraphs to analyze in a single
            LLM call (prompt), or whose text is sent to a decision model in one request for concepts.
            Defaults to 0, in which case all the paragraphs are analyzed.
        :type max_paragraphs_to_analyze_per_call: int
        :param max_images_to_analyze_per_call: The maximum number of images to analyze in a single
            LLM call (prompt). Defaults to 0, in which case all the images are analyzed.
        :type max_images_to_analyze_per_call: int
        :param raise_exception_on_extraction_error: Whether to raise an exception if the extraction fails
            due to invalid data returned by a model or an error in the model API. If False, a warning is
            logged instead: the instances of the call that failed get no items, and the
            others are extracted. Defaults to True.
        :type raise_exception_on_extraction_error: bool, optional
        :return: None
        """

        # If concurrency is enabled, get the limiter of the model, as well as of each
        # of its fallback models, for the running event loop. The limiters are keyed
        # by the ID of the model instance, so that the requests to each model are
        # paced by its own limiter. The limiter of a model is the same in all
        # the extraction calls that run in the event loop, so that the calls that
        # run concurrently, e.g. for the concepts of different aspects, share
        # the rate of the model.
        async_limiters: dict[int, AsyncLimiter] = (
            {
                id(llm_instance): llm_instance._get_async_limiter_for_running_loop()
                for llm_instance in [llm, *llm.fallback_models]
            }
            if use_concurrency
            else {}
        )

        async def run_extraction(
            instances_to_process: list[_Aspect] | list[_Concept],
            add_justifications: bool = False,
            justification_depth: JustificationDepth = "brief",
            justification_max_sents: int = 2,
            add_references: bool = False,
            reference_depth: ReferenceDepth = "paragraphs",
            modality: Modality = "text",
        ) -> None:
            """
            Utility function for extracting instances using the provided model.

            :param instances_to_process: List of instances to extract
            :type instances_to_process: list[_Aspect] | list[_Concept]
            :param add_justifications: Whether to provide justification for extracted items
            :type add_justifications: bool
            :param add_references: Whether to provide references for extracted items
            :type add_references: bool
            :param justification_depth: The level of detail of justifications. Defaults to "brief".
            :type justification_depth: JustificationDepth
            :param justification_max_sents: The maximum number of sentences in a justification.
                Defaults to 2.
            :type justification_max_sents: int
            :param reference_depth: The structural depth of the references, i.e. whether to provide
                paragraphs as references or sentences as references. Defaults to "paragraphs".
                ``extracted_items`` will have values based on this parameter.
            :type reference_depth: ReferenceDepth
            :param modality: The document content the concepts are extracted from.
                Defaults to "text".
            :type modality: Modality
            :return: None
            :rtype: None
            """

            if not instances_to_process:
                return

            def get_invalid_output_error(
                model: _DocumentModel,
                instances: list[_Aspect] | list[_Concept],
                result: tuple[list[_Aspect] | list[_Concept] | None, _ModelUsage]
                | None,
                n_retries: int,
            ) -> ModelExtractionError:
                """
                Returns the error for the instances that could not be processed
                because the model returned an output that cannot be used, and no
                call is left to make for them: ``ModelRefusalError`` if the model or
                its provider declined to answer the last call, and
                ``ModelExtractionError`` otherwise. Its message names the instances,
                and says what is wrong with the last output.

                :param model: The model that returned such output.
                :type model: _DocumentModel
                :param instances: The instances that could not be processed.
                :type instances: list[_Aspect] | list[_Concept]
                :param result: The result of the last call.
                :type result: tuple[list[_Aspect] | list[_Concept] | None, _ModelUsage]
                    | None
                :param n_retries: The number of times that the model was called again
                    for the instances.
                :type n_retries: int
                :return: The error.
                :rtype: ModelExtractionError
                """
                failed_instances_msg = _get_failed_instances_msg(
                    instance_type, instances
                )
                # The same names as in the message, for the calling code
                failed_names = [instance.name for instance in instances]
                failed_aspects = failed_names if instance_type == "aspect" else []
                failed_concepts = failed_names if instance_type == "concept" else []
                refused_call = _get_model_call_result_refused_call(result)
                if refused_call is not None and refused_call._refusal is not None:
                    return ModelRefusalError(
                        _get_model_refusal_msg(
                            kind_name=model._kind_name,
                            model=model.model,
                            refusal=refused_call._refusal,
                            subject=refused_call._refusal_subject,
                        )
                        + f" {failed_instances_msg}",
                        retry_count=n_retries,
                        # The error of litellm for a request or an answer that
                        # the provider blocked
                        original_error=refused_call._original_error_of_refusal,
                        model=model.model,
                        failed_aspects=failed_aspects,
                        failed_concepts=failed_concepts,
                    )
                error_msg = (
                    f"Some {instance_type}s could not be processed due to "
                    f"{model._invalid_output_desc} returned by {model._kind_name}. "
                    f"{failed_instances_msg}"
                )
                if result is not None and result[1]._invalid_response_msg:
                    # The model and what is wrong with its last response
                    error_msg += f". {result[1]._invalid_response_msg}"
                return ModelExtractionError(
                    error_msg,
                    retry_count=n_retries,
                    model=model.model,
                    failed_aspects=failed_aspects,
                    failed_concepts=failed_concepts,
                )

            async def extract_items_keeping_usage(
                **kwargs: Any,
            ) -> tuple[list[_Aspect] | list[_Concept] | None, _ModelUsage]:
                """
                Extracts items in a single call, i.e. for a single chunk, and makes
                sure that the usage of a request that got a response is not lost if
                an error is raised afterwards, e.g. as an aspect or a concept is
                found processed, by another extraction, when the response is
                processed. No usage is returned in such case, so the usage and cost
                of the model are updated here, before the error is raised.

                The error of a request that failed for good, or whose response was
                cut off, gets a note here that names the instances of the call, as
                its message does not, and their names in its attributes: each call of
                the extraction is made here.

                :param kwargs: Keyword arguments of `_extract_items_from_instances`.
                :type kwargs: Any
                :return: The extraction result.
                :rtype: tuple[list[_Aspect] | list[_Concept] | None, _ModelUsage]
                """
                unrecorded_usage: list[_ModelUsage] = []
                try:
                    return await self._extract_items_from_instances(
                        **kwargs, unrecorded_usage=unrecorded_usage
                    )
                except ModelAPIError as e:
                    # Raised when the usage and cost of the model are already updated
                    failed_instances = kwargs["instances_to_process"]
                    e.add_note(
                        _get_failed_instances_msg(instance_type, failed_instances)
                    )
                    # The same names as in the note, for the calling code
                    failed_names = [instance.name for instance in failed_instances]
                    if instance_type == "aspect":
                        e.failed_aspects = failed_names
                    else:
                        e.failed_concepts = failed_names
                    raise
                except BaseException:
                    # An error of the update is not to replace the one raised
                    with contextlib.suppress(Exception):
                        await kwargs["llm"]._update_usage_and_cost_of_results(
                            [(None, usage) for usage in unrecorded_usage]
                        )
                    raise

            async def retry_processing_for_result(
                llm_instance: _DocumentModel,
                res: tuple[list[_Aspect] | list[_Concept] | None, _ModelUsage],
                instances: list[_Aspect] | list[_Concept],
                n_retries: int = 0,
                retry_is_final: bool = False,
                partial_extraction: _PartialExtraction | None = None,
            ) -> tuple[list[_Aspect] | list[_Concept] | None, _ModelUsage]:
                """
                Checks the processed result for validity and, if it is invalid, makes
                the call with the model given: again, if the model is the one that
                returned the result, or for the first time, if it is a fallback model,
                which is then called again for the invalid data that it returns itself.

                The retries stop as soon as a model API request fails, as such request
                is already retried (if the error is transient) when it is sent, or as
                soon as a response is cut off at the max output tokens, as the same
                request would be cut off again. A refusal of the model or of its
                provider is made again as invalid data is.

                :param llm_instance: The model instance to process the data.
                :type llm_instance: _DocumentModel
                :param res: Result to check and retry if invalid.
                :type res: tuple[list[_Aspect] | list[_Concept] | None, _ModelUsage]
                :param instances: List of processed instances associated with the result.
                :type instances: list[_Aspect] | list[_Concept]
                :param n_retries: Number of times to call the model again at most, for
                    invalid data that it returned. The first call of a fallback model
                    is not one of them: a fallback model is called once more than that.
                    Reported as the number of retries if the data stays invalid.
                :type n_retries: int
                :param retry_is_final: Whether the retry is final and will not be repeated by
                    a (next) fallback model.
                :type retry_is_final: bool
                :param partial_extraction: The state of the call with this model, which
                    keeps what is extracted from the parts of the content that are
                    answered with valid data: each time the call is made again, it is
                    continued from the part that failed. For the model that returned
                    the result, it is the state of the call that gave the result.
                :type partial_extraction: _PartialExtraction | None
                :return: The result of the last call made, or the result given if
                    no call is made. The retry was successful if it is valid.
                :rtype: tuple[list[_Aspect] | list[_Concept] | None, _ModelUsage]
                """

                # A fallback model is called for the first time here, which
                # is logged where it is tried, and whatever the failure it is
                # tried for. Only the calls after that one are its retries.
                n_first_calls = 0 if llm_instance is llm else 1
                n_calls = n_first_calls + n_retries
                if n_calls <= 0:
                    return res
                if not _model_call_result_is_valid(res):
                    for i in range(n_calls):
                        if i >= n_first_calls:
                            # A call is made again only for invalid data returned
                            # by this model: for the result given if the model is
                            # the one that returned it, or in the previous call
                            reason = (
                                "after a refusal"
                                if _model_call_result_is_refused(res)
                                else f"with {llm_instance._invalid_output_desc}"
                            )
                            logger.info(
                                f"Retrying {instance_type}s {reason} "
                                f"({i + 1 - n_first_calls}/{n_retries})"
                            )
                        res = await extract_items_keeping_usage(
                            extracted_item_type=instance_type,
                            source=context,
                            llm=llm_instance,
                            instances_to_process=instances,
                            document=document,
                            overwrite_existing=overwrite_existing,
                            add_justifications=add_justifications,
                            justification_depth=justification_depth,
                            justification_max_sents=justification_max_sents,
                            add_references=add_references,
                            reference_depth=reference_depth,
                            modality=modality,
                            max_paragraphs_to_analyze_per_call=max_paragraphs_to_analyze_per_call,
                            max_images_to_analyze_per_call=max_images_to_analyze_per_call,
                            num_retries_failed_request=llm_instance.num_retries_failed_request,
                            max_retries_failed_request=llm_instance._provider_retries_failed_request,
                            async_limiter=async_limiters.get(id(llm_instance)),
                            raise_exception_on_extraction_error=raise_exception_on_extraction_error,
                            has_fallback_pending=not retry_is_final,
                            partial_extraction=partial_extraction,
                        )
                        # Update usage stats and cost
                        await llm_instance._update_usage_and_cost(res)
                        if res[0] is not None:
                            break
                        if is_reported_failure(res):
                            # The retries of the failed request are already performed,
                            # or the response was cut off at the max output tokens,
                            # i.e. sending it to the same model again is pointless
                            break
                    # A failed model API request, as well as a response cut off
                    # at the max output tokens, is already reported at this point
                    if (
                        not _model_call_result_is_valid(res)
                        and retry_is_final
                        and not is_reported_failure(res)
                    ):
                        error = get_invalid_output_error(
                            llm_instance, instances, res, n_retries
                        )
                        if raise_exception_on_extraction_error:
                            logger.error(error.message)
                            raise error
                        logger.warning(
                            error.message
                            + f" ({n_retries} retries). "
                            + "If you want to raise an exception instead, "
                            "set `raise_exception_on_extraction_error` to True."
                        )
                return res

            async def retry_chunk_with_fallbacks(
                chunk: list[_Aspect] | list[_Concept],
                result: tuple[list[_Aspect] | list[_Concept] | None, _ModelUsage],
                partial_extraction: _PartialExtraction,
            ) -> bool:
                """
                Retries a single failed chunk on the primary model and then on each
                fallback model in order (if configured), returning whether any
                retry path produced a valid result.

                Each model is called again for invalid data that it returns as many
                times as it has retries for such data (``max_retries_invalid_data``),
                a fallback model after its first call, i.e. a fallback model is
                called as many times as a primary model with the same setting.
                A refusal of the model or of its provider is retried, and passed on
                to the fallback models, as invalid data is.

                :param chunk: The chunk of instances to retry.
                :type chunk: list[_Aspect] | list[_Concept]
                :param result: The original failed extraction result.
                :type result: tuple[list[_Aspect] | list[_Concept] | None, _ModelUsage]
                :param partial_extraction: The state of the call that gave the result,
                    with which the primary model continues the call from the part of
                    the content that failed. A fallback model starts the call over,
                    with a state of its own for the retries of that model.
                :type partial_extraction: _PartialExtraction
                :return: True if any retry succeeded, False otherwise.
                :rtype: bool
                """
                retry_successful = False
                # Retry on the primary model only if it returned invalid data. If its API
                # request failed, the retries of that request are already performed.
                # If its response was cut off at the max output tokens, the same
                # request would be cut off again.
                if (
                    llm._retries_invalid_data > 0
                    and not _model_call_result_is_api_failure(result)
                    and not _model_call_result_is_output_truncated(result)
                ):
                    retry_result = await retry_processing_for_result(
                        llm_instance=llm,
                        res=result,
                        instances=chunk,
                        n_retries=llm._retries_invalid_data,
                        retry_is_final=not llm.fallback_models,
                        partial_extraction=partial_extraction,
                    )
                    retry_successful = _model_call_result_is_valid(retry_result)
                n_fallbacks = len(llm.fallback_models)
                for i, fallback_llm in enumerate(llm.fallback_models):
                    if retry_successful:
                        break
                    logger.info(
                        f"Trying with fallback {fallback_llm._kind_name} "
                        f"{fallback_llm.model} ({i + 1}/{n_fallbacks})"
                    )
                    # The fallback model is called once, and then again for invalid
                    # data that it returns, as many times as it has retries for it
                    retry_result = await retry_processing_for_result(
                        llm_instance=fallback_llm,
                        res=result,
                        instances=chunk,
                        n_retries=fallback_llm._retries_invalid_data,
                        retry_is_final=i == n_fallbacks - 1,
                        partial_extraction=_PartialExtraction(),
                    )
                    retry_successful = _model_call_result_is_valid(retry_result)
                return retry_successful

            def is_reported_failure(
                result: tuple[list[_Aspect] | list[_Concept] | None, _ModelUsage]
                | None,
            ) -> bool:
                """
                Checks whether the invalid result of a call is already reported
                by the model that made the call, i.e. whether its API request failed
                or its response was cut off at the max output tokens. Such a result
                is not to be reported as an invalid output of the model as well.

                :param result: The invalid result of a call, or None if no result
                    is received.
                :type result: tuple[list[_Aspect] | list[_Concept] | None, _ModelUsage]
                    | None
                :return: True if the failure is already reported, False otherwise.
                :rtype: bool
                """
                return _model_call_result_is_api_failure(
                    result
                ) or _model_call_result_is_output_truncated(result)

            def report_invalid_output_of_call_not_made_again(
                instances: list[_Aspect] | list[_Concept],
                result: tuple[list[_Aspect] | list[_Concept] | None, _ModelUsage]
                | None,
            ) -> None:
                """
                Reports the output that cannot be used, returned by the model for
                a call that is not made again, as the model has no retries for such
                output and no fallback model: raises the error, or logs a warning
                instead if `raise_exception_on_extraction_error` is False.

                :param instances: The instances of the call, which could not be
                    processed.
                :type instances: list[_Aspect] | list[_Concept]
                :param result: The result of the call.
                :type result: tuple[list[_Aspect] | list[_Concept] | None, _ModelUsage]
                    | None
                :raises ModelExtractionError: If `raise_exception_on_extraction_error`
                    is True: ``ModelRefusalError`` if the model or its provider
                    declined to answer.
                """
                error = get_invalid_output_error(llm, instances, result, 0)
                if raise_exception_on_extraction_error:
                    raise error
                logger.warning(
                    error.message
                    + " (0 retries). "
                    + "If you want to raise an exception instead, "
                    "set `raise_exception_on_extraction_error` to True."
                )

            if use_concurrency:
                # default - each item in a separate call
                max_items_per_call_inner = max(1, max_items_per_call)
            else:
                # default - all items in a single call
                max_items_per_call_inner = max(0, max_items_per_call)
                max_items_per_call_inner = (
                    len(instances_to_process)
                    if max_items_per_call_inner == 0
                    else max_items_per_call_inner
                )

            # Prepare data for processing
            data_chunks = _chunk_list(instances_to_process, max_items_per_call_inner)
            base_params = {
                "extracted_item_type": instance_type,
                "source": context,
                "llm": llm,
                "document": document,
                "overwrite_existing": overwrite_existing,
                "add_justifications": add_justifications,
                "justification_depth": justification_depth,
                "justification_max_sents": justification_max_sents,
                "add_references": add_references,
                "reference_depth": reference_depth,
                "modality": modality,
                "max_paragraphs_to_analyze_per_call": max_paragraphs_to_analyze_per_call,
                "max_images_to_analyze_per_call": max_images_to_analyze_per_call,
                "num_retries_failed_request": llm.num_retries_failed_request,
                "max_retries_failed_request": llm._provider_retries_failed_request,
                "async_limiter": async_limiters.get(id(llm)),
                "raise_exception_on_extraction_error": raise_exception_on_extraction_error,
                "has_fallback_pending": bool(llm.fallback_models),
            }
            # Each call has a state of its own, with which the call is continued from
            # the part of the content that failed if it is made again
            partial_extractions = [_PartialExtraction() for _ in data_chunks]
            data_list = [
                {
                    **base_params,
                    "instances_to_process": chunk,
                    "partial_extraction": partial_extraction,
                }
                for chunk, partial_extraction in zip(
                    data_chunks, partial_extractions, strict=True
                )
            ]

            if (
                use_concurrency and len(data_list) > 1
            ):  # Disable overhead if a single call

                async def extract_items_and_keep_result(**kwargs: Any) -> Any:
                    """
                    Extracts items from a single chunk, and keeps the result for
                    its usage to be counted if the processing of the other chunks
                    is interrupted. An error raised for the chunk, e.g. a model API
                    error, which is raised only when it is final, stops
                    the processing of the other chunks. So does an output that
                    cannot be used, if the model has no retries for such output and
                    no fallback model, i.e. the call is not made again: the error
                    is raised here, and not when all the chunks are processed.

                    :param kwargs: Keyword arguments of `_extract_items_from_instances`.
                    :type kwargs: Any
                    :return: The extraction result.
                    :rtype: Any
                    :raises ModelExtractionError: If the model returned an output
                        that cannot be used, the call is not made again, and
                        `raise_exception_on_extraction_error` is True.
                    """
                    result = await extract_items_keeping_usage(**kwargs)
                    completed_results.append(result)
                    if (
                        raise_exception_on_extraction_error
                        and not (llm._retries_invalid_data > 0 or llm.fallback_models)
                        and not _model_call_result_is_valid(result)
                        and not is_reported_failure(result)
                    ):
                        report_invalid_output_of_call_not_made_again(
                            kwargs["instances_to_process"], result
                        )
                    return result

                # Process chunks concurrently
                completed_results: list[Any] = []
                try:
                    results = await _async_multi_executor(
                        func=extract_items_and_keep_result,
                        data_list=data_list,
                    )
                except BaseException:
                    # Either a call raised an error: a model API error, which is
                    # raised only when it is final, i.e. the retries of the failed
                    # request are already performed and there is no fallback model
                    # to try, an error for an output that cannot be used, when
                    # the call is not made again, or an error that is not a failure
                    # of the model, e.g. for a prompt that exceeds the context
                    # window of the model when there is no fallback model to try.
                    # The other calls are stopped by then, and the error is raised
                    # unchanged, as it is without concurrency. Or the extraction is
                    # cancelled, e.g. on a timeout set by the calling code, or as
                    # the extraction with another model of the group failed. In both
                    # cases, the calls completed by then are counted: their results,
                    # with the usage, would be lost otherwise. An error of
                    # the update is not to replace the one raised.
                    with contextlib.suppress(Exception):
                        await llm._update_usage_and_cost_of_results(completed_results)
                    raise
                if len(results) != len(data_chunks):
                    raise RuntimeError(
                        f"Number of results ({len(results)}) does not match "
                        f"number of data chunks ({len(data_chunks)})."
                    )

                # Update usage stats and cost
                await llm._update_usage_and_cost_of_results(results)

                # Retry failed chunks concurrently. An error raised for a chunk,
                # i.e. a failure that no retry and no fallback model is left for,
                # stops the retries of the other chunks, as it stops the processing
                # of the other chunks above. The usage of the calls completed by
                # then is counted, as each call made again is counted when it is
                # completed. Original chunk order is preserved in `failed_calls`,
                # so the failures that are not raised by the retries are handled
                # below in the order of the chunks.
                failed_calls = [
                    (chunk, result, partial_extraction)
                    for chunk, result, partial_extraction in zip(
                        data_chunks, results, partial_extractions, strict=True
                    )
                    if not _model_call_result_is_valid(result)
                ]
                if failed_calls:
                    retry_outcomes = await _async_multi_executor(
                        func=retry_chunk_with_fallbacks,
                        data_list=[
                            {
                                "chunk": chunk,
                                "result": result,
                                "partial_extraction": partial_extraction,
                            }
                            for chunk, result, partial_extraction in failed_calls
                        ],
                    )
                    for (chunk, result, _), outcome in zip(
                        failed_calls, retry_outcomes, strict=True
                    ):
                        if not outcome:
                            if llm._retries_invalid_data > 0 or llm.fallback_models:
                                if raise_exception_on_extraction_error:
                                    # Final retry was already performed, therefore an exception should have
                                    # been raised in case of extraction error such as invalid JSON.
                                    raise RuntimeError(
                                        "Extraction failed after all retries with "
                                        "`raise_exception_on_extraction_error` set to True, "
                                        "yet no exception was raised."
                                    )
                            elif not is_reported_failure(result):
                                # A warning: the error is raised by the call itself
                                # (see above), which stops the other calls
                                report_invalid_output_of_call_not_made_again(
                                    chunk, result
                                )
            else:
                # Process sequentially
                for i, data in enumerate(data_list):
                    result = await extract_items_keeping_usage(**data)
                    logger.debug(
                        f"Result for chunk ({i + 1}/{len(data_list)}) processed."
                    )

                    # Update usage stats and cost
                    await llm._update_usage_and_cost(result)

                    # Retry if needed, including with fallback models if they are provided
                    if not _model_call_result_is_valid(result):
                        retry_successful = await retry_chunk_with_fallbacks(
                            chunk=data["instances_to_process"],  # ty: ignore[invalid-argument-type]
                            result=result,
                            partial_extraction=data["partial_extraction"],  # ty: ignore[invalid-argument-type]
                        )
                        if not retry_successful:
                            if llm._retries_invalid_data > 0 or llm.fallback_models:
                                if raise_exception_on_extraction_error:
                                    # Final retry was already performed, therefore an exception should have
                                    # been raised in case of extraction error such as invalid JSON.
                                    raise RuntimeError(
                                        "Extraction failed after all retries with "
                                        "`raise_exception_on_extraction_error` set to True, "
                                        "yet no exception was raised."
                                    )
                            elif not is_reported_failure(result):
                                report_invalid_output_of_call_not_made_again(
                                    data["instances_to_process"],  # ty: ignore[invalid-argument-type]
                                    result,
                                )

        # Group instances for processing, based on the relevant params, with the relevant prompts.
        if instance_type == "aspect":
            instance_class = _Aspect
            attribute_name = "aspects"
        elif instance_type == "concept":
            instance_class = _Concept
            attribute_name = "concepts"
        else:
            raise NotImplementedError(f"Unknown instance_type: {instance_type}")

        all_instances = getattr(context, attribute_name)

        # If `from_instances` is specified, make sure they are valid.
        if from_instances is not None:
            if (
                not isinstance(from_instances, list)
                or not all(isinstance(i, instance_class) for i in from_instances)
                or not all(i in all_instances for i in from_instances)
            ):
                raise ValueError(
                    f"`from_instances` must be a list of {instance_class.__name__} instances "
                    f"assigned to {context.__class__.__name__}. Use get_*() methods to retrieve such "
                    f"assigned instances from the object, e.g. document.get_aspect_by_name(name), etc."
                )
            instances_to_process = from_instances
        else:
            instances_to_process = all_instances

        # First, select the instances to be extracted by the current model. In a model group,
        # an instance is routed to the model with the same role. A standalone model extracts
        # all the instances, regardless of their model roles.
        if self.is_group:
            filtered_instances = [
                i for i in instances_to_process if i.model_role == llm.role
            ]
        else:
            filtered_instances = list(instances_to_process)

        # If we are not overwriting, check that none of the instances is already processed.
        self._check_instances_already_processed(
            instance_type=instance_type,
            # Safe cast: filtered_instances contains only _Aspect or _Concept instances
            # based on instance_type
            instances=cast(list[_Aspect] | list[_Concept], filtered_instances),
            overwrite_existing=overwrite_existing,
        )

        # Next, group instances with the same values for extraction params.
        fields_to_group_by = [
            "add_justifications",
            "justification_depth",
            "justification_max_sents",
            "add_references",  # references are always added to aspects automatically
            "reference_depth",
        ]
        if instance_type == "concept":
            # Concepts with different modalities are extracted from different content
            # (aspects are always extracted from text)
            fields_to_group_by.append("modality")
        # Safe cast: filtered_instances contains only _Aspect or _Concept instances
        # based on instance_type
        typed_instances = (
            cast(list[_Aspect], filtered_instances)
            if instance_type == "aspect"
            else cast(list[_Concept], filtered_instances)
        )
        # A model of a kind whose requests do not depend on some of these params,
        # e.g. a decision model, is not called separately for the instances that
        # differ only in them
        instance_groups = llm._group_instances_for_calls(
            instance_type=instance_type,
            instances=typed_instances,
            fields=fields_to_group_by,
        )

        # Run extraction for each group separately, as prompts will be rendered differently and
        # the expected JSON structures will be different based on the group's extraction params.
        cals_and_kwargs: AsyncCalsAndKwargs = []
        for group in instance_groups:
            if not group:
                continue
            # Build a dictionary of "params" from the group's first instance
            # because they all share the same values for these fields.
            params_combination = {
                field: getattr(group[0], field, False) for field in fields_to_group_by
            }
            logger.debug(
                f"Processing group of {instance_class.__name__}s ({len(group)}) "
                f"with {llm._kind_name} `{llm.model}` with params: {params_combination}"
            )
            cals_and_kwargs.append(
                (
                    run_extraction,
                    {
                        **params_combination,
                        "instances_to_process": group,
                    },
                )
            )
        await _run_async_calls(
            cals_and_kwargs=cals_and_kwargs, use_concurrency=use_concurrency
        )

    @staticmethod
    def _validate_sub_aspects_nesting_level(
        parent_aspect: _Aspect,
    ) -> None:
        """
        Validates that all sub-aspects have the correct nesting level relative
        to their parent aspect.

        :param parent_aspect: The parent aspect
        :type parent_aspect: _Aspect
        :return: None
        :rtype: None
        :raises ValueError: If any sub-aspect of the parent aspect has
            an incorrect nesting level.
        """

        expected_level = parent_aspect._nesting_level + 1
        if not all(
            sub_aspect._nesting_level == expected_level
            for sub_aspect in parent_aspect.aspects
        ):
            raise ValueError(
                f"Sub-aspects must have a nesting level of `{expected_level}`. "
                f"Current nesting levels: "
                f"{[sub_aspect._nesting_level for sub_aspect in parent_aspect.aspects]}"
            )

    def _get_usage_or_cost(
        self,
        retrieval_type: Literal["usage", "cost"],
        model_role: str | None = None,
    ) -> list[_ModelUsageOutputContainer | _ModelCostOutputContainer]:
        """
        Retrieves specified information (usage or cost) for either a single model or
        the models of a group. For groups, optionally filters the results by the specified
        model role. Iterates through primary models and their fallback models, collecting
        details about their usage or cost based on the specified retrieval type.

        :param retrieval_type: Determines the type of information to retrieve. Must be either
            "usage" to collect model usage statistics or "cost" to collect cost details.
        :type retrieval_type: Literal["usage", "cost"]
        :param model_role: The optional role of the model to filter the results. If provided,
            only results associated with models matching this role are returned. If no model
            with the specified role exists, an exception is raised. If the matching model has
            fallback models, their usage or cost details are also collected. The role is
            validated in the same way as the roles assigned to models. Defaults to None.
        :type model_role: str | None
        :return: A list of containers, each representing usage or cost information for
            a primary model and its fallback models, if any, in the order they are tried.
            The specific container type depends on the retrieval type.
        :rtype: list[_ModelUsageOutputContainer | _ModelCostOutputContainer]
        """

        info_containers = []
        # For individual model, use self and its fallbacks
        # For group, iterate through all models in self.models
        llms_to_process = self.models if self.is_group else [self]  # type: ignore[attr-defined]  # ty: ignore[missing-attribute]
        # Safe cast: llms_to_process contains only single models, of any kind
        llms_to_process = cast(list["_DocumentModel"], llms_to_process)

        for primary_llm in llms_to_process:
            for llm in [primary_llm, *primary_llm.fallback_models]:
                if retrieval_type == "usage":
                    info_container = _ModelUsageOutputContainer(
                        model=llm.model,
                        role=llm.role,
                        is_fallback=llm.is_fallback,
                        usage=llm._get_raw_usage(),
                    )
                elif retrieval_type == "cost":
                    info_container = _ModelCostOutputContainer(
                        model=llm.model,
                        role=llm.role,
                        is_fallback=llm.is_fallback,
                        cost=llm._get_raw_cost(),
                    )
                else:
                    raise ValueError(f"Invalid retrieval type `{retrieval_type}`")
                info_containers.append(info_container)

        if model_role is not None:
            # Validate the role in the same way as the roles assigned to models,
            # e.g. remove the surrounding whitespace
            model_role = _validate_model_role(model_role)
            info_containers = [
                i for i in info_containers if i.role == model_role
            ]  # for both main and fallback models
            if not info_containers:
                raise ValueError(
                    f"No {_get_common_kind_name(llms_to_process)} with the given role "
                    f"`{model_role}` was found in group."
                )
        return info_containers


@_disable_direct_initialization
class _DocumentModel(_GenericModelProcessor):
    """
    Base class of single models of any kind.

    This class holds what every kind of single model has, whatever requests it sends
    and whatever responses it gets: the model identifier and the API credentials,
    the role used for routing in a model group, the timeout and the retries of failed
    requests, the rate limiter of concurrent requests, the fallback models, and
    the tracking of usage and cost, together with the validation of these params.

    A kind of model, such as an LLM, is defined in a subclass, which adds the params
    and the processing logic of its own.
    """

    # Model config
    model: NonEmptyStr = Field(
        ...,
        description="Model identifier '<provider>/<model>' (e.g., 'openai/gpt-6-luna').",
    )
    api_key: NonEmptyStr | None = Field(
        default=None,
        # The key is a secret. It is not shown when the model is printed (`repr`),
        # e.g. in logs, or in the error of a validation that the model is the input
        # of. It is not serialized by pydantic (`exclude`) either: the `json()`
        # method of such an error, which writes the inputs out, writes the model
        # out without the key, and the serialized data of the model (`to_dict()`)
        # has the key as not set.
        # In the validation of the model itself, the key is an input as it is
        # passed, not as a part of a model: the text of the errors of that
        # validation shows no inputs at all (see `model_config` below), and
        # the inputs that such an error reports have the key redacted (see
        # `_ApiKeyRedactionMixin`).
        repr=False,
        exclude=True,
        description="API key for provider authentication; optional for local models.",
    )
    api_base: NonEmptyStr | None = Field(
        default=None,
        description="Base URL of the provider API endpoint.",
    )
    role: ModelRole | None = Field(
        default=None,
        description=(
            "Free-form role label (up to 64 printable characters) used for routing "
            "in a DocumentModelGroup: the model extracts the aspects/concepts with "
            "the same `model_role`. Defaults to None, "
            "i.e. the model extracts the aspects/concepts without `model_role`. Ignored "
            "when the model is used on its own, as it then extracts all aspects/concepts."
        ),
    )
    num_retries_failed_request: StrictInt = Field(
        default=3,
        ge=0,
        description=(
            "Retry count for requests that fail with a transient error "
            "(timeout, rate limit, server or connection error); "
            "retried with exponential backoff and jitter."
        ),
    )
    timeout: StrictInt = Field(
        default=600,
        ge=0,
        description="Request timeout in seconds.",
    )
    pricing_details: _ModelPricing | None = Field(
        default=None,
        description="Explicit pricing configuration for cost calculation.",
    )
    is_fallback: StrictBool = Field(
        default=False,
        description="Marks this model as a fallback model.",
    )
    fallback_models: list[_DocumentModel] = Field(
        default_factory=list,
        description=(
            "Fallback models (LLMs, decision models, or both) to try, in the given "
            "order, if this one fails, also after a refusal; "
            "each must have the same role, and applies "
            "its own retry settings. A fallback LLM of an LLM must also have "
            "the same output_language, system_message and tools configuration."
        ),
    )
    # Auto-pricing via genai-prices (optional)
    auto_pricing: StrictBool = Field(
        default=False,
        description=(
            "Enable automatic price lookup via genai-prices when pricing_details is not set."
        ),
    )
    auto_pricing_refresh: StrictBool = Field(
        default=False,
        description="Allow genai-prices to auto-refresh cached pricing data.",
    )

    # Derived automatically from `model`, while the automatic pricing is enabled
    _auto_pricing_provider_id: str | None = PrivateAttr(default=None)
    _auto_pricing_model_ref: str | None = PrivateAttr(default=None)
    # The `model` that the two attributes above were derived from, i.e. None while
    # the automatic pricing is disabled
    _auto_pricing_source_model: str | None = PrivateAttr(default=None)
    _auto_pricing_refresh_attempted: bool = PrivateAttr(
        default=False
    )  # update pricing only once to avoid redundant updates during extraction

    # Async
    _async_limiter: AsyncLimiter = PrivateAttr()
    # Limiters that pace the requests, by event loops, at the rate of the limiter above
    _loop_async_limiters: _LoopAsyncLimiters = PrivateAttr(
        default_factory=_LoopAsyncLimiters
    )

    # Token counting
    _usage: _ModelUsage = PrivateAttr(default_factory=_ModelUsage)
    # Processing cost
    _cost: _ModelCost = PrivateAttr(default_factory=_ModelCost)

    # Guards the state that the calls share, also the calls in other threads
    _state_lock: _StateLock = PrivateAttr(default_factory=_StateLock)

    # Fallback models as of the last validation. The config params of the fallback
    # models are checked for redundancy when the fallback models are set, not each
    # time another param of the model is assigned.
    _validated_fallback_models: tuple[_DocumentModel, ...] = PrivateAttr(default=())

    # Private attributes must be set only once before model validation.
    # We shouldn't set private attributes in post-init method because
    # some model validators which run before post-init require access to
    # such attributes. We also want to avoid re-setting private attributes
    # in every call of a model validator that validates any new assignment.
    _private_attrs_initialized: bool = PrivateAttr(default=False)

    # The text of a validation error of a model does not show the inputs of
    # the validation (`input_value=..., input_type=...`), as the API key is among
    # them: when the key itself is rejected, e.g. a key of a wrong type, and when
    # a check that involves several params fails, the input of which is all
    # the params that the model is created with. Such an input is cut in the middle
    # in the text of the error, i.e. the beginning or the end of the key would be
    # shown there. The error still names the param and tells what is wrong with it.
    # This applies to the text of the error only: the inputs are still returned by
    # its `errors()` and `json()` methods, unless `include_input=False` is passed.
    # A model that is among the inputs is returned by `errors()` as it is, and is
    # written out by `json()` without its key (see `api_key` above). A key that is
    # among the inputs as it is passed, as in the two cases above, is redacted in
    # what both methods return (see `_ApiKeyRedactionMixin`).
    model_config = ConfigDict(hide_input_in_errors=True)

    def __init__(self, **data: Any):
        # Pop the async_limiter if provided; otherwise use a default.
        limiter = data.pop("async_limiter", None)

        super().__init__(**data)
        if limiter is not None:
            self.async_limiter = limiter
        else:
            self.async_limiter = AsyncLimiter(10, 10)

    @_post_init_method
    def _post_init(self, context: Any, /):
        """
        Post-initialization method that logs the model, and the information that
        applies to its kind.

        :param context: Pydantic context (unused).
        :type context: Any
        """
        logger.info(f"Using model {self.model}")

        # Log the information that applies to the specific kind of the model
        self._log_kind_specific_info()

    def _log_kind_specific_info(self) -> None:
        """
        Logs the information on the model that applies to its specific kind only,
        when the model is created. Does nothing by default: to be overridden
        in the subclasses that have such information.

        :return: None
        :rtype: None
        """
        return

    def _set_private_attrs(self) -> None:
        """
        Initializes and configures private attributes for the model instance.
        Runs only once.

        :return: None
        :rtype: None
        """

        if self._private_attrs_initialized:
            return

        # Set the private attributes that only the specific kind of the model has
        self._set_kind_specific_private_attrs()

        self._private_attrs_initialized = True

    def _set_kind_specific_private_attrs(self) -> None:
        """
        Initializes and configures the private attributes that only the specific
        kind of the model has. Does nothing by default: to be overridden
        in the subclasses that have such attributes.

        :return: None
        :rtype: None
        """
        return

    @property
    def async_limiter(self) -> AsyncLimiter:
        """
        Gets the async rate limiter for this model.

        :return: The AsyncLimiter instance controlling request rate limits.
        :rtype: AsyncLimiter
        """
        return self._async_limiter

    @async_limiter.setter
    def async_limiter(self, value: AsyncLimiter) -> None:
        """
        Sets the async rate limiter for this model.

        :param value: The AsyncLimiter instance to set.
        :type value: AsyncLimiter
        :return: None
        :rtype: None
        :raises TypeError: If value is not an AsyncLimiter instance.
        """
        if not isinstance(value, AsyncLimiter):
            raise TypeError("async_limiter must be an AsyncLimiter instance")
        self._async_limiter = value

    def _get_async_limiter_for_running_loop(self) -> AsyncLimiter:
        """
        Returns the limiter that paces the requests to the model in the running
        event loop, at the rate of the limiter set for the model
        (see :attr:`async_limiter`).

        The limiter is the same for all the extraction calls that run in the event
        loop, including the calls that run concurrently, e.g. those that extract
        the concepts of different aspects, so that the requests of all of them
        together stay within the rate.

        :return: The limiter of the running event loop.
        :rtype: AsyncLimiter
        :raises RuntimeError: If no event loop is running.
        """
        return self._loop_async_limiters.get(
            max_rate=self._async_limiter.max_rate,
            time_period=self._async_limiter.time_period,
        )

    @property
    def is_group(self) -> bool:
        """
        Returns False indicating this is a single model, not a group.

        :return: Always False for single models.
        :rtype: bool
        """
        return False

    @property
    def list_roles(self) -> list[str | None]:
        """
        Returns a list containing the role of this model.

        (For a single model, this returns a list with just one element - the model's role,
        or None if the model has no role. For model groups, the method implementation returns
        roles of all models in the group.)

        :return: A list containing the role of this model.
        :rtype: list[str | None]
        """
        return [self.role]

    @property
    def _kind_name(self) -> str:
        """
        Returns the name of the kind of the model, as used in the messages of
        the logic that models of all kinds share. To be overridden in the subclasses.

        :return: The name of the kind of the model, e.g. "LLM".
        :rtype: str
        """
        return _ANY_KIND_NAME

    @property
    def _invalid_output_desc(self) -> str:
        """
        Returns what the model is said to have returned when its output cannot
        be used, as worded in the messages on the extraction that fails for it.
        To be overridden in the subclasses of the kinds of models whose output
        is invalid in a specific way, e.g. is not a valid JSON.

        :return: The description of an output of the model that cannot be used.
        :rtype: str
        """
        return "an invalid response"

    @property
    def _retries_invalid_data(self) -> int:
        """
        Returns the number of times that a call is made again when the model returns
        invalid data for it. Zero by default, i.e. such a call is not made again:
        to be overridden in the subclasses of the kinds of models that may return
        valid data when the same call is repeated, as an LLM may. A fallback model
        has the same number of retries, after the first call that is made with it.

        :return: The number of retries of a call with invalid data returned.
        :rtype: int
        """
        return 0

    @property
    def _provider_retries_failed_request(self) -> int:
        """
        Returns the number of retries of a failed request that are left to the SDK
        of the model provider, in addition to the retries performed by the framework
        (``num_retries_failed_request``). Zero by default, i.e. there are no such
        retries: to be overridden in the subclasses of the kinds of models whose
        requests are sent through such an SDK.

        :return: The number of retries of a failed request by the provider's SDK.
        :rtype: int
        """
        return 0

    def _check_instances_servable(
        self,
        instances: Sequence[_Aspect | _Concept],
        routed_in_group: bool = False,
        max_paragraphs_to_analyze_per_call: int = 0,
    ) -> None:
        """
        Checks, before any requests are sent, that the model can extract the given
        aspects and concepts, which are to be extracted by it. Does nothing by
        default, i.e. the model extracts any aspect or concept: to be overridden
        in the subclasses of the kinds of models that extract only some of them.

        :param instances: The aspects and concepts to be extracted by the model.
        :type instances: Sequence[_Aspect | _Concept]
        :param routed_in_group: Whether the aspects and concepts are routed to
            the model by its role in a model group, which is what the error is
            to tell how to change in such a case. Defaults to False.
        :type routed_in_group: bool
        :param max_paragraphs_to_analyze_per_call: The max number of paragraphs to
            analyze per call that the extraction is run with, for the kinds of
            models for which it decides what they can extract. Defaults to 0
            (all paragraphs).
        :type max_paragraphs_to_analyze_per_call: int
        :return: None
        :rtype: None
        :raises ValueError: If the model cannot extract some of the aspects
            or concepts.
        """
        return

    def _check_request_params(self, *, use_tools: bool = False) -> None:
        """
        Checks the params that the requests of the model are sent with, without
        sending a request. Does nothing by default: to be overridden in the
        subclasses of the kinds of models that have such params to check.

        :param use_tools: Whether the requests are sent with the tools of the model,
            for the kinds of models that have tools. Defaults to False.
        :type use_tools: bool
        :return: None
        :rtype: None
        :raises ValueError: If a param of the requests is invalid.
        """
        return

    def _group_instances_for_calls(
        self,
        instance_type: ExtractedInstanceType,
        instances: list[_Aspect] | list[_Concept],
        fields: list[str],
    ) -> list[list[_Aspect] | list[_Concept]]:
        """
        Groups the aspects or concepts to be extracted by the model into the groups
        that are extracted in separate calls. By default, the instances of a group
        have the same values of all the given extraction params, each of which
        changes the prompt of an LLM and the output expected from it: to be
        overridden in the subclasses of the kinds of models whose requests do not
        depend on some of the params.

        :param instance_type: Type of the instances ("aspect" or "concept").
        :type instance_type: ExtractedInstanceType
        :param instances: The aspects or concepts to be extracted by the model.
        :type instances: list[_Aspect] | list[_Concept]
        :param fields: The extraction params of the instances to group them by.
        :type fields: list[str]
        :return: The groups of the instances.
        :rtype: list[list[_Aspect] | list[_Concept]]
        """
        return _group_instances_by_fields(fields=fields, instances=instances)

    @field_validator("model")
    @classmethod
    def _validate_model(cls, model: str) -> str:
        """
        Validates the model identifier to ensure it conforms to the expected format.

        :param model: Model identifier string to validate.
        :type model: str
        :return: The validated model string.
        :rtype: str
        :raises ValueError: If `model` is not in the form of
            `<model_provider>/<model_name>`, with a provider and a model name.
        """
        provider, _, model_name = model.partition("/")
        if not provider.strip() or not model_name.strip():
            raise ValueError(
                f"Model identifier must be in the form of `<model_provider>/<model_name>`. "
                f"See {cls._get_providers_url()} for the list of supported providers."
            )
        # Check what the specific kind of the model requires of the model identifier
        cls._validate_kind_specific_model_id(model)
        return model

    @classmethod
    def _get_providers_url(cls) -> str:
        """
        Returns the address of the list of the providers that serve models of
        this kind, given in the error on a model identifier without a provider or
        a model name. To be overridden in the subclasses of the kinds of models
        that fewer providers serve.

        :return: The address.
        :rtype: str
        """
        return "https://docs.litellm.ai/docs/providers"

    @classmethod
    def _validate_kind_specific_model_id(cls, model: str) -> None:
        """
        Validates the model identifier against what the specific kind of the model
        requires of it, e.g. a provider that serves models of that kind. Does
        nothing by default: to be overridden in the subclasses that have such
        requirements.

        Called when the model identifier is validated, after it is checked to be
        in the form of ``<model_provider>/<model_name>``.

        :param model: The model identifier.
        :type model: str
        :return: None
        :rtype: None
        :raises ValueError: If the model identifier does not meet the requirements.
        """
        return

    @field_validator("fallback_models")
    @classmethod
    def _validate_fallback_models(
        cls,
        fallback_models: list[_DocumentModel],
    ) -> list[_DocumentModel]:
        """
        Validates the ``fallback_models`` input to ensure each model meets the expected
        condition of being a fallback model.

        :param fallback_models: The list of _DocumentModel instances to be validated.
        :type fallback_models: list[_DocumentModel]
        :return: The valid fallback_models that meet the expected criteria.
        :rtype: list[_DocumentModel]
        :raises ValueError: If any of the ``fallback_models`` is not a fallback model, as
            indicated by the ``is_fallback`` attribute set to ``False``.
        """
        for fallback_llm in fallback_models:
            if not fallback_llm.is_fallback:
                raise ValueError(
                    f"Fallback {fallback_llm._kind_name} must be a fallback model. "
                    f"Use `is_fallback=True`."
                )
        return fallback_models

    @model_validator(mode="after")
    def _ensure_private_attrs(self) -> Self:
        """
        Ensures private attributes are available for any code in/after this validator.

        :return: The instance of the current model after setting private attributes.
        :rtype: Self
        """
        self._set_private_attrs()
        return self

    @model_validator(mode="after")
    def _validate_document_model_post(self) -> Self:
        """
        Validate the integrity of the model after initialization: its pricing params
        and its fallback models.

        :return: The instance of the current model after successful validation.
        :rtype: Self
        :raises ValueError: If the model is not properly configured.
        """

        # pricing_details and auto_pricing are mutually exclusive
        if self.pricing_details is not None and self.auto_pricing:
            raise ValueError(
                "`pricing_details` cannot be set together with `auto_pricing=True`. "
                "Provide manual ModelPricing or enable auto_pricing, not both."
            )

        if (
            any(self.model.startswith(provider) for provider in _LOCAL_MODEL_PROVIDERS)
            and self.auto_pricing
        ):
            raise ValueError(
                f"`auto_pricing=True` is not supported for local models, "
                f"such as `{self.model}`. "
                f"Disable `auto_pricing` or provide explicit `pricing_details`."
            )

        # The models are named in the messages by their kind, e.g. as LLMs.
        # A fallback model may be of another kind than the main one.
        kind = self._kind_name

        # Fallback model validation
        if self.is_fallback and self.fallback_models:
            raise ValueError(
                f"Fallback {kind} cannot have its own fallback "
                f"{_get_common_kind_name([self, *self.fallback_models])}s "
                f"and must be attached to a non-fallback model."
            )

        # A fallback model with the same config params as the main model or as another
        # fallback model is redundant. This is checked when the fallback models are
        # set, i.e. when the model is created with them or they are assigned, except
        # when the model is deserialized: the API credentials are removed from
        # the serialized data, i.e. the models that differ only in `api_key` or
        # `api_base` (e.g. the same model served from another endpoint) have the same
        # config params in such data. For the same reason, this is not checked when
        # another param is assigned: the API credentials of a deserialized model and
        # of its fallback models are set again one by one, i.e. some of these models
        # have the same config params until all the credentials are set.
        fallback_models_are_set = len(self.fallback_models) != len(
            self._validated_fallback_models
        ) or any(
            current is not validated
            for current, validated in zip(
                self.fallback_models, self._validated_fallback_models, strict=True
            )
        )
        check_same_config = (
            fallback_models_are_set and not _is_deserialization_in_progress()
        )

        def get_config_params(llm: _DocumentModel) -> dict[str, Any]:
            """
            Returns the config params of the model to compare it with another model:
            without the `is_fallback` and `fallback_models` params, and with the tools
            as a set, as the order of the tools makes no difference.

            :param llm: The model to get the config params of.
            :type llm: _DocumentModel
            :return: The config params by name.
            :rtype: dict[str, Any]
            """
            config_params = {
                k: v
                for k, v in llm.__dict__.items()
                if k not in ["is_fallback", "fallback_models"]
            }
            if config_params.get("tools") is not None:
                config_params["tools"] = set(config_params["tools"])
            # Models of different classes are different, whatever their config params
            config_params["__class__"] = type(llm)
            return config_params

        # Config params of the main model and of the fallback models validated so far
        main_llm_dict = get_config_params(self)
        fallback_llm_dicts: list[dict[str, Any]] = []

        for fallback_llm in self.fallback_models:
            fallback_kind = fallback_llm._kind_name

            # Check for the consistency of the fallback model role
            if fallback_llm.role != self.role:
                raise ValueError(
                    f"The fallback {fallback_kind} must have the same role `{self.role}` as the main one."
                )

            # Check the params that the specific kind of the model requires its
            # fallback models to share with it, e.g. the output language of an LLM
            self._validate_kind_specific_fallback(fallback_llm)

            # Check that the fallback model is not the replica of the main model or of
            # another fallback model, just with different `is_fallback` and
            # `fallback_models` params.
            # Only the models of the same kind can have the same config params.
            fallback_llm_dict = get_config_params(fallback_llm)
            if check_same_config:
                if main_llm_dict == fallback_llm_dict:
                    raise ValueError(
                        f"Fallback {fallback_kind} must not have the exact same config params as the main {kind}."
                    )
                if fallback_llm_dict in fallback_llm_dicts:
                    raise ValueError(
                        f"Fallback {fallback_kind}s must not have the exact same config params as each other."
                    )
            fallback_llm_dicts.append(fallback_llm_dict)

        # The fallback models are valid, i.e. are not to be checked for redundancy again
        self._validated_fallback_models = tuple(self.fallback_models)

        # Update the state derived from the params of the specific kind of the model,
        # and emit the warnings on these params, now that all the checks have passed
        self._finish_kind_specific_validation()

        # Update what the prices of the model are looked up by, in case `model` or
        # `auto_pricing` has changed
        self._update_auto_pricing_ids()

        return self

    def _validate_kind_specific_fallback(self, fallback_model: _DocumentModel) -> None:
        """
        Validates a fallback model against the params that the specific kind of
        the current model requires its fallback models to share with it. Does nothing
        by default: to be overridden in the subclasses that have such params.

        Called for each fallback model after its role is validated, and before it is
        checked for being a replica of the current model or of another fallback model.

        :param fallback_model: The fallback model to validate.
        :type fallback_model: _DocumentModel
        :return: None
        :rtype: None
        :raises ValueError: If the fallback model does not share such a param
            with the current model.
        """
        return

    def _finish_kind_specific_validation(self) -> None:
        """
        Updates the state derived from the params of the specific kind of the model,
        and emits the warnings on these params, after all the params of the model
        are validated. Does nothing by default: to be overridden in the subclasses
        that have such state or warnings.

        :return: None
        :rtype: None
        """
        return

    def _eq_deserialized_model_config(self, other: _DocumentModel) -> bool:
        """
        Custom config equality method to compare this model with a deserialized instance.

        Compares the __dict__ of both instances and performs specific checks for
        certain attributes that require special handling: first for what models
        of all kinds have, then for what only the specific kind of the model has
        (see ``_eq_deserialized_kind_specific_config``).

        Note that, by default, the reconstructed deserialized model will be only partially
        equal (==) to the original one, as the api credentials are redacted, and the async
        limiter and the async lock are not serialized and point to different objects
        in memory post-initialization. Also, usage and cost are reset by default pre-serialization.

        :param other: Another model instance to compare with
        :type other: _DocumentModel
        :return: True if the instances are equal, False otherwise
        :rtype: bool
        """

        kind = self._kind_name

        # A model deserialized as an instance of another class is another model
        if type(self) is not type(other):
            logger.debug(f"Class of deserialized {kind} is different.")
            return False

        # Create a copy of the dictionaries to modify
        self_dict = self.__dict__.copy()
        other_dict = other.__dict__.copy()

        # Fallback models are compared separately, each with this same method
        self_fallback_models = self_dict.pop("fallback_models")
        other_fallback_models = other_dict.pop("fallback_models")
        if len(self_fallback_models) != len(other_fallback_models):
            raise RuntimeError(f"Deserialized fallback {kind}s were not properly set")
        for self_fallback_llm, other_fallback_llm in zip(
            self_fallback_models, other_fallback_models, strict=True
        ):
            if not self_fallback_llm._eq_deserialized_model_config(other_fallback_llm):
                logger.debug(
                    f"Fallback {kind} config of deserialized {kind} is different."
                )
                return False

        # Skip checks for api_key and api_base that were redacted pre-serialization
        self_dict.pop("api_key")
        other_dict.pop("api_key")
        self_dict.pop("api_base")
        other_dict.pop("api_base")
        if not (other.api_key is None and other.api_base is None):
            raise RuntimeError(
                f"Deserialized {kind} has api_key or api_base set, "
                f"while API credentials should have been redacted pre-serialization"
            )

        # Compare the modified dictionaries
        if self_dict != other_dict:
            logger.debug(f"{kind} __dict__ of deserialized {kind} is different.")
            return False

        # Special checks for specific private attributes

        # Check that usage and cost stats were reset pre-serialization
        if not (other._usage == _ModelUsage() and other._cost == _ModelCost()):
            raise RuntimeError(
                "Usage and cost stats were not properly reset during serialization"
            )

        # Check _async_limiter
        if (
            self._async_limiter.time_period != other._async_limiter.time_period
            or self._async_limiter.max_rate != other._async_limiter.max_rate
        ):
            logger.debug(f"Async limiter params of deserialized {kind} are different.")
            return False

        # Check _state_lock
        if not (
            isinstance(self._state_lock, _StateLock)
            and isinstance(other._state_lock, _StateLock)
        ):
            logger.debug(f"State lock of deserialized {kind} is different.")
            return False

        # Check _private_attrs_initialized
        if self._private_attrs_initialized != other._private_attrs_initialized:
            logger.debug(
                f"`_private_attrs_initialized` of deserialized {kind} is different."
            )
            return False

        # Check what only the specific kind of the model has
        return self._eq_deserialized_kind_specific_config(other)

    def _eq_deserialized_kind_specific_config(self, other: _DocumentModel) -> bool:
        """
        Compares what only the specific kind of the model has with the same
        of a deserialized instance of the same class, e.g. the prompts and
        the capabilities of an LLM. Nothing is compared by default: to be overridden
        in the subclasses whose instances have such attributes.

        Called at the end of ``_eq_deserialized_model_config``, i.e. when what models
        of all kinds have is found to be equal.

        :param other: Another instance of the same class to compare with
        :type other: _DocumentModel
        :return: True if the instances are equal in what is compared, False otherwise
        :rtype: bool
        """
        return True

    def _get_raw_usage(self) -> _ModelUsage:
        """
        Retrieves the raw usage information of the model.

        :return: _ModelUsage object containing usage data for the model.
        :rtype: _ModelUsage
        """
        return self._usage

    def _get_raw_cost(self) -> _ModelCost:
        """
        Retrieves the cost information of the model, quantized for reporting.

        The internal accumulators keep full precision. Quantization is applied
        only on access to ensure stable presentation while avoiding stepwise
        rounding errors during accumulation.

        :return: _ModelCost object containing quantized cost data for the model.
        :rtype: _ModelCost
        """

        if self.pricing_details is None and not self.auto_pricing:
            kind = self._kind_name
            logger.info(
                f"No pricing params provided for the {kind} `{self.model}`"
                f"{f' with role `{self.role}`' if self.role else ''}. "
                f"Its costs are not calculated: set `pricing_details`, or "
                f"`auto_pricing=True`, to calculate them."
            )

        # Quantize for presentation without mutating internal state
        input_q = self._cost.input.quantize(_COST_QUANT, rounding=ROUND_HALF_UP)
        output_q = self._cost.output.quantize(_COST_QUANT, rounding=ROUND_HALF_UP)
        total_q = (input_q + output_q).quantize(_COST_QUANT, rounding=ROUND_HALF_UP)
        return _ModelCost(input=input_q, output=output_q, total=total_q)

    def get_usage(self) -> list[_ModelUsageOutputContainer]:
        """
        Retrieves the usage information of the model and of its fallback models,
        if configured.

        This method collects token usage statistics for the current model instance and
        for its fallback models (if configured), providing insights into API consumption.

        :return: A list of usage statistics containers for the model and its
            fallback models, in the order in which they are tried, each with
            ``model``, ``role``, ``is_fallback`` and ``usage`` (``input`` and
            ``output`` tokens, and ``calls``).
        :rtype: list[_ModelUsageOutputContainer]
        """

        # Safe cast: _get_usage_or_cost with retrieval_type="usage"
        # returns only list of _ModelUsageOutputContainer
        return cast(
            list["_ModelUsageOutputContainer"],
            self._get_usage_or_cost(retrieval_type="usage"),
        )

    def get_cost(self) -> list[_ModelCostOutputContainer]:
        """
        Retrieves the accumulated cost information of the model and of its fallback
        models, if configured.

        This method collects cost statistics for the current model instance and for its
        fallback models (if configured), providing insights into API usage expenses.

        The costs are added up unrounded, and rounded to 5 decimal places when they
        are retrieved: the cost of a small call can be rounded to zero.

        :return: A list of cost statistics containers for the model and its
            fallback models, in the order in which they are tried, each with
            ``model``, ``role``, ``is_fallback`` and ``cost`` (``input``, ``output``
            and ``total``, as ``Decimal``).
        :rtype: list[_ModelCostOutputContainer]
        """

        # Safe cast: _get_usage_or_cost with retrieval_type="cost"
        # returns only list of _ModelCostOutputContainer
        return cast(
            list["_ModelCostOutputContainer"],
            self._get_usage_or_cost(retrieval_type="cost"),
        )

    def reset_usage_and_cost(self) -> None:
        """
        Resets the usage and cost statistics for the model and its fallback models
        (if configured).

        This method clears accumulated usage and cost data, which is useful when processing
        multiple documents sequentially and tracking metrics for each document separately.

        :return: None
        :rtype: None
        """

        for llm in [self, *self.fallback_models]:
            llm._usage = _ModelUsage()
            llm._cost = _ModelCost()

    def _calculate_auto_pricing_costs(
        self,
        input_tokens: int,
        output_tokens: int,
        cache_read_tokens: int = 0,
        cache_write_tokens: int = 0,
    ) -> tuple[Decimal, Decimal]:
        """
        Utility method to calculate costs using genai-prices for the given
        input/output token counts. Requires `_auto_pricing_provider_id` and
        `_auto_pricing_model_ref` to be set.

        The input tokens read from and written to the prompt cache are priced
        at the cache prices of the model, where genai-prices has such prices,
        and as regular input tokens otherwise.

        :param input_tokens: Number of input tokens, including the tokens read from
            and written to the prompt cache
        :type input_tokens: int
        :param output_tokens: Number of output tokens
        :type output_tokens: int
        :param cache_read_tokens: Number of input tokens read from the prompt cache.
            Defaults to 0.
        :type cache_read_tokens: int
        :param cache_write_tokens: Number of input tokens written to the prompt cache.
            Defaults to 0.
        :type cache_write_tokens: int
        :return: Tuple of (input_cost, output_cost) as Decimals, where the input cost
            includes the cost of the tokens read from and written to the prompt cache
        :rtype: tuple[Decimal, Decimal]
        :raises LookupError: If auto-pricing provider/model are not set
        :raises Exception: Propagates exceptions from genai-prices lookup/calculation
        """

        if (
            self._auto_pricing_provider_id is None
            or self._auto_pricing_model_ref is None
        ):
            raise LookupError(
                f"Auto-pricing provider/model are not set for this {self._kind_name} instance"
            )

        # Cache tokens are a part of the input tokens, in genai-prices as well
        usage = _GPUsage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_read_tokens=cache_read_tokens,
            cache_write_tokens=cache_write_tokens,
        )

        if self.auto_pricing_refresh and not self._auto_pricing_refresh_attempted:
            # Attempt price update only once, as it involves a network call
            self._auto_pricing_refresh_attempted = True
            kind = self._kind_name
            with _GPUpdatePrices() as update_prices:
                logger.info(
                    f"Updating {kind} API prices since `auto_pricing_refresh=True` for model `{self.model}`"
                )
                try:
                    update_prices.wait()
                    logger.info(f"Finished updating {kind} API prices")
                except Exception as e:  # noqa: BLE001 - a failed price update is logged
                    logger.error(f"Error updating {kind} API prices: {e}.")
                price_data = _calc_auto_price(
                    usage,
                    model_ref=self._auto_pricing_model_ref,
                    provider_id=self._auto_pricing_provider_id,
                )
        else:
            price_data = _calc_auto_price(
                usage,
                model_ref=self._auto_pricing_model_ref,
                provider_id=self._auto_pricing_provider_id,
            )
        input_cost = Decimal(str(price_data.input_price))
        output_cost = Decimal(str(price_data.output_price))
        return input_cost, output_cost

    def _increment_cost(self, usage: _ModelUsage) -> None:
        """
        Calculates and increments the self._cost attribute values based on
        the additional usage details provided. Relevant only if the user has
        provided pricing details for the model or if auto-pricing is enabled.

        :param usage: _ModelUsage instance containing usage information on
                      additional number of input and output tokens processed,
                      including the input tokens read from and written to
                      the prompt cache, and on the calls that used these tokens.
        :type usage: _ModelUsage

        :return: None
        :rtype: None
        """

        if self.pricing_details or self.auto_pricing:
            mil_dec = Decimal(1000000)
            cost_input: Decimal = Decimal(0)
            cost_output: Decimal = Decimal(0)

            if self.pricing_details:
                pricing = self.pricing_details
                input_price = Decimal(str(pricing.input_per_1m_tokens))
                # Cache tokens are a part of the input tokens, and are priced
                # as regular input tokens unless they have a price of their own
                cache_read_price = (
                    input_price
                    if pricing.cache_read_per_1m_tokens is None
                    else Decimal(str(pricing.cache_read_per_1m_tokens))
                )
                cache_write_price = (
                    input_price
                    if pricing.cache_write_per_1m_tokens is None
                    else Decimal(str(pricing.cache_write_per_1m_tokens))
                )
                regular_input = usage.input - usage.cache_read - usage.cache_write
                cost_input = (
                    Decimal(str(regular_input)) * input_price
                    + Decimal(str(usage.cache_read)) * cache_read_price
                    + Decimal(str(usage.cache_write)) * cache_write_price
                ) / mil_dec
                cost_output = (Decimal(str(usage.output)) / mil_dec) * Decimal(
                    str(pricing.output_per_1m_tokens)
                )

            elif self.auto_pricing:
                # Use genai-prices to calculate input/output costs
                if (
                    self._auto_pricing_provider_id is None
                    or self._auto_pricing_model_ref is None
                ):
                    # If not set, skip cost update
                    return
                try:
                    # Each call is priced on its own, as the prices of some models
                    # depend on the number of input tokens in a request (price tiers),
                    # which the usage summed up over several calls would misrepresent
                    call_costs = [
                        self._calculate_auto_pricing_costs(
                            call._input_tokens,
                            call._output_tokens,
                            cache_read_tokens=call._cache_read_tokens,
                            cache_write_tokens=call._cache_write_tokens,
                        )
                        for call in usage.calls
                    ]
                    if not all(
                        isinstance(cost, Decimal)
                        for call_cost in call_costs
                        for cost in call_cost
                    ):
                        raise RuntimeError("Auto-pricing returned non-Decimal values")
                    cost_input = sum(
                        (call_cost[0] for call_cost in call_costs), Decimal(0)
                    )
                    cost_output = sum(
                        (call_cost[1] for call_cost in call_costs), Decimal(0)
                    )
                except Exception as e:  # noqa: BLE001 - auto-pricing is skipped on any error
                    # Attributed to the line of the calling code that called the method
                    # that made the calls, e.g. an extraction method. The usage of
                    # the calls is recorded before, so that it is kept if a warning
                    # filter makes the warning an error, e.g. to stop a run whose cost
                    # is not known.
                    _warn_from_caller_code(
                        f"Unable to fetch pricing data for model `{self.model}`: {e}. "
                        "Auto-pricing is skipped. "
                        f"{self._get_missing_auto_pricing_advice()}",
                        category=UnknownPricesWarning,
                    )
                else:
                    # Checked after the calculation, as it can refresh the pricing
                    # data. There are no calls to price if no request was made,
                    # e.g. for the concepts of an aspect without paragraphs.
                    unusable_prices_msg = (
                        self._get_unusable_auto_prices_msg() if call_costs else None
                    )
                    if unusable_prices_msg is not None:
                        cost_input = cost_output = Decimal(0)
                        _warn_from_caller_code(
                            unusable_prices_msg, category=UnknownPricesWarning
                        )

            cost_total = cost_input + cost_output

            # Accumulate with full precision; quantization happens on read
            self._cost.input += cost_input
            self._cost.output += cost_output
            self._cost.total += cost_total

    async def _update_usage_and_cost(
        self, result: tuple[Any, _ModelUsage] | None
    ) -> None:
        """
        Updates the model usage and cost details based on the given processing result.
        This method modifies the model instance's usage statistics, whether or not pricing
        params are provided, and increments the associated cost if they are provided.

        :param result: A tuple containing an optional value and usage data. The usage
            data is used to update the instance's input and output usage, as well as
            the total cost. If the result is None, the method does nothing.
        :type result: tuple[Any, _ModelUsage]
        :return: None
        :rtype: None
        """

        with self._state_lock:
            if result is None:
                return
            new_usage = result[1]
            # Tokens data
            self._usage.input += new_usage.input
            self._usage.output += new_usage.output
            self._usage.cache_read += new_usage.cache_read
            self._usage.cache_write += new_usage.cache_write
            # Calls data
            self._usage.calls += new_usage.calls
            # Pricing data (if pricing is configured), last: a warning that
            # the prices are not known can be made an error by a warning filter
            self._increment_cost(new_usage)

    async def _update_usage_and_cost_of_results(
        self, results: Sequence[tuple[Any, _ModelUsage]]
    ) -> None:
        """
        Updates the model usage and cost details based on several processing results,
        e.g. those of the calls that are made concurrently. The usage of each result is
        recorded, also when the update raises an error for some of them, e.g. as
        the prices of the model are not known and a warning filter makes the warning
        an error.

        :param results: The processing results, as for `_update_usage_and_cost`.
        :type results: Sequence[tuple[Any, _ModelUsage]]
        :return: None
        :rtype: None
        :raises Exception: The first error that the update raised, if any, once
            the usage of all the results is recorded.
        """
        first_error: Exception | None = None
        for result in results:
            try:
                await self._update_usage_and_cost(result)
            except Exception as e:  # noqa: BLE001 - raised below
                first_error = first_error or e
        if first_error is not None:
            raise first_error

    def _get_unusable_auto_prices_msg(self) -> str | None:
        """
        Returns the message of the warning for the prices that the pricing data has
        for the model, if the costs of its calls are not to be calculated with them.
        Any prices found are used by default: to be overridden in the subclasses for
        whose models the pricing data can have the prices of other requests.

        :return: The message, or None if the prices can be used.
        :rtype: str | None
        """
        return None

    def _get_missing_auto_pricing_advice(self) -> str:
        """
        Returns the advice for the warnings issued when the pricing data of the model
        cannot be fetched. Unless the refresh of the pricing data is already enabled,
        it is suggested first, as the pricing data bundled with genai-prices may not
        include a recently released model.

        :return: Advice on getting the costs of the model calculated
        :rtype: str
        """

        if self.auto_pricing_refresh:
            return (
                "Consider setting `pricing_details=ModelPricing(...)` "
                "or disabling auto-pricing."
            )
        return (
            "The bundled pricing data may not include recently released models: "
            "consider setting `auto_pricing_refresh=True` to fetch the latest "
            "pricing data, setting `pricing_details=ModelPricing(...)`, "
            "or disabling auto-pricing."
        )

    def _update_auto_pricing_ids(self) -> None:
        """
        Updates the provider and the model by which genai-prices looks up the prices
        of the model, after the params of the model are validated, i.e. when
        the model is created and when a value is assigned to its param.

        They are derived from `model` when the automatic pricing is enabled, and
        derived again when `model` is changed, so that the costs are calculated with
        the prices of the current model. They are unset when the automatic pricing
        is disabled. When another param is assigned, they are left as they are,
        i.e. the pricing data is not looked up, and its absence not warned about,
        again. If the assignment is rejected here, they are those of the model that
        is kept.

        :return: None
        :rtype: None
        """
        if not self.auto_pricing:
            self._auto_pricing_provider_id = None
            self._auto_pricing_model_ref = None
            self._auto_pricing_source_model = None
            return
        if self._auto_pricing_source_model == self.model:
            return

        ids_before = (
            self._auto_pricing_provider_id,
            self._auto_pricing_model_ref,
            self._auto_pricing_source_model,
        )
        # Not left from the previous model if they cannot be derived from this one
        self._auto_pricing_provider_id = None
        self._auto_pricing_model_ref = None
        self._auto_pricing_source_model = self.model
        try:
            self._set_provider_and_model_for_auto_pricing()
        except Exception:
            # e.g. as a warning filter makes the warning that the model has no prices
            # an error. A rejected assignment restores the fields only: without
            # this, the prices of the rejected model would be looked up for the costs.
            (
                self._auto_pricing_provider_id,
                self._auto_pricing_model_ref,
                self._auto_pricing_source_model,
            ) = ids_before
            raise

    def _get_auto_pricing_provider_id(self, provider: str) -> str:
        """
        Returns the ID of the provider under which genai-prices has the prices
        of the model.

        :param provider: The provider in the identifier of the model, i.e. the part
            of `model` before the first "/".
        :type provider: str
        :return: The ID of the provider for genai-prices, which is the provider
            in the identifier of the model.
        :rtype: str
        """
        return provider

    def _set_provider_and_model_for_auto_pricing(self) -> None:
        """
        Sets (provider_id, model_ref) pair for genai-prices from `model` field.
        Does nothing when local models are detected.

        :return: None
        :rtype: None
        """

        if any(self.model.startswith(provider) for provider in _LOCAL_MODEL_PROVIDERS):
            # Local models are not supported for auto-pricing
            return

        # From `model`, which is validated as "<provider>/<model name>"
        provider, _, model_ref = self.model.partition("/")
        provider_id = self._get_auto_pricing_provider_id(provider)
        self._auto_pricing_provider_id = provider_id
        self._auto_pricing_model_ref = model_ref

        # Probe calculation with dummy tokens.
        try:
            self._calculate_auto_pricing_costs(1000, 25000)
        except Exception as e:  # noqa: BLE001 - auto-pricing is skipped on any error
            warning_msg = (
                f"Unable to fetch pricing data for model `{self.model}`: {e}. "
                "Auto-pricing will be skipped. "
                f"{self._get_missing_auto_pricing_advice()}"
            )
            _warn_from_caller_code(warning_msg, category=UnknownPricesWarning)


@_disable_direct_initialization
class _DocumentModelGroup(_GenericModelProcessor):
    """
    Internal implementation of the ``DocumentModelGroup`` class.
    """

    models: list[_DocumentModel] = Field(
        ...,
        min_length=2,
        description=(
            "List of models (LLMs, decision models, or both) with unique roles, i.e. "
            "at most one model without a role; minimum 2. An aspect/concept is routed "
            "to the model with the `role` equal to the `model_role` of the aspect/concept."
        ),
    )
    output_language: LanguageRequirement = Field(
        default="en",
        description=(
            "Language for generated textual output (string values, justifications, "
            "explanations): a BCP 47 language tag, e.g. 'en', 'ja', 'zh-Hant' or "
            "'pt-BR', stored in its standard form, or 'adapt' for the language of "
            "the document/image. "
            "Must be consistent across all LLMs in the group. "
            "Applies to the extraction prompts of the LLMs, and to their default "
            "system messages."
        ),
    )

    # The text of a validation error of a group does not show the inputs of
    # the validation either. The models of a group are shown without their API
    # keys, but an API key that is passed to the group itself by mistake (a group
    # has no such param: the key is set for each model) would be shown in the text
    # of the error that rejects it, as the value of any input that is not a model.
    # Such a key is also redacted in the inputs that the `errors()` and `json()`
    # methods of the error return (see `_ApiKeyRedactionMixin`).
    model_config = ConfigDict(hide_input_in_errors=True)

    @property
    def is_group(self) -> bool:
        """
        Returns True indicating this is a group of models.

        :return: Always True for DocumentModelGroup instances.
        :rtype: bool
        """
        return True

    @property
    def list_roles(self) -> list[str | None]:
        """
        Returns a list of all roles assigned to the models in this group.

        :return: A list of model roles, with None standing for the model without a role
        :rtype: list[str | None]
        """
        return [i.role for i in self.models]

    @property
    def _llms(self) -> list[_DocumentLLM]:
        """
        Returns the LLMs of the group, i.e. its models other than those of
        the kinds that generate no text, such as decision models. The params
        that only LLMs have, e.g. the output language and the tools, apply
        to these models of the group only.

        :return: The models of the group that are LLMs, in the order of the group.
        :rtype: list[_DocumentLLM]
        """
        # Imported here, as the module that defines LLMs imports this module
        from contextgem.internal.base.llms import _DocumentLLM

        return [model for model in self.models if isinstance(model, _DocumentLLM)]

    def group_update_output_language(
        self, output_language: LanguageRequirement
    ) -> None:
        """
        Updates the output language for all LLMs in the group.

        :param output_language: The new output language to set for all LLMs:
            a BCP 47 language tag, e.g. "ja" or "zh-Hant", or "adapt"
        :type output_language: LanguageRequirement
        :return: None
        :rtype: None
        :raises ValueError: If the output language is not valid. The LLMs then
            keep their output language.
        """
        # Imported here, as the module that defines LLMs imports this module
        from contextgem.internal.base.llms import _DocumentLLM

        # A fallback LLM must have the output language of the LLM that it replaces,
        # which is checked when the language of that LLM is assigned: its fallback
        # LLMs get the language first
        llms: list[_DocumentLLM] = []
        for llm in self._llms:
            llms.extend(
                fallback_model
                for fallback_model in llm.fallback_models
                if isinstance(fallback_model, _DocumentLLM)
            )
            llms.append(llm)
        previous_output_languages = [llm.output_language for llm in llms]
        try:
            for llm in llms:
                llm.output_language = output_language
            self.output_language = output_language
        except ValueError:
            # The languages assigned before the failure are put back, in the same
            # order, so that the group is left as it was
            for llm, previous_output_language in zip(
                llms, previous_output_languages, strict=True
            ):
                llm.output_language = previous_output_language
            raise
        logger.info(
            f"Updated output language for all LLMs in the group to `{self.output_language}`"
        )

    def _eq_deserialized_llm_config(
        self,
        other: _DocumentModelGroup,
    ) -> bool:
        """
        Custom config equality method to compare this _DocumentModelGroup with a deserialized instance.

        Uses the `_eq_deserialized_model_config` method of each model in the group, of any
        kind, to compare it with its counterpart, including fallbacks, if any.

        :param other: Another _DocumentModelGroup instance to compare with
        :type other: _DocumentModelGroup
        :return: True if the instances are equal, False otherwise
        :rtype: bool
        """
        for self_llm, other_llm in zip(self.models, other.models, strict=True):
            if not self_llm._eq_deserialized_model_config(other_llm):
                return False
        return True

    def _warn_tools_ignored_if_enabled(self) -> None:
        """
        Warns if any LLM in the group has tools configured, since tools are ignored
        during extraction workflows. Tools are only supported in ``llm.chat(...)``.

        :return: None
        :rtype: None
        """
        models_with_tools = [llm.model for llm in self._llms if llm.tools]
        if models_with_tools:
            models_with_tools_list = ", ".join(models_with_tools)
            _warn_from_caller_code(
                "Tool calling is ignored during extraction workflows. "
                f"Models with tools configured: {models_with_tools_list}. "
                "Tools are only supported in `llm.chat(...)`."
            )

    @field_validator("models")
    @classmethod
    def _validate_models(cls, models: list[_DocumentModel]) -> list[_DocumentModel]:
        """
        Validates the provided list of models ensuring that each
        model has a unique role within the group, so that each aspect/concept
        is routed to a single model. No role (None) also counts as a role,
        i.e. only one model in the group can have no role.

        :param models: A list of `_DocumentModel` instances to be validated.
        :type models: list[_DocumentModel]
        :return: A validated list of `_DocumentModel` instances.
        :rtype: list[_DocumentModel]
        :raises ValueError: If not all model roles are unique.
        """
        seen_roles = set()
        for llm in models:
            if llm.role in seen_roles:
                raise ValueError(
                    _get_non_unique_model_roles_msg(_get_common_kind_name(models))
                )
            seen_roles.add(llm.role)
        return models

    def get_usage(
        self, model_role: str | None = None
    ) -> list[_ModelUsageOutputContainer]:
        """
        Retrieves the usage information of the models in the group, filtered by the specified
        model role if provided.

        :param model_role: Optional; A string representing the role of the model to filter
            the usage data, validated in the same way as the roles assigned to models.
            If None, returns usage for all models in the group, including the model
            without a role.
        :type model_role: str | None
        :return: A list of usage statistics containers for the specified models and their fallbacks.
        :rtype: list[_ModelUsageOutputContainer]
        :raises ValueError: If the specified role is invalid, or if no model with
            the specified role exists in the group.
        """
        # Safe cast: _get_usage_or_cost with retrieval_type="usage"
        # returns only list of _ModelUsageOutputContainer
        return cast(
            list["_ModelUsageOutputContainer"],
            self._get_usage_or_cost(retrieval_type="usage", model_role=model_role),
        )

    def get_cost(
        self, model_role: str | None = None
    ) -> list[_ModelCostOutputContainer]:
        """
        Retrieves the accumulated cost information of the models in the group, filtered by the specified
        model role if provided.

        The costs are added up unrounded, and rounded to 5 decimal places when they
        are retrieved: the cost of a small call can be rounded to zero.

        :param model_role: Optional; A string representing the role of the model to filter
            the cost data, validated in the same way as the roles assigned to models.
            If None, returns cost for all models in the group, including the model
            without a role.
        :type model_role: str | None
        :return: A list of cost statistics containers for the specified models and their fallbacks.
        :rtype: list[_ModelCostOutputContainer]
        :raises ValueError: If the specified role is invalid, or if no model with
            the specified role exists in the group.
        """
        # Safe cast: _get_usage_or_cost with retrieval_type="cost"
        # returns only list of _ModelCostOutputContainer
        return cast(
            list["_ModelCostOutputContainer"],
            self._get_usage_or_cost(retrieval_type="cost", model_role=model_role),
        )

    def reset_usage_and_cost(self, model_role: str | None = None) -> None:
        """
        Resets the usage and cost statistics for models in the group.

        This method clears accumulated usage and cost data, which is useful when processing
        multiple documents sequentially and tracking metrics for each document separately.

        :param model_role: Optional; A string representing the role of the model to reset statistics for,
            validated in the same way as the roles assigned to models. If None, resets statistics
            for all models in the group, including the model without a role.
        :type model_role: str | None
        :return: None
        :rtype: None
        :raises ValueError: If the specified role is invalid, or if no model with
            the specified role exists in the group.
        """

        if model_role is not None:
            # Validate the role in the same way as the roles assigned to models,
            # e.g. remove the surrounding whitespace
            model_role = _validate_model_role(model_role)
            try:
                llm = next(i for i in self.models if i.role == model_role)
                llm.reset_usage_and_cost()
            except StopIteration:
                raise ValueError(
                    f"No {_get_common_kind_name(self.models)} with the given role "
                    f"`{model_role}` was found in group."
                ) from None
        else:
            for llm in self.models:
                llm.reset_usage_and_cost()

    @model_validator(mode="after")
    def _validate_document_model_group_post(self) -> Self:
        """
        Validates the model group to ensure consistency of the `output_language`
        attribute across all LLMs within the group. The models of the group that
        generate no text, such as decision models, have no output language.

        :return: The model group instance after successful validation.
        :rtype: Self
        :raises ValueError: Raised if any LLM's `output_language` differs from the
            group's `output_language`.
        """

        if any(i.output_language != self.output_language for i in self._llms):
            raise ValueError(
                "All LLMs in the group must have the same value of "
                "`output_language` attribute as the group."
            )
        return self
