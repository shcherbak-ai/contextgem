# SPDX-FileCopyrightText: Shcherbak AI AS
# SPDX-License-Identifier: Apache-2.0

"""
Module defining tests for usage, cost and pricing.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import threading
import time
import types
import warnings
from collections.abc import Generator
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
from decimal import Decimal
from typing import Any, Self, cast
from unittest.mock import patch

import pytest
from genai_prices import UpdatePrices, data_snapshot
from genai_prices.types import ClauseEquals, ModelInfo, ModelPrice
from litellm.types.decisions import (
    OpenAIDecisionInputTokensDetails,
    OpenAIDecisionResponse,
    OpenAIDecisionUsage,
    OpenAIPredicateAnswer,
)

from contextgem.internal.base import llms as llms_module
from contextgem.internal.base import models as models_module
from contextgem.internal.base.concepts import _Concept
from contextgem.internal.data_models import _ModelCall, _ModelCost, _ModelUsage
from contextgem.internal.exceptions import ModelAPIError
from contextgem.internal.loggers import logger
from contextgem.internal.utils import _get_llm_cache_token_counts
from contextgem.public import (
    BooleanConcept,
    ContextGemWarning,
    Document,
    DocumentDecisionModel,
    DocumentLLM,
    DocumentModelGroup,
    ModelPricing,
    RatingConcept,
    StringConcept,
    UnknownPricesWarning,
)
from tests.base import BaseTest
from tests.utils import get_test_document_text


class _PriceRefreshStub:
    """
    Stand-in for the price update of genai-prices (``UpdatePrices``), which fetches
    no data: it adds the given prices of models to the pricing data in use, in which
    they replace the prices that the models have, and which stays in use afterwards,
    as it does in genai-prices.

    :ivar prices: The prices to add, by the models, each named with its provider.
    :vartype prices: dict[str, ModelPrice]
    :ivar n_refreshes: The number of updates made.
    :vartype n_refreshes: int
    """

    def __init__(self, prices: dict[str, ModelPrice]) -> None:
        self.prices = prices
        self.n_refreshes = 0

    @contextmanager
    def installed(self) -> Generator[None]:
        """
        Replaces the price update with the stand-in, and restores the pricing data
        in use afterwards, which the whole process shares.
        """
        with (
            patch.object(models_module, "_GPUpdatePrices", lambda: self),
            patch.object(
                data_snapshot, "_custom_snapshot", data_snapshot._custom_snapshot
            ),
        ):
            yield

    def __enter__(self) -> Self:
        """
        Starts the update.
        """
        return self

    def __exit__(self, *_args: object) -> None:
        """
        Stops the update.
        """

    def wait(self) -> bool:
        """
        Adds the prices to the pricing data in use.
        """
        self.n_refreshes += 1
        new_models: dict[str, list[ModelInfo]] = {}
        for model, prices in self.prices.items():
            provider_id, model_id = model.split("/", 1)
            new_models.setdefault(provider_id, []).append(
                ModelInfo(id=model_id, match=ClauseEquals(model_id), prices=prices)
            )
        data_snapshot.set_custom_snapshot(
            data_snapshot.DataSnapshot(
                # The first model of a provider that matches a name is the one used
                providers=[
                    replace(
                        provider,
                        models=[*new_models.get(provider.id, []), *provider.models],
                    )
                    for provider in data_snapshot.get_snapshot().providers
                ],
                from_auto_update=True,
            )
        )
        return True


class TestUsageAndCost(BaseTest):
    """
    Tests for tracking the usage and cost of models, and for model pricing.
    """

    def test_attr_models(self):
        """
        Tests for attribute validation models.
        """
        # Usage data model
        _ModelUsage(input=30, output=10)
        _ModelUsage(input=30, output=10, cache_read=20, cache_write=5)
        with pytest.raises(ValueError):
            _ModelUsage(input=-1, output=2)
        with pytest.raises(ValueError):
            _ModelUsage(input=30, output=10, cache_read=-1)
        with pytest.raises(ValueError):
            _ModelUsage(input=30, output=10, cache_write=-1)
        # Pricing data model
        ModelPricing(input_per_1m_tokens=0.00015, output_per_1m_tokens=0.0006)
        ModelPricing(
            input_per_1m_tokens=0.00015,
            output_per_1m_tokens=0.0006,
            cache_read_per_1m_tokens=0.000075,
            cache_write_per_1m_tokens=0.0001875,
        )
        with pytest.raises(ValueError):
            ModelPricing(input_per_1m_tokens=-1, output_per_1m_tokens=0)
        with pytest.raises(ValueError):
            ModelPricing(input_per_1m_tokens=0.1)  # ty: ignore[missing-argument]
        # Cost data model
        _ModelCost(input=Decimal("0.01"), output=Decimal("0.02"), total=Decimal("0.03"))
        with pytest.raises(ValueError):
            _ModelCost(
                input=-Decimal("0.01"), output=Decimal("0.02"), total=Decimal("0.03")
            )
        with pytest.raises(ValueError):
            _ModelCost(input=-Decimal("0.001"))

    def test_model_group_usage_and_cost_by_role(self):
        """
        Tests for retrieving and resetting the usage and cost of the LLMs in a group
        by the model role, which also applies to the fallback LLMs of the LLM with such role.
        """

        fallback = DocumentLLM(
            model="openai/gpt-5.6-luna",
            api_key="test_api_key",
            role="named",
            is_fallback=True,
        )
        primary = DocumentLLM(
            model="openai/gpt-6-luna",
            api_key="test_api_key",
            role="named",
            fallback_models=[fallback],
        )
        llm_no_role = DocumentLLM(model="openai/gpt-6.1-sol", api_key="test_api_key")
        group = DocumentModelGroup(models=[primary, llm_no_role])
        for llm in [primary, fallback, llm_no_role]:
            llm._usage = _ModelUsage(input=10, output=5)
            llm._cost = _ModelCost(input=Decimal(1), total=Decimal(1))

        invalid_roles: list[Any] = ["", "  ", 1, "line\nbreak", "r" * 65]
        for getter in [group.get_usage, group.get_cost]:
            # The LLM with the role is selected together with its fallback LLMs
            selected = getter(model_role="named")
            assert [i.model for i in selected] == [primary.model, fallback.model]
            assert [i.is_fallback for i in selected] == [False, True]
            # All LLMs are selected if no role is specified
            assert [i.role for i in getter()] == ["named", "named", None]
            assert len(getter(model_role=None)) == 3
            with pytest.raises(ValueError, match="`missing`"):
                getter(model_role="missing")
            # The role is validated in the same way as the roles assigned to LLMs
            assert len(getter(model_role=" named ")) == 2
            for invalid_role in invalid_roles:
                with pytest.raises(ValueError, match="Model role must"):
                    getter(model_role=invalid_role)

        for invalid_role in invalid_roles:
            with pytest.raises(ValueError, match="Model role must"):
                group.reset_usage_and_cost(model_role=invalid_role)
        assert all(i.usage.input == 10 for i in group.get_usage())  # no change
        group.reset_usage_and_cost(model_role=" named ")
        assert [i.usage.input for i in group.get_usage()] == [0, 0, 10]
        assert [i.cost.total for i in group.get_cost()] == [0, 0, 1]
        with pytest.raises(ValueError, match="`missing`"):
            group.reset_usage_and_cost(model_role="missing")
        group.reset_usage_and_cost()
        assert all(i.usage.input == 0 for i in group.get_usage())
        assert all(i.cost.total == 0 for i in group.get_cost())

    @pytest.mark.parametrize("raise_exception_on_extraction_error", [True, False])
    def test_usage_recorded_when_extraction_fails(
        self, raise_exception_on_extraction_error: bool
    ):
        """
        Tests that the usage of the requests sent in an extraction is recorded when
        the extraction fails after some of them, whether or not the error is raised.

        LLM API calls are stubbed, i.e. no cassette is required.
        """

        class StubbedLLMAPIError(Exception):
            """
            Non-transient error of the stubbed LLM API, i.e. an error that is not retried.
            """

            status_code = 401

        requests: list[str] = []

        async def acompletion_stub(**kwargs: Any):
            """
            Simulates the LLM API, with the second request failing.
            """
            requests.append(kwargs["model"])
            if len(requests) == 2:
                raise StubbedLLMAPIError("Authentication failed")
            return types.SimpleNamespace(
                choices=[
                    types.SimpleNamespace(
                        message=types.SimpleNamespace(
                            content='[{"concept_id": "C0", "extracted_items": ["Item"]}]'
                        )
                    )
                ],
                usage=types.SimpleNamespace(prompt_tokens=10, completion_tokens=5),
            )

        llm = DocumentLLM(model="openai/gpt-6-luna", api_key="test_api_key")
        # Three paragraphs processed one per call, i.e. in three requests
        document = Document(
            raw_text="First paragraph.\n\nSecond paragraph.\n\nThird paragraph."
        )
        document.concepts = [
            StringConcept(name="Topic", description="Topic of the text")
        ]

        with patch.object(llms_module.litellm, "acompletion", new=acompletion_stub):
            if raise_exception_on_extraction_error:
                with pytest.raises(ModelAPIError, match="Authentication failed"):
                    llm.extract_concepts_from_document(
                        document, max_paragraphs_to_analyze_per_call=1
                    )
            else:
                with patch.object(
                    logger, "warning", wraps=logger.warning
                ) as log_warning:
                    llm.extract_concepts_from_document(
                        document,
                        max_paragraphs_to_analyze_per_call=1,
                        raise_exception_on_extraction_error=False,
                    )
                assert any(
                    "Authentication failed" in str(call.args[0])
                    for call in log_warning.call_args_list
                )
        assert len(requests) == 2

        # The usage has the request that succeeded, and the request that failed
        # as an unfinished call
        usage = llm.get_usage()[0].usage
        assert (usage.input, usage.output) == (10, 5)
        assert [bool(call.timestamp_received) for call in usage.calls] == [True, False]

    def test_blocked_request_recorded_as_refused_call(self):
        """
        Tests that a request that the provider blocked, or whose answer it blocked,
        is recorded as a finished call without a response and without tokens, with
        the refusal and the error of litellm, and that the call can be copied with
        the usage that holds it, the copy sharing the error: an error of litellm
        cannot be copied.
        """
        litellm = llms_module.litellm
        error = litellm.ContentPolicyViolationError(
            message="The request was rejected by the safety system",
            model="openai/gpt-6-luna",
            llm_provider="openai",
        )
        with pytest.raises(TypeError):
            deepcopy(error)

        call = _ModelCall(prompt_kwargs={}, prompt="Tell me about ContextGem.")
        call._record_blocked(error)
        assert call.timestamp_received is not None
        assert call.response is None
        assert call._refusal == "blocked"
        assert call._original_error_of_refusal is error
        assert (call._input_tokens, call._output_tokens) == (0, 0)

        usage = _ModelUsage(calls=[call])
        usage_copy = deepcopy(usage)
        (call_copy,) = usage_copy.calls
        assert call_copy is not call
        assert call_copy._refusal == "blocked"
        assert call_copy._original_error_of_refusal is error
        # The error is not serialized with the usage
        assert "safety system" not in usage.to_json()

        # The other calls have no error of a refusal
        assert (
            _ModelCall(prompt_kwargs={}, prompt="p")._original_error_of_refusal is None
        )

    def test_usage_recorded_when_error_is_raised_after_response(self):
        """
        Tests that the usage and cost of a request that got a response are recorded,
        once, when an error is raised afterwards: when the response is processed,
        e.g. as a concept is found processed by another extraction that ran
        meanwhile, or before the next request is sent. This holds with and without
        concurrency, for an LLM, a fallback LLM, a decision model and the models of
        a group. A request that failed is recorded as a call without a response,
        and a request cancelled in flight is not recorded.

        The usage of a request to an LLM was lost in such case: no usage is returned
        when an error is raised.

        The model APIs are stubbed, i.e. no cassette is required.
        """
        litellm = llms_module.litellm
        llm_model = "openai/gpt-6-luna"
        fallback_llm_model = "openai/gpt-5.6-luna"
        decision_model = "typesafe/jev-latest"
        cut_off_answer = '[{"concept_id": "C0", "extracted_items": [tr'
        # Each input token costs 1, and each output token costs 2
        pricing = ModelPricing(
            input_per_1m_tokens=1_000_000.0, output_per_1m_tokens=2_000_000.0
        )
        # What the request with a given number does before it is answered
        actions: dict[int, Any] = {}
        # The models of the requests sent, answered, failed and cancelled in flight
        requests: list[str] = []
        responses: list[str] = []
        failed_requests: list[str] = []
        cancelled_requests: list[str] = []

        async def send_request(model: str) -> Any:
            """
            Records the request, and does what is set for the request with its
            number before it is answered: raises the error, or calls the function,
            waiting for what the function returns if it is to be waited for.
            Returns what the function returns.
            """
            requests.append(model)
            action = actions.get(len(requests))
            if isinstance(action, Exception):
                failed_requests.append(model)
                raise action
            result = action() if action else None
            if asyncio.iscoroutine(result):
                try:
                    result = await result
                except asyncio.CancelledError:
                    cancelled_requests.append(model)
                    raise
            responses.append(model)
            return result

        async def acompletion_stub(**kwargs: Any):
            """
            Simulates the LLM API: responds with the text that the request is set
            to be answered with, which is cut off if it is the cut-off answer, or
            with an item for each concept of the prompt. Each response uses 10 input
            tokens and 5 output tokens.
            """
            content = await send_request(kwargs["model"])
            if content is None:
                content = json.dumps(
                    [
                        {"concept_id": concept_id, "extracted_items": [True]}
                        for concept_id in re.findall(
                            r"<concept_id>(C\d+)</concept_id>",
                            kwargs["messages"][-1]["content"],
                        )
                    ]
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
            Simulates the API of the decision model: answers "yes" to each question.
            Each response uses 10 input tokens and no output tokens.
            """
            await send_request(kwargs["model"])
            return OpenAIDecisionResponse(
                model="jev-1.13.0",
                answers=tuple(
                    OpenAIPredicateAnswer(name=question["name"], probability=0.9)
                    for question in kwargs["questions"]
                ),
                usage=OpenAIDecisionUsage(
                    input_tokens=10,
                    output_tokens=0,
                    total_tokens=10,
                    input_tokens_details=OpenAIDecisionInputTokensDetails(
                        cached_tokens=0, cache_write_tokens=0
                    ),
                ),
            )

        def create_llm(model: str = llm_model, **kwargs: Any) -> DocumentLLM:
            """
            Creates an LLM with the pricing set.
            """
            return DocumentLLM(
                model=model, api_key="test_api_key", pricing_details=pricing, **kwargs
            )

        def create_decision_model(**kwargs: Any) -> DocumentDecisionModel:
            """
            Creates a decision model with the pricing set.
            """
            return DocumentDecisionModel(
                model=decision_model,
                api_key="test_api_key",
                pricing_details=pricing,
                **kwargs,
            )

        def create_document(n_concepts: int = 1, n_paragraphs: int = 2) -> Document:
            """
            Creates a document with concepts that both an LLM and a decision model
            can extract. In a model group, each second concept is routed to
            the model with the role "other".
            """
            document = Document(
                raw_text="\n\n".join(
                    f"Paragraph {i} of the agreement." for i in range(n_paragraphs)
                )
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

        def set_actions(request_actions: dict[int, Any]) -> None:
            """
            Sets what the requests do, by their numbers, and resets the records.
            """
            actions.clear()
            actions.update(request_actions)
            for record in (requests, responses, failed_requests, cancelled_requests):
                record.clear()

        def process_meanwhile(concept: _Concept) -> Any:
            """
            Returns the action of a request during which the concept is processed,
            as by another extraction, i.e. the concept is found processed when
            the response to the request is processed.
            """

            def mark_processed() -> None:
                """
                Marks the concept as processed.
                """
                concept._is_processed = True

            return mark_processed

        def process_when_extracted(concept: _Concept, other_concept: _Concept) -> Any:
            """
            Returns the action of a request that is answered when the other concept
            is extracted by another call, the concept being processed meanwhile.
            """

            async def wait_and_mark_processed() -> None:
                """
                Waits for the other concept to be extracted, and marks the concept
                as processed.
                """
                for _ in range(1000):
                    if other_concept._is_processed:
                        break
                    await asyncio.sleep(0)
                concept._is_processed = True

            return wait_and_mark_processed

        async def cancel_extraction() -> None:
            """
            The action of a request during which the extraction is cancelled, as
            on a timeout set by the calling code.
            """
            # Safe cast: the request is sent in a task
            cast(asyncio.Task, asyncio.current_task()).cancel()
            await asyncio.sleep(0)

        async def extract_twice(
            model: DocumentLLM | DocumentDecisionModel, document: Document
        ) -> tuple[Any, Any]:
            """
            Runs two extractions of the concepts of the document at the same time,
            and returns what each extraction returns, or the error that it raises.
            """
            return await asyncio.gather(
                model.extract_concepts_from_document_async(document),
                model.extract_concepts_from_document_async(document),
                return_exceptions=True,
            )

        def check_usage(
            model: DocumentLLM | DocumentDecisionModel | DocumentModelGroup,
            expected_responses: list[str],
        ) -> None:
            """
            Checks that the requests of the given models, in this order, got
            a response, and that the usage and cost recorded for the model, with
            its fallback models, or for the models of the group, are those of
            the requests made: each request that got a response is recorded once,
            with its tokens and their cost, each request that failed is recorded
            as a call without a response, and a request cancelled in flight is
            not recorded.
            """
            assert responses == expected_responses
            for usage_info, cost_info in zip(
                model.get_usage(), model.get_cost(), strict=True
            ):
                usage = usage_info.usage
                n_responses = responses.count(usage_info.model)
                n_output_tokens = 0 if usage_info.model == decision_model else 5
                assert usage.input == 10 * n_responses
                assert usage.output == n_output_tokens * n_responses
                assert cost_info.cost.total == usage.input + 2 * usage.output
                assert [
                    call.timestamp_received is not None for call in usage.calls
                ].count(True) == n_responses
                assert len(usage.calls) - n_responses == failed_requests.count(
                    usage_info.model
                )
            assert len(requests) == (
                len(responses) + len(failed_requests) + len(cancelled_requests)
            )

        api_error = litellm.AuthenticationError(
            message="Simulated API error", model=llm_model, llm_provider="openai"
        )
        already_processed_error = "have already been processed"

        with (
            patch.object(litellm, "acompletion", new=acompletion_stub),
            patch.object(litellm, "adecisions", new=adecisions_stub),
        ):
            # === Two extractions of the same concept that overlap ===
            # The request of the first extraction is answered when the second
            # extraction is completed, i.e. when the concept is processed
            for create_model in (create_llm, create_decision_model):
                model = create_model()
                set_actions({1: lambda: asyncio.sleep(0)})
                first_outcome, second_outcome = asyncio.run(
                    extract_twice(model, create_document())
                )
                assert isinstance(first_outcome, ValueError)
                assert already_processed_error in str(first_outcome)
                assert not isinstance(second_outcome, BaseException)
                # Both requests got a response
                check_usage(model, [model.model] * 2)

            # === A concept that is found processed when the response is processed ===
            for create_model in (create_llm, create_decision_model):
                # Without concurrency, and with it, in which case a single call
                # is made as well
                for use_concurrency in (False, True):
                    model = create_model()
                    document = create_document()
                    set_actions({1: process_meanwhile(document.concepts[0])})
                    with pytest.raises(ValueError, match=already_processed_error):
                        model.extract_concepts_from_document(
                            document, use_concurrency=use_concurrency
                        )
                    check_usage(model, [model.model])

                # With concurrency and several calls: the request of the first
                # call is answered when the second call is completed, and
                # the request of the third call is in flight
                model = create_model()
                document = create_document(n_concepts=3)
                set_actions(
                    {
                        1: process_when_extracted(*document.concepts[:2]),
                        3: lambda: asyncio.sleep(5),
                    }
                )
                with pytest.raises(ValueError, match=already_processed_error):
                    model.extract_concepts_from_document(document, use_concurrency=True)
                assert cancelled_requests == [model.model]
                # The requests of the second and the first call got a response
                check_usage(model, [model.model] * 2)

            # === The request that is sent again, as the LLM returned invalid data ===
            llm = create_llm()
            document = create_document()
            set_actions(
                {
                    1: lambda: "<<<not-json>>>",
                    2: process_meanwhile(document.concepts[0]),
                }
            )
            with pytest.raises(ValueError, match=already_processed_error):
                llm.extract_concepts_from_document(document)
            check_usage(llm, [llm_model] * 2)

            # === The request to a fallback model, after the request to the LLM failed ===
            for fallback_model in (
                create_llm(fallback_llm_model, is_fallback=True),
                create_decision_model(is_fallback=True),
            ):
                llm = create_llm(fallback_models=[fallback_model])
                document = create_document()
                set_actions({1: api_error, 2: process_meanwhile(document.concepts[0])})
                with pytest.raises(ValueError, match=already_processed_error):
                    llm.extract_concepts_from_document(document)
                assert failed_requests == [llm_model]
                check_usage(llm, [fallback_model.model])

            # === A call that takes several requests, one for each paragraph ===
            # The concept is found processed when the second response is processed
            llm = create_llm()
            document = create_document(n_paragraphs=3)
            set_actions({2: process_meanwhile(document.concepts[0])})
            with pytest.raises(ValueError, match=already_processed_error):
                llm.extract_concepts_from_document(
                    document, max_paragraphs_to_analyze_per_call=1
                )
            check_usage(llm, [llm_model] * 2)

            # An error is raised after the first response is processed, when
            # the second request is prepared
            llm = create_llm()
            build_user_message = DocumentLLM._build_user_message
            error = RuntimeError("Simulated error")

            def build_first_user_message(*args: Any, **kwargs: Any) -> Any:
                """
                Builds the user message of the first request, and fails to build
                the message of the next one.
                """
                if requests:
                    raise error
                return build_user_message(*args, **kwargs)

            set_actions({})
            with (
                patch.object(
                    DocumentLLM, "_build_user_message", new=build_first_user_message
                ),
                pytest.raises(RuntimeError) as exc_info,
            ):
                llm.extract_concepts_from_document(
                    create_document(n_paragraphs=3),
                    max_paragraphs_to_analyze_per_call=1,
                )
            assert exc_info.value is error
            check_usage(llm, [llm_model])

            # The extraction is cancelled with the second request in flight:
            # the first request, which the usage and cost of the LLM are already
            # updated with, is not recorded again
            llm = create_llm()
            set_actions({2: cancel_extraction})
            with pytest.raises(asyncio.CancelledError):
                llm.extract_concepts_from_document(
                    create_document(n_paragraphs=3),
                    max_paragraphs_to_analyze_per_call=1,
                )
            assert cancelled_requests == [llm_model]
            check_usage(llm, [llm_model])

            # === A response cut off at the max output tokens ===
            # It fails the call with a model API error, which is raised when
            # the usage and cost of the LLM are already updated
            llm = create_llm()
            set_actions({1: lambda: cut_off_answer})
            with pytest.raises(ModelAPIError, match="cut off at the max output tokens"):
                llm.extract_concepts_from_document(create_document())
            check_usage(llm, [llm_model])

            # === An error of another type, raised when the response is processed ===
            llm = create_llm()
            set_actions({})
            with (
                patch.object(
                    models_module, "_validate_parsed_llm_output", side_effect=error
                ),
                pytest.raises(RuntimeError) as exc_info,
            ):
                llm.extract_concepts_from_document(create_document())
            assert exc_info.value is error
            check_usage(llm, [llm_model])

            # === A model group ===
            # The concept of the decision model is extracted, and the concept of
            # the LLM is found processed when the response of the LLM is processed
            for use_concurrency in (False, True):
                group = DocumentModelGroup(
                    models=[create_decision_model(), create_llm(role="other")]
                )
                document = create_document(n_concepts=2)
                set_actions({2: process_meanwhile(document.concepts[1])})
                with pytest.raises(ValueError, match=already_processed_error):
                    group.extract_concepts_from_document(
                        document, use_concurrency=use_concurrency
                    )
                check_usage(group, [decision_model, llm_model])

    def test_cached_tokens_usage_and_cost(self):
        """
        Tests for tracking the input tokens read from and written to the prompt cache
        of the LLM provider, and for pricing such tokens when calculating the costs.
        """

        litellm = llms_module.litellm
        answer = '[{"concept_id": "C0", "extracted_items": ["Item"]}]'

        # === Cache token counts reported by litellm ===
        usage_cases: list[tuple[dict[str, Any], tuple[int, int]]] = [
            # No cache tokens reported
            ({}, (0, 0)),
            ({"prompt_tokens_details": {"cached_tokens": None}}, (0, 0)),
            # As reported e.g. for OpenAI, Gemini
            ({"prompt_tokens_details": {"cached_tokens": 1500}}, (1500, 0)),
            # As reported e.g. for Anthropic, Bedrock
            ({"cache_read_input_tokens": 1200}, (1200, 0)),
            ({"cache_creation_input_tokens": 500}, (0, 500)),
            (
                {"cache_read_input_tokens": 1200, "cache_creation_input_tokens": 500},
                (1200, 500),
            ),
            # As reported e.g. for DeepSeek
            ({"prompt_cache_hit_tokens": 800}, (800, 0)),
            # Cache tokens are a part of the prompt tokens, i.e. cannot exceed them
            ({"prompt_tokens_details": {"cached_tokens": 3000}}, (2000, 0)),
            (
                {"cache_read_input_tokens": 1500, "cache_creation_input_tokens": 900},
                (1500, 500),
            ),
        ]
        for usage_kwargs, expected_counts in usage_cases:
            completion_usage = litellm.Usage(
                prompt_tokens=2000, completion_tokens=100, **usage_kwargs
            )
            assert _get_llm_cache_token_counts(completion_usage) == expected_counts
        # Usage data without the prompt token details
        assert _get_llm_cache_token_counts(
            types.SimpleNamespace(prompt_tokens=2000, completion_tokens=100)
        ) == (0, 0)

        # === Usage and cost of an LLM ===
        completion_usages: list[Any] = []  # usage data of the upcoming completions

        async def acompletion_stub(**kwargs: Any):
            """
            Simulates the LLM API, with the usage data of each completion
            taken from the queue.
            """
            return types.SimpleNamespace(
                choices=[
                    types.SimpleNamespace(message=types.SimpleNamespace(content=answer))
                ],
                usage=completion_usages.pop(0),
            )

        def create_llm(model: str = "openai/gpt-6-luna", **kwargs: Any) -> DocumentLLM:
            """
            Creates an LLM with the specified pricing params.
            """
            return DocumentLLM(
                model=model, api_key="test_api_key", system_message="", **kwargs
            )

        def queue_completion_usages() -> None:
            """
            Queues the usage data of two completions: the first one writes
            a part of the prompt to the cache, the second one reads it from the cache.
            """
            completion_usages[:] = [
                litellm.Usage(
                    prompt_tokens=200_000,
                    completion_tokens=10_000,
                    cache_creation_input_tokens=150_000,
                ),
                litellm.Usage(
                    prompt_tokens=200_000,
                    completion_tokens=10_000,
                    prompt_tokens_details={"cached_tokens": 150_000},
                ),
            ]

        def calc_auto_prices(
            model: str, **usage_kwargs: int
        ) -> tuple[Decimal, Decimal]:
            """
            Calculates the input and output prices of the usage with genai-prices.
            """
            provider_id, model_ref = model.split("/")
            price = models_module._calc_auto_price(
                models_module._GPUsage(**usage_kwargs),
                model_ref=model_ref,
                provider_id=provider_id,
            )
            return price.input_price, price.output_price

        def check_usage(llm: DocumentLLM) -> None:
            """
            Checks the usage of the LLM after the two queued completions.
            """
            assert not completion_usages  # both completions are received
            usage = llm.get_usage()[0].usage
            assert (usage.input, usage.output) == (400_000, 20_000)
            assert (usage.cache_read, usage.cache_write) == (150_000, 150_000)
            assert len(usage.calls) == 2

        document = Document(
            raw_text="Non-disclosure agreement\n\nThe parties agree as follows."
        )
        document.concepts = [StringConcept(name="Title", description="Contract title")]

        with patch.object(litellm, "acompletion", new=acompletion_stub):
            # Cache tokens are priced at the cache prices, if set
            for pricing_kwargs, expected_input_cost in [
                # 100K regular * 1.0 + 150K read * 0.1 + 150K written * 1.25
                (
                    {
                        "cache_read_per_1m_tokens": 0.1,
                        "cache_write_per_1m_tokens": 1.25,
                    },
                    Decimal("0.3025"),
                ),
                # 250K regular and written * 1.0 + 150K read * 0.1
                ({"cache_read_per_1m_tokens": 0.1}, Decimal("0.265")),
                # 250K regular and read * 1.0 + 150K written * 1.25
                ({"cache_write_per_1m_tokens": 1.25}, Decimal("0.4375")),
                # 150K read * 0.0 (cache tokens can be free of charge)
                ({"cache_read_per_1m_tokens": 0.0}, Decimal("0.25")),
                # ...and as regular input tokens otherwise: 400K * 1.0
                ({}, Decimal("0.4")),
            ]:
                llm = create_llm(
                    pricing_details=ModelPricing(
                        input_per_1m_tokens=1.0,
                        output_per_1m_tokens=4.0,
                        **pricing_kwargs,
                    )
                )
                # Each paragraph is processed in a separate request,
                # with the usage of the requests merged
                queue_completion_usages()
                llm.extract_concepts_from_document(
                    document,
                    overwrite_existing=True,
                    max_paragraphs_to_analyze_per_call=1,
                )
                check_usage(llm)
                cost = llm.get_cost()[0].cost
                assert cost.input == expected_input_cost
                assert cost.output == Decimal("0.08")  # 20K * 4.0
                assert cost.total == cost.input + cost.output
                self._check_deserialized_llm_config_eq(llm)

            # The same applies to chat
            llm = create_llm(
                pricing_details=ModelPricing(
                    input_per_1m_tokens=1.0,
                    output_per_1m_tokens=4.0,
                    cache_read_per_1m_tokens=0.1,
                    cache_write_per_1m_tokens=1.25,
                )
            )
            queue_completion_usages()
            llm.chat("Test")
            llm.chat("Test")
            check_usage(llm)
            assert llm.get_cost()[0].cost.input == Decimal("0.3025")

            llm.reset_usage_and_cost()
            usage = llm.get_usage()[0].usage
            assert (usage.cache_read, usage.cache_write) == (0, 0)

            # Tokens are counted whether or not pricing is configured
            llm = create_llm()
            queue_completion_usages()
            llm.extract_concepts_from_document(
                document, overwrite_existing=True, max_paragraphs_to_analyze_per_call=1
            )
            check_usage(llm)
            cost = llm.get_cost()[0].cost
            assert (cost.input, cost.output, cost.total) == (0, 0, 0)

            # Auto-pricing: cache tokens are priced at the cache prices of the model.
            # Each request is priced on its own, also when the usage of the requests
            # is merged, as the price tier of a model with tiered prices depends
            # on the number of input tokens in a request.
            for model, has_price_tiers in [
                ("anthropic/claude-haiku-4-5", False),
                ("openai/gpt-6-luna", True),  # higher prices above 272K
            ]:
                llm = create_llm(model, auto_pricing=True)
                queue_completion_usages()
                llm.extract_concepts_from_document(
                    document,
                    overwrite_existing=True,
                    max_paragraphs_to_analyze_per_call=1,
                )
                check_usage(llm)
                request_prices = [
                    calc_auto_prices(
                        model,
                        input_tokens=200_000,
                        output_tokens=10_000,
                        **cache_tokens,
                    )
                    for cache_tokens in [
                        {"cache_write_tokens": 150_000},
                        {"cache_read_tokens": 150_000},
                    ]
                ]
                cost = llm.get_cost()[0].cost
                assert cost.input == sum(i[0] for i in request_prices)
                assert cost.output == sum(i[1] for i in request_prices)
                # ...which differs from the price of the same tokens without the cache
                assert (
                    cost.input
                    != 2
                    * calc_auto_prices(
                        model, input_tokens=200_000, output_tokens=10_000
                    )[0]
                )
                # ...and from the price of the merged usage, if it gets to another tier
                merged_usage_prices = calc_auto_prices(
                    model,
                    input_tokens=400_000,
                    output_tokens=20_000,
                    cache_read_tokens=150_000,
                    cache_write_tokens=150_000,
                )
                assert (
                    merged_usage_prices != (cost.input, cost.output)
                ) == has_price_tiers

        # === Missing pricing data ===
        # The warning suggests refreshing the pricing data, as the bundled data
        # may not include a recently released model
        with pytest.warns(UserWarning, match="auto_pricing_refresh=True"):
            llm = create_llm("openai/gptXX", auto_pricing=True)
        # ...unless the refresh is already enabled
        llm.auto_pricing_refresh = True
        assert "auto_pricing_refresh" not in llm._get_missing_auto_pricing_advice()

        # === Pricing model ===
        invalid_pricing_cases: list[dict[str, Any]] = [
            {"cache_read_per_1m_tokens": -0.1},
            {"cache_write_per_1m_tokens": -0.1},
            {"cache_read_per_1m_tokens": "0.1"},
        ]
        for invalid_pricing_kwargs in invalid_pricing_cases:
            with pytest.raises(ValueError):
                ModelPricing(
                    input_per_1m_tokens=1.0,
                    output_per_1m_tokens=4.0,
                    **invalid_pricing_kwargs,
                )
        # Pricing serialized without the cache prices can still be deserialized
        pricing = ModelPricing(input_per_1m_tokens=1.0, output_per_1m_tokens=4.0)
        pricing_dict = pricing.to_dict()
        for key in ["cache_read_per_1m_tokens", "cache_write_per_1m_tokens"]:
            assert pricing_dict.pop(key) is None
        assert ModelPricing.from_dict(pricing_dict) == pricing

    def test_auto_pricing_follows_assigned_params(self):
        """
        Tests that the automatic pricing of a model follows the values assigned to
        its `model` and `auto_pricing` params after the model is created: the costs
        are calculated with the prices of the current model, as for a model created
        with the same params, for LLMs and decision models.
        """

        def get_cost_of_call(model: DocumentLLM | DocumentDecisionModel) -> Decimal:
            """
            Records the usage of one call of 1M input and 1M output tokens for
            the model, and returns the total cost of the model.
            """
            model.reset_usage_and_cost()
            call = _ModelCall(
                prompt_kwargs={}, prompt="Prompt", response="Response", timestamp_sent=0
            )
            call._input_tokens = 1_000_000
            call._output_tokens = 1_000_000
            with warnings.catch_warnings():
                # The costs of a model without prices are skipped with a warning
                warnings.simplefilter("ignore")
                model._increment_cost(
                    _ModelUsage(input=1_000_000, output=1_000_000, calls=[call])
                )
            return model.get_cost()[0].cost.total

        def get_warning_messages(
            caught_warnings: list[warnings.WarningMessage],
        ) -> list[str]:
            """
            Returns the messages of the caught warnings of ContextGem.
            """
            return [
                str(caught_warning.message)
                for caught_warning in caught_warnings
                if issubclass(caught_warning.category, ContextGemWarning)
            ]

        def create_llm(model: str, **kwargs: Any) -> DocumentLLM:
            """
            Creates an LLM with a dummy API key.
            """
            return DocumentLLM(model=model, api_key="test_api_key", **kwargs)

        def check_warning_attributed_to_this_file(
            caught_warnings: pytest.WarningsRecorder, match: str
        ) -> None:
            """
            Checks that the warning that has the given text is attributed to
            this file, i.e. to the code that creates the model or assigns a value
            to its param, and not to the framework or to Pydantic.
            """
            (caught_warning,) = [
                caught_warning
                for caught_warning in caught_warnings
                if match in str(caught_warning.message)
            ]
            assert os.path.normcase(caught_warning.filename) == os.path.normcase(
                __file__
            )

        # A model with prices is created without a warning
        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always")
            llm = create_llm("openai/gpt-6-luna", auto_pricing=True)
        assert not get_warning_messages(caught_warnings)
        cost_of_model = get_cost_of_call(llm)
        other_llm = create_llm("openai/gpt-5.6-luna", auto_pricing=True)
        cost_of_other_model = get_cost_of_call(other_llm)
        assert Decimal(0) < cost_of_model != cost_of_other_model

        # === The model is changed ===
        # The costs are calculated with the prices of the new model, which are
        # looked up without a warning
        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always")
            llm.model = "openai/gpt-5.6-luna"
        assert not get_warning_messages(caught_warnings)
        assert llm._auto_pricing_model_ref == "gpt-5.6-luna"
        assert get_cost_of_call(llm) == cost_of_other_model
        # ... and are not calculated with the prices of the previous model, if
        # there are no prices for the new one
        with pytest.warns(
            UserWarning, match="Unable to fetch pricing data"
        ) as caught_pricing_warnings:
            llm.model = "openai/model-without-prices"
        check_warning_attributed_to_this_file(
            caught_pricing_warnings, "Unable to fetch pricing data"
        )
        assert get_cost_of_call(llm) == Decimal(0)
        # The prices are not looked up again when another param is assigned
        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always")
            llm.timeout = 60
        assert not any(
            "pricing data" in message
            for message in get_warning_messages(caught_warnings)
        )

        # === The automatic pricing is enabled and disabled ===
        llm = create_llm("openai/gpt-6-luna")
        assert llm._auto_pricing_provider_id is None
        assert get_cost_of_call(llm) == Decimal(0)
        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always")
            llm.auto_pricing = True
        assert not get_warning_messages(caught_warnings)
        assert get_cost_of_call(llm) == cost_of_model
        llm.auto_pricing = False
        assert llm._auto_pricing_provider_id is None
        assert llm._auto_pricing_model_ref is None
        assert get_cost_of_call(llm) == Decimal(0)
        # ... also when the model is changed while it is disabled
        llm.model = "openai/gpt-5.6-luna"
        llm.auto_pricing = True
        assert get_cost_of_call(llm) == cost_of_other_model

        # === A decision model ===
        decision_model = DocumentDecisionModel(
            model="typesafe/jev-latest", api_key="test_api_key", auto_pricing=True
        )
        cost_of_decision_model = get_cost_of_call(decision_model)
        decision_model.model = "perplexity/pplx-decider-v1-27b"
        other_decision_model = DocumentDecisionModel(
            model="perplexity/pplx-decider-v1-27b",
            api_key="test_api_key",
            auto_pricing=True,
        )
        cost_of_other_decision_model = get_cost_of_call(other_decision_model)
        assert cost_of_other_decision_model != cost_of_decision_model
        assert get_cost_of_call(decision_model) == cost_of_other_decision_model

    def test_unknown_prices_raise_with_a_warning_filter(self):
        """
        Tests the documented way to keep a model whose costs are not known from
        running: a warning filter that makes the warnings on unknown prices errors,
        by their category, `UnknownPricesWarning`. A model that genai-prices has no prices for
        then raises where it is created, while a model with prices is created.
        For a model created before the filter is set,
        the warning issued when the usage of its calls is recorded is attributed
        to the line that calls the extraction method, and with the filter it
        stops the extraction after the usage of the call is recorded.

        LLM API calls are stubbed, i.e. no cassette is required.
        """
        litellm = llms_module.litellm

        async def acompletion_stub(**kwargs: Any):
            """
            Simulates the LLM API: returns one item for the concept of the prompt.
            """
            return types.SimpleNamespace(
                choices=[
                    types.SimpleNamespace(
                        message=types.SimpleNamespace(
                            content='[{"concept_id": "C0", "extracted_items": ["Acme"]}]'
                        )
                    )
                ],
                usage=types.SimpleNamespace(prompt_tokens=100, completion_tokens=10),
            )

        def make_unknown_prices_errors() -> None:
            """
            Sets the warning filter of the documentation.
            """
            warnings.filterwarnings("error", category=UnknownPricesWarning)

        # === Where the model is created ===
        with warnings.catch_warnings():
            make_unknown_prices_errors()
            with pytest.raises(
                UnknownPricesWarning, match="Unable to fetch pricing data"
            ):
                DocumentLLM(
                    model="openai/model-without-prices",
                    api_key="test_api_key",
                    auto_pricing=True,
                )
            # A model with prices
            DocumentLLM(
                model="openai/gpt-6-luna", api_key="test_api_key", auto_pricing=True
            )

        # === Where the usage of the calls is recorded ===
        with pytest.warns(UnknownPricesWarning, match="Unable to fetch pricing data"):
            llm = DocumentLLM(
                model="openai/model-without-prices",
                api_key="test_api_key",
                auto_pricing=True,
            )
        document = Document(raw_text="Acme signs the agreement.")
        document.concepts = [StringConcept(name="Party", description="A party")]
        with (
            patch.object(litellm, "acompletion", new=acompletion_stub),
            pytest.warns(
                UnknownPricesWarning, match="Unable to fetch pricing data"
            ) as caught_warnings,
        ):
            llm.extract_concepts_from_document(document)
        (caught_warning,) = list(caught_warnings)
        assert os.path.normcase(caught_warning.filename) == os.path.normcase(__file__)
        assert [item.value for item in document.concepts[0].extracted_items] == ["Acme"]

        with (
            patch.object(litellm, "acompletion", new=acompletion_stub),
            warnings.catch_warnings(),
        ):
            make_unknown_prices_errors()
            with pytest.raises(
                UnknownPricesWarning, match="Unable to fetch pricing data"
            ):
                llm.extract_concepts_from_document(document, overwrite_existing=True)
        # The usage of both calls is recorded, and their cost is not known
        usage = llm.get_usage()[0].usage
        assert len(usage.calls) == 2
        assert usage.input == sum(call._input_tokens for call in usage.calls) == 200
        assert usage.output == sum(call._output_tokens for call in usage.calls) == 20
        assert llm.get_cost()[0].cost.total == Decimal(0)

    def test_usage_of_calls_in_several_threads(self):
        """
        Tests that a model can be used in several threads at the same time: each
        sync call runs in an event loop of its own, and the usage of each call is
        recorded, also while another thread takes long to record the usage of its
        call, e.g. when the prices are fetched.
        """
        litellm = llms_module.litellm
        n_threads, n_calls = 8, 3
        llm = DocumentLLM(model="openai/gpt-6-luna", api_key="test_api_key")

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

        increment_cost = models_module._DocumentModel._increment_cost

        def slow_increment_cost(model: Any, usage: _ModelUsage) -> None:
            """
            Adds the cost of the usage, as the model does, after a wait in which
            the other threads reach the recording of their usage.

            :param model: The model.
            :type model: Any
            :param usage: The usage to add the cost of.
            :type usage: _ModelUsage
            :return: None
            :rtype: None
            """
            time.sleep(0.02)
            increment_cost(model, usage)

        extracted_values: list[list[str]] = []
        errors: list[BaseException] = []

        def extract() -> None:
            """
            Extracts a concept from a document of the thread, several times.

            :return: None
            :rtype: None
            """
            document = Document(raw_text="Acme signs the agreement.")
            document.concepts = [StringConcept(name="Party", description="A party")]
            try:
                for _ in range(n_calls):
                    llm.extract_concepts_from_document(
                        document, overwrite_existing=True
                    )
            except BaseException as error:  # noqa: BLE001 - reported by the test
                errors.append(error)
                return
            extracted_values.append(
                [item.value for item in document.concepts[0].extracted_items]
            )

        with (
            patch.object(litellm, "acompletion", new=acompletion_stub),
            patch.object(
                models_module._DocumentModel, "_increment_cost", new=slow_increment_cost
            ),
        ):
            # Daemon threads, joined with a timeout: a thread that waits forever
            # fails the test, and does not keep the test run from ending
            threads = [
                threading.Thread(target=extract, daemon=True) for _ in range(n_threads)
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=60)
            assert not any(thread.is_alive() for thread in threads)
        assert not errors
        assert extracted_values == [["Acme"]] * n_threads
        usage = llm.get_usage()[0].usage
        assert len(usage.calls) == n_threads * n_calls
        # Each simulated response reports 10 input tokens and 20 output tokens
        assert usage.input == 10 * n_threads * n_calls
        assert usage.output == 20 * n_threads * n_calls

        # A copy of the lock is a lock of its own, which is not held
        with llm._state_lock:
            lock_copy = deepcopy(llm._state_lock)
            assert lock_copy is not llm._state_lock
            with lock_copy:
                pass

    @pytest.mark.vcr
    def test_auto_pricing(self):
        """
        Tests for optional auto-pricing using genai-prices when no manual pricing is provided.

        The refresh of the pricing data is stubbed: the cassette has no request for
        the data, and the refreshed data would be left to the tests that follow.
        """

        # Prices that the model has in the refreshed data only
        price_refresh = _PriceRefreshStub(
            {
                "openai/gpt-6-luna": ModelPrice(
                    input_mtok=Decimal(1000), output_mtok=Decimal(3000)
                )
            }
        )
        with price_refresh.installed():
            # Use an LLM with auto pricing enabled and no manual pricing details
            llm = DocumentLLM(
                model="openai/gpt-6-luna",
                api_key=os.getenv("CONTEXTGEM_OPENAI_API_KEY"),
                auto_pricing=True,
                auto_pricing_refresh=True,  # test with auto-refresh
            )
            # Refreshed already, since we use dummy call to check auto-pricing support
            # for provider/model
            assert llm._auto_pricing_refresh_attempted
            assert price_refresh.n_refreshes == 1
            document = Document(raw_text=get_test_document_text())
            document.concepts = [
                RatingConcept(
                    name="NDA compliance rating",
                    description="Rating of the NDA's compliance with best practices",
                    rating_scale=(1, 10),
                    add_justifications=True,
                    justification_max_sents=5,
                ),
            ]
            llm.extract_concepts_from_document(document)
            assert price_refresh.n_refreshes == 1
            cost_info = llm.get_cost()
            assert len(cost_info) == 1
            cost = cost_info[0].cost
            # Calculated with the refreshed prices
            usage = llm.get_usage()[0].usage
            assert cost.input == Decimal(usage.input) / 1000 > Decimal(0)
            assert cost.output == Decimal(usage.output) * 3 / 1000 > Decimal(0)
            assert cost.total == cost.input + cost.output
            logger.debug(
                f"Costs for model {llm.model} (auto-pricing): "
                f"input {cost.input}, output {cost.output}, total {cost.total}"
            )

            # Check serialization of LLM
            self._check_deserialized_llm_config_eq(llm)

        # Test errors

        # Local LLMs
        with pytest.raises(ValueError, match="local models"):
            llm = DocumentLLM(
                model="lm_studio/mistralai/mistral-small-3.2",
                api_base="http://localhost:1234/v1",
                api_key="random-key",  # required for LM Studio API
                auto_pricing=True,
            )
        with pytest.raises(ValueError, match="local models"):
            DocumentLLM(
                model="ollama_chat/mistral-small:24b",
                api_base="http://localhost:11434",
                auto_pricing=True,
            )
        with pytest.raises(ValueError, match="local models"):
            DocumentLLM(
                model="ollama/mistral-small:24b",
                api_base="http://localhost:11434",
                auto_pricing=True,
            )

        # Setting auto-pricing and ModelPricing together
        with pytest.raises(ValueError, match="auto_pricing=True"):
            DocumentLLM(
                model="openai/gpt-6-luna",
                api_key=os.getenv("CONTEXTGEM_OPENAI_API_KEY"),
                pricing_details=ModelPricing(
                    input_per_1m_tokens=0.00015, output_per_1m_tokens=0.0006
                ),
                auto_pricing=True,
            )

        # Test warnings

        # Unknown model initialization
        with pytest.warns(UserWarning, match="Unable to fetch pricing data for model"):
            llm = DocumentLLM(
                model="openai/gptXX",
                api_key=os.getenv("CONTEXTGEM_OPENAI_API_KEY"),
                auto_pricing=True,
            )

    def test_failed_auto_pricing_refresh_is_logged(self):
        """
        Tests that a failed refresh of the pricing data is logged as an error, and
        that the costs are then calculated with the data in use before it.
        """

        def fail_to_fetch(_update_prices: UpdatePrices) -> None:
            """
            Stands in for the download of the pricing data.
            """
            raise ConnectionError("No connection to the pricing data")

        costs: list[tuple[Decimal, Decimal]] = []
        for auto_pricing_refresh in [False, True]:
            with (
                patch.object(UpdatePrices, "fetch", fail_to_fetch),
                patch.object(logger, "error", wraps=logger.error) as log_error,
            ):
                llm = DocumentLLM(
                    model="openai/gpt-6-luna",
                    api_key="test_api_key",
                    auto_pricing=True,
                    auto_pricing_refresh=auto_pricing_refresh,
                )
            assert [call.args[0] for call in log_error.call_args_list] == (
                ["Error updating LLM API prices: No connection to the pricing data."]
                if auto_pricing_refresh
                else []
            )
            costs.append(llm._calculate_auto_pricing_costs(1_000_000, 1_000_000))
        assert costs[0] == costs[1]
        assert min(costs[0]) > 0

    def test_auto_pricing_refresh_checks_decision_model_prices(self):
        """
        Tests that the prices of a decision model are checked again when the pricing
        data is refreshed: a model for which the refreshed data has chat prices, i.e.
        a price of output tokens, is rejected like one for which the bundled data has
        them, instead of having its costs calculated with these prices.
        """
        chat_priced_model = "openrouter/acme/new-chat-priced"
        input_priced_model = "openrouter/acme/new-input-priced"
        price_refresh = _PriceRefreshStub(
            {
                chat_priced_model: ModelPrice(
                    input_mtok=Decimal(3), output_mtok=Decimal(15)
                ),
                input_priced_model: ModelPrice(input_mtok=Decimal(3)),
            }
        )

        def create_decision_model(model: str, **params: Any) -> DocumentDecisionModel:
            """
            Creates a decision model that refreshes the pricing data.
            """
            return DocumentDecisionModel(
                model=model, api_key="test-key", auto_pricing_refresh=True, **params
            )

        with price_refresh.installed():
            # The model has no prices before the refresh, and chat prices after it
            data_snapshot.set_custom_snapshot(None)
            with pytest.raises(ValueError, match="has a price of output tokens"):
                create_decision_model(chat_priced_model, auto_pricing=True)
            assert price_refresh.n_refreshes == 1

            # A model with input prices only is created, and priced with them
            data_snapshot.set_custom_snapshot(None)
            decision_model = create_decision_model(
                input_priced_model, auto_pricing=True
            )
            assert price_refresh.n_refreshes == 2
            assert decision_model._calculate_auto_pricing_costs(1_000_000, 10) == (
                Decimal(3),
                Decimal(0),
            )
            decision_model.timeout = 99
            assert price_refresh.n_refreshes == 2

            # The refresh happens when the automatic pricing is enabled later:
            # the model is left without it
            data_snapshot.set_custom_snapshot(None)
            decision_model = create_decision_model(chat_priced_model)
            assert price_refresh.n_refreshes == 2
            with pytest.raises(ValueError, match="has a price of output tokens"):
                decision_model.auto_pricing = True
            assert price_refresh.n_refreshes == 3
            assert decision_model.auto_pricing is False
            assert decision_model._auto_pricing_provider_id is None
            assert decision_model._auto_pricing_model_ref is None
            decision_model.timeout = 99

            # The refresh happens when another model is assigned: the decision model
            # keeps the prices of the model that it had
            data_snapshot.set_custom_snapshot(None)
            decision_model = DocumentDecisionModel(
                model="typesafe/jev-latest", api_key="test-key", auto_pricing=True
            )
            costs = decision_model._calculate_auto_pricing_costs(1_000_000, 0)
            decision_model.auto_pricing_refresh = True
            assert price_refresh.n_refreshes == 3
            with pytest.raises(ValueError, match="has a price of output tokens"):
                decision_model.model = chat_priced_model
            assert price_refresh.n_refreshes == 4
            assert decision_model.model == "typesafe/jev-latest"
            assert decision_model._calculate_auto_pricing_costs(1_000_000, 0) == costs

    @pytest.mark.parametrize("refreshed_by", ["the_model_itself", "another_model"])
    def test_chat_prices_are_not_applied_to_decision_requests(self, refreshed_by: str):
        """
        Tests that the costs of a decision model are not calculated with the chat
        prices of a model of the same name that the pricing data gets after
        the decision model is created: with the refresh of the decision model
        itself, enabled later and made with its first request, or with that of
        another model, as all models share the pricing data. The requests are made
        by then: the extraction is completed, and a warning says why there are no
        costs, as for a model without prices.
        """
        litellm = llms_module.litellm
        chat_priced_model = "openrouter/acme/new-chat-priced"
        input_priced_model = "openrouter/acme/new-input-priced"
        price_refresh = _PriceRefreshStub(
            {
                chat_priced_model: ModelPrice(
                    input_mtok=Decimal(3), output_mtok=Decimal(15)
                ),
                input_priced_model: ModelPrice(input_mtok=Decimal(3)),
            }
        )

        async def decide(**kwargs: Any) -> OpenAIDecisionResponse:
            """
            Simulates the Decisions API, with a million input tokens for a request.
            """
            return OpenAIDecisionResponse(
                model="new-model",
                answers=tuple(
                    OpenAIPredicateAnswer(name=question["name"], probability=0.9)
                    for question in kwargs["questions"]
                ),
                usage=OpenAIDecisionUsage(
                    input_tokens=1_000_000,
                    output_tokens=0,
                    total_tokens=1_000_000,
                    input_tokens_details=OpenAIDecisionInputTokensDetails(
                        cached_tokens=0, cache_write_tokens=0
                    ),
                ),
            )

        def extract(decision_model: DocumentDecisionModel) -> list[str]:
            """
            Extracts a concept, and returns the messages of the warnings on
            the prices of the model, which are attributed to this file.
            """
            document = Document(raw_text="The agreement is confidential.")
            document.concepts = [
                BooleanConcept(name="Confidential", description="It is confidential")
            ]
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                decision_model.extract_concepts_from_document(document)
            assert document.concepts[0].extracted_items[0].value is True
            price_warnings = [
                i for i in caught if issubclass(i.category, UnknownPricesWarning)
            ]
            assert all(i.filename == __file__ for i in price_warnings)
            return [str(i.message) for i in price_warnings]

        expected_messages = {
            chat_priced_model: [
                (
                    f"Auto-pricing is skipped for decision model `{chat_priced_model}`: "
                    f"the pricing data found for it has a price of output tokens, i.e. it "
                    f"has the prices of the chat requests to this model, which differ from "
                    f"the prices of the decision requests and would be applied instead of "
                    f"them. Disable `auto_pricing` and provide explicit `pricing_details` "
                    f"to get the costs calculated."
                )
            ],
            input_priced_model: [],
        }
        expected_costs = {chat_priced_model: Decimal(0), input_priced_model: Decimal(3)}
        with (
            price_refresh.installed(),
            patch.object(litellm, "adecisions", new=decide),
        ):
            for model, messages in expected_messages.items():
                data_snapshot.set_custom_snapshot(None)
                with pytest.warns(UnknownPricesWarning, match="Unable to fetch"):
                    decision_model = DocumentDecisionModel(
                        model=model, api_key="test-key", auto_pricing=True
                    )
                if refreshed_by == "the_model_itself":
                    decision_model.auto_pricing_refresh = True
                else:
                    DocumentLLM(
                        model="openai/gpt-6-luna",
                        api_key="test-key",
                        auto_pricing=True,
                        auto_pricing_refresh=True,
                    )
                for n_requests in (1, 2):
                    assert extract(decision_model) == messages
                    (usage,) = decision_model.get_usage()
                    assert usage.usage.input == n_requests * 1_000_000
                    (cost,) = decision_model.get_cost()
                    assert cost.cost.input == n_requests * expected_costs[model]
                    assert cost.cost.output == 0
                    assert cost.cost.total == cost.cost.input
                # The pricing data is refreshed once for a model
                assert price_refresh.n_refreshes == 1
                price_refresh.n_refreshes = 0

                # Nothing is priced for an extraction that sends no request
                with warnings.catch_warnings():
                    warnings.simplefilter("error", category=UnknownPricesWarning)
                    decision_model._increment_cost(_ModelUsage())

            # With the warning made an error, the usage of the request is recorded
            data_snapshot.set_custom_snapshot(None)
            with pytest.warns(UnknownPricesWarning, match="Unable to fetch"):
                decision_model = DocumentDecisionModel(
                    model=chat_priced_model, api_key="test-key", auto_pricing=True
                )
            price_refresh.wait()
            document = Document(raw_text="The agreement is confidential.")
            document.concepts = [
                BooleanConcept(name="Confidential", description="It is confidential")
            ]
            with warnings.catch_warnings():
                warnings.simplefilter("error", category=UnknownPricesWarning)
                with pytest.raises(UnknownPricesWarning, match="chat requests"):
                    decision_model.extract_concepts_from_document(document)
            assert decision_model.get_usage()[0].usage.input == 1_000_000
            assert decision_model.get_cost()[0].cost.total == 0

    @pytest.mark.parametrize(
        ("model_class", "priced_model", "unpriced_model"),
        [
            (DocumentLLM, "openai/gpt-6-luna", "openai/model-without-prices"),
            (
                DocumentDecisionModel,
                "typesafe/jev-latest",
                "typesafe/model-without-prices",
            ),
        ],
    )
    def test_rejected_assignment_keeps_the_prices(
        self,
        model_class: type[DocumentLLM | DocumentDecisionModel],
        priced_model: str,
        unpriced_model: str,
    ):
        """
        Tests that an assignment rejected as the model has no prices, with a warning
        filter that makes ``UnknownPricesWarning`` an error, leaves the model with
        what it was: the costs are calculated with the prices of the model that is
        kept, and the automatic pricing that is not enabled leaves nothing to look
        the prices up by.
        """
        model = model_class(model=priced_model, api_key="test-key", auto_pricing=True)
        costs = model._calculate_auto_pricing_costs(1_000_000, 0)
        assert costs[0] > 0
        with warnings.catch_warnings():
            warnings.simplefilter("error", category=UnknownPricesWarning)
            with pytest.raises(UnknownPricesWarning, match=unpriced_model):
                model.model = unpriced_model
            assert model.model == priced_model
            assert model._calculate_auto_pricing_costs(1_000_000, 0) == costs

        # Without the filter, the model is assigned, and has no prices
        with pytest.warns(UnknownPricesWarning, match=unpriced_model):
            model.model = unpriced_model
        with pytest.raises(LookupError):
            model._calculate_auto_pricing_costs(1_000_000, 0)

        # The automatic pricing of a model without prices
        model = model_class(model=unpriced_model, api_key="test-key")
        with warnings.catch_warnings():
            warnings.simplefilter("error", category=UnknownPricesWarning)
            with pytest.raises(UnknownPricesWarning, match=unpriced_model):
                model.auto_pricing = True
        assert model.auto_pricing is False
        assert model._auto_pricing_provider_id is None
        assert model._auto_pricing_model_ref is None
        # The warning is issued again when it is enabled again
        with pytest.warns(UnknownPricesWarning, match=unpriced_model):
            model.auto_pricing = True
