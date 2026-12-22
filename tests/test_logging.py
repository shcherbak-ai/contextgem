# SPDX-FileCopyrightText: Shcherbak AI AS
# SPDX-License-Identifier: Apache-2.0

"""
Module defining tests for the logger.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import io
import json
import logging
import os
import subprocess  # nosec B404 - runs the Python of the tests, no shell
import sys
import threading
import warnings
from typing import Any, cast
from unittest.mock import patch

import httpx
import pytest
from litellm.types.decisions import (
    OpenAIDecisionInputTokensDetails,
    OpenAIDecisionResponse,
    OpenAIDecisionUsage,
    OpenAIPredicateAnswer,
)
from pydantic import TypeAdapter

from contextgem.internal.base import llms as llms_module
from contextgem.internal.exceptions import (
    _MAX_MODEL_API_ERROR_LENGTH,
    _describe_model_api_error,
)
from contextgem.internal.loggers import LOGGER_LEVEL_ENV_VAR_NAME, logger
from contextgem.internal.suppressions import (
    _LITELLM_WARNING_FILTERS,
    _install_litellm_warning_filters,
    _SuppressLiteLLMNoiseFilter,
)
from contextgem.public import (
    BooleanConcept,
    ContextGemWarning,
    Document,
    DocumentDecisionModel,
    DocumentLLM,
    ModelAPIError,
    StringConcept,
    reload_logger_settings,
)
from tests.base import BaseTest


# Loggers that the filter of the noisy logs of litellm is installed on
_LITELLM_NOISE_FILTER_LOGGER_NAMES = ("LiteLLM", "litellm", "asyncio")

# Environment variable that the filter of the noisy logs of litellm is disabled with
_SUPPRESS_LITELLM_NOISE_ENV_VAR_NAME = "CONTEXTGEM_SUPPRESS_LITELLM_NOISE"

if sys.version_info >= (3, 13):
    from typing import ReadOnly, TypedDict

    class _ReadOnlyItemHidden(TypedDict):
        """
        A TypedDict with a read-only item, as some of the response types of litellm,
        for which Pydantic warns when it builds its schema: the schema whose warning
        is hidden.
        """

        summary: ReadOnly[str]

    class _ReadOnlyItemsHidden(TypedDict):
        """
        A TypedDict with several read-only items, for which Pydantic words the
        warning in the plural: the schema whose warning is hidden.
        """

        summary: ReadOnly[str]
        details: ReadOnly[str]

    class _ReadOnlyItemShown(TypedDict):
        """
        The same TypedDict as ``_ReadOnlyItemHidden``, for the schema whose warning
        is shown: a schema is built for each of them once.
        """

        summary: ReadOnly[str]


def _issue_warnings_of_litellm() -> None:
    """
    Issues the warnings of pydantic and httpx that litellm can cause in a request, one
    for each filter of ContextGem for them, as these libraries issue them.
    """
    for message, category, module in (
        ("Pydantic serializer warnings:\n  ...", UserWarning, "pydantic.main"),
        (
            "Item 'login' on TypedDict class '_Payload' is using the `ReadOnly` qualifier",
            UserWarning,
            "pydantic._internal._generate_schema",
        ),
        (
            "Use 'content=<...>' to upload raw bytes/text content.",
            DeprecationWarning,
            "httpx._content",
        ),
    ):
        warnings.warn_explicit(message, category, "library.py", 1, module=module)


def _create_unreadable_response_error(provider: str, body: str) -> Exception | None:
    """
    Creates the error that litellm raises for a response of the provider with
    the status 200, whose body it cannot read. Returns None if litellm can read it.

    :param provider: The name of the provider in litellm.
    :type provider: str
    :param body: The body of the response.
    :type body: str
    :return: The error, or None.
    :rtype: Exception | None
    """
    # Imported here, after litellm is imported by the framework
    from litellm.types.utils import LlmProviders
    from litellm.utils import ProviderConfigManager

    class _NoLogging:
        """
        Stands in for the logging object of litellm.
        """

        def __getattr__(self, name: str) -> Any:
            return lambda *args, **kwargs: None

    litellm = llms_module.litellm
    config = ProviderConfigManager.get_provider_chat_config(
        "some-model", LlmProviders(provider)
    )
    assert config is not None
    try:
        try:
            response = config.transform_response(
                model="some-model",
                raw_response=httpx.Response(
                    200, text=body, request=httpx.Request("POST", "https://test")
                ),
                model_response=litellm.ModelResponse(),
                logging_obj=cast(Any, _NoLogging()),
                request_data={},
                messages=[{"role": "user", "content": "Prompt"}],
                optional_params={},
                litellm_params={},
                encoding=litellm.encoding,
                api_key="test_api_key",
                json_mode=False,
            )
            if inspect.iscoroutine(response):
                # Async for a provider
                asyncio.run(response)
        except Exception as e:
            # As in `litellm.acompletion()`
            raise litellm.exception_type(
                model="some-model",
                custom_llm_provider=provider,
                original_exception=e,
                completion_kwargs={},
                extra_kwargs={},
            ) from e
    except Exception as e:  # noqa: BLE001 - the error to return
        return e
    return None


@pytest.mark.usefixtures("restore_logger_settings")
class TestLogging(BaseTest):
    """
    Tests for the logger settings and log levels.

    Each test changes the logger settings, which are restored after the test.
    """

    @pytest.mark.skipif(
        sys.version_info < (3, 13), reason="`typing.ReadOnly` requires Python 3.13+"
    )
    def test_litellm_warnings_suppressed(self):
        """
        Tests that the warning that Pydantic issues for a read-only item of
        a TypedDict, or for several of them, as when it builds the schemas of
        the types of litellm, which users cannot act on, is suppressed by
        the filters of ContextGem, also where a filter of the application makes all
        warnings errors, and that this filter still applies to the other warnings,
        e.g. to those of ContextGem itself.
        """

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            _install_litellm_warning_filters()
            TypeAdapter(_ReadOnlyItemHidden)
            TypeAdapter(_ReadOnlyItemsHidden)
            with pytest.raises(UserWarning, match="Another warning"):
                warnings.warn("Another warning", UserWarning, stacklevel=1)
            with pytest.raises(ContextGemWarning, match="A warning of ContextGem"):
                warnings.warn(
                    "A warning of ContextGem", ContextGemWarning, stacklevel=1
                )

        # Pydantic issues the warning where the filters are not installed
        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.resetwarnings()
            TypeAdapter(_ReadOnlyItemShown)
        (caught_warning,) = caught_warnings
        assert "is using the `ReadOnly` qualifier" in str(caught_warning.message)

    def test_pydantic_deprecation_warnings_shown(self):
        """
        Tests that the filters of ContextGem do not hide the deprecation warnings of
        Pydantic, e.g. one on a model of the application: litellm causes none.
        """

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            _install_litellm_warning_filters()
            with pytest.raises(DeprecationWarning, match="`json_encoders` is"):
                warnings.warn_explicit(
                    "`json_encoders` is deprecated.",
                    DeprecationWarning,
                    "library.py",
                    1,
                    module="pydantic._internal._config",
                )

    @pytest.mark.parametrize(
        "env_level,should_debug,should_info,should_success,should_warning,should_error,should_critical",
        [
            ("DEBUG", True, True, True, True, True, True),
            ("INFO", False, True, True, True, True, True),
            ("SUCCESS", False, False, True, True, True, True),
            ("WARNING", False, False, False, True, True, True),
            ("ERROR", False, False, False, False, True, True),
            ("CRITICAL", False, False, False, False, False, True),
            # The logger is disabled
            ("OFF", False, False, False, False, False, False),
        ],
    )
    def test_log_levels(
        self,
        monkeypatch,
        capsys,
        env_level,
        should_debug,
        should_info,
        should_success,
        should_warning,
        should_error,
        should_critical,
    ):
        """
        Tests for outputting log messages of different log levels.

        For each env_level, verifies which messages appear in stdout.
        We test debug, info, success, warning, error, critical logging calls.

        Also handy for debugging format changes in the logger's output,
        e.g. overall design, icon width, etc.
        """

        # 1) Set the log level.
        monkeypatch.setenv(LOGGER_LEVEL_ENV_VAR_NAME, env_level)
        reload_logger_settings()

        # 2) Emit one message per level:
        def log_messages():
            """
            Helper function to emit log messages at all levels for testing.
            """
            logger.debug("DEBUG message")
            logger.info("INFO message")
            logger.success("SUCCESS message")
            logger.warning("WARNING message")
            logger.error("ERROR message")
            logger.critical("CRITICAL message")

        log_messages()

        # 3) Capture output
        captured = capsys.readouterr()

        # 4) Check presence/absence of each message
        debug_present = "DEBUG message" in captured.out
        info_present = "INFO message" in captured.out
        success_present = "SUCCESS message" in captured.out
        warning_present = "WARNING message" in captured.out
        error_present = "ERROR message" in captured.out
        critical_present = "CRITICAL message" in captured.out

        # 5) Compare actual results with expected booleans
        assert debug_present == should_debug, f"DEBUG unexpected for level {env_level}"
        assert info_present == should_info, f"INFO unexpected for level {env_level}"
        assert success_present == should_success, (
            f"SUCCESS unexpected for level {env_level}"
        )
        assert warning_present == should_warning, (
            f"WARNING unexpected for level {env_level}"
        )
        assert error_present == should_error, f"ERROR unexpected for level {env_level}"
        assert critical_present == should_critical, (
            f"CRITICAL unexpected for level {env_level}"
        )

        # 6) After the last check, output all messages for visual formatting check
        if env_level == "CRITICAL":
            monkeypatch.setenv(LOGGER_LEVEL_ENV_VAR_NAME, "DEBUG")
            reload_logger_settings()
            print()
            log_messages()

    def test_colors_only_in_a_terminal(self, monkeypatch):
        """
        Tests that the log has the escape codes of its colors only where it is
        written to a terminal, e.g. not to a file or to the log of a CI job, unless
        the colors are forced with ``FORCE_COLOR``, and never with ``NO_COLOR``.
        """

        class _TerminalStream(io.StringIO):
            """
            A stream that is taken for a terminal.
            """

            def isatty(self) -> bool:
                return True

        escape_code = "\x1b["
        monkeypatch.delenv("FORCE_COLOR", raising=False)
        monkeypatch.delenv("NO_COLOR", raising=False)
        monkeypatch.setenv(LOGGER_LEVEL_ENV_VAR_NAME, "INFO")
        for stream_class, env_var, is_colored in [
            (io.StringIO, None, False),
            (io.StringIO, "FORCE_COLOR", True),
            (_TerminalStream, None, True),
            (_TerminalStream, "NO_COLOR", False),
        ]:
            stream = stream_class()
            monkeypatch.setattr(sys, "stdout", stream)
            if env_var is not None:
                monkeypatch.setenv(env_var, "1")
            reload_logger_settings()
            logger.warning("Colored message")
            assert "Colored message" in stream.getvalue()
            assert (escape_code in stream.getvalue()) == is_colored
            if env_var is not None:
                monkeypatch.delenv(env_var)

    def test_application_handler_kept_at_any_level(self, monkeypatch, capsys):
        """
        Tests that a handler that the application added to the logger is kept when
        the settings are reloaded, also with the logger disabled: it gets no messages
        while the logger is disabled, and gets them again once it is enabled. Only
        the handler of ContextGem is replaced, i.e. it is not added twice.
        """

        class _ListHandler(logging.Handler):
            """
            A handler that keeps the messages of the records it gets.
            """

            def __init__(self) -> None:
                super().__init__()
                self.messages: list[str] = []

            def emit(self, record: logging.LogRecord) -> None:
                self.messages.append(record.getMessage())

        app_handler = _ListHandler()
        logger.addHandler(app_handler)
        try:
            for level, is_received in [
                ("INFO", True),
                ("OFF", False),
                ("INFO", True),
                ("WARNING", True),
            ]:
                monkeypatch.setenv(LOGGER_LEVEL_ENV_VAR_NAME, level)
                reload_logger_settings()
                assert app_handler in logger.handlers
                n_stream_handlers = sum(
                    type(handler) is logging.StreamHandler
                    for handler in logger.handlers
                )
                assert n_stream_handlers == (0 if level == "OFF" else 1)

                app_handler.messages.clear()
                logger.warning(f"Message at {level}")
                assert app_handler.messages == (
                    [f"Message at {level}"] if is_received else []
                )
                assert (f"Message at {level}" in capsys.readouterr().out) == (
                    is_received
                )
        finally:
            logger.removeHandler(app_handler)

    @pytest.mark.parametrize(
        ("first_level", "second_level"),
        [
            # The logger is disabled first, i.e. when the package is imported
            ("OFF", "INFO"),
            # ... or after it was enabled
            ("INFO", "OFF"),
        ],
    )
    def test_litellm_noise_filter_installed_at_any_level(
        self, monkeypatch, first_level, second_level
    ):
        """
        Tests that the filter of the noisy logs of litellm is installed whatever
        the level of the logger is, including when the logger is disabled, and
        in whichever order the levels are set: with the logger disabled, the logs
        of litellm would otherwise be shown, while they are hidden at other levels.
        """
        monkeypatch.delenv(_SUPPRESS_LITELLM_NOISE_ENV_VAR_NAME, raising=False)
        loggers = [
            logging.getLogger(name) for name in _LITELLM_NOISE_FILTER_LOGGER_NAMES
        ]
        filters_before_test = [list(lg.filters) for lg in loggers]

        def get_noise_filters(lg: logging.Logger) -> list[logging.Filter]:
            """
            Returns the filters of the noisy logs of litellm that a logger has.

            :param lg: The logger.
            :type lg: logging.Logger
            :return: The filters.
            :rtype: list[logging.Filter]
            """
            return [f for f in lg.filters if isinstance(f, _SuppressLiteLLMNoiseFilter)]

        def create_record(name: str, message: str) -> logging.LogRecord:
            """
            Creates a warning of a logger.

            :param name: The name of the logger.
            :type name: str
            :param message: The message of the warning.
            :type message: str
            :return: The log record.
            :rtype: logging.LogRecord
            """
            return logging.LogRecord(
                name, logging.WARNING, __file__, 0, message, None, None
            )

        try:
            # As when the package is imported: no filter is installed yet
            for lg in loggers:
                for noise_filter in get_noise_filters(lg):
                    lg.removeFilter(noise_filter)
                assert not get_noise_filters(lg)

            for level in (first_level, second_level):
                monkeypatch.setenv(LOGGER_LEVEL_ENV_VAR_NAME, level)
                reload_logger_settings()
                # Installed once on each logger, also when the settings are
                # reloaded
                for lg in loggers:
                    assert len(get_noise_filters(lg)) == 1
                # The warning that litellm logs when its async calls are made from
                # another event loop, as each call of a sync method does, is hidden
                litellm_logger = logging.getLogger("LiteLLM")
                assert not litellm_logger.filter(
                    create_record(
                        "LiteLLM",
                        "LoggingWorker: event loop changed; carried 1 pending and "
                        "revived 0 dequeued logging task(s) onto the new loop",
                    )
                )
                # ... while the other logs of litellm are not
                assert litellm_logger.filter(
                    create_record("LiteLLM", "Request failed with status 500")
                )
        finally:
            for lg, filters in zip(loggers, filters_before_test, strict=True):
                lg.filters[:] = filters

    @pytest.mark.parametrize("level", ["OFF", "INFO"])
    def test_litellm_noise_filter_follows_its_variable_on_reload(
        self, monkeypatch, level
    ):
        """
        Tests that the filter of the noisy logs of litellm follows its environment
        variable when the logger settings are reloaded, whatever the level of
        the logger is: the variable, and not the level, decides on the filter.
        A filter that is installed is removed once the variable disables it, is
        not installed while it does, and is installed again once it no longer does.
        The other filters of the same loggers are left as they are.
        """
        monkeypatch.setenv(LOGGER_LEVEL_ENV_VAR_NAME, level)
        loggers = [
            logging.getLogger(name) for name in _LITELLM_NOISE_FILTER_LOGGER_NAMES
        ]
        filters_before_test = [list(lg.filters) for lg in loggers]
        # A filter of another kind, e.g. one that the application has added
        other_filter = logging.Filter()
        try:
            for lg in loggers:
                lg.addFilter(other_filter)

            # The value of the variable (None if it is not set), and whether
            # the filter is installed after the settings are reloaded with it
            for value, is_installed in [
                (None, True),
                # Disabled after it was installed: removed
                ("0", False),
                # ... and not installed when the settings are reloaded again
                ("0", False),
                # No longer disabled: installed again
                ("1", True),
                ("0", False),
                (None, True),
                # Reloading the settings does not install it twice
                (None, True),
            ]:
                if value is None:
                    monkeypatch.delenv(
                        _SUPPRESS_LITELLM_NOISE_ENV_VAR_NAME, raising=False
                    )
                else:
                    monkeypatch.setenv(_SUPPRESS_LITELLM_NOISE_ENV_VAR_NAME, value)
                reload_logger_settings()
                for lg in loggers:
                    n_noise_filters = sum(
                        isinstance(f, _SuppressLiteLLMNoiseFilter) for f in lg.filters
                    )
                    assert n_noise_filters == (1 if is_installed else 0)
                    assert other_filter in lg.filters
        finally:
            for lg, filters in zip(loggers, filters_before_test, strict=True):
                lg.filters[:] = filters

    def test_litellm_warning_filters_installed_on_import(self):
        """
        Tests that the import of ContextGem adds its filters of the warnings of
        litellm before those that the application has set, and leaves no other
        filter behind. litellm, which adds filters of its own, is imported later
        (see `test_litellm_is_imported_when_needed` in `tests/test_units.py`).

        The import runs in a new Python process, in which nothing has imported
        ContextGem before.
        """
        script = (
            # On Windows, the import can run `ver` for the version of Windows,
            # which the network guard of the tests refuses to start
            "import platform\n"
            "platform._syscmd_ver = lambda system='', release='', version='', *args: (\n"
            "    system, release, version\n"
            ")\n"
            "import warnings\n"
            "warnings.filterwarnings('error', message='Set by the application')\n"
            "filters_before = list(warnings.filters)\n"
            "import contextgem\n"
            "from contextgem.internal.suppressions import _LITELLM_WARNING_FILTERS\n"
            "assert warnings.filters == [*_LITELLM_WARNING_FILTERS, *filters_before]\n"
        )
        result = subprocess.run(  # nosec B603 - the Python of the tests, no shell
            [sys.executable, "-c", script],
            env={**os.environ, "LITELLM_LOCAL_MODEL_COST_MAP": "True"},
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        assert result.returncode == 0, result.stderr

    def test_litellm_warning_filters_installed_again(self):
        """
        Tests that the filters of the warnings of litellm are installed again by
        an extraction when they were lost, e.g. where ContextGem was imported within
        ``warnings.catch_warnings()``, and that filters that come first already are
        not touched: a change of the filters makes Python show again a warning that
        it shows once for the line that issues it.
        """
        litellm = llms_module.litellm
        llm = DocumentLLM(model="openai/gpt-6-luna", api_key="test_api_key")
        document = Document(raw_text="The invoice INV-001 is due.")
        document.add_concepts([StringConcept(name="Invoice", description="Its ID")])

        async def acompletion_stub(**kwargs: Any) -> Any:
            """
            Simulates the LLM API with the answer for the concept of the request.
            """
            answer = [{"concept_id": "C0", "extracted_items": ["INV-001"]}]
            return litellm.mock_completion(**kwargs, mock_response=json.dumps(answer))

        with (
            patch.object(litellm, "acompletion", new=acompletion_stub),
            warnings.catch_warnings(record=True) as caught_warnings,
        ):
            warnings.resetwarnings()
            for _ in range(2):
                llm.extract_concepts_from_document(document, overwrite_existing=True)
                assert warnings.filters == list(_LITELLM_WARNING_FILTERS)
                # Shown once for this line
                warnings.warn("A warning of the application", stacklevel=1)
        assert [str(w.message) for w in caught_warnings] == [
            "A warning of the application"
        ]

    def test_warning_filters_kept_by_overlapping_extractions(self):
        """
        Tests that extractions that run at the same time in an event loop leave
        the warning filters of the process as they are, and do not undo what
        the application does with them in the meantime: a filter that it adds is
        kept, and the warnings that it records are recorded.
        """
        litellm = llms_module.litellm
        llm = DocumentLLM(model="openai/gpt-6-luna", api_key="test_api_key")

        def create_document(invoice_id: str) -> Document:
            """
            Creates a document with a concept to extract.
            """
            document = Document(raw_text=f"The invoice {invoice_id} is due.")
            document.add_concepts([StringConcept(name="Invoice", description="Its ID")])
            return document

        async def run() -> None:
            """
            Runs the extractions, whose answers come when the events are set.
            """
            is_sent = {"INV-001": asyncio.Event(), "INV-002": asyncio.Event()}
            is_answered = {"INV-001": asyncio.Event(), "INV-002": asyncio.Event()}

            async def acompletion_stub(**kwargs: Any) -> Any:
                """
                Simulates the LLM API, with an answer when the test asks for it.
                """
                prompt = kwargs["messages"][-1]["content"]
                invoice_id = "INV-001" if "INV-001" in prompt else "INV-002"
                is_sent[invoice_id].set()
                await is_answered[invoice_id].wait()
                answer = [{"concept_id": "C0", "extracted_items": [invoice_id]}]
                return litellm.mock_completion(
                    **kwargs, mock_response=json.dumps(answer)
                )

            with patch.object(litellm, "acompletion", new=acompletion_stub):
                # The first extraction ends while the second one waits
                extractions = {}
                for invoice_id, is_request_sent in is_sent.items():
                    extractions[invoice_id] = asyncio.create_task(
                        llm.extract_concepts_from_document_async(
                            create_document(invoice_id)
                        )
                    )
                    await is_request_sent.wait()
                is_answered["INV-001"].set()
                await extractions["INV-001"]
                assert warnings.filters == filters_before

                # The second extraction ends within the block of the application
                warnings.filterwarnings("error", message="Set by the application")
                with warnings.catch_warnings(record=True) as caught_warnings:
                    warnings.simplefilter("always")
                    is_answered["INV-002"].set()
                    await extractions["INV-002"]
                    warnings.warn("A warning of the application", stacklevel=1)
                assert [str(w.message) for w in caught_warnings] == [
                    "A warning of the application"
                ]

        with warnings.catch_warnings():
            _install_litellm_warning_filters()
            filters_before = list(warnings.filters)
            asyncio.run(run())
            assert warnings.filters[1:] == filters_before
            with pytest.raises(UserWarning, match="Set by the application"):
                warnings.warn("Set by the application", stacklevel=1)

    @pytest.mark.parametrize(
        ("call", "raise_exception"),
        [
            ("extraction", True),
            ("extraction", False),
            ("decision model", True),
            ("decision model", False),
            # A chat raises the exception in any case
            ("chat", True),
        ],
    )
    def test_answer_left_out_of_failed_requests(
        self, monkeypatch, call, raise_exception
    ):
        """
        Tests that the answer of a model, which litellm adds to the text of its error
        when it cannot read the response, is neither logged nor in the message of
        the exception raised, also when a fallback model is tried, while the error
        of litellm is given unchanged as the original error.
        """
        litellm = llms_module.litellm
        errors: list[Exception] = []

        async def failing_stub(**kwargs: Any) -> Any:
            """
            Simulates the API of a model whose response is cut off within its JSON.
            """
            error = _create_unreadable_response_error(
                "anthropic",
                '{"content": [{"type": "text", "text": "The salary is 48213',
            )
            assert error is not None
            errors.append(error)
            raise error

        params: dict[str, Any] = {
            "api_key": "test_api_key",
            "num_retries_failed_request": 0,
        }
        document = Document(raw_text="The salary is 48213.")
        model: DocumentLLM | DocumentDecisionModel
        if call == "decision model":
            document.add_concepts([BooleanConcept(name="Salary", description="Any")])
            model = DocumentDecisionModel(model="openai/gpt-6-luna", **params)
            model.fallback_models = [
                DocumentDecisionModel(
                    model="typesafe/jev-1", is_fallback=True, **params
                )
            ]
        else:
            document.add_concepts([StringConcept(name="Salary", description="Any")])
            params["system_message"] = ""
            model = DocumentLLM(model="anthropic/claude-haiku-5-5", **params)
            model.fallback_models = [
                DocumentLLM(model="openai/gpt-6-luna", is_fallback=True, **params)
            ]

        stream = io.StringIO()
        monkeypatch.setattr(sys, "stdout", stream)
        monkeypatch.setenv(LOGGER_LEVEL_ENV_VAR_NAME, "TRACE")
        reload_logger_settings()
        raised_error: ModelAPIError | None = None
        with (
            patch.object(litellm, "acompletion", new=failing_stub),
            patch.object(litellm, "adecisions", new=failing_stub),
        ):
            try:
                if call == "chat":
                    cast(DocumentLLM, model).chat("What is the salary?")
                else:
                    model.extract_concepts_from_document(
                        document, raise_exception_on_extraction_error=raise_exception
                    )
            except ModelAPIError as e:
                raised_error = e

        # The requests to the model and to its fallback model
        assert len(errors) == 2
        assert all("The salary is 48213" in str(error) for error in errors)
        log = stream.getvalue()
        assert "48213" not in log
        # Logged for both requests, and again where no exception is raised
        assert log.count("Unterminated string starting at: line 1 column 39") == (
            2 if raise_exception else 3
        )
        assert (raised_error is not None) == raise_exception
        if raised_error is not None:
            assert str(raised_error).endswith(
                "(after 0 retries) - Original error: litellm.APIConnectionError: "
                "AnthropicException - Unable to get json response - Unterminated "
                "string starting at: line 1 column 39 (char 38), Original Response: ..."
            )
            assert raised_error.original_error is errors[-1]
            assert raised_error.__cause__ is errors[-1]

    def test_answer_left_out_of_errors_of_litellm(self):
        """
        Tests that the text of an error of litellm for a response that it cannot
        read is given without the response, whichever provider it is of: litellm puts
        other words before the response for some of them. A new version of litellm
        that changes these words, or adds a provider with others, fails the test.
        """
        # Imported here, after litellm is imported by the framework
        from litellm.types.utils import LlmProviders
        from litellm.utils import ProviderConfigManager

        answer = "The salary is 48213"
        bodies = [
            # The JSON is cut off
            '{"content": [{"type": "text", "text": "' + answer,
            # Not JSON
            f"<html>{answer}</html>",
            # Another format than that of the API
            json.dumps(
                {
                    "id": "1",
                    "choices": [
                        {"finish_reason": "stop", "message": {"content": {"a": answer}}}
                    ],
                }
            ),
            json.dumps({"id": "1", "choices": [{"message": None, "text": answer}]}),
            json.dumps({"unexpected": answer}),
        ]
        n_errors_with_answer = 0
        # In place also where pytest has dropped them after the import of ContextGem
        _install_litellm_warning_filters()
        for provider in LlmProviders:
            config = None
            # Not all the providers have chat models
            with contextlib.suppress(Exception):
                config = ProviderConfigManager.get_provider_chat_config(
                    "some-model", provider
                )
            if config is None:
                continue
            for body in bodies:
                error = _create_unreadable_response_error(provider.value, body)
                if error is None or answer not in str(error):
                    continue
                n_errors_with_answer += 1
                text = _describe_model_api_error(error)
                if provider is LlmProviders.NLP_CLOUD and "{" in text:
                    # litellm gives JSON of another format alone, as the message of
                    # the provider, which is only cut off when it is long
                    continue
                assert answer not in text, (provider, body)
                assert text.startswith("litellm."), (provider, body)
        assert n_errors_with_answer > 100

    def test_text_of_errors_of_failed_requests(self):
        """
        Tests that the text of an error of a failed request that has no response in
        it is given as it is, and that a long one is cut off.
        """
        litellm = llms_module.litellm
        for error in [
            litellm.RateLimitError("Rate limit", llm_provider="openai", model="m"),
            litellm.BadRequestError(
                'AnthropicException - {"error": {"message": "max_tokens: 1 > 0"}}',
                llm_provider="anthropic",
                model="m",
            ),
            TimeoutError("Timed out"),
            ValueError("a" * _MAX_MODEL_API_ERROR_LENGTH),
        ]:
            assert _describe_model_api_error(error) == str(error)
            assert str(ModelAPIError("Failed", original_error=error)) == (
                f"Failed - Original error: {error}"
            )

        long_error = ValueError("a" * (_MAX_MODEL_API_ERROR_LENGTH + 1))
        assert _describe_model_api_error(long_error) == (
            "a" * _MAX_MODEL_API_ERROR_LENGTH + "..."
        )

    @pytest.mark.parametrize("action", ["error", "always"])
    @pytest.mark.parametrize(
        "call",
        ["extraction", "extraction_async", "chat", "chat_async", "decision model"],
    )
    def test_filters_for_all_warnings_leave_out_warnings_of_litellm(self, call, action):
        """
        Tests that the warnings that litellm causes in a request neither make
        the request fail where a filter of the application makes all warnings errors,
        nor are shown where it shows all of them, e.g. in ``pytest.warns()``, while
        the filter still applies to the other warnings, those of ContextGem included.
        """
        litellm = llms_module.litellm
        answer = [{"concept_id": "C0", "extracted_items": ["INV-001"]}]

        async def acompletion_stub(**kwargs: Any) -> Any:
            """
            Simulates the LLM API, with the warnings that litellm causes.
            """
            _issue_warnings_of_litellm()
            return litellm.mock_completion(**kwargs, mock_response=json.dumps(answer))

        async def adecisions_stub(**kwargs: Any) -> OpenAIDecisionResponse:
            """
            Simulates the API of the decision model, with the same warnings.
            """
            _issue_warnings_of_litellm()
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

        params: dict[str, Any] = {
            "api_key": "test_api_key",
            "num_retries_failed_request": 0,
        }
        llm = DocumentLLM(model="openai/gpt-6-luna", system_message="", **params)
        decision_model = DocumentDecisionModel(model="typesafe/jev-1", **params)
        document = Document(raw_text="The invoice INV-001 is due.")
        if call == "decision model":
            document.add_concepts([BooleanConcept(name="Due", description="Is due")])
        else:
            document.add_concepts([StringConcept(name="Invoice", description="ID")])

        with (
            patch.object(litellm, "acompletion", new=acompletion_stub),
            patch.object(litellm, "adecisions", new=adecisions_stub),
            warnings.catch_warnings(record=True) as caught_warnings,
        ):
            # Set after the filters of ContextGem are installed, i.e. before them in
            # the list of the filters until the call
            warnings.simplefilter(action)
            if call == "extraction":
                llm.extract_concepts_from_document(document)
            elif call == "extraction_async":
                asyncio.run(llm.extract_concepts_from_document_async(document))
            elif call == "chat":
                assert llm.chat("Which invoice is due?") == json.dumps(answer)
            elif call == "chat_async":
                response = asyncio.run(llm.chat_async("Which invoice is due?"))
                assert response == json.dumps(answer)
            else:
                decision_model.extract_concepts_from_document(document)
            assert caught_warnings == []

            for category in (UserWarning, ContextGemWarning):
                with (
                    pytest.raises(category, match="Not of litellm")
                    if action == "error"
                    else contextlib.nullcontext()
                ):
                    warnings.warn("Not of litellm", category, stacklevel=1)
        assert [w.category for w in caught_warnings] == (
            [] if action == "error" else [UserWarning, ContextGemWarning]
        )
        if "extraction" in call or call == "decision model":
            assert document.concepts[0].extracted_items

    def test_litellm_warning_filters_installed_once(self):
        """
        Tests that the filters of the warnings of litellm are in the list of
        the warning filters once, before that of the application, however many
        extractions run at the same time, and however many threads install them at
        the same time: up to Python 3.13, ``warnings`` adds a filter without a lock.
        """
        litellm = llms_module.litellm
        llm = DocumentLLM(model="openai/gpt-6-luna", api_key="test_api_key")

        async def acompletion_stub(**kwargs: Any) -> Any:
            """
            Simulates the LLM API, which answers once the other extractions run.
            """
            await asyncio.sleep(0)
            answer = [{"concept_id": "C0", "extracted_items": ["INV-001"]}]
            return litellm.mock_completion(**kwargs, mock_response=json.dumps(answer))

        async def run_extractions() -> None:
            """
            Runs 100 extractions at the same time.
            """
            documents = [
                Document(raw_text=f"The invoice INV-{i:03} is due.")
                for i in range(1, 101)
            ]
            for document in documents:
                document.add_concepts([StringConcept(name="Invoice", description="ID")])
            await asyncio.gather(
                *(llm.extract_concepts_from_document_async(i) for i in documents)
            )

        with (
            patch.object(litellm, "acompletion", new=acompletion_stub),
            warnings.catch_warnings(),
        ):
            _install_litellm_warning_filters()
            other_filters = warnings.filters[len(_LITELLM_WARNING_FILTERS) :]
            warnings.filterwarnings("error", message="Set by the application")
            application_filter = warnings.filters[0]
            expected_filters = [
                *_LITELLM_WARNING_FILTERS,
                application_filter,
                *other_filters,
            ]
            asyncio.run(run_extractions())
            assert warnings.filters == expected_filters

            switch_interval = sys.getswitchinterval()
            sys.setswitchinterval(1e-6)
            try:
                for _ in range(50):
                    warnings.filterwarnings("error", message="Set by the application")
                    barrier = threading.Barrier(8)

                    def install(barrier: threading.Barrier = barrier) -> None:
                        """
                        Installs the filters when all the threads are ready to.
                        """
                        barrier.wait()
                        _install_litellm_warning_filters()

                    threads = [threading.Thread(target=install) for _ in range(8)]
                    for thread in threads:
                        thread.start()
                    for thread in threads:
                        thread.join()
                    assert warnings.filters == expected_filters
            finally:
                sys.setswitchinterval(switch_interval)
