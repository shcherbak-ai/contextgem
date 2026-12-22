# SPDX-FileCopyrightText: Shcherbak AI AS
# SPDX-License-Identifier: Apache-2.0

"""
Centralized suppression utilities for third-party dependency noise (such as LiteLLM).

- Logging: filters to hide non-actionable error logs emitted by third-party dependencies
  that are irrelevant to ContextGem users.

- Warnings: filters to hide non-actionable warnings emitted by third-party dependencies
  that are irrelevant to ContextGem users, installed for the process when this module
  is imported, before the filters of the application.

TODO: Remove this module (in whole or in part) once the relevant third-party dependencies
stop emitting the corresponding noisy logs/warnings that are irrelevant to ContextGem users.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import sys
import threading
import traceback
import warnings
from typing import Literal


# Singleton used to avoid adding duplicate LiteLLM suppression filters on reloads
_CONTEXTGEM_SUPPRESS_LITELLM_NOISE_FILTER: _SuppressLiteLLMNoiseFilter | None = None

# Loggers that the LiteLLM suppression filter is attached to: the LiteLLM-related
# loggers and asyncio (for logging worker noise), to avoid global side effects
_LITELLM_NOISE_FILTER_LOGGER_NAMES = ("LiteLLM", "litellm", "asyncio")

# The filters of the warnings of pydantic and httpx that the use of these libraries by
# litellm causes, which are not actionable by users, as the entries of
# ``warnings.filters``: the action, the pattern of the start of the message (None for any
# message), the category, the pattern of the module that the warning is attributed to, and
# the line number (0 for any line)
_LITELLM_WARNING_FILTERS: tuple[
    tuple[
        Literal["ignore"], re.Pattern[str] | None, type[Warning], re.Pattern[str], int
    ],
    ...,
] = (
    # Pydantic deprecations, but not those of the packages whose name starts with
    # "pydantic", e.g. pydantic_settings
    ("ignore", None, DeprecationWarning, re.compile(r"pydantic(\..*)?$"), 0),
    # Pydantic serialization warnings on the responses of litellm.
    # TODO: Remove when fixed in a future litellm release:
    # https://github.com/BerriAI/litellm/issues/11759
    (
        "ignore",
        re.compile(r"^Pydantic serializer warnings:", re.IGNORECASE),
        UserWarning,
        re.compile(r"pydantic\.main"),
        0,
    ),
    # The `ReadOnly` qualifier on one item of a TypedDict, or on several, issued when
    # Pydantic builds the schemas of litellm's types on their first use (e.g. the types
    # of the GitHub Copilot provider, which litellm 1.113.5 imports with the first
    # request to any model)
    (
        "ignore",
        re.compile(
            r"^Items? '.*' on TypedDict class '.*' (is|are) using the `ReadOnly` "
            r"qualifier",
            re.IGNORECASE,
        ),
        UserWarning,
        re.compile(r"pydantic(\..*)?"),
        0,
    ),
    # The `content` parameter of httpx, typically when using local LLMs
    (
        "ignore",
        re.compile("Use 'content=<...>'", re.IGNORECASE),
        DeprecationWarning,
        re.compile("httpx"),
        0,
    ),
)

# Held while the filters are installed: up to Python 3.13, ``warnings`` has no lock, and
# two threads that install a filter at the same time could leave it in the list twice
_LITELLM_WARNING_FILTERS_LOCK = threading.Lock()


class _SuppressLiteLLMNoiseFilter(logging.Filter):
    """
    Suppress noisy LiteLLM logs that are non-actionable for ContextGem users, such as:
    - Proxy optional dependency errors (e.g., missing 'backoff', suggests `litellm[proxy]`).
    - Logging worker noise (e.g., "LoggingWorker cancelled", asyncio.CancelledError traces).

    Rationale:
    - ContextGem does not require LiteLLM proxy features. Recent LiteLLM versions
      attempt to set up proxy logging on import and emit ERROR logs if proxy extras are not
      installed. This is confusing for users since ContextGem works without those extras.
    - LiteLLM's internal async logging worker can generate cancellation/loop-mismatch messages
      during test teardown or when event loops change. These are benign in ContextGem's usage
      and create distracting noise.

    Scope:
    - The filter is attached only to `LiteLLM`, `litellm`, and `asyncio` loggers to avoid global
      side effects. For `asyncio`, suppression is limited to entries clearly tied to LiteLLM
      (requires "litellm" in the message or traceback frames from litellm).
    - Suppression can be disabled by env var `CONTEXTGEM_SUPPRESS_LITELLM_NOISE=0`.
      The variable is read each time the logger settings are loaded, i.e. it also
      takes effect when it is changed later and the settings are reloaded.
    """

    PROXY_DEP_MISSING_KEYWORDS = (
        "missing dependency",
        "backoff",
        "litellm[proxy]",
    )

    def filter(self, record: logging.LogRecord) -> bool:
        """
        Filter LiteLLM-related noisy records.

        Suppresses:
        - Proxy optional dependency errors (e.g., missing 'backoff', suggests `litellm[proxy]`).
        - Async logging worker noise tied to LiteLLM (e.g., cancellations, "Task exception was
          never retrieved", or event-loop mismatch), only when the message or traceback references
          LiteLLM.

        :param record: The log record to evaluate
        :type record: logging.LogRecord
        :return: True to log the record, False to suppress it
        :rtype: bool
        """
        try:
            message = record.getMessage()
        except Exception:  # noqa: BLE001 - a log filter must never raise
            message = str(record.msg)

        name_lower = record.name.lower()
        msg_lower = message.lower()

        is_litellm_logger = name_lower.startswith("litellm")
        is_asyncio_logger = name_lower.startswith("asyncio")

        mentions_litellm = "litellm" in msg_lower
        mentions_worker = ("loggingworker" in msg_lower) or (
            "logging_worker" in msg_lower
        )

        # Check traceback frames for litellm involvement when available
        litellm_in_traceback = False
        if (
            record.exc_info
            and isinstance(record.exc_info, tuple)
            and record.exc_info[2] is not None
        ):
            try:
                for frame in traceback.extract_tb(record.exc_info[2]):
                    if "litellm" in str(frame.filename).lower():
                        litellm_in_traceback = True
                        break
            except Exception:  # noqa: BLE001 - a log filter must never raise
                litellm_in_traceback = False

        # Only handle records from litellm, or asyncio records clearly tied to litellm
        if not (
            is_litellm_logger
            or (is_asyncio_logger and (mentions_litellm or litellm_in_traceback))
        ):
            return True

        # Case 1: Proxy optional dependency error noise
        is_proxy_dep_error = all(
            kw in msg_lower for kw in self.PROXY_DEP_MISSING_KEYWORDS
        )
        if is_proxy_dep_error:
            return False

        # Case 2: Async logging worker cancellation/noise
        # Examples: "LoggingWorker cancelled", stack traces with asyncio.CancelledError,
        # "coroutine ... was never retrieved" related to logging worker
        has_cancelled = "cancelled" in msg_lower
        has_never_retrieved = "never retrieved" in msg_lower
        has_different_loop = "different event loop" in msg_lower

        exc_is_cancelled = False
        if (
            record.exc_info
            and isinstance(record.exc_info, tuple)
            and len(record.exc_info) >= 1
        ):
            try:
                exc_type = record.exc_info[0]
                exc_is_cancelled = isinstance(exc_type, type) and issubclass(
                    exc_type, asyncio.CancelledError
                )
            except Exception:  # noqa: BLE001 - a log filter must never raise
                exc_is_cancelled = False

        is_litellm_related = (
            mentions_litellm or litellm_in_traceback or is_litellm_logger
        )

        is_logging_worker_noise = is_litellm_related and (
            has_cancelled
            or has_never_retrieved
            or has_different_loop
            or mentions_worker
            or exc_is_cancelled
        )

        # Allow everything else unless it's recognized as logging worker noise
        return not is_logging_worker_noise


def _configure_litellm_noise_filters() -> None:
    """
    Install standard-logging filters to hide noisy, non-actionable dependency logs,
    or remove them if the suppression is disabled.

    Controlled by env var `CONTEXTGEM_SUPPRESS_LITELLM_NOISE` (default: "1").
    Set to "0" to disable suppression. The variable is read on each call, so
    the filters installed by an earlier call are removed once it is set to "0",
    and installed again once it is no longer.

    :return: None
    :rtype: None
    """
    global _CONTEXTGEM_SUPPRESS_LITELLM_NOISE_FILTER

    suppress = os.getenv("CONTEXTGEM_SUPPRESS_LITELLM_NOISE", "1") != "0"
    if not suppress:
        for name in _LITELLM_NOISE_FILTER_LOGGER_NAMES:
            lg = logging.getLogger(name)
            for existing_filter in list(getattr(lg, "filters", [])):
                if isinstance(existing_filter, _SuppressLiteLLMNoiseFilter):
                    lg.removeFilter(existing_filter)
        return

    if _CONTEXTGEM_SUPPRESS_LITELLM_NOISE_FILTER is None:
        _CONTEXTGEM_SUPPRESS_LITELLM_NOISE_FILTER = _SuppressLiteLLMNoiseFilter()

    for name in _LITELLM_NOISE_FILTER_LOGGER_NAMES:
        lg = logging.getLogger(name)
        existing_filters = getattr(lg, "filters", [])
        if not any(
            isinstance(f, _SuppressLiteLLMNoiseFilter) for f in existing_filters
        ):
            lg.addFilter(_CONTEXTGEM_SUPPRESS_LITELLM_NOISE_FILTER)


def _litellm_warning_filters_come_first() -> bool:
    """
    Checks whether the filters of ``_LITELLM_WARNING_FILTERS`` are the first warning
    filters, i.e. decide on the warnings that they match.

    :return: True if they are. False if they are not, or if it is not known: with
        ``sys.flags.context_aware_warnings``, ``warnings.filters`` does not hold the
        filters of a ``warnings.catch_warnings()`` block.
    :rtype: bool
    """
    if getattr(sys.flags, "context_aware_warnings", False):
        return False
    first_filters = warnings.filters[: len(_LITELLM_WARNING_FILTERS)]
    return first_filters == list(_LITELLM_WARNING_FILTERS)


def _install_litellm_warning_filters() -> None:
    """
    Installs the filters that hide the warnings of ``_LITELLM_WARNING_FILTERS``, for
    the whole process, before all the other warning filters.

    They come before the filters of the application, as a filter for all warnings would
    otherwise decide on these warnings: one that makes them errors, e.g. ``-W error``
    or the ``filterwarnings = error`` of pytest, would make each request fail, and one
    that shows all of them, e.g. that of ``pytest.warns()``, would show these too.

    They are never installed for a part of the run with ``warnings.catch_warnings()``:
    it replaces the filters of the whole process and puts back those that it found, i.e.,
    held while a coroutine waits for a response, it undoes what other code does with
    the filters in the meantime, e.g. a filter that the application adds, and two calls
    that overlap leave the filters of one of them in place.

    Called when this module is imported, and again when the calls to the models start:
    since then, the application can have added a filter, which comes first, or have
    left the ``warnings.catch_warnings()`` block in which ContextGem was imported.
    Filters that come first already are left as they are: changing the filters makes
    Python show again the warnings that it shows once for each line.

    :return: None
    :rtype: None
    """
    if _litellm_warning_filters_come_first():
        return
    with _LITELLM_WARNING_FILTERS_LOCK:
        # Another thread can have installed them while this one waited for the lock
        if _litellm_warning_filters_come_first():
            return
        # The filter installed last comes first. A filter that is in place already is
        # moved to the front.
        for action, message, category, module, _ in reversed(_LITELLM_WARNING_FILTERS):
            warnings.filterwarnings(
                action,
                message=message.pattern if message is not None else "",
                category=category,
                module=module.pattern,
            )


_install_litellm_warning_filters()
