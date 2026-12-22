# SPDX-FileCopyrightText: Shcherbak AI AS
# SPDX-License-Identifier: Apache-2.0

"""
Module defining internal utility functions of the framework.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextvars
import inspect
import json
import math
import os
import random
import re
import string
import sys
import threading
import warnings
import weakref
from collections import defaultdict
from collections.abc import Callable, Coroutine, Mapping, Sequence
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from functools import cache
from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypeVar, cast, get_args

import langcodes
import pydantic
from jinja2 import Environment, Template, nodes

from contextgem.internal.data_models import _ModelCall, _ModelUsage
from contextgem.internal.exceptions import (
    _MAX_MODEL_API_ERROR_LENGTH,
    ContextGemWarning,
)
from contextgem.internal.llm_output_structs.aspect_structs import (
    _get_aspect_extraction_output_struct,
)
from contextgem.internal.llm_output_structs.concept_structs import (
    _get_concept_extraction_output_struct,
)
from contextgem.internal.loggers import logger
from contextgem.internal.suppressions import _install_litellm_warning_filters
from contextgem.internal.typings.types import (
    AsyncCalsAndKwargs,
    ExtractedInstanceType,
    ModelRefusal,
    ReferenceDepth,
    SaTModelId,
    StandardSaTModelId,
)


if TYPE_CHECKING:
    from wtpsplit_lite import SaT

    from contextgem.internal.base.aspects import _Aspect
    from contextgem.internal.base.concepts import _Concept
    from contextgem.internal.base.paras_and_sents import _Paragraph


T = TypeVar("T")
# An aspect or a concept, i.e. an instance that items are extracted for
InstanceT = TypeVar("InstanceT", bound="_Aspect | _Concept")


# Directories of the code that the checks of an instance run in when it is validated:
# the framework, and Pydantic, which calls the validators of the framework.
# A warning issued by such a check is attributed to the first frame outside them.
_FRAMEWORK_AND_PYDANTIC_DIRS: tuple[str, ...] = tuple(
    os.path.normcase(os.path.abspath(package_dir)) + os.sep
    for package_dir in (
        os.path.dirname(os.path.dirname(__file__)),  # the package of the framework
        os.path.dirname(pydantic.__file__),
    )
)
# Paths of the code of the standard library that the coroutines of the framework
# run under: the event loop, and the thread that a sync method runs its event loop
# in when the calling code runs one already. A warning issued while a model is
# called, e.g. on its prices, is attributed to the first frame outside them and
# the directories above, i.e. to the line of the calling code that called
# the method of the framework, where the thread has such a line.
_EVENT_LOOP_PATHS: tuple[str, ...] = (
    *(
        os.path.normcase(os.path.abspath(os.path.dirname(module_file))) + os.sep
        for module_file in (asyncio.__file__, concurrent.futures.__file__)
    ),
    os.path.normcase(os.path.abspath(threading.__file__)),
)

# SaT models in use, by their keys (see `_get_sat_model()`): a model is here only
# while something else holds it, e.g. a segmentation in a thread, or the entry
# below
_SAT_MODELS_IN_USE: weakref.WeakValueDictionary[str, SaT] = (
    weakref.WeakValueDictionary()
)
# The SaT model used last, by its key: kept loaded for the documents that follow,
# until another model is used or `_release_sat_model()` is called. One model at
# most, as a loaded model holds about a gigabyte of memory
_KEPT_SAT_MODEL: dict[str, SaT] = {}
# The threshold of each SaT model that is loaded, by the model (see
# `_choose_sat_threshold()`): chosen when the model is loaded, by the path that it
# is loaded from, which can be relative to the current directory of that time
_SAT_THRESHOLDS: weakref.WeakKeyDictionary[SaT, float] = weakref.WeakKeyDictionary()
# Lets one thread at a time look up, keep or release the SaT models
_SAT_MODELS_LOCK = threading.Lock()
# Lets one thread at a time load a SaT model, by the keys of the models
_SAT_MODEL_LOADING_LOCKS: dict[str, threading.Lock] = {}
# Number of texts that a SaT model splits into sentences in one batch (see
# `_split_into_sentences()`): in batches of 16 rather than of the 32 of
# wtpsplit-lite, the paragraphs of the long documents measured took about a tenth
# less time, with the same sentences
_SAT_BATCH_SIZE = 16

# The characters that the tokenizer of the SaT models gives no tokens for, with
# whitespace: the replacement character, which a broken encoding leaves, and the
# word boundary mark of the tokenizer itself. The model fails on a text of such
# characters only (see `_split_into_sentences()`)
_SAT_TOKENLESS_CHARACTERS = string.whitespace + "\ufffd\u2581"

# HTTP status codes of model API errors that are worth retrying, in addition to
# server errors (5xx): request timeout, conflict (lock timeout), rate limit.
_MODEL_API_RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({408, 409, 429})

# Bounds (in seconds) of the exponential backoff between the retries
# of a failed model API request.
_MODEL_API_RETRY_BACKOFF_BASE = 1.0
_MODEL_API_RETRY_BACKOFF_MAX = 10.0

# The longest wait (in seconds) that is waited for when the provider of a model asks
# for one with a failed request, e.g. until its rate limit is reset. If it asks for
# more, the request is not retried: the retries would fail before that time.
_MODEL_API_RETRY_AFTER_MAX = 60.0

# The longest time (in seconds) that a sync method waits, after its last request, for
# the callbacks that the application has registered with litellm (see
# `_finish_litellm_callbacks_of_running_loop()`)
_LITELLM_CALLBACKS_TIMEOUT = 5.0

# Name of the attribute set on an exception raised by a failed model API request,
# holding the number of retries attempted for that request.
_MODEL_API_RETRIES_ATTEMPTED_ATTR = "_contextgem_retries_attempted"

# Name of the attribute set to True on the ValueError raised for a prompt that exceeds
# the context window of an LLM, which tells it apart from a ValueError for a mistake
# in the calling code: it is a failure of that LLM only, as an error of its API is
# (see `_ask_fallbacks_about_refused` of the decision models).
_CONTEXT_WINDOW_EXCEEDED_ATTR = "_contextgem_context_window_exceeded"


# Pre-compiled patterns for hot-path text cleaning and LLM-output parsing.
_RE_CONTROL_CHARS_PRESERVE_NEWLINES = re.compile(
    r"[\x00-\x09\x0B-\x1F\x7F-\x9F\u200B-\u200F\u2028-\u202F\uFEFF]"
)
_RE_CONTROL_CHARS_ALL = re.compile(
    r"[\x00-\x1F\x7F-\x9F\u200B-\u200F\u2028-\u202F\uFEFF]"
)
# The control characters above that are not whitespace, e.g. zero-width ones.
_RE_NON_WHITESPACE_CONTROL_CHARS = re.compile(
    r"[\x00-\x08\x0E-\x1B\x7F-\x84\x86-\x9F\u200B-\u200F\u202A-\u202E\uFEFF]"
)
# The other control characters above, i.e. whitespace such as the tab, the line
# feed and the form feed, where they are all that separates two words. In a text
# cleaned for a prompt, they are replaced with a space before the control
# characters are removed, so that the words are not joined: all of them, or all
# but the line feed where the line breaks are preserved.
_RE_WHITESPACE_CONTROL_CHARS_BETWEEN_WORDS = re.compile(
    r"(?<=\S)[\x09-\x0D\x1C-\x1F\x85\u2028\u2029\u202F]+(?=\S)"
)
_RE_WHITESPACE_CONTROL_CHARS_BETWEEN_WORDS_EXCEPT_NEWLINES = re.compile(
    r"(?<=\S)[\x09\x0B-\x0D\x1C-\x1F\x85\u2028\u2029\u202F]+(?=\S)"
)
_RE_NORMALIZE_NEWLINES = re.compile(r"\r\n|\r")
_RE_HORIZONTAL_WHITESPACE = re.compile(r"[ \t]+")
_RE_EXTRA_BLANK_LINES = re.compile(r"\n{3,}")
_RE_ANY_WHITESPACE = re.compile(r"\s+")
_RE_JSON_CODE_BLOCK = re.compile(r"^```json\s*([\s\S]*?)\s*```$")

# The IDs that the extraction prompts show: of an aspect ("A3"), a concept ("C3")
# or a paragraph ("P3"), and of a sentence of a paragraph ("P3-S1"). A position
# in an ID is a number in ASCII digits, without a sign or leading zeros.
_ID_POSITION_PATTERN = r"(0|[1-9][0-9]*)"
_RE_PROMPT_IDS = {
    prefix: re.compile(prefix + _ID_POSITION_PATTERN) for prefix in ("A", "C", "P")
}
_RE_PROMPT_SENTENCE_ID = re.compile(f"P{_ID_POSITION_PATTERN}-S{_ID_POSITION_PATTERN}")
# A short text that is an ID of a prompt or a misspelled one, e.g. "p3", "3" or
# "P3_0", i.e. that is not a text of the document
_RE_ID_LIKE_TEXT = re.compile(r"(?=.*[0-9])[ACPSacps0-9 _+-]{1,20}")

# What pydantic adds to the location of an error besides the names of fields, keys
# and positions: the mark of an error of a key, and the types of a union
_PYDANTIC_LOCATION_TAGS = frozenset({"[key]", "bool", "float", "int", "str"})


@cache
def _get_template(
    template_name: str,
    template_type: Literal["prompt", "system"] = "prompt",
) -> Template:
    """
    Retrieves a Jinja2 template based on the given parameters. The template is read from a specific file path
    determined by the `template_type`.

    The template is read, validated and compiled once: the calls that follow with
    the same params return the same object. Compiling the templates of the built-in
    prompts takes tens of milliseconds, which each LLM would otherwise spend when it
    is created. The object returned is thus shared, e.g. by all the LLMs that use
    the built-in prompts, and must not be modified. Rendering a compiled template
    does not change it: each rendering has a context of its own, so that a template
    can be rendered for several LLMs, and from several threads, at the same time.
    A template that replaces a built-in one for an LLM is compiled for that LLM
    (see ``_DocumentLLM._update_default_prompt``).

    Threads that request a template for the first time at the same moment may each
    compile it. The templates they get are then separate objects with the same
    content, one of which is returned by the calls that follow.

    :param template_name: The name of the template to be retrieved. This is the base name of the file without any
        extensions.
    :type template_name: str
    :param template_type: The type of the template, which determines the folder it is retrieved from. It can
        be either "prompt" or "system". Defaults to "prompt".
    :type template_type: Literal["prompt", "system"]
    :return: The loaded template, as a compiled Jinja2 `Template` object.
    :rtype: Template
    :raises NotImplementedError: If the `template_type` provided is unsupported.
    :raises RuntimeError: If the template file is not found in the package resources, is empty, or contains
        only whitespace, or if the template validation fails.
    """

    if template_type == "prompt":
        template_package = resources.files("contextgem.internal.prompts")
        template_file = f"{template_name}.j2"
    elif template_type == "system":
        template_package = resources.files("contextgem.internal.system")
        template_file = f"{template_name}.j2"
    else:
        raise NotImplementedError(f"Unknown template type: {template_type}")

    try:
        template_text = (
            (template_package / template_file).read_text(encoding="utf-8").strip()
        )
        if not template_text:
            raise RuntimeError(
                f"Template file '{template_file}' is empty or contains only whitespace"
            )
    except FileNotFoundError as e:
        raise RuntimeError(
            f"Template file '{template_file}' not found in {template_type} templates"
        ) from e
    # Validate template text
    if not _are_prompt_template_brackets_balanced(template_text):
        raise RuntimeError("Prompt template brackets are not balanced.")
    if not _are_prompt_template_xml_tags_balanced(template_text):
        raise RuntimeError("Prompt template XML tags are not balanced.")
    if bool(re.search(r"(\r\n|\r|\n){3,}", template_text)):
        raise RuntimeError("Too many newlines in template.")
    return _setup_jinja2_template(template_text)


def _setup_jinja2_template(template_text: str) -> Template:
    """
    Creates and configures a Jinja2 template from the provided text.

    This function handles the complete process of:
    1. Validating that the template contains Jinja2 tags (dynamic content)
    2. Creating the Template object with appropriate options
    3. Setting up global functions available to the template

    :param template_text: The raw text content of the template.
    :type template_text: str
    :return: A fully configured Jinja2 Template object.
    :rtype: Template
    :raises ValueError: If the template does not contain any Jinja2 tags.
    """

    if not _contains_jinja2_tags(template_text):
        raise ValueError("Template contains no Jinja2 tags.")

    # Create the Template object with appropriate options
    template = Template(template_text, trim_blocks=True, lstrip_blocks=True)

    # Set up global functions
    template.globals["enumerate"] = enumerate
    template.globals["_clean_text_for_llm_prompt"] = _clean_text_for_llm_prompt
    template.globals["_describe_output_language"] = _describe_output_language

    return template


@cache
def _describe_output_language(tag: str) -> str:
    """
    Describes the language of a BCP 47 language tag for a prompt: its name in
    English, followed by the tag, e.g. "Japanese [ja]" or "Chinese (Traditional,
    Taiwan) [zh-Hant-TW]". The tag tells what the name leaves out, e.g. the
    spelling of "de-CH-1996", which is named "German (Switzerland)".

    :param tag: The language tag, as the output language of an LLM stores it.
    :type tag: str
    :return: The name of the language, followed by the tag in brackets.
    :rtype: str
    """
    return f"{langcodes.Language.get(tag).display_name()} [{tag}]"


def _contains_jinja2_tags(text: str) -> bool:
    """
    Determines if a string contains Jinja2 template tags or expressions.

    This function parses the input text using Jinja2's parser and examines
    the resulting abstract syntax tree (AST) to check for the presence of
    dynamic content such as variables, expressions, or control structures.

    :param text: The text to check for Jinja2 template tags
    :type text: str
    :return: True if the text contains Jinja2 tags, False otherwise
    :rtype: bool
    """
    env = Environment()  # nosec B701 - templates used for internal LLM prompts
    parsed = env.parse(text)
    # If any node in the top-level body is not TemplateData (and isn't an Output
    # wrapping only TemplateData), it indicates the presence of Jinja2 tags,
    # i.e. dynamic content.
    for node in parsed.body:
        if isinstance(node, nodes.Output):
            if not all(isinstance(child, nodes.TemplateData) for child in node.nodes):
                return True
        elif not isinstance(node, nodes.TemplateData):
            return True
    return False


def _clean_control_characters(
    text: str, preserve_newlines: bool = True, strip_text: bool = True
) -> str:
    """
    Removes control characters from text.

    :param text: The input string to be cleaned of control characters.
    :type text: str
    :param preserve_newlines: Whether to preserve newline characters (\n).
        If True, removes control characters except newlines.
        If False, removes all control characters including newlines.
    :type preserve_newlines: bool
    :param strip_text: Whether to strip the text of leading and trailing whitespace.
        If False, the text is not stripped. Defaults to True.
    :type strip_text: bool
    :return: The text with control characters removed and optionally stripped.
    :rtype: str
    """
    if preserve_newlines:
        # Remove control characters EXCEPT newlines (\n = ASCII 10)
        # This includes:
        # - ASCII control characters except LF (0x00-0x09, 0x0B-0x1F and 0x7F)
        # - Zero-width characters
        # - Bidirectional text markers
        # - Other invisible unicode characters
        cleaned = _RE_CONTROL_CHARS_PRESERVE_NEWLINES.sub("", text)
    else:
        # Remove all control characters including newlines
        cleaned = _RE_CONTROL_CHARS_ALL.sub("", text)

    return cleaned.strip() if strip_text else cleaned


def _clean_text_for_llm_prompt(
    text: str, preserve_linebreaks: bool = True, strip_text: bool = True
) -> str:
    """
    Removes control characters and other problematic elements from text
    to make it suitable for model input.

    The words that a tab, a line break or another whitespace character separates
    stay separated: where such a character is all that separates two words, it is
    replaced with a space, or kept as a line break, and is not removed with
    the control characters.

    :param text: The input string to be cleaned.
    :type text: str
    :param preserve_linebreaks: Whether to preserve linebreaks in the text.
        If False, all whitespace is collapsed to a single space. Defaults to True.
    :type preserve_linebreaks: bool
    :param strip_text: Whether to strip the text of leading and trailing whitespace.
        If False, the text is not stripped. Defaults to True.
    :type strip_text: bool
    :return: A cleaned and formatted version of the input text.
    :rtype: str
    """

    if preserve_linebreaks:
        # Normalize newlines to \n
        cleaned = _RE_NORMALIZE_NEWLINES.sub("\n", text)

        # Remove the control characters that are not whitespace
        cleaned = _RE_NON_WHITESPACE_CONTROL_CHARS.sub("", cleaned)

        # Replace the whitespace that would be removed with the control characters,
        # e.g. a tab, with a space where it is all that separates two words, so that
        # the words are not joined
        cleaned = _RE_WHITESPACE_CONTROL_CHARS_BETWEEN_WORDS_EXCEPT_NEWLINES.sub(
            " ", cleaned
        )

        # Remove the remaining control characters except newlines
        cleaned = _clean_control_characters(
            cleaned, preserve_newlines=True, strip_text=strip_text
        )

        # Replace horizontal whitespace sequences (spaces and tabs) with a single space
        # while preserving linebreaks
        cleaned = _RE_HORIZONTAL_WHITESPACE.sub(" ", cleaned)

        # Remove extra blank lines (more than one consecutive newline)
        cleaned = _RE_EXTRA_BLANK_LINES.sub("\n\n", cleaned)

    else:
        # Remove the control characters that are not whitespace
        cleaned = _RE_NON_WHITESPACE_CONTROL_CHARS.sub("", text)

        # Replace the whitespace that would be removed with the control characters,
        # e.g. a tab or a line break, with a space where it is all that separates
        # two words, so that the words are not joined
        cleaned = _RE_WHITESPACE_CONTROL_CHARS_BETWEEN_WORDS.sub(" ", cleaned)

        # Remove the remaining control characters including newlines
        cleaned = _clean_control_characters(
            cleaned, preserve_newlines=False, strip_text=strip_text
        )

        # Remove all whitespace sequences with a single space
        cleaned = _RE_ANY_WHITESPACE.sub(" ", cleaned)

    return cleaned.strip() if strip_text else cleaned


def _is_text_content_empty(text: str) -> bool:
    """
    Checks if text content is empty or whitespace-only after removing control characters.

    This function first removes all control characters (including newlines) and then
    checks if the remaining text is empty or contains only whitespace. This catches
    cases where text contains only invisible unicode characters, control characters,
    tabs, spaces, or any other whitespace characters.

    :param text: Text to check
    :return: True if text is empty or contains only whitespace after control character removal
    """
    if not text:
        return True

    # Remove all control characters including newlines
    cleaned_text = _clean_control_characters(
        text, preserve_newlines=False, strip_text=True
    )

    # Check if remaining text is only whitespace (covers all Unicode whitespace categories)
    return not cleaned_text or cleaned_text.isspace()


def _are_prompt_template_brackets_balanced(prompt: str) -> bool:
    """
    Checks whether each opening bracket in prompt template has a matching closing bracket.
    Relevant for JSON object / array structures in the prompt.

    To be used only on a prompt template, not on a rendered prompt, which may contain arbitrary text
    submitted by users, i.e. may contain any combinations of brackets.

    :param prompt: The text prompt to be validated.
    :type prompt: str
    :return: bool
    :rtype: bool
    """
    stack = []
    brackets = {
        "]": "[",
        "}": "{",
    }  # Closing brackets mapped to their counterparts

    for char in prompt:
        if char in "[{":  # If opening bracket, push onto stack
            stack.append(char)
        elif char in "]}":  # If closing bracket
            if (
                not stack or stack[-1] != brackets[char]
            ):  # Check for matching opening bracket
                return False
            stack.pop()  # Pop the matching opening bracket off the stack

    return not stack  # If stack is empty, all brackets were matched


def _are_prompt_template_xml_tags_balanced(prompt: str) -> bool:
    """
    Checks whether each opening XML tag in prompt template has a matching closing tag.
    Relevant for XML structure validation in prompts with semantic tags.

    To be used only on a prompt template, not on a rendered prompt, which may contain arbitrary text
    submitted by users, i.e. may contain any combinations of XML-like content.

    :param prompt: The text prompt to be validated.
    :type prompt: str
    :return: bool
    :rtype: bool
    """

    stack = []

    # Find all XML tags (both opening and closing)
    # Pattern matches: <tag>, <tag id="value">, </tag>
    tag_pattern = r"<(/?)([a-zA-Z_][a-zA-Z0-9_-]*)\s*[^>]*>"

    for match in re.finditer(tag_pattern, prompt):
        is_closing = match.group(1) == "/"  # True if it's a closing tag
        tag_name = match.group(2)

        if is_closing:
            # Closing tag - check if it matches the most recent opening tag
            if not stack or stack[-1] != tag_name:
                return False
            stack.pop()  # Remove the matching opening tag
        else:
            # Opening tag - add to stack
            stack.append(tag_name)

    if stack:
        logger.error(f"Unmatched XML tags in prompt: {stack}")

    return not stack  # If stack is empty, all tags were matched


def _split_text_into_paragraphs(raw_text: str) -> list[str]:
    """
    Splits a given raw text into a list of paragraphs, filtering out empty ones.

    :param raw_text: The input raw text to be split.
    :type raw_text: str
    :return: A list of paragraphs.
    :rtype: list[str]
    """
    paragraphs = re.split(r"[\r\n]+", raw_text)
    paragraphs = [i.strip() for i in paragraphs]
    paragraphs = [i for i in paragraphs if not _is_text_content_empty(i)]
    return paragraphs


def _chunk_list(lst: list, n: int) -> list[list]:
    """
    Divides a given list into smaller lists (chunks) of a specified size.

    This function takes a list and an integer `n` as input and returns a new list
    of lists where each sublist contains up to `n` elements from the original
    list. The last sublist may contain fewer elements if the list's length
    is not evenly divisible by `n`.

    :param lst: The original list to be divided into chunks.
    :type lst: list
    :param n: The size of each chunk.
    :type n: int
    :return: A list of lists where each sublist has up to `n` elements from
        the original list.
    :rtype: list[list]
    """
    return [lst[i : i + n] for i in range(0, len(lst), n)]


async def _async_multi_executor(
    func: Callable[..., Any], data_list: list[dict[str, Any]]
) -> list[Any]:
    """
    Executes an async function concurrently over a list of keyword-arg dictionaries.

    An error raised by a call is raised as it is, i.e. it is not turned into
    a result of the call, and only when no call is left running: on the first error
    of a call, or when the caller is cancelled, the calls that are still running
    are cancelled and waited for, as in `_run_async_calls`.

    :param func: An async function (i.e., defined with "async def").
                 It must accept keyword arguments that match each dict in data_list.
    :param data_list: A list of dictionaries to pass as keyword arguments to `func`.
    :return: A list of results corresponding to each input dictionary in `data_list`.
    """

    if not data_list:
        logger.warning("No data to process in tasks.")
        return []

    # Run one call per item in data_list, and wait for all the calls to finish
    logger.debug(f"Starting tasks ({len(data_list)})")
    results = await _run_async_calls(
        cals_and_kwargs=[(func, kwargs) for kwargs in data_list],
        use_concurrency=True,
    )
    logger.debug(f"Completed all tasks ({len(data_list)})")
    return results


async def _run_async_calls(
    cals_and_kwargs: AsyncCalsAndKwargs,
    use_concurrency: bool,
) -> list[Any]:
    """
    Runs a series of asynchronous callables with the provided arguments, optionally using
    concurrency for executing them. If concurrency is enabled, all callables will be scheduled
    and awaited simultaneously; otherwise, they will be awaited sequentially.

    "Sequential" mode is "stop on first error," while "concurrent" mode is
    "cancel other tasks on first error." Returned results maintain the same index order as
    cals_and_kwargs.

    In "concurrent" mode, the error is raised only when no task is left running: on the first
    error of a task, or when the caller is cancelled, the tasks that are still running are
    cancelled and waited for. A task therefore does nothing in the background, e.g. sends
    no requests and changes no objects, after the caller gets the error.

    :param cals_and_kwargs: A list of tuples where each tuple contains an asynchronous
        callable and a dictionary of keyword arguments to be passed to the callable.
    :param use_concurrency: A boolean flag indicating whether all tasks should be executed
        concurrently or sequentially.
    :return: A list containing the results of each asynchronous task. The results are
        ordered according to the order of the input list.
    """

    _install_litellm_warning_filters()

    if use_concurrency:
        tasks = [asyncio.create_task(i[0](**i[1])) for i in cals_and_kwargs]
        try:
            return await asyncio.gather(*tasks)
        except BaseException:
            # `gather` raises the first error without stopping the other tasks.
            # Cancelling a task that is already done has no effect.
            for task in tasks:
                task.cancel()
            # The errors of the other tasks, including their cancellation, are
            # not raised: the first error is
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
    else:
        results = []
        for cal, kwargs in cals_and_kwargs:
            result = await cal(**kwargs)
            results.append(result)
        return results


async def _run_ready_tasks() -> None:
    """
    Lets the tasks of the running event loop that are ready run, as
    ``asyncio.sleep(0)`` does, which the tests of an application can replace, e.g. to
    skip the waits between the retries.

    :return: None
    :rtype: None
    """
    loop = asyncio.get_running_loop()
    done = loop.create_future()
    loop.call_soon(done.set_result, None)
    await done


def _get_running_litellm_callbacks() -> list[asyncio.Task[Any]]:
    """
    Returns the tasks of the running event loop in which the logging worker of
    ``litellm`` runs the callbacks on a request.

    A task whose callbacks have ended elsewhere is left out: if a request in another
    thread moves the worker to its event loop at the moment when it starts
    the callbacks, ``litellm`` runs them in both event loops (litellm 1.113.5), and
    the task that comes second can wait forever.

    :return: The tasks.
    :rtype: list[asyncio.Task[Any]]
    """
    from litellm.litellm_core_utils.logging_worker import LoggingWorker

    running: list[asyncio.Task[Any]] = []
    for task in asyncio.all_tasks():
        # The tasks of the worker have no names: they are found by their code
        coro = cast(Any, task.get_coro())
        if getattr(coro, "cr_code", None) is LoggingWorker._process_log_task.__code__:
            callbacks = coro.cr_frame.f_locals["task"]["coroutine"]
            if inspect.getcoroutinestate(callbacks) != inspect.CORO_CLOSED:
                running.append(task)
    return running


async def _finish_litellm_callbacks_of_running_loop() -> None:
    """
    Waits for the success callbacks that the application has registered with
    ``litellm``, e.g. for tracing, on the requests of the running event loop.

    ``litellm`` calls them in the background: it queues them when a request returns,
    and a worker, which it starts in the event loop of the request, runs them.
    A sync method runs its coroutine in an event loop of its own, which is closed when
    the method returns: the callbacks would be stopped halfway, or be left in the queue
    until the program exits. An entry of the queue holds its request and the response,
    also if no callback is registered, i.e. the queue has to be emptied in any case.

    The callbacks are waited for up to ``_LITELLM_CALLBACKS_TIMEOUT``. The event loop
    is then closed, which cancels those that are still running, and ``litellm`` keeps
    those that it has not started for the next request. Nothing is raised, also if
    the worker of the installed version of ``litellm`` is not as expected.

    The worker is one for the process, i.e. for the event loops of all its threads:
    a request in another event loop moves it there, with the callbacks that it has not
    started. ``LoggingWorker.flush()`` of ``litellm`` is not used, as it does not
    expect this: it waits forever for a queue that was moved, and does not wait for
    the callbacks that were started before the move.

    :return: None
    :rtype: None
    """
    if "litellm" not in sys.modules:
        # No request was sent
        return
    try:
        # What is used here and in `_get_running_litellm_callbacks()` is not public in
        # litellm: `test_litellm_logging_worker_is_as_expected` in
        # `tests/test_internals.py` fails when an upgrade changes it
        from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER

        loop = asyncio.get_running_loop()
        deadline = loop.time() + _LITELLM_CALLBACKS_TIMEOUT
        # The callbacks of a request are queued in a task, which runs first
        await _run_ready_tasks()
        worker_loop = GLOBAL_LOGGING_WORKER._bound_loop
        if worker_loop is not None and (worker_loop is loop or worker_loop.is_closed()):
            # Moves to this event loop also what was left by one that is closed
            GLOBAL_LOGGING_WORKER.start()
        while (time_left := deadline - loop.time()) > 0:
            queue = GLOBAL_LOGGING_WORKER._queue
            if running := _get_running_litellm_callbacks():
                # In short steps: what another thread does with a callback does not
                # wake up this event loop
                await asyncio.wait(running, timeout=min(time_left, 0.05))
            elif (
                GLOBAL_LOGGING_WORKER._bound_loop is loop
                and queue is not None
                and not queue.empty()
            ):
                # The worker starts them when its task runs
                await _run_ready_tasks()
            else:
                return
        logger.warning(
            f"The callbacks registered with litellm have not finished within "
            f"{_LITELLM_CALLBACKS_TIMEOUT:.0f}s after the last request, and are stopped"
        )
    except Exception as e:  # noqa: BLE001 - the callbacks must not fail the call
        logger.debug(f"Could not wait for the callbacks of litellm: {e}")


async def _close_litellm_clients_of_running_loop() -> None:
    """
    Closes the HTTP clients that ``litellm`` created for the running event loop,
    and removes them from its cache of clients.

    ``litellm`` keeps a client for each event loop that it sends requests in, with
    its connections open, for minutes after its last use, and closes it from that
    event loop only. A sync method runs its coroutine in an event loop of its own,
    which is closed when the method returns: the connections of its clients would
    stay open until the program exits, when Python reports them as unclosed.
    The clients that ``litellm`` was given, e.g. ``litellm.aclient_session``, are
    left open, as ``litellm`` leaves them. Nothing is raised: a client that cannot
    be closed is left as it is.

    :return: None
    :rtype: None
    """
    litellm = sys.modules.get("litellm")
    cache = getattr(litellm, "in_memory_llm_clients_cache", None)
    if cache is None:
        # No request was sent
        return
    try:
        # The keys of the clients of an event loop end with the ID of the loop
        loop_key_suffix = cache.update_cache_key_with_event_loop("")
        is_created_by_litellm = cache.evicted_client_closer._is_owned
        keys = list(cache.cache_dict)
    except Exception as e:  # noqa: BLE001 - the cleanup must not fail the call
        logger.debug(f"Could not find the HTTP clients of litellm to close: {e}")
        return
    if not loop_key_suffix:
        # No event loop is running, i.e. no client is kept for it
        return
    for key in keys:
        if not key.endswith(loop_key_suffix):
            continue
        client = cache.cache_dict.get(key)
        if client is None or not is_created_by_litellm(client):
            continue
        # Removed as litellm removes an expired client, but without queueing it to be
        # closed later from this event loop, which is closed when the method returns
        cache.cache_dict.pop(key, None)
        cache.ttl_dict.pop(key, None)
        close = getattr(client, "aclose", None) or getattr(client, "close", None)
        if close is None:
            continue
        try:
            closing = close()
            if inspect.isawaitable(closing):
                await closing
        except Exception as e:  # noqa: BLE001 - the cleanup must not fail the call
            logger.debug(f"Could not close an HTTP client of litellm: {e}")


async def _run_and_clean_up_litellm(coro: Coroutine[Any, Any, T]) -> T:
    """
    Runs the coroutine of a sync method in the event loop of the method, and then
    finishes what ``litellm`` left in the event loop, whether the coroutine returns or
    fails: waits for the callbacks that are registered with ``litellm`` (see
    `_finish_litellm_callbacks_of_running_loop()`), and closes the HTTP clients that
    it created for the event loop (see `_close_litellm_clients_of_running_loop()`).

    :param coro: A coroutine object to run.
    :return: Whatever the coroutine returns.
    """
    try:
        return await coro
    finally:
        try:
            await _finish_litellm_callbacks_of_running_loop()
        finally:
            # Last, as the callbacks can use these clients
            await _close_litellm_clients_of_running_loop()


def _run_sync(coro: Coroutine[Any, Any, T]) -> T:
    """
    Synchronously runs an async function, whether or not an event
    loop is already running (e.g. in a Jupyter notebook).

    The coroutine runs in an event loop of its own, which is closed when it is done.
    The callbacks that are registered with ``litellm`` are waited for before, and
    the HTTP clients that ``litellm`` created for the event loop are closed, with their
    connections (see `_run_and_clean_up_litellm()`). Where
    an event loop is running, that loop runs in a thread of its own, with a copy of
    the context variables of the calling code.

    :param coro: A coroutine object to run.
    :return: Whatever the coroutine returns.
    """

    _install_litellm_warning_filters()

    try:
        # If there's a running loop, get it.
        loop = asyncio.get_running_loop()
    except RuntimeError:
        # No running loop, so just create a new one
        loop = None

    if loop and loop.is_running():
        # We are in an environment (like Jupyter) that already has a running loop.
        # Start a new loop in a fresh thread to avoid conflicts, with the context
        # variables of the calling code, which a new thread does not have: as
        # where no loop is running, the coroutine sees them, and so do the tool
        # functions of a chat
        with concurrent.futures.ThreadPoolExecutor() as pool:
            future = pool.submit(
                contextvars.copy_context().run,
                asyncio.run,
                _run_and_clean_up_litellm(coro),
            )
            return future.result()
    else:
        # No running loop, so just run it directly.
        return asyncio.run(_run_and_clean_up_litellm(coro))


async def _run_in_thread(func: Callable[..., T], /, **kwargs: Any) -> T:
    """
    Runs a sync function in a worker thread, as ``asyncio.to_thread()`` does: the function
    does not block the event loop, and no event loop runs in its thread, e.g. for
    a library that refuses to run where one is running, such as the ORM of Django.
    The context variables of the caller are copied into the thread.

    When the call is cancelled, the function is waited for before the cancellation
    is raised: a thread cannot be stopped, i.e. the function would otherwise go on
    in the background, e.g. change objects, after the caller gets the cancellation.

    :param func: A sync function.
    :param kwargs: The keyword arguments to call the function with.
    :return: What the function returns.
    """

    task = asyncio.ensure_future(asyncio.to_thread(func, **kwargs))
    try:
        # Shielded, so that a cancellation of the caller leaves the task running,
        # to be waited for
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        await asyncio.wait([task])
        raise


def _warn_from_caller_code(
    message: str, category: type[ContextGemWarning] = ContextGemWarning
) -> None:
    """
    Issues a ``ContextGemWarning``, or a warning of one of its subclasses, e.g.
    ``UnknownPricesWarning``, attributed to the code that called the framework,
    i.e. to the first frame of the call stack outside the framework, Pydantic and
    the event loop that the framework runs its coroutines in, e.g. to the line that
    creates a model, assigns a value to its param or calls an extraction method.

    A warning issued by a check that runs when an instance is validated is issued
    under frames of the framework and of Pydantic, whose number differs between
    the creation of the instance, its deserialization and an assignment to its
    param, i.e. no fixed ``stacklevel`` attributes it to the calling code in all
    these cases. A warning issued in a coroutine of the framework is issued under
    the frames of the event loop as well, and of the thread that runs it, if any.
    If there is no frame outside them, e.g. in a thread that the framework started,
    the warning is attributed to the outermost frame.

    :param message: The message of the warning.
    :type message: str
    :param category: The category of the warning. Defaults to ``ContextGemWarning``.
    :type category: type[ContextGemWarning]
    :return: None
    :rtype: None
    """
    current_frame = inspect.currentframe()
    frame = current_frame.f_back if current_frame is not None else None
    # The level of the frame of the caller of this function
    stacklevel = 2
    while (
        frame is not None
        and frame.f_back is not None
        and os.path.normcase(frame.f_code.co_filename).startswith(
            _FRAMEWORK_AND_PYDANTIC_DIRS + _EVENT_LOOP_PATHS
        )
    ):
        frame = frame.f_back
        stacklevel += 1
    # The frames are released before the warning is issued (reference cycles)
    del current_frame, frame
    warnings.warn(message, category, stacklevel=stacklevel)


def _model_call_result_is_valid(res: tuple[Any, _ModelUsage] | None) -> bool:
    """
    Determines whether the result from a model call is valid.

    Determines if a result exists and contains validated data as a result of a model processing function.
    Result may be one of the following:
    - None - if no result is received, in which case token and cost calculation is not possible.
        An exception raised during model processing does not give such a result: it is raised
        as it is, with and without concurrency.
    - None, _ModelUsage - if model processing failed due to a caught exception or failed data validation,
        e.g. invalid data returned by the model. In this case, token and cost calculation is still possible.
    - Any, _ModelUsage - if model processing was successful and result is validated. In this case,
        token and cost calculation are performed as normal.

    :param res: The result to check, represented as a tuple where the first element is the relevant
        result value, and the second element is model usage stats dict that follows the _ModelUsage pattern,
        or None if the result is not received or failed validation.
    :type res: tuple[Any, _ModelUsage] | None
    :return: A boolean indicating whether the result is successfully received and validated.
    :rtype: bool
    """
    return not (res is None or res[0] is None)


def _model_call_result_is_api_failure(res: tuple[Any, _ModelUsage] | None) -> bool:
    """
    Determines whether the result from a model call is invalid because the model API
    request failed, as opposed to the model returning invalid data.

    A failed model API request is recorded as an unfinished call, i.e. as the last call
    in the usage stats with no response received. By the time such a result is returned,
    the retries of the failed request are already exhausted (or the error is not
    retryable), so that sending the same request to the same model again is pointless.
    A request that the provider blocked for its content, or whose answer it blocked,
    is not a failed request: it is recorded as a finished call with its refusal (see
    ``_model_call_result_is_refused``).

    :param res: The result to check, represented as a tuple where the first element is the relevant
        result value, and the second element is model usage stats dict that follows the _ModelUsage pattern,
        or None if the result is not received (in which case the reason of the failure is unknown).
    :type res: tuple[Any, _ModelUsage] | None
    :return: A boolean indicating whether the result is invalid due to a failed model API request.
    :rtype: bool
    """
    if res is None or res[0] is not None:
        return False
    calls = res[1].calls
    return bool(calls) and calls[-1].timestamp_received is None


def _model_call_result_is_output_truncated(
    res: tuple[Any, _ModelUsage] | None,
) -> bool:
    """
    Determines whether the result from an LLM call is invalid because the response
    of the LLM was cut off at the max output tokens, as opposed to the LLM returning
    invalid data in a complete response.

    Such a response is recorded as the last call in the usage stats, with the tokens
    it used. The same request to the same LLM would be cut off again, so that sending
    it to that LLM again is pointless.

    :param res: The result to check, represented as a tuple where the first element is the relevant
        result value, and the second element is model usage stats dict that follows the _ModelUsage pattern,
        or None if the result is not received (in which case the reason of the failure is unknown).
    :type res: tuple[Any, _ModelUsage] | None
    :return: A boolean indicating whether the result is invalid due to a response
        cut off at the max output tokens.
    :rtype: bool
    """
    if res is None or res[0] is not None:
        return False
    calls = res[1].calls
    return bool(calls) and calls[-1]._output_truncated


def _model_call_result_is_refused(res: tuple[Any, _ModelUsage] | None) -> bool:
    """
    Determines whether the result from a model call is invalid because the model or
    its provider declined to answer (see ``ModelRefusal``), as opposed to the model
    returning invalid data, or a request failing for another reason.

    The answer of a refused request is not used. The call is made again as for
    invalid data, as the verdict of a model or of a content filter can differ on
    another request, and then with the fallback models, and the refusal is
    reported if none of them answers. So is a request that the provider blocked
    for its content, or whose answer it blocked, which litellm raises as
    ``ContentPolicyViolationError`` for both: a finished call without an answer.
    The refused request is recorded in the usage stats with its refusal, as the last
    call of an LLM, or as one of the calls of a decision model, whose requests on
    the texts of the call are recorded together.

    :param res: The result to check, represented as a tuple where the first element is the relevant
        result value, and the second element is model usage stats dict that follows the _ModelUsage pattern,
        or None if the result is not received (in which case the reason of the failure is unknown).
    :type res: tuple[Any, _ModelUsage] | None
    :return: A boolean indicating whether the result is invalid due to a refusal.
    :rtype: bool
    """
    return _get_model_call_result_refused_call(res) is not None


def _get_model_call_result_refused_call(
    res: tuple[Any, _ModelUsage] | None,
) -> _ModelCall | None:
    """
    Returns the request that the model or its provider declined to answer in
    the call that gave the result, i.e. the last refused request of the call,
    with its refusal and what the refused answer was for, or None if the result
    is valid, or invalid for another reason.

    :param res: The result to check, represented as a tuple where the first element is the relevant
        result value, and the second element is model usage stats dict that follows the _ModelUsage pattern,
        or None if the result is not received.
    :type res: tuple[Any, _ModelUsage] | None
    :return: The refused request, or None.
    :rtype: _ModelCall | None
    """
    if res is None or res[0] is not None:
        return None
    for call in reversed(res[1].calls):
        if call._refusal is not None:
            return call
    return None


def _get_model_refusal_msg(
    *, kind_name: str, model: str, refusal: ModelRefusal, subject: str = ""
) -> str:
    """
    Returns the message on a request that a model or its provider declined to
    answer. It names the model and what declined the answer, and never has
    the answer of the model or the text that the request was sent with.

    :param kind_name: The name of the kind of the model, e.g. "LLM" or "decision
        model", capitalized at the start of the message.
    :type kind_name: str
    :param model: The model, as set on the model object.
    :type model: str
    :param refusal: How the request was declined.
    :type refusal: ModelRefusal
    :param subject: What the request was for, put after the model in the message,
        e.g. " for concepts ['Parties']". Defaults to an empty string.
    :type subject: str
    :return: The message.
    :rtype: str
    """
    if refusal == "refusal":
        kind = kind_name[:1].upper() + kind_name[1:]
        what = f"{kind} `{model}` refused to answer{subject}."
    elif refusal == "content_filter":
        what = (
            f"The answer of {kind_name} `{model}`{subject} was stopped with "
            f"the `content_filter` finish reason: the model refused to answer, "
            f"or the content filter of its provider stopped the answer."
        )
    else:
        what = (
            f"The provider of {kind_name} `{model}` blocked the request{subject}, "
            f"or the answer to it, for its content."
        )
    return what


def _get_failed_instances_msg(
    instance_type: ExtractedInstanceType,
    instances: Sequence[_Aspect | _Concept],
) -> str:
    """
    Returns the part of the messages on a call that failed that names the aspects
    or concepts of the call, i.e. what is not extracted.

    :param instance_type: The type of the instances ("aspect" or "concept").
    :type instance_type: ExtractedInstanceType
    :param instances: The aspects or concepts of the call.
    :type instances: Sequence[_Aspect | _Concept]
    :return: The part of the message, e.g. "Failed concepts: ['Parties']".
    :rtype: str
    """
    return f"Failed {instance_type}s: {[instance.name for instance in instances]}"


def _is_retryable_model_api_error(error: Exception) -> bool:
    """
    Determines whether a failed model API request is worth retrying, i.e. whether
    the error is transient.

    Relies on the HTTP status code that litellm assigns to the errors of all model providers.
    Request timeouts, conflicts, rate limits, and server errors (including connection errors,
    which litellm reports as server errors) are retryable. Other client errors, such as
    an invalid request, a failed authentication, or an exceeded context window, will fail
    again in the same way and are therefore not retryable.

    An error without a status code is not an error of litellm, which gives one to each
    error of a request that it raises, also to an error that it cannot map
    (``APIConnectionError``, 500). It is e.g. an error of a stand-in for the API in
    a test, which would fail again in the same way: it is not retryable, unless it is
    a timeout or a connection error of Python (``TimeoutError``, ``ConnectionError``),
    e.g. one that a stand-in raises to simulate such a failure.

    A request that the client of the OpenAI SDK rejects before sending it, e.g. for
    a missing API key, is not retryable either, whatever its status code (see
    ``_is_rejected_by_sdk_before_sending``).

    :param error: The exception raised by the model API request.
    :type error: Exception
    :return: True if the request is worth retrying, False otherwise.
    :rtype: bool
    """
    status_code = getattr(error, "status_code", None)
    if not isinstance(status_code, int):
        return isinstance(error, TimeoutError | ConnectionError)
    if _is_rejected_by_sdk_before_sending(error):
        return False
    return status_code in _MODEL_API_RETRYABLE_STATUS_CODES or status_code >= 500


def _is_rejected_by_sdk_before_sending(error: BaseException) -> bool:
    """
    Returns whether a failed model API request was rejected by the client of
    the OpenAI SDK, with which litellm sends the requests of OpenAI, Azure OpenAI
    and other providers, before the request was sent: e.g. for a missing API key,
    the client raises ``openai.OpenAIError`` itself, the base class of the errors
    of the SDK, where an error of an HTTP exchange (an error status, a failed
    connection, a timeout) is an ``openai.APIError``.

    litellm raises such an error as a server error (500), e.g. ``InternalServerError``
    for a missing key of an OpenAI model and ``APIError`` for one of an Azure OpenAI
    model (litellm 1.113.5, openai 3.69.1), as it no longer recognizes the message of
    the SDK, while the request would fail again in the same way. The error of the SDK
    is found among the errors that the error of litellm was raised from.

    :param error: The exception raised by the model API request.
    :type error: BaseException
    :return: True if the client of the OpenAI SDK rejected the request before
        sending it.
    :rtype: bool
    """
    # Imported here, as the module is imported without litellm, which the SDK
    # is imported with
    import openai

    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        # Only the base class itself: the errors of litellm and those of an HTTP
        # exchange are its subclasses
        if type(current) is openai.OpenAIError:
            return True
        current = current.__cause__ or current.__context__
    return False


def _get_model_api_retry_delay(retry_number: int) -> float:
    """
    Calculates the delay before a retry of a failed model API request.

    Uses capped exponential backoff with jitter: the backoff doubles with each retry,
    and a random part of it (up to a half) is cut off, so that the requests that failed
    together, e.g. when hitting a rate limit with concurrency enabled, are not retried
    all at the same moment.

    :param retry_number: The number of the retry to be performed, starting from 1.
    :type retry_number: int
    :return: The delay in seconds.
    :rtype: float
    """
    backoff = min(
        _MODEL_API_RETRY_BACKOFF_BASE * 2 ** (retry_number - 1),
        _MODEL_API_RETRY_BACKOFF_MAX,
    )
    return backoff * random.uniform(0.5, 1.0)  # nosec B311 - not a security context


def _get_model_api_retry_after(error: Exception) -> float:
    """
    Returns how long the provider of a model asks to wait before the next request,
    by the headers of its response to a request that failed, e.g. for a rate limit.

    The wait is read from the headers that give it unambiguously:

    - ``retry-after-ms``, in milliseconds, which OpenAI and Azure OpenAI send, and
      which is more precise than the other one;
    - ``Retry-After``, a number of seconds or the date to wait for.

    The headers on the state of the rate limits (e.g. ``x-ratelimit-reset-tokens``)
    are not used: they are for several limits, without saying which of them
    the request hit, and their format depends on the provider.

    litellm keeps the headers of the response on its errors, but for a few providers,
    e.g. Cohere (litellm 1.113.5). An error that a stand-in for the API raises in
    a test has them on its response.

    :param error: The exception raised by the model API request.
    :type error: Exception
    :return: The time to wait in seconds, or zero if the provider asks for none, or if
        the header cannot be read.
    :rtype: float
    """

    def get_seconds(header_name: str, value: Any) -> float | None:
        """
        Reads the time to wait from the value of a header.

        :param header_name: The name of the header, in lower case.
        :type header_name: str
        :param value: The value of the header.
        :type value: Any
        :return: The time to wait in seconds, or None if the value cannot be read.
        :rtype: float | None
        """
        try:
            seconds = float(value)
        except (TypeError, ValueError):
            if header_name != "retry-after":
                return None
            try:
                retry_date = parsedate_to_datetime(value)
            except (TypeError, ValueError):
                return None
            if retry_date.tzinfo is None:
                retry_date = retry_date.replace(tzinfo=UTC)
            return max(0.0, (retry_date - datetime.now(UTC)).total_seconds())
        if header_name == "retry-after-ms":
            seconds /= 1000
        return seconds if math.isfinite(seconds) and seconds >= 0 else None

    for headers in (
        getattr(error, "litellm_response_headers", None),
        getattr(getattr(error, "response", None), "headers", None),
    ):
        if not isinstance(headers, Mapping):
            continue
        values = {str(name).lower(): value for name, value in headers.items()}
        for header_name in ("retry-after-ms", "retry-after"):
            seconds = get_seconds(header_name, values.get(header_name))
            if seconds is not None:
                return seconds
    return 0.0


def _get_cache_token_counts(
    input_tokens: int, input_tokens_details: Any
) -> tuple[int, int]:
    """
    Retrieves the number of input tokens read from, and written to, the prompt cache
    of the model provider, from the details of the input tokens of a request, as
    reported in the usage data of the response to it.

    Relies on the token details that litellm populates in the same way for all
    model providers that report such tokens, where they are a part of the input tokens.
    Missing or invalid counts are treated as zero, and the counts are capped so that
    together they do not exceed the number of input tokens, e.g. if a custom API
    endpoint reports them separately from the input tokens.

    :param input_tokens: The number of input tokens of the request.
    :type input_tokens: int
    :param input_tokens_details: The details of the input tokens of the request,
        as returned by litellm, or None if there are no such details.
    :type input_tokens_details: Any
    :return: A tuple of the number of tokens read from the cache and the number
        of tokens written to the cache.
    :rtype: tuple[int, int]
    """

    def get_count(attr_name: str) -> int:
        """
        Retrieves a token count from the details of the input tokens.

        :param attr_name: The name of the attribute holding the token count.
        :type attr_name: str
        :return: The token count, or zero if it is missing or invalid.
        :rtype: int
        """
        count = getattr(input_tokens_details, attr_name, None)
        return count if isinstance(count, int) and count > 0 else 0

    cache_read = min(get_count("cached_tokens"), input_tokens)
    cache_write = min(get_count("cache_write_tokens"), input_tokens - cache_read)
    return cache_read, cache_write


def _get_llm_cache_token_counts(completion_usage: Any) -> tuple[int, int]:
    """
    Retrieves the number of input tokens read from, and written to, the prompt cache
    of the LLM provider, as reported in the usage data of a completion.

    Relies on the prompt token details that litellm populates in the same way for all
    LLM providers that report such tokens, where they are a part of the prompt tokens.
    Missing or invalid counts are treated as zero, and the counts are capped so that
    together they do not exceed the number of prompt tokens, e.g. if a custom API
    endpoint reports them separately from the prompt tokens.

    :param completion_usage: The usage data of a completion returned by litellm.
    :type completion_usage: Any
    :return: A tuple of the number of tokens read from the cache and the number
        of tokens written to the cache.
    :rtype: tuple[int, int]
    """
    return _get_cache_token_counts(
        completion_usage.prompt_tokens,
        getattr(completion_usage, "prompt_tokens_details", None),
    )


def _remove_thinking_content_from_llm_output(output_str: str | None) -> str | None:
    """
    Removes thinking content enclosed in <think></think> tags from the beginning of LLM outputs.

    When using local reasoning LLMs (e.g. DeepSeek R1 in Ollama), the output may include
    thinking steps enclosed in <think></think> tags at the beginning. This function removes those tags
    and their content only if they appear at the start of the string, then strips any remaining whitespace.

    This preserves any <think></think> tags that might appear later in the content as part of the
    actual response.

    :param output_str: The output string from an LLM that may contain thinking content, can be None
                      if LLM outputs invalid content
    :type output_str: str | None

    :return: The cleaned string without initial thinking content and extra whitespace, or None if
             the input was None or an error occurred during processing
    :rtype: str | None
    """
    if output_str is None:
        return None

    try:
        # Check if the string starts with <think> tag
        if output_str.strip().startswith("<think>"):
            # Find the first closing </think> tag
            end_tag_pos = output_str.find("</think>")
            if end_tag_pos != -1:
                # Remove everything from start to the end of </think> tag
                cleaned_str = output_str[end_tag_pos + len("</think>") :]
                # Strip any remaining whitespace
                cleaned_str = cleaned_str.strip()
                if not cleaned_str:
                    raise ValueError("Cleaned string is empty")
                return cleaned_str

        return output_str.strip()
    except (ValueError, AttributeError):
        return None


def _get_finite_float(number_text: str) -> float:
    """
    Converts a number of a JSON text with a fraction or an exponent to a float,
    which must be finite: a number too large for a float, e.g. ``1e400``, is not
    read as an infinity, which JSON does not have.

    :param number_text: The number, as written in the JSON text.
    :type number_text: str
    :return: The number.
    :rtype: float
    :raises ValueError: If the number is too large for a float.
    """
    number = float(number_text)
    if not math.isfinite(number):
        if len(number_text) > 30:
            # The message is sent to an LLM that wrote the number in a tool call
            number_text = f"{number_text[:20]}..."
        raise ValueError(f"The number `{number_text}` is too large for a float.")
    return number


def _reject_json_constant(constant: str) -> float:
    """
    Rejects ``NaN``, ``Infinity`` and ``-Infinity`` in a JSON text, which JSON does
    not have, while ``json.loads()`` reads them as floats by default.

    :param constant: The constant, as written in the JSON text.
    :type constant: str
    :return: Never returns.
    :rtype: float
    :raises ValueError: Always.
    """
    raise ValueError(f"`{constant}` is not a JSON value.")


def _load_json(text: str) -> Any:
    """
    Parses a JSON text, which must be valid JSON: a number that is not finite
    (``NaN``, ``Infinity``, ``-Infinity``), or that is too large for a float, is
    rejected rather than read as a float that is not finite.

    :param text: The JSON text.
    :type text: str
    :return: The parsed object.
    :rtype: Any
    :raises ValueError: If the text is not valid JSON, has a number that is not
        finite, or has an integer with more digits than Python converts.
    :raises RecursionError: If arrays or objects are nested deeper than
        the parser can recurse.
    """
    return json.loads(
        text, parse_float=_get_finite_float, parse_constant=_reject_json_constant
    )


def _parse_llm_output_as_json(
    output_str: str | dict | list | None,
) -> dict | list | None:
    """
    Parses the provided LLM-generated output into a JSON-compatible Python object.

    This function attempts to parse the `output_str` string into a dictionary or a list.
    If the string cannot be parsed (either due to a JSON decoding error or an incompatible type),
    it returns `None`. The function also includes handling for strings that include a surrounding
    ` ```json` code block, removing them before parsing.

    The output must be valid JSON: a number that is not finite (``NaN``, ``Infinity``,
    ``-Infinity``), or that is too large for a float (e.g. ``1e400``), which
    ``json.loads()`` reads by default as a float that is not finite, makes the output
    unparseable, as do an integer with more digits than Python converts, and
    arrays or objects nested deeper than the parser can recurse.

    :param output_str: The output string to parse. It may already be a JSON-parsed Python object,
        a JSON string, or a string containing a JSON code block marked with ` ```json`. Can be None
        if LLM outputs invalid content.
    :type output_str: str | dict | list | None

    :return: A dictionary, a list, or `None` if parsing fails or the `output_str` type is invalid.
    :rtype: dict | list | None
    """

    # Handle None case
    if output_str is None:
        return None

    # Handle already parsed JSON
    if isinstance(output_str, dict | list):
        return output_str

    # Only proceed if it's a string
    if not isinstance(output_str, str):
        return None

    # A JSON text that cannot be parsed raises json.JSONDecodeError, which is
    # a ValueError, as is the error for a number that is not finite, or for
    # an integer with more digits than Python converts. Arrays or objects nested
    # deeper than the parser can recurse raise RecursionError.
    try:
        parsed = _load_json(output_str)

    except (ValueError, RecursionError):
        try:
            # Handle markdown code blocks using regex
            answer = output_str.strip()
            match = _RE_JSON_CODE_BLOCK.match(answer)

            if match:
                # Get the content between the markers
                answer = match.group(1).strip()

            parsed = _load_json(answer)
        except (ValueError, RecursionError):
            return None

    # JSON primitives (numbers, booleans, strings, null) are not extraction
    # outputs — only dict/list root values are valid. Reject anything else
    # to honor the declared return type.
    return parsed if isinstance(parsed, dict | list) else None


def _get_invalid_prompt_id_msg(prompt_id: str, id_prefix: str, n_ids: int) -> str:
    """
    Returns the message for an ID returned by an LLM that is not one of the IDs
    that the prompt shows, with the ID and the IDs that are valid.

    The message is logged. The ID is given only if it looks like one: an LLM can
    return any text in its place, e.g. that of a paragraph, and the text of
    the document does not belong in the logs of the calling code.

    :param prompt_id: The ID returned by the LLM.
    :type prompt_id: str
    :param id_prefix: What the valid IDs start with, before the position: e.g. "P",
        or "P3-S" for the sentences of the paragraph "P3".
    :type id_prefix: str
    :param n_ids: The number of the valid IDs, whose positions start with 0.
    :type n_ids: int
    :return: The message.
    :rtype: str
    """
    prompt_id = prompt_id.strip()
    returned = (
        f"`{prompt_id}`"
        if _RE_ID_LIKE_TEXT.fullmatch(prompt_id)
        else f"a text of {len(prompt_id)} characters that is not an ID"
    )
    if n_ids > 1:
        expected = f"expected an ID from `{id_prefix}0` to `{id_prefix}{n_ids - 1}`"
    elif n_ids == 1:
        expected = f"expected `{id_prefix}0`, the only valid ID"
    else:
        expected = f"but the prompt has no ID that starts with `{id_prefix}`"
    return f"got {returned}, {expected}"


def _get_position_from_prompt_id(
    prompt_id: str, prefix: Literal["A", "C", "P"], n_ids: int
) -> int:
    """
    Returns the position that an ID returned by an LLM refers to, e.g. 3 for "P3",
    the ID of the fourth paragraph shown in the prompt.

    The ID must be one of those that the prompt shows: the prefix and the position
    in ASCII digits, without a sign or leading zeros. Surrounding whitespace is
    ignored. Any other ID, e.g. "P03", "P-3", "PP3", "3" or "P3_0", or "P3" in
    a prompt with three paragraphs, is not an ID of the prompt, and is not read as
    one.

    :param prompt_id: The ID returned by the LLM.
    :type prompt_id: str
    :param prefix: Prefix of the IDs of the kind: "A" for aspects, "C" for
        concepts, "P" for paragraphs.
    :type prefix: Literal["A", "C", "P"]
    :param n_ids: The number of the IDs of the kind that the prompt shows.
    :type n_ids: int
    :return: The position in the ID.
    :rtype: int
    :raises ValueError: If the ID is not one of the IDs of the kind that the prompt
        shows. The message has the ID and the valid ones.
    """
    match = _RE_PROMPT_IDS[prefix].fullmatch(prompt_id.strip())
    if match is None or int(match.group(1)) >= n_ids:
        raise ValueError(_get_invalid_prompt_id_msg(prompt_id, prefix, n_ids))
    return int(match.group(1))


def _get_sentence_position_from_prompt_id(
    sentence_id: str, paragraph_position: int, n_sentences: int
) -> int:
    """
    Returns the position of the sentence that a sentence ID returned by an LLM
    refers to in its paragraph, e.g. 1 for "P3-S1", the ID of the second sentence
    of the paragraph "P3" shown in the prompt.

    The ID must be one of the sentence IDs that the prompt shows, and be the ID
    of a sentence of the paragraph that the LLM lists it for: a sentence of
    another paragraph is an error of the LLM, and is not read as a sentence of
    either paragraph. Surrounding whitespace is ignored.

    :param sentence_id: The sentence ID returned by the LLM.
    :type sentence_id: str
    :param paragraph_position: Position of the paragraph that the LLM lists
        the sentence for.
    :type paragraph_position: int
    :param n_sentences: The number of the sentences of that paragraph.
    :type n_sentences: int
    :return: The position of the sentence in its paragraph.
    :rtype: int
    :raises ValueError: If the ID is not the ID of a sentence of the paragraph.
        The message has the ID and the valid ones.
    """
    match = _RE_PROMPT_SENTENCE_ID.fullmatch(sentence_id.strip())
    if (
        match is None
        or int(match.group(1)) != paragraph_position
        or int(match.group(2)) >= n_sentences
    ):
        raise ValueError(
            _get_invalid_prompt_id_msg(
                sentence_id, f"P{paragraph_position}-S", n_sentences
            )
        )
    return int(match.group(2))


def _get_field_names(value_type: Any) -> set[str]:
    """
    Returns the names of the fields of a type that an output of a model is
    validated against, at any depth: those of a pydantic model, and of the models
    in the types of its fields, by their aliases, by which values are given.

    :param value_type: The type.
    :type value_type: Any
    :return: The names of the fields. Empty for a type without fields.
    :rtype: set[str]
    """
    names: set[str] = set()
    if isinstance(value_type, type) and issubclass(value_type, pydantic.BaseModel):
        for name, field in value_type.model_fields.items():
            names.add(field.alias or name)
            names |= _get_field_names(field.annotation)
    for arg in get_args(value_type):
        names |= _get_field_names(arg)
    return names


def _describe_error_without_values(error: Exception, value_type: Any = None) -> str:
    """
    Describes an error raised while an output of a model is validated or processed,
    without the values of the output that the error was raised for, so that it can
    be logged: the output can hold text of the document, e.g. in an extracted value,
    which does not belong in the logs of the calling code.

    A ``ValidationError`` of pydantic is described by the location and the message
    of each of its errors, i.e. without the input of each error that its text
    gives. The messages of the validators of the framework that check the values
    of a model's output do not give the values either. Any other error is described
    by its text.

    A location can have a key of the output, which is a value of it as well: a key
    of a mapping, or one that the type does not have a field for. If the type is
    given, each part of a location that is not a position or the name of a field
    is given as "*".

    :param error: The error to describe.
    :type error: Exception
    :param value_type: The type that the output was validated against. Defaults to
        None, in which case the locations are given as they are.
    :type value_type: Any
    :return: The description of the error.
    :rtype: str
    """
    if not isinstance(error, pydantic.ValidationError):
        return str(error)
    known_parts = (
        _get_field_names(value_type) | _PYDANTIC_LOCATION_TAGS
        if value_type is not None
        else None
    )
    descriptions: list[str] = []
    for details in error.errors(
        include_url=False, include_context=False, include_input=False
    ):
        location = ".".join(
            str(part)
            if known_parts is None or isinstance(part, int) or part in known_parts
            else "*"
            for part in details["loc"]
        )
        message = details["msg"]
        descriptions.append(f"`{location}`: {message}" if location else message)
    return "; ".join(descriptions)


def _report_unusable_llm_answer(
    model: str,
    usage: _ModelUsage,
    reason: str,
    error: ValueError | None = None,
    value_type: Any = None,
) -> None:
    """
    Logs why an answer of an LLM cannot be used in an extraction, and keeps it in
    the usage of the call with the model, as it is part of the message of
    the error that is raised if no call is left to make.

    Neither has the values of the answer, which can hold text of the document, or
    its keys that are not names of fields, which can hold it too (see
    ``_describe_error_without_values``). In what is kept for the message, a long
    text, e.g. on many items that are not valid, is cut off.

    :param model: The LLM that returned the answer.
    :type model: str
    :param usage: The usage of the call, returned with its result.
    :type usage: _ModelUsage
    :param reason: Why the answer cannot be used.
    :type reason: str
    :param error: The error raised for the answer, described after the reason.
        Defaults to None.
    :type error: ValueError | None
    :param value_type: The type that the answer, or the value in it, was validated
        against, for an error of the validation. Defaults to None.
    :type value_type: Any
    :return: None
    :rtype: None
    """
    if error is not None:
        reason += f": {_describe_error_without_values(error, value_type)}"
    logger.error(reason)
    if len(reason) > _MAX_MODEL_API_ERROR_LENGTH:
        reason = f"{reason[:_MAX_MODEL_API_ERROR_LENGTH]}..."
    usage._invalid_response_msg = f"LLM `{model}` returned invalid data: {reason}"


def _validate_parsed_llm_output(
    parsed_json: dict | list | None,
    extracted_item_type: ExtractedInstanceType,
    justification_provided: bool,
    references_provided: bool,
    reference_depth: ReferenceDepth,
    model: str,
    usage: _ModelUsage,
) -> dict | list | None:
    """
    Validates the parsed LLM output against a specific validation model. An output
    that is not valid is reported (see ``_report_unusable_llm_answer``).

    :param parsed_json: The JSON content output from the LLM to be validated.
        If None, the previous parsing step failed.
    :type parsed_json: dict | list | None
    :param extracted_item_type: Specifies the type of extracted item(s) to validate
        ("aspect" or "concept").
    :type extracted_item_type: ExtractedInstanceType
    :param justification_provided: Indicates whether the extracted data includes
        justifications.
    :type justification_provided: bool
    :param references_provided: Indicates whether the extracted data includes references.
    :type references_provided: bool
    :param reference_depth: The structural depth of the references, i.e. whether to provide
        paragraphs as references or sentences as references. Defaults to "paragraphs".
        ``extracted_items`` will have values based on this parameter.
    :type reference_depth: ReferenceDepth
    :param model: The LLM that returned the output.
    :type model: str
    :param usage: The usage of the call that returned the output.
    :type usage: _ModelUsage
    :return: The validated JSON content if it conforms to the schema, otherwise ``None``.
    :rtype: dict | list | None
    """

    if parsed_json is None:
        _report_unusable_llm_answer(
            model,
            usage,
            "LLM output is not JSON: it cannot be parsed as a JSON array or object",
        )
        return None

    validation_context = {}
    if extracted_item_type == "aspect":
        with_extra_data = justification_provided
        validation_model = _get_aspect_extraction_output_struct(
            with_extra_data=with_extra_data, reference_depth=reference_depth
        )
    elif extracted_item_type == "concept":
        if justification_provided or references_provided:
            with_extra_data = True
        else:
            with_extra_data = False
        validation_model = _get_concept_extraction_output_struct(
            with_extra_data=with_extra_data,
            with_justification=justification_provided,
            with_references=references_provided,
            reference_depth=reference_depth,
        )
    else:
        raise ValueError(f"Invalid extracted item type: `{extracted_item_type}`")

    try:
        validation_model.model_validate(parsed_json, context=validation_context)
    except ValueError as e:
        _report_unusable_llm_answer(
            model,
            usage,
            "LLM output does not match the answer format",
            e,
            validation_model,
        )
        return None

    return parsed_json


def _load_sat_model(model_id: SaTModelId = "sat-3l-sm") -> SaT:
    """
    Loads a SaT model to be used for paragraphs and sentence segmentation.
    Performs validation of the model ID or path before attempting to load the model.

    :param model_id:
        The identifier of the SaT model. Defaults to "sat-3l-sm".
        Can be:
        - A standard SaT model ID (e.g., "sat-3l-sm")
        - A local path to a SaT model directory (as a string or Path object).
          If the directory also has the tokenizer of the model (tokenizer.json),
          the model is loaded without network access. Otherwise, the tokenizer
          is downloaded from Hugging Face, or read from its cache.

    :return:
        An instance of the SaT model associated with the given `model_id`.

    :raises ValueError:
        If the provided path doesn't exist or is not a directory.
    :raises RuntimeError:
        If the provided path exists but the SaT model cannot be loaded from it.
    """
    # Convert Path object to string if needed
    if isinstance(model_id, Path):
        model_id = str(model_id)

    # Check if it's a standard model ID
    is_standard_model = False
    if isinstance(model_id, str):
        # Get standard models directly from the type definition
        standard_models = get_args(StandardSaTModelId)
        is_standard_model = model_id in standard_models

    # Determine if it's a local path (but not a standard model ID)
    is_local_path = False
    if isinstance(model_id, str) and not is_standard_model:
        path = Path(model_id)

        # Validate that the path exists and is a directory
        if not path.exists() or not path.is_dir():
            raise ValueError(
                f"The provided SaT model path '{model_id}' does not exist or is not a directory."
            )

        is_local_path = True

    # Log appropriate message
    if is_local_path:
        logger.info(f"Loading SaT model from local path {model_id}...")
    else:
        logger.info(f"Loading SaT model {model_id}...")

    # A local model is loaded with the tokenizer in its directory, if it has one.
    # Otherwise, wtpsplit-lite takes the tokenizer from Hugging Face, also for
    # a local model, i.e. a local model alone would not load without network access
    local_tokenizer_path = None
    if is_local_path:
        tokenizer_path = Path(model_id) / "tokenizer.json"
        if tokenizer_path.is_file():
            local_tokenizer_path = tokenizer_path

    # wtpsplit-lite is imported when a SaT model is first needed: with ONNX Runtime
    # and NumPy, its import takes about as long as that of the rest of the framework
    # without litellm, and a document that is segmented into paragraphs by newlines,
    # with no sentence-level references, does not need it
    from wtpsplit_lite import SaT

    # Attempt to load the model
    try:
        if local_tokenizer_path is not None:
            model = SaT(model_id, tokenizer_name_or_path=local_tokenizer_path)
        else:
            model = SaT(model_id)
        logger.info("SaT model loaded successfully.")
        return model
    except Exception as e:
        if is_local_path:
            # If it's a local path that exists but isn't a valid SaT model
            logger.error(f"Failed to load SaT model from path '{model_id}': {e}")
            tokenizer_note = (
                ""
                if local_tokenizer_path is not None
                else ", or the tokenizer of the model, which is taken from Hugging Face "
                "as the directory has no tokenizer.json, could not be loaded"
            )
            raise RuntimeError(
                f"The directory at '{model_id}' exists but does not contain a valid SaT model"
                f"{tokenizer_note}. Error: {e}"
            ) from e
        else:
            # For standard model IDs or other errors
            logger.error(f"Failed to load SaT model '{model_id}': {e}")
            raise


def _get_sat_model(model_id: SaTModelId = "sat-3l-sm") -> SaT:
    """
    Returns the SaT model with the given ID or path: the one that is loaded, i.e.
    kept for the documents that follow the one it was used for last, or in use,
    e.g. by a segmentation in another thread, or a new one, which it loads.

    The model is then kept as the one used last, in place of the one kept before,
    which is released unless it is in use: documents processed one after another
    load their model once, while the memory of at most one model is kept between
    them. The documents segmented at the same time share one model, rather than
    each loading a model of its own. Threads that need the same model at the same
    time load it once: they wait for the one that loads it, while the threads
    that need other models do not.

    :param model_id: The ID of the SaT model or the path of a folder with one,
        as for ``_load_sat_model()``. Defaults to "sat-3l-sm".
    :type model_id: SaTModelId
    :return: The SaT model.
    :rtype: SaT
    """
    key = _get_sat_model_key(model_id)
    with _SAT_MODELS_LOCK:
        model = _SAT_MODELS_IN_USE.get(key)
        if model is not None:
            _keep_sat_model(key, model)
            return model
        loading_lock = _SAT_MODEL_LOADING_LOCKS.setdefault(key, threading.Lock())
    # The model is loaded under a lock of its own, so that the threads that need
    # other models, e.g. one that is in use, do not wait for it, which can take
    # minutes when the model is downloaded
    with loading_lock:
        with _SAT_MODELS_LOCK:
            # Loaded by another thread while this one waited
            model = _SAT_MODELS_IN_USE.get(key)
        if model is None:
            model = _load_sat_model(model_id)
        with _SAT_MODELS_LOCK:
            _SAT_THRESHOLDS.setdefault(model, _choose_sat_threshold(model_id))
            _SAT_MODELS_IN_USE[key] = model
            _keep_sat_model(key, model)
    return model


def _choose_sat_threshold(model_id: SaTModelId) -> float:
    """
    Returns the threshold of a SaT model: the probability above which the model
    ends a sentence. The models are trained in different ways, and a threshold for
    one kind splits the texts of another too often or too rarely.

    The threshold is chosen as wtpsplit-lite chooses it, by what the name of
    the model has in it: "sm" for the models trained further on a mixture of texts
    split into sentences ("supervised mixture"), e.g. "sat-3l-sm",
    "no-limited-lookahead" for those that look at all of the text that follows, or
    neither. wtpsplit-lite looks for these in the whole path of a local model, e.g.
    in the name of a user, while the name of a local model is here that of its
    folder.

    :param model_id: The ID of the SaT model or the path of a folder with one, as
        for ``_load_sat_model()``.
    :type model_id: SaTModelId
    :return: The threshold.
    :rtype: float
    """
    # The absolute path has the name of the folder in it also where the path is
    # e.g. "."
    path = Path(os.path.abspath(model_id))
    name = path.name
    repository = path.parent.parent.name
    if path.parent.name == "snapshots" and repository.startswith("models--"):
        # The folder of a model in the cache of Hugging Face is named after
        # a commit, in the folder of its repository, two folders up, e.g.
        # "models--segment-any-text--sat-3l-sm"
        name = repository.rsplit("--", 1)[-1]
    if "sm" in name:
        return 0.25
    if "no-limited-lookahead" in name:
        return 0.01
    return 0.025


def _get_sat_threshold(model: SaT) -> float | None:
    """
    Returns the threshold of a SaT model (see ``_choose_sat_threshold()``), to split
    a text with.

    :param model: The SaT model.
    :type model: SaT
    :return: The threshold, or None for a model that ``_get_sat_model()`` has not
        loaded, for which wtpsplit-lite chooses it.
    :rtype: float | None
    """
    return _SAT_THRESHOLDS.get(model)


def _keep_sat_model(key: str, model: SaT) -> None:
    """
    Keeps the SaT model loaded as the one used last, in place of the one kept
    before, if another, which is released unless it is in use. To be called with
    ``_SAT_MODELS_LOCK`` held.

    :param key: The key of the model (see ``_get_sat_model_key()``).
    :type key: str
    :param model: The model.
    :type model: SaT
    :return: None
    :rtype: None
    """
    if _KEPT_SAT_MODEL.get(key) is not model:
        _KEPT_SAT_MODEL.clear()
        _KEPT_SAT_MODEL[key] = model


def _release_sat_model() -> None:
    """
    Releases the SaT model that is kept loaded for the documents that follow
    the one it was used for last (see ``_get_sat_model()``). A model that is in
    use, e.g. by a segmentation in another thread, is released when it is no
    longer used. A document that needs a model then loads it again.

    :return: None
    :rtype: None
    """
    with _SAT_MODELS_LOCK:
        _KEPT_SAT_MODEL.clear()


def _get_sat_model_key(model_id: SaTModelId) -> str:
    """
    Returns what tells a SaT model from the others in ``_get_sat_model()``: the ID
    of a standard model, or the absolute path of a folder with a model, with
    symbolic links resolved and, on Windows, the case of the letters folded.

    The same folder thus gets the same key in whatever form its path is given,
    e.g. relative or absolute, with a trailing separator or a symbolic link,
    while the same relative path gets another key when the current directory has
    changed, as it is then the path of another folder.

    :param model_id: The ID of the SaT model or the path of a folder with one.
    :type model_id: SaTModelId
    :return: The key of the model.
    :rtype: str
    """
    model_id = str(model_id)
    if model_id in get_args(StandardSaTModelId):
        # As in `_load_sat_model()`, such an ID is that of a standard model
        return model_id
    return os.path.normcase(os.path.realpath(model_id))


def _split_into_sentences(model: SaT, texts: list[str]) -> list[list[str]]:
    """
    Splits each of the texts, e.g. those of the paragraphs of a document, into
    sentences with a SaT model.

    The model pads each text of a batch to the longest text of the batch, up to
    its block size of 512 tokens, and runs on the padding as well. The texts are
    therefore passed to it sorted by length, in batches of their own
    (``_SAT_BATCH_SIZE``), so that the texts of a batch are of about the same
    length. Passed in their order, the texts were padded to the longest text of
    each 1,000, which for the paragraphs of a long document, most of them short,
    took about ten times as long. The sentences are the same: each text is split
    into the same chunks of the input of the model either way, and the padding
    is masked.

    A text that the model has no tokens for, e.g. one of replacement characters
    only (U+FFFD), which a broken encoding leaves, is one sentence: the model fails
    on a batch with such a text.

    :param model: The SaT model.
    :type model: SaT
    :param texts: The texts.
    :type texts: list[str]
    :return: The sentences of each text, in the order of the texts.
    :rtype: list[list[str]]
    """
    threshold = _get_sat_threshold(model)

    def split(batch: list[str]) -> list[list[str]]:
        """
        Splits the texts of a batch with the model.

        :param batch: The texts.
        :type batch: list[str]
        :return: The sentences of each text.
        :rtype: list[list[str]]
        """
        return list(
            model.split(
                batch,
                threshold=threshold,
                batch_size=_SAT_BATCH_SIZE,
                outer_batch_size=_SAT_BATCH_SIZE,
            )
        )

    sentences_of_texts: list[list[str]] = [[] for _ in texts]
    order = []
    for position in sorted(
        range(len(texts)), key=lambda position: len(texts[position])
    ):
        # The characters known to give no tokens, which are not passed to the model
        if texts[position] and not texts[position].strip(_SAT_TOKENLESS_CHARACTERS):
            sentences_of_texts[position] = [texts[position]]
        else:
            order.append(position)
    ordered_texts = [texts[position] for position in order]
    try:
        sentences_of_ordered_texts = split(ordered_texts)
    except AssertionError:
        # The model has no tokens for another text: the texts are split one by
        # one, to find it
        sentences_of_ordered_texts = []
        for text in ordered_texts:
            try:
                sentences_of_ordered_texts += split([text])
            except AssertionError:
                sentences_of_ordered_texts.append([text])
    for position, sentences in zip(order, sentences_of_ordered_texts, strict=True):
        sentences_of_texts[position] = sentences
    return sentences_of_texts


def _group_instances_by_fields(
    fields: list[str], instances: list[_Aspect] | list[_Concept]
) -> list[list[_Aspect] | list[_Concept]]:
    """
    Group instances by a list of fields.

    :param fields: A list of field names by which to group the instances.
    :param instances: A list of instances to be grouped.
    :return: A list of lists, where each inner list contains instances
        that share the same values for the given fields.
    """
    grouped_dict = defaultdict(list)
    for instance in instances:
        # Build the key based on the specified fields
        key = tuple(getattr(instance, field, False) for field in fields)
        grouped_dict[key].append(instance)
    # Return the grouped instances as a list of lists
    return list(grouped_dict.values())


def _get_distinct_instances(instances: Sequence[InstanceT]) -> list[InstanceT]:
    """
    Returns the given aspects or concepts without the repeated ones, i.e. each of
    them once, in the order in which they are first given.

    An aspect or a concept that is passed to an extraction method more than once
    is extracted once: it would otherwise be listed in a prompt several times and
    get the items of each listing, or be processed in several calls at once.

    :param instances: The aspects or concepts, possibly with repeated ones.
    :type instances: Sequence[_Aspect] | Sequence[_Concept]
    :return: The distinct aspects or concepts.
    :rtype: list[_Aspect] | list[_Concept]
    """
    distinct_instances: dict[str, InstanceT] = {}
    for instance in instances:
        distinct_instances.setdefault(instance.unique_id, instance)
    return list(distinct_instances.values())


def _is_json_serializable(data: Any) -> bool:
    """
    Determines if the provided data is JSON serializable.

    This function attempts to serialize the given input data to JSON format
    using the `json.dumps` method. If the data cannot be serialized due to a
    TypeError or ValueError, the function returns False. Otherwise, it returns
    True, indicating that the data is JSON serializable.

    :param data: The input data to check for JSON serializability.
    :type data: Any
    :return: A boolean value indicating whether the data is JSON
             serializable (True) or not (False).
    :rtype: bool
    """
    try:
        json.dumps(data, ensure_ascii=False)
    except (TypeError, ValueError, OverflowError, RecursionError) as e:
        logger.error(f"Data is not JSON serializable. Error: {e}")
        return False
    return True


def _are_paragraphs_in_text_in_order(
    paragraphs: list[_Paragraph], document_text: str
) -> bool:
    """
    Returns whether the texts of the paragraphs are found in the document text one
    after another, in the order of the paragraphs and without overlapping.

    Paragraphs that are found so pass ``_check_paragraphs_match_in_text()`` and
    ``_check_paragraphs_ordering_in_text()``, as well as the matching of
    the segmented paragraphs in the text of a document. Each of those looks for
    a paragraph from the start of the text, i.e. takes time proportional to
    the number of the paragraphs times the length of the text, which adds up to
    seconds for a long document. This check looks for a paragraph from the end of
    the previous one, i.e. reads the text once, so the others are needed only to
    report the paragraphs that fail it.

    :param paragraphs: The paragraphs, in the order of the document.
    :type paragraphs: list[_Paragraph]
    :param document_text: The text of the document.
    :type document_text: str
    :return: Whether the paragraphs are found in the text in their order.
    :rtype: bool
    """
    position = 0
    for paragraph in paragraphs:
        found_at = document_text.find(paragraph.raw_text, position)
        if found_at == -1:
            return False
        position = found_at + len(paragraph.raw_text)
    return True


def _check_paragraphs_match_in_text(
    paragraphs: list[_Paragraph], document_text: str
) -> list[_Paragraph]:
    """
    Check that all paragraph texts exist in the given document text.

    :param paragraphs: List of paragraph objects to check
    :param document_text: The document text to search in
    :return: List of unmatched paragraphs
    """
    return [p for p in paragraphs if p.raw_text not in document_text]


def _check_paragraphs_ordering_in_text(
    paragraphs: list[_Paragraph], document_text: str
) -> None:
    """
    Check that paragraphs are ordered according to their appearance in document text.
    Handles cases where paragraphs may have duplicate text content.

    :param paragraphs: List of paragraph objects to check ordering for
    :param document_text: The document text to check ordering in
    :raises ValueError: If paragraphs are not ordered correctly
    """
    if len(paragraphs) <= 1:
        return

    current_search_pos = 0
    for i in range(len(paragraphs) - 1):
        current_para_text = paragraphs[i].raw_text
        next_para_text = paragraphs[i + 1].raw_text

        # Find current paragraph starting from the current search position
        current_pos = document_text.find(current_para_text, current_search_pos)
        if current_pos == -1:  # This shouldn't happen due to earlier check
            current_pos = document_text.find(current_para_text)

        # Update search position for next paragraph to start after current paragraph
        current_search_pos = current_pos + len(current_para_text)

        # Find next paragraph starting from the current search position
        next_pos = document_text.find(next_para_text, current_search_pos)
        if (
            next_pos == -1
        ):  # If not found from current position, check if it exists earlier
            next_pos = document_text.find(next_para_text)
            if next_pos < current_search_pos:
                raise ValueError(
                    f"Paragraphs are not ordered according to their appearance "
                    f"in the document's raw text: the paragraph at index {i + 1} "
                    f"comes before the paragraph at index {i} in the text."
                )
