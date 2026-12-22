# SPDX-FileCopyrightText: Shcherbak AI AS
# SPDX-License-Identifier: Apache-2.0

"""
Module defining custom exceptions for the ContextGem framework.
"""

from __future__ import annotations

import json
import re


# The texts (as patterns) that the errors of litellm 1.113.5 have before the body of
# a response that litellm could not read, i.e. before the answer of the model, or before
# the messages of the request
_RAW_BODY_MARKERS: tuple[str, ...] = (
    # The JSON of the response cannot be parsed: most of the providers
    r"Original [Rr]esponse: ?",
    # The response does not have the format of a chat completion: most of the providers
    # with an API like that of OpenAI
    r"received_args=",
    # The input of an error of pydantic, e.g. on a field of a message
    r"input_value=",
    # OpenAI
    r"LLM endpoint\. Received: ",
    r"Received response - ",
    # The Responses API of OpenAI
    r"items in responses API response: ",
    # Gemini, also on Vertex AI
    r"completion_response\. Got=",
    # Amazon Bedrock
    r"Error processing=",
    r"Error parsing received text=",
    r"Error (?:parsing response|setting response content): ",
    # Other providers: fal, GigaChat, Predibase, Replicate, SageMaker, ScaleDown
    # and watsonx
    r"unexpected response body: ",
    r"Invalid JSON response: ",
    r"is not a (?:key response )?dictionary - ",
    r"prediction (?:not succeeded|url is None) - ",
    r"RAW RESPONSE ",
    r"returned a non-JSON response: ",
    r"Invalid response from Watsonx\.ai API: ",
    # An answer that does not match the JSON schema of the request
    r"returned an invalid response=",
    # The messages of the request, which cannot be converted for the provider
    r"Received Messages=",
    r"Invalid Message passed in ",
)
_RAW_BODY_PATTERN = re.compile("|".join(_RAW_BODY_MARKERS))

# The max length of the text of an error of a request to a model in the log and in
# the messages of the exceptions of the framework, and of what is wrong with an answer
# of an LLM in the message of its exception
_MAX_MODEL_API_ERROR_LENGTH = 1000


def _describe_model_api_error(error: BaseException) -> str:
    """
    Describes an error of a request to a model for the log and for the messages of
    the exceptions of the framework, which can end up in the logs of the calling
    code: by its text, without the body of the response that litellm adds to the text
    of some errors, e.g. of a response whose JSON is cut off. The body has the answer
    of the model, i.e. text of the document. A long text is cut off.

    The body is found by the words that litellm puts before it. A body that is not
    JSON, which litellm gives as the whole message of some providers, is found by the
    error of parsing it, which led to the error of litellm and is given instead.

    :param error: The error to describe.
    :type error: BaseException
    :return: The text of the error, with an ellipsis where the rest of it is left out.
    :rtype: str
    """
    text = str(error)

    seen: set[int] = set()
    cause: BaseException | None = error
    while cause is not None and id(cause) not in seen:
        seen.add(id(cause))
        if isinstance(cause, json.JSONDecodeError) and cause.doc:
            # The body is after the name of the provider, e.g. "CohereException - "
            text = text.replace(f" - {cause.doc}", f" - {cause}")
        cause = cause.__cause__ or cause.__context__

    marker = _RAW_BODY_PATTERN.search(text)
    if marker is not None:
        text = f"{text[: marker.end()]}..."
    if len(text) > _MAX_MODEL_API_ERROR_LENGTH:
        text = f"{text[:_MAX_MODEL_API_ERROR_LENGTH]}..."
    return text


# Base exception


class ContextGemError(Exception):
    """
    Base class of the exceptions that the framework raises when a run fails, i.e.
    of :class:`ModelAPIError`, :class:`ModelExtractionError` (with its subclass
    :class:`ModelRefusalError`) and :class:`LLMToolLoopLimitError`. Catch it to
    handle any of them in one clause, e.g. ``except ContextGemError``.

    An error in the calling code, e.g. an invalid argument or an object that
    cannot be used where it is passed, is raised as ``ValueError`` or ``TypeError``
    instead, which includes the ``ValidationError`` of pydantic, a subclass
    of ``ValueError``. A file that cannot be read or written, e.g. by ``from_disk()``
    or ``to_disk()``, raises ``OSError``.

    Can be imported from ``contextgem``.

    :ivar message: Human-readable error description
    :vartype message: str
    :ivar retry_count: Number of retries attempted before failure
    :vartype retry_count: int or None
    :ivar original_error: The underlying exception that caused the failure
    :vartype original_error: Exception or None
    :ivar model: The identifier of the model that the error is for, as set on that
        model (``model``), i.e. of the last model that was tried, also where it is
        a fallback model or a model of a group. None where the error is for no model.
    :vartype model: str or None
    :ivar failed_aspects: The names of the aspects of the call that failed, in
        the order in which its note or message names them. Empty for a call for
        concepts, and for a chat. The aspects of other calls that were not made, or
        were stopped, are not listed: their ``is_processed`` is False.
    :vartype failed_aspects: list[str]
    :ivar failed_concepts: The names of the concepts of the call that failed, as for
        the aspects
    :vartype failed_concepts: list[str]
    """

    def __init__(
        self,
        message: str,
        retry_count: int | None = None,
        original_error: Exception | None = None,
        model: str | None = None,
        failed_aspects: list[str] | None = None,
        failed_concepts: list[str] | None = None,
    ):
        """
        Initialize the exception.

        :param message: Human-readable error description
        :type message: str
        :param retry_count: Number of retries attempted before failure
        :type retry_count: int or None
        :param original_error: The underlying exception that caused the failure
        :type original_error: Exception or None
        :param model: Identifier of the model that the error is for
        :type model: str or None
        :param failed_aspects: Names of the aspects of the call that failed. None is
            the same as an empty list.
        :type failed_aspects: list[str] or None
        :param failed_concepts: Names of the concepts of the call that failed. None is
            the same as an empty list.
        :type failed_concepts: list[str] or None
        """
        super().__init__(message)
        self.message = message
        self.retry_count = retry_count
        self.original_error = original_error
        self.model = model
        self.failed_aspects: list[str] = list(failed_aspects or [])
        self.failed_concepts: list[str] = list(failed_concepts or [])

    def __str__(self) -> str:
        """
        Return a string representation of the exception.

        :return: Formatted error message with retry and original error information
        :rtype: str
        """
        base_msg = self.message

        if self.retry_count is not None:
            base_msg += f" (after {self.retry_count} retries)"

        if self.original_error is not None:
            base_msg += (
                f" - Original error: {_describe_model_api_error(self.original_error)}"
            )

        return base_msg


# Model exceptions


class ModelExtractionError(ContextGemError):
    """
    Exception raised by the extraction methods when a model returns data that cannot
    be used, and there is no fallback model left to try.

    This is the case when:

    - the response of an LLM cannot be parsed or validated, also after the LLM
      was asked again ``max_retries_invalid_data`` times;
    - the response of a decision model cannot be used, e.g. an answer without
      the probability of one of the options, also after the requests whose answers
      cannot be used were sent again ``max_retries_invalid_data`` times. A response
      that ``litellm`` itself cannot read raises :class:`ModelAPIError` instead;
    - the model or its provider declined to answer, also after the retries and
      the fallback models: then the subclass :class:`ModelRefusalError` is raised.

    The message names the aspects or concepts that were not extracted, and ends with
    what is wrong with the last response of the last model that was tried, e.g.
    ``LLM `openai/gpt-6-luna` returned invalid data: LLM output is not JSON: ...``.
    It has no values of the response, which can hold text of the document, except
    an ID that is not valid. A key of the response that is not the name of a field
    is given as ``*``.

    If ``raise_exception_on_extraction_error=False`` is passed to the extraction
    method, a warning with the message is logged instead.

    Can be imported from ``contextgem``.

    :ivar message: Human-readable error description
    :vartype message: str
    :ivar retry_count: Number of times that the model the error is for, i.e. the last
        model that was tried, was called again after it returned invalid data.
        The first call of the model, also of a fallback model, is not counted.
    :vartype retry_count: int or None
    :ivar original_error: The underlying exception that caused the failure.
        ``None`` when the model answered and its answer could not be used, e.g.
        was not JSON or not in the answer format: the reason is then in the message.
    :vartype original_error: Exception or None
    :ivar model: The identifier of the last model that was tried, as set on that
        model (``model``), e.g. of the last fallback model
    :vartype model: str or None
    :ivar failed_aspects: The names of the aspects that the message names, i.e. those
        of the call that failed. Empty for a call for concepts.
    :vartype failed_aspects: list[str]
    :ivar failed_concepts: The names of the concepts that the message names, i.e.
        those of the call that failed. Empty for a call for aspects.
    :vartype failed_concepts: list[str]
    """


class ModelRefusalError(ModelExtractionError):
    """
    Exception raised when a model or its provider declined to answer, in extraction
    and in chat, and there is no retry and no fallback model left to try:

    - the model refused to answer, e.g. an LLM of OpenAI with its ``refusal``
      field, or a decision model with a refused answer to a question of a concept,
      or to the question of an aspect on every paragraph;
    - the content filter of the provider stopped the answer, which litellm reports
      with the ``content_filter`` finish reason for all the providers, e.g. for
      a refusal of a Claude model, the safety filters of Gemini and of Azure
      OpenAI, and the guardrails of Amazon Bedrock;
    - the provider blocked the request or its answer for their content, which
      litellm raises as ``litellm.ContentPolicyViolationError`` for both, e.g.
      the content filter of Azure OpenAI on a prompt, or a blocked answer of
      a Gemini or a Claude model on Vertex AI.

    litellm reports a model's refusal and a content filter with the same finish
    reason, i.e. the message cannot always tell them apart. It also reports
    a question that a decision model left unanswered as a refused answer.

    The answer of a refused request is not used, also if it is valid JSON. A refusal
    is asked for again as invalid data is, up to ``max_retries_invalid_data`` times,
    as the verdict of a model or of a content filter can differ on another request,
    and then from the fallback models, each with its own retries. In a chat,
    a refused answer that has a text is returned as it is, with a warning logged,
    while a refused answer without a text, or a blocked request, is asked for again
    as an empty answer is, and then from the next fallback LLM.

    As a subclass of :class:`ModelExtractionError`, it is caught by
    ``except ModelExtractionError`` and ``except ContextGemError``. If
    ``raise_exception_on_extraction_error=False`` is passed to the extraction
    method, a warning is logged instead, and the aspects or concepts of the call
    get no items.

    The message names the model and what declined the answer. It never has
    the answer of the model or the text of the document.

    Can be imported from ``contextgem``.

    :ivar message: Human-readable error description
    :vartype message: str
    :ivar retry_count: Number of times that the model the error is for, i.e. the last
        model that was tried, was called again, as for
        :class:`ModelExtractionError`. In a chat, the number of times that
        the request was sent again.
    :vartype retry_count: int or None
    :ivar original_error: The exception of litellm for a request or an answer that
        the provider blocked (``litellm.ContentPolicyViolationError``), of the last
        request that was sent, None otherwise
    :vartype original_error: Exception or None
    :ivar model: The identifier of the last model that was tried, as set on that
        model (``model``), e.g. of the last fallback model
    :vartype model: str or None
    :ivar failed_aspects: The names of the aspects that the message names, i.e. those
        of the call that was refused. Empty for a call for concepts, and in a chat.
    :vartype failed_aspects: list[str]
    :ivar failed_concepts: The names of the concepts that the message names, i.e.
        those of the call that was refused. Empty for a call for aspects, and in
        a chat.
    :vartype failed_concepts: list[str]
    """


class ModelAPIError(ContextGemError):
    """
    Exception raised when a request to a model fails for good, and there is
    no fallback model left to try.

    This is the case when:

    - the request fails with a non-transient error, e.g. an invalid request or
      a failed authentication;
    - the request fails with a transient error (request timeout, rate limit, server
      or connection error), also after ``num_retries_failed_request`` retries;
    - ``litellm`` cannot read the response of a decision model, e.g. one that is not
      JSON, which it raises as a server error, i.e. after the same retries;
    - the response of an LLM is cut off at the max output tokens during extraction,
      which is not requested again, or is empty in a chat, also after the request
      was sent again ``max_retries_invalid_data`` times.

    A request that the provider blocks for its content, or whose answer it blocks,
    is a refusal, which raises :class:`ModelRefusalError`.

    The text of the exception, and what is logged for the failed request, have the text
    of ``original_error``, without the body of the response that ``litellm`` adds to it
    for a response that it cannot read, which has the answer of the model, and at most
    1,000 characters of it. The full text is that of ``original_error``, which is also
    the cause of the exception (``__cause__``), i.e. Python prints it in a traceback.

    During extraction, the exception has a note (``__notes__``) that names the aspects
    or concepts of the failed request, e.g. ``Failed concepts: ['Parties']``, which
    Python prints after the exception in a traceback, and which is not in
    ``message``. The names are in ``failed_aspects`` and ``failed_concepts`` as well.
    If ``raise_exception_on_extraction_error=False`` is passed to the extraction
    method, a warning is logged instead, which names them too.

    Can be imported from ``contextgem``.

    :ivar message: Human-readable error description
    :vartype message: str
    :ivar retry_count: Number of retries attempted for the failed request, or, for
        an empty response in a chat, the number of times that the request was sent
        again. None for a response cut off at the max output tokens during
        extraction, which is not requested again.
    :vartype retry_count: int or None
    :ivar original_error: The underlying exception that caused the failure, of
        ``litellm`` for a failed request, unchanged, i.e. its text can have the answer
        of the model. None for a response that is cut off or empty, which the message
        describes.
    :vartype original_error: Exception or None
    :ivar model: The identifier of the model whose request failed, as set on that
        model (``model``): the last one that was tried, e.g. the last fallback model
    :vartype model: str or None
    :ivar failed_aspects: The names of the aspects of the failed request, those that
        the note names. Empty for a request for concepts, and in a chat.
    :vartype failed_aspects: list[str]
    :ivar failed_concepts: The names of the concepts of the failed request, those that
        the note names. Empty for a request for aspects, and in a chat.
    :vartype failed_concepts: list[str]
    """


# Tool calling / tooling exceptions


class LLMToolLoopLimitError(ContextGemError):
    """
    Exception raised from a chat when the tool-calling loop reaches the configured
    ``tool_max_rounds`` limit and the LLM continues requesting tools.

    Typically indicates that the LLM is stuck in a loop or needs more rounds to
    complete the workflow. Consider increasing ``tool_max_rounds`` or adjusting
    the tool instructions or the tool choice.

    Can be imported from ``contextgem``.

    :ivar message: Human-readable error description
    :vartype message: str
    :ivar retry_count: Always 0: the chat is not started again
    :vartype retry_count: int or None
    :ivar original_error: Always None
    :vartype original_error: Exception or None
    :ivar model: The identifier of the LLM that kept requesting tools, as set on that
        LLM (``model``)
    :vartype model: str or None
    :ivar failed_aspects: Always empty, as tools are used in a chat only
    :vartype failed_aspects: list[str]
    :ivar failed_concepts: Always empty, as tools are used in a chat only
    :vartype failed_concepts: list[str]
    """


class ToolCallError(Exception):
    """
    Exception that a tool function raises to tell the LLM why its call failed, e.g.
    that no record has the ID that the LLM passed. The chat goes on: the message
    of the exception is sent to the LLM in the result of the tool call,
    ``{"error": "ToolCallError", "message": "<the message>"}``, and the LLM can
    call the tool again in the next round.

    Any other exception that a tool function raises is an error in the function,
    e.g. a bug, and is raised from ``chat()`` as it is, with a note that names
    the tool: its message is not sent to the LLM, no further requests are sent,
    and no fallback LLM is tried.

    The message is sent unchanged: write it for the LLM, and keep out of it what
    the LLM should not receive.

    Not a subclass of :class:`ContextGemError`, which is the base of the errors that
    the framework raises: the framework does not raise this one, but sends its
    message to the LLM.

    Can be imported from ``contextgem``.
    """


# Warnings


class ContextGemWarning(UserWarning):
    """
    Category of the warnings that the framework issues for something in the calling
    code that will not have the expected effect, e.g. tools set on an LLM that is
    used for extraction, or an output language set together with a custom system
    message. Such a warning is attributed to the line of the calling code that
    caused it, where possible.

    The warnings are Python warnings, not log messages, i.e. the logging level does
    not affect them. To filter them, use this category, e.g.
    ``warnings.filterwarnings("ignore", category=ContextGemWarning)``, or make them
    errors, e.g. in the tests of the calling code: a filter by the module of
    the framework does not match a warning attributed to the calling code.
    What happens while the framework runs, e.g. an extraction that fails when
    ``raise_exception_on_extraction_error=False`` is passed to the extraction
    method, is logged instead.

    Can be imported from ``contextgem``.
    """


class UnknownPricesWarning(ContextGemWarning):
    """
    Category of the warning that the framework issues for a model whose costs it
    cannot calculate: a model with ``auto_pricing=True`` that ``genai-prices`` has
    no prices for. The warning is issued when such a model is created, or when its
    ``model`` or ``auto_pricing`` is assigned, and again when the usage of its calls
    is recorded. The costs of the model stay at zero. It is also issued when the usage
    of the calls of a decision model is recorded, if the pricing data was refreshed
    after the model was created and now has the prices of the chat requests to a model
    of the same name: these calls add nothing to its costs.

    To keep such a model from running, e.g. where its costs count against a budget
    of your own, make the warning an error:
    ``warnings.filterwarnings("error", category=UnknownPricesWarning)``. The model
    then raises where it is created, and a model created before the filter is set
    stops the extraction method after the usage of the call is recorded. A subclass
    of ``ContextGemWarning``, which a filter on that category matches as well.

    Can be imported from ``contextgem``.
    """


class _ToolFunctionError(Exception):
    """
    Internal exception that carries an error of a tool function out of the tool-calling
    loop, so that it is not handled as an error of the LLM API: it is an error
    in the calling code. The error is an exception that the tool function raised,
    other than :class:`ToolCallError`, or the error for an invalid value that it
    returned (a value other than a non-empty string). It is never raised to
    the calling code: the error it carries is raised instead.

    :ivar error: The exception raised by the tool function, or the error for
        the invalid value that it returned
    :vartype error: Exception
    """

    def __init__(self, error: Exception):
        """
        Initialize the exception.

        :param error: The exception raised by the tool function, or the error for
            the invalid value that it returned
        :type error: Exception
        """
        super().__init__(str(error))
        self.error = error


# Decision model exceptions


class _InvalidDecisionResponseError(ValueError):
    """
    Internal exception raised when the answer of a decision model to a question
    cannot be used, which makes the whole response of the model invalid: the answer
    is missing, refused, of another kind than the question, without the needed
    probabilities, with a probability outside [0, 1], with options other than
    the options offered, or with a zero probability of each option. A refused
    answer to the question of an aspect can be used, as "not included in
    the aspect", unless the model refused to answer the question on every paragraph.

    :ivar question_name: Name of the question whose answer cannot be used
    :vartype question_name: str
    :ivar reason: What is wrong with the answer
    :vartype reason: str
    :ivar location: Where the text that the question was asked on is, as a part of
        a message, e.g. " on paragraph 3 of 5 (index 2)". Empty if it is not known,
        or if the text is not a part of a larger one.
    :vartype location: str
    """

    def __init__(self, question_name: str, reason: str):
        """
        Initialize the exception.

        :param question_name: Name of the question whose answer cannot be used
        :type question_name: str
        :param reason: What is wrong with the answer
        :type reason: str
        """
        super().__init__(
            f"Invalid answer to the decision question `{question_name}`: {reason}"
        )
        self.question_name = question_name
        self.reason = reason
        self.location: str = ""


class _RefusedDecisionAnswerError(_InvalidDecisionResponseError):
    """
    Internal exception raised when the answer of a decision model to a question
    cannot be used because the model refused to answer it: a refused answer to
    a question of a concept, or to the question of an aspect on every paragraph.
    The response is handled as other responses that cannot be used, i.e. passed
    on to the fallback models, and the extraction raises
    :class:`ModelRefusalError` for it if none of them answers.
    """
