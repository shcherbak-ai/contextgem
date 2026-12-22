.. meta::
   :description: How to set the level and the output of the ContextGem logger with environment variables, change them at runtime, read the log format, filter its Python warnings, and trace the requests to the models with LiteLLM callbacks.


Logging Configuration
========================

ContextGem provides comprehensive logging to help you monitor and debug the extraction process. You can control logging behavior using environment variables. ContextGem uses a **namespaced logger** under the name ``contextgem``.


⚙️ Environment Variables
--------------------------

ContextGem uses the following environment variables for logging configuration:

**CONTEXTGEM_LOGGER_LEVEL**
  Sets the logging level. Valid values are:

  * ``TRACE`` - Most verbose, shows all log messages
  * ``DEBUG`` - Shows debug information and above
  * ``INFO`` - Shows informational messages and above (default)
  * ``SUCCESS`` - Shows success messages and above
  * ``WARNING`` - Shows warnings and errors only
  * ``ERROR`` - Shows errors and critical messages only
  * ``CRITICAL`` - Shows only critical messages
  * ``OFF`` - Completely disables logging

  **Default:** ``INFO``

**CONTEXTGEM_SUPPRESS_LITELLM_NOISE**
  ContextGem hides the non-actionable log messages of ``litellm``, at any logging level, including ``OFF``. Set the variable to ``0`` to show these messages. With any other value, they stay hidden.

  **Default:** ``1``

.. warning::
   **Not recommended:** Setting the level above ``INFO`` hides what ContextGem reports at that level, e.g. the retries and the fallback models that it tries. ``ERROR`` and above, or ``OFF``, also hide the warnings on what happens while it runs, e.g. an extraction that fails when ``raise_exception_on_extraction_error=False`` is passed. The default ``INFO`` level shows these without being too verbose.


🔧 Setting Environment Variables
----------------------------------

**Before importing ContextGem:**

.. code-block:: bash

   # Set logging level to WARNING
   export CONTEXTGEM_LOGGER_LEVEL=WARNING

   # Disable logging completely
   export CONTEXTGEM_LOGGER_LEVEL=OFF

**In Python before import:**

.. code-block:: python

   import os

   # Set logging level to DEBUG
   os.environ["CONTEXTGEM_LOGGER_LEVEL"] = "DEBUG"

   # Import ContextGem after setting environment variables
   import contextgem


🔄 Changing Settings at Runtime
---------------------------------

If you need to change logging settings after importing ContextGem, set the environment variables and call the ``reload_logger_settings()`` function, which applies both of them:

.. literalinclude:: ../../dev/usage_examples/docstrings/utils/reload_logger_settings.py
   :language: python
   :caption: Changing logger settings at runtime


⚠️ Warnings
-------------

ContextGem reports what needs your attention in one of two ways, by what it is about:

- **What happens while ContextGem runs is logged**, at the ``WARNING`` level or above: e.g. an extraction that fails when ``raise_exception_on_extraction_error=False`` is passed to the extraction method, a chat response cut off at the max output tokens, a request that a model or its provider refuses to answer, or the answers that a decision model refuses to give in aspect extraction. Each occurrence is logged, and ``CONTEXTGEM_LOGGER_LEVEL`` controls these messages as any other.
- **What in your code will not have the expected effect is issued as a Python warning** of the :class:`~contextgem.public.exceptions.ContextGemWarning` category, a subclass of ``UserWarning``: e.g. tools set on an LLM that is used for extraction, or an output language set together with a custom system message. Such a warning points to the line of your code that caused it, e.g. the line that creates the model, and Python shows it once for that line. The warning on a model whose costs cannot be calculated has a category of its own, :class:`~contextgem.public.exceptions.UnknownPricesWarning`, a subclass of ``ContextGemWarning`` (see :ref:`llm-unknown-prices-label`).

Python warnings are not log messages: ``CONTEXTGEM_LOGGER_LEVEL`` does not affect them, and they are shown also with ``OFF``. Filter them with the standard ``warnings`` module, by their category, as a filter by the module of ContextGem does not match a warning that points to your code. In your tests, you can make them errors, to catch such code before it runs in production.

.. code-block:: python

   import warnings

   from contextgem import ContextGemWarning

   # Hide all the warnings of ContextGem
   warnings.filterwarnings("ignore", category=ContextGemWarning)

   # Or only some of them, by the start of the message
   warnings.filterwarnings(
       "ignore",
       message="`output_language` applies to the extraction prompts only",
       category=ContextGemWarning,
   )

   # Or make them errors, e.g. in your tests
   warnings.filterwarnings("error", category=ContextGemWarning)

ContextGem also hides some warnings of the libraries that ``litellm`` uses, which come from how ``litellm`` uses them, i.e. which you cannot act on:

- the warnings of ``pydantic`` on the serialization of a response (``Pydantic serializer warnings: ...``);
- the warnings of ``pydantic`` on the read-only items of a ``TypedDict`` (``Item '...' on TypedDict class '...' is using the `ReadOnly` qualifier``);
- the deprecation warning of ``httpx`` on the ``content`` parameter (``Use 'content=<...>' ...``).

The filters for them are installed when ContextGem is imported, for the whole process, and come before the filters of your application, also before those that you set after the import: they are moved to the front when an extraction or a chat starts. A filter of yours for all warnings, e.g. one that makes them errors in your tests, therefore does not make the requests fail on these warnings, and applies to all the others. The filters also hide such warnings on the ``pydantic`` models of your application, even if a filter of yours is for exactly these warnings. ContextGem leaves the filters of your application as they are, also while extractions run.


📋 Log Format
---------------

ContextGem writes its log to standard output (``sys.stdout``) with a handler of its own, and its logger does not pass the messages on to the root logger: a handler of your application, e.g. one that sends your logs to a log collector, does not get them, unless you add it to the ``contextgem`` logger (``logging.getLogger("contextgem").addHandler(...)``), where it stays when the settings are changed. With ``OFF``, it gets no messages, until the level is changed again.

The errors that ContextGem logs on an answer of a model that cannot be used say where and how the answer is invalid, without its values, which can hold text of your documents. Only an ID that the answer gives for an aspect, a concept, or a paragraph or a sentence that it references, is logged, next to the valid ones, and only if it looks like one, e.g. ``P99``. The message of :class:`~contextgem.public.exceptions.ModelExtractionError` ends with the same text on the last answer. A key of an answer that is not the name of a field, e.g. a key of a mapping in a JSON object, can hold such text too: both give ``*`` in its place.

For a failed request, ContextGem logs the text of the error of ``litellm``, the same as in the message of :class:`~contextgem.public.exceptions.ModelAPIError`. The warning that is logged instead of the exception, with ``raise_exception_on_extraction_error=False``, also names the aspects or concepts of the request, as a note of the exception does. Where ``litellm`` cannot read a response, e.g. one that is cut off, it adds the response, with the answer of the model, to the text of its error: ContextGem leaves the response out, and ends the text with ``...``, as it does after 1,000 characters. The rest is the message of the provider or of ``litellm``, which can quote a part of the request. The full text is in the ``original_error`` of the exception, which is also its cause (``__cause__``): a traceback that your application logs, e.g. with ``logger.exception()``, has it too.

``litellm`` logs with loggers of its own: if your application logs them at the ``DEBUG`` level, they log each request that ``litellm`` sends, its prompt included.

ContextGem logs use the following format:

.. code-block:: text

   [contextgem] 2025-01-11 15:30:45.123 | INFO    | Your log message here

Each log entry includes:

* Timestamp (with milliseconds)
* Log level
* Log message

The timestamp and the level are in color where the log is written to a terminal. Written elsewhere, e.g. to a file or to the log of a CI job, the log has no color codes, unless the ``FORCE_COLOR`` environment variable is set, e.g. for a CI service that shows colors. With ``NO_COLOR`` set, the log has no colors at all (see `no-color.org <https://no-color.org/>`_). In a Jupyter notebook, whose output is not a terminal, set ``FORCE_COLOR=1`` to see the colors.


.. _tracing-litellm-callbacks-label:

🔭 Tracing Requests with litellm Callbacks
--------------------------------------------

To trace what ContextGem sends to the models, e.g. each prompt with its answer, its tokens and its duration, register a callback with ``litellm``, which sends the requests of both LLMs and decision models: a function of your own, or, by its name, one of the `integrations of LiteLLM <https://docs.litellm.ai/docs/observability/callbacks>`_ with observability platforms. ``litellm`` calls it once for each request, retries included, with the whole request, i.e. also with the text of your document.

.. code-block:: python

   import litellm


   async def trace(kwargs, response, start_time, end_time):
       print(kwargs["model"], end_time - start_time, kwargs.get("exception"))


   litellm.success_callback = [trace]
   litellm.failure_callback = [trace]

Write the function with ``async def``, also if you use the sync methods of ContextGem: for these requests, ``litellm`` calls a plain function only when a request fails. ``kwargs["model"]`` is the name of the model without its provider, e.g. ``gpt-6-luna`` for ``openai/gpt-6-luna``, which is in ``kwargs["custom_llm_provider"]``, while the ``model`` attribute of an error of ContextGem is the model as you set it.

To test your callback without requests, let the stand-in for the API (see :doc:`testing`) call the function of ``litellm`` that it replaces, with a ``mock_response``, i.e. ``await real_acompletion(**kwargs, mock_response="...")`` with ``real_acompletion = litellm.acompletion`` taken before it is replaced: ``litellm`` then sends no request and runs the callbacks, which ``litellm.mock_completion`` does not. An exception as the ``mock_response`` is raised as the error of the request.

- **A sync method**, e.g. ``extract_all()``, returns once the callbacks have finished. It waits for them up to 5 seconds after its last request, and then stops those that are still running and logs a warning.
- **An async method**, e.g. ``extract_all_async()``, does not wait for them. They run in your event loop, which has to run until they have finished: ``asyncio.run()`` stops them if it ends with the last extraction.

Use the async methods if you extract in several threads at once, where ``litellm`` can lose some of the callbacks of sync methods, or if an integration collects its traces and sends them in batches from a background task, which ends with the call of a sync method.
