.. meta::
   :description: How to give an LLM Python functions to call as tools in chat: registering them, how their schemas are built from type hints and docstrings, where sync and async functions run, and how tool errors are handled.


Chat with Tools
================

This guide explains how to use LLM tool calling (function calling) with ContextGem's chat interface.
Tools allow the LLM to invoke Python functions during a conversation to perform actions or retrieve information.
For a tool that runs an extraction for an agent, see :ref:`agentic-tool-label`.

.. note::
   Tool support is only available in ``chat(...)`` and ``chat_async(...)`` methods. It is not used by extraction methods: the tools of an LLM are not sent with the requests of an extraction.

   To chat and to extract with the same model, create an LLM for each: one with the tools and the system message of the chat, and one for the extraction. The system message of an LLM is sent with its extraction requests as well, in place of the default one written for extraction, and an extraction with an LLM that has tools issues a warning that they are ignored, which a test that makes the warnings of ContextGem errors fails on (see :doc:`../logging_config`).


Basic Usage
------------

A tool is a Python function decorated with ``@register_tool``. The function defines the tool: its name is the name of the tool, its docstring describes the tool to the LLM, and its parameters, with their type hints and default values, define the parameters of the tool.

.. literalinclude:: ../../../dev/usage_examples/docs/llm_config/chat_with_tools.py
   :language: python

**Key points:**

* Decorate a function with ``@register_tool``, and pass the function itself to ``tools=[...]`` when creating the LLM, or assign the functions to ``llm.tools`` later. This is the only way to define and assign tools
* A tool function must have a docstring and type hints for all its parameters, and must not have positional-only parameters, ``*args`` or ``**kwargs``
* To use an object of your application in a tool, e.g. a database connection or a client, define the tool as a function that uses it, e.g. a closure in the function that sets up the LLM. A bound method or a ``functools.partial`` cannot be registered
* A parameter that has a default value, or is typed as ``Optional``, is optional for the LLM. A parameter typed as ``Optional`` is ``None`` when the LLM passes null for it, or leaves it out and it has no default value. The tool definition that the LLM receives lists such a parameter as not required, without its default value and without null among its types: say in the description of the parameter what leaving it out means
* Tool handlers must return a non-empty string (serialize structured data with ``json.dumps`` if needed)
* A tool function can be sync or async. A sync function runs in a worker thread, so that it does not block the event loop of the chat (see :ref:`llm-tools-sync-async-label`)
* To tell the LLM why a call failed, e.g. that a record does not exist, raise ``ToolCallError`` in the function: its message is sent to the LLM. Any other exception stops the chat, and is raised from ``chat(...)`` (see :ref:`llm-tools-errors-label`)
* Use :class:`~contextgem.public.llms.ChatSession` to maintain conversation history across turns. The history keeps the tool calls of each turn and their results, so the LLM is sent them with the next turns and does not need to call the tools again for what it already found. ``ChatSession.messages`` lists the system message, if any, the messages of the user and the answers of the LLM, without the tool calls. A session answers one turn at a time, and raises ``ValueError`` for a message sent while it answers another: in a server, where two messages of a conversation can come at once, wait for the answer to one before sending the next, e.g. with a lock for each session
* The thinking blocks that an LLM returns with its tool calls and answers, e.g. those of Claude when ``reasoning_effort`` is set, are sent back to it unchanged in the next tool rounds and, in a chat session, in the next turns, so that it keeps its reasoning. They are sent back only to the same model with the same tools and system message, as a provider may reject them otherwise


Docstring Formats
------------------

The schema generator extracts parameter descriptions from docstrings. Multiple formats are supported:

**Sphinx/reST**

.. code-block:: python

   @register_tool
   def my_tool(query: str) -> str:
       """
       Search for information.

       :param query: The search query
       """
       return "results"

**Google style:**

.. code-block:: python

   @register_tool
   def my_tool(query: str) -> str:
       """Search for information.

       Args:
           query: The search query
       """
       return "results"

**NumPy style:**

.. code-block:: python

   @register_tool
   def my_tool(query: str) -> str:
       """
       Search for information.

       Parameters
       ----------
       query : str
           The search query
       """
       return "results"


.. note::
   A docstring in any other format works as well: the whole docstring describes the tool,
   and the parameters are sent to the LLM without descriptions, unless they are described
   with ``Annotated`` (see :ref:`llm-tools-annotated-label`).


Schema Generation Best Practices
---------------------------------

Use TypedDict for Object Parameters
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Plain ``dict`` generates a generic ``{"type": "object"}`` schema without property definitions.
Use ``TypedDict`` to specify field names and types explicitly:

.. code-block:: python

   from typing import TypedDict

   class InvoiceItem(TypedDict):
       qty: float
       price: float

   @register_tool
   def compute_total(items: list[InvoiceItem]) -> str:
       """
       Compute invoice total.

       :param items: List of invoice items
       """
       total = sum(it["qty"] * it["price"] for it in items)
       return str(total)

This generates a schema with typed properties for the ``items`` parameter:

.. code-block:: json

   {
     "items": {
       "type": "array",
       "items": {
         "type": "object",
         "properties": {
           "qty": {"type": "number"},
           "price": {"type": "number"}
         },
         "required": ["price", "qty"]
       },
       "description": "List of invoice items"
     }
   }

.. note::
   If a module uses ``from __future__ import annotations``, define the types used in the type
   hints of a tool (e.g. a ``TypedDict``) at module level, not inside a function. Otherwise,
   they cannot be found when the tool schema is generated, and ``TypeError`` is raised.

Supported Type Hints
~~~~~~~~~~~~~~~~~~~~~

The schema generator supports the following Python type hints:

* **Primitives:** ``str``, ``int``, ``float``, ``bool``, ``None``
* **Collections:** ``list[T]``, ``dict[K, V]``, ``tuple[T, ...]``, ``tuple[X, Y]`` (an item of each type, in this order), ``set[T]``
* **Optionals:** ``Optional[T]``, ``T | None``
* **Unions:** ``Union[X, Y, ...]``, ``X | Y``
* **Literals:** ``Literal["a", "b", "c"]``
* **Structured:** ``TypedDict``
* **Annotated:** ``Annotated[T, ...]`` with a description and/or constraints (see :ref:`llm-tools-annotated-label`)

.. note::
   **JSON serialization of collections:** Since tool arguments are transmitted as JSON,
   ``tuple`` and ``set`` types are received as Python ``list`` at runtime (JSON only has
   arrays). If you need specific collection behavior, convert inside your function:
   ``items = set(items)`` or ``items = tuple(items)``. ContextGem says so in a
   ``ContextGemWarning`` when an LLM is given a tool with such a parameter: where
   your tests make warnings errors, type the parameter as a ``list``, or leave
   this warning out of the filter.

   **Whole numbers:** An LLM may write an integer as ``3.0``, which is valid for ``int``
   in JSON Schema: the function receives the ``int`` ``3``, also inside a collection or
   a ``TypedDict``. A number with a fractional part, e.g. ``3.5``, is not valid for ``int``.

**Examples:**

.. code-block:: python

   from typing import Literal, TypedDict

   class SearchFilters(TypedDict):
       category: str
       max_price: float

   @register_tool
   def search(
       query: str,
       limit: int = 10,
       sort: Literal["relevance", "date", "price"] = "relevance",
       filters: SearchFilters | None = None,
   ) -> str:
       """
       Search products.

       :param query: Search query
       :param limit: Maximum results to return
       :param sort: Sort order
       :param filters: Optional filters
       """
       return "results"


.. _llm-tools-annotated-label:

Parameter Descriptions and Constraints
---------------------------------------

Besides the docstring, a parameter can be described with ``Annotated``, next to its type. ``Annotated`` can also set constraints on the values of the parameter, with pydantic's ``Field``:

.. code-block:: python

   from typing import Annotated, Literal

   from pydantic import Field

   @register_tool
   def search_database(
       query: Annotated[str, Field(description="Search query", min_length=1)],
       category: Annotated[
           Literal["electronics", "clothing", "books"], "Product category filter"
       ] = "books",
       limit: Annotated[int, Field(description="Maximum results", ge=1, le=50)] = 10,
   ) -> str:
       """
       Search the product database.
       """
       return f"Results for '{query}' in {category}"

* A string in ``Annotated``, or ``Field(description=...)``, is the description of the parameter. It takes precedence over the description of the parameter in the docstring
* The constraints are added to the tool schema sent to the LLM, and the arguments of each tool call are validated against them. If the LLM passes an invalid value, the tool is not called: the LLM receives the validation error and can correct the call

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - Constraints
     - Apply to
   * - ``gt``, ``ge``, ``lt``, ``le``, ``multiple_of``
     - ``int``, ``float``
   * - ``min_length``, ``max_length``
     - ``str``, ``list``, ``tuple``, ``set``, ``dict``
   * - ``pattern``
     - ``str``

``Annotated`` can also be used for the items of a collection (e.g. ``list[Annotated[int, Field(ge=0)]]``) and for the fields of a ``TypedDict``. A constraint that does not apply to the type of the parameter raises ``TypeError`` when the tools are set.

.. note::
   There is no way to pass a hand-written tool schema: the schema is always generated from
   the function, so that the two cannot go out of sync.


Serializing an LLM with Tools
------------------------------

An LLM with tools is serialized as usual (``to_dict()``, ``to_json()``, ``to_disk()``). The functions themselves are not stored: the serialized data holds the tool schemas generated from them. When the LLM is loaded, each tool is matched by its name to a function decorated with ``@register_tool``, so the functions of the tools have to be defined or imported, under their own names, in the code that loads the LLM.


Tool Configuration Options
---------------------------

The :class:`~contextgem.public.llms.DocumentLLM` class accepts several tool-related parameters:

.. list-table::
   :header-rows: 1
   :widths: 20 15 65

   * - Parameter
     - Default
     - Description
   * - ``tools``
     - ``None``
     - Functions decorated with ``@register_tool``, as a list or a tuple.
   * - ``tool_choice``
     - ``None``
     - Controls how the model uses tools. Options: ``"none"`` (model will not call tools),
       ``"auto"`` (model decides whether to call tools or respond with text),
       ``"required"`` (model must call at least one tool), or
       ``{"type": "function", "function": {"name": "..."}}`` to force a specific tool.
       When ``None``, defers to the API default (equivalent to ``"auto"`` when tools are defined).
       Note: ``"required"`` or a forced function is automatically relaxed to ``"auto"`` in the
       follow-up rounds, i.e. after the results of the tools are returned to the model, so that
       the model can either call more tools or produce the final text response, instead of
       being forced to call tools in every round until ``tool_max_rounds`` is reached.
   * - ``parallel_tool_calls``
     - ``None``
     - Whether the LLM may call several tools at once. When ``None``, defers to the API/model default.
       Set to ``True`` to explicitly enable or ``False`` to disable (if supported by the model).
       With ``True``, the tool calls of a response also run at the same time, each sync function
       in a thread of its own; otherwise they run one after another.
   * - ``tool_max_rounds``
     - ``10``
     - Maximum number of tool execution rounds per request. Prevents infinite or excessively
       long tool chains.


Return Value Requirements
--------------------------

Tool handlers must return a non-empty string. For structured data, serialize it before returning:

.. code-block:: python

   import json

   @register_tool
   def get_user_data(user_id: str) -> str:
       """
       Retrieve user data.

       :param user_id: The user ID
       """
       data = {"name": "John", "email": "john@example.com"}
       return json.dumps(data)

The LLM will interpret the returned string and incorporate it into its response.

If a tool returns a value of another type, ``TypeError`` is raised from ``chat(...)``, and if it returns an empty string, ``ValueError`` is raised. No further requests are sent in such cases.


.. _llm-tools-sync-async-label:

Sync and Async Tool Functions
------------------------------

A tool function can be sync or async (``async def``). An async function runs in the event loop of the chat, and a sync function runs in a worker thread, so that it does not block the loop: while it runs, the other tool calls of the same response run too, with ``parallel_tool_calls=True``, and so do the other tasks of your event loop, in ``chat_async(...)``. Use an async function for work that awaits, e.g. an extraction with the ``_async`` methods (see :ref:`agentic-tool-label`).

* **No event loop runs in the thread of a sync function**, so it can use libraries that refuse to run where one is running, e.g. the ORM of Django
* **The thread is not the thread of the code that calls** ``chat(...)``: what that code keeps for its own thread is not there, e.g. a database transaction that it has open, and an object that works only in the thread that created it fails, e.g. a ``sqlite3`` connection opened when your application starts, which raises ``sqlite3.ProgrammingError``. Open such a connection in the function, or open it with ``check_same_thread=False`` and let one call use it at a time, e.g. with a ``threading.Lock``, as parallel tool calls run at the same time. A library that opens a database connection for each thread, as Django does, opens one in the worker thread, which the function can close when it is done, e.g. with ``django.db.connection.close()``. The context variables of the calling code (``contextvars``) are copied into the thread
* **With** ``parallel_tool_calls=True``, **the sync tool calls of a response run at the same time**, each in a thread of its own: a function that changes state that the calls share must be thread-safe
* **A sync function cannot be stopped once it has started.** When the chat stops while it runs, e.g. when ``chat_async(...)`` is cancelled on a timeout, or when another tool call of the response raises an exception, the chat waits for it to return before the error reaches your code, so that the function changes nothing after that


.. _llm-tools-errors-label:

Errors in Tool Calls
---------------------

When the LLM can correct a failed tool call, the chat is not stopped: the error is sent to the LLM as the result of the tool call, a JSON object with the kind of the error and its message, e.g. ``{"error": "ToolCallError", "message": "No order has the ID 'ORD-1010'"}``, and the LLM can call the tool again in the next round. The other kinds are ``UnknownTool``, ``InvalidToolArguments`` (arguments that are not valid JSON) and ``SchemaValidationError``, which a stand-in for the LLM in a test can check (see :doc:`../testing`). A tool function tells the LLM why a call failed by raising :class:`~contextgem.public.exceptions.ToolCallError`, e.g. for a record that does not exist. Any other exception that it raises is an error in the function, e.g. a bug, and stops the chat:

.. code-block:: python

   from contextgem import ToolCallError, register_tool

   @register_tool
   def get_order_status(order_id: str) -> str:
       """
       Returns the status of an order.

       :param order_id: The ID of the order, e.g. "ORD-123"
       """
       order = orders.get(order_id)  # e.g. a lookup in your database
       if order is None:
           # Sent to the LLM, which can call the tool again with another ID
           raise ToolCallError(f"No order has the ID {order_id!r}")
       return order.status

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - What happens
     - How it is handled
   * - The LLM calls a tool that does not exist
     - The LLM receives an error with the names of the available tools
   * - The LLM passes arguments that are not valid JSON, or that do not match the parameters of the tool or their constraints, e.g. with an argument that the tool does not have
     - The tool is not called, and the LLM receives the validation error
   * - The tool function raises ``ToolCallError``
     - The LLM receives the message of the exception
   * - The tool function raises another exception
     - The exception is raised from ``chat(...)`` as it is, with a note that names the tool. Its message is not sent to the LLM, no further requests are sent, and no fallback LLM is tried
   * - The LLM returns a tool call that cannot be processed, e.g. without the name of the tool or the ID of the call
     - No tool is called. This is handled as a failed request: a fallback LLM is tried, or :class:`~contextgem.public.exceptions.ModelAPIError` is raised
   * - The tool function returns a value other than a non-empty string
     - ``TypeError`` or ``ValueError`` is raised from ``chat(...)``
   * - The LLM still calls tools after ``tool_max_rounds`` rounds of tool calls
     - :class:`~contextgem.public.exceptions.LLMToolLoopLimitError` is raised from ``chat(...)``

``ModelAPIError`` and ``LLMToolLoopLimitError`` can be imported from ``contextgem``, and ``except ContextGemError`` catches either of them (:class:`~contextgem.public.exceptions.ContextGemError`).

When ``chat(...)`` raises an error, or is cancelled (e.g. on a timeout set by the calling code), the requests completed before that are still counted in the usage and cost of the LLM.

.. note::
   The message of a ``ToolCallError`` is sent to the LLM unchanged, in the result of the tool call: write it for the LLM, and keep out of it anything that the LLM should not receive. The message of any other exception is not sent.


.. _llm-tools-fallback-label:

Tools and Fallback LLMs
------------------------

An LLM with tools can have fallback LLMs (see :ref:`llm-fallback-llms-label`). Each fallback LLM must have the same tools as the primary LLM, in any order, the same ``tool_choice`` and ``parallel_tool_calls``, and the same support for tool calls, as detected by ``litellm`` with ``litellm.supports_function_calling()`` or set with ``supports_tools`` (see :ref:`llm-capabilities-label`). This is checked when the fallback LLMs are set. Before any request of a chat is sent, it is also checked that each fallback LLM with ``parallel_tool_calls`` set supports parallel tool calls.

A fallback LLM takes over when a request to the current LLM fails, at any point of the chat, or when the current LLM returns an empty response also after the request was sent again ``max_retries_invalid_data`` times. A request with an empty response is sent again with the messages that it had, i.e. with the results of the tool calls made before it: the tools are not called again for it. The fallback LLM starts the chat over: it is sent the prompt, without the tool calls made by the LLM that failed and without their results.

.. warning::
   If an LLM fails after it has called tools, the fallback LLM may call the same tools again, i.e. a tool can be called more than once in a single ``chat(...)`` call. Make sure that the tools that change something (e.g. send a message or create a record) can be safely called again with the same arguments.

A fallback LLM is not tried when the chat is stopped for a reason other than a failure of the LLM, i.e. when a tool function raises an exception other than ``ToolCallError`` or returns an invalid value, or when ``tool_max_rounds`` is reached (see :ref:`llm-tools-errors-label`).

An empty response is handled as a failure of the LLM: the request is sent again, up to ``max_retries_invalid_data`` times (3 by default), then the next fallback LLM is tried, and ``ModelAPIError`` is raised if there is none left to try. A response cut off at the max output tokens is returned as it is, with a warning logged (see :ref:`llm-max-output-tokens-label`). A refused response with a text is returned as it is, with a warning logged, while a refused response without a text, or a request that the provider blocks, is handled as an empty response, and raises ``ModelRefusalError`` if no fallback LLM is left to try (see :ref:`llm-refusals-label`).
