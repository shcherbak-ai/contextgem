# Changelog

All notable changes to ContextGem will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/), with the following additional categories:

- **Refactor**: Code reorganization that doesn't change functionality but improves structure or maintainability

## [Unreleased]

### Added

- Decision models of Google Gemini (`gemini/gemini-decision-1`), of Vercel AI Gateway (`vercel_ai_gateway/`) and of a LiteLLM proxy (`litellm_proxy/`) are supported (see "Supported Providers and Models" of the decision models page).
- Aspects and concepts have a read-only property `is_processed`, which tells an extraction that found nothing (`True`, without extracted items) from one that failed with `raise_exception_on_extraction_error=False` (`False`). It is also `False` for the concepts and sub-aspects of an aspect in which nothing was found, as no model is asked about them.
- `extract_concepts_from_aspect()` accepts a sub-aspect as `aspect`: its concepts, or those selected with `from_concepts`, are extracted from its own paragraphs, e.g. to extract again only a concept whose request failed. A call for an aspect that would extract an already extracted concept of a sub-aspect again raises `ValueError` before its first request, unless `overwrite_existing=True` is set.
- The extraction methods take `skip_processed=True`, which extracts only the aspects and concepts that are not processed yet and leaves the others as they are, e.g. to complete an extraction that failed half way without paying for all of it again. It cannot be set together with `overwrite_existing=True`.
- Each concept has the read-only properties `value`, the value of its first extracted item or `None` if there is none, and `values`, the values of all its items. For a `LabelConcept`, the value of an item is the list of its labels.
- The errors of a failed run (`ContextGemError` and its subclasses) have the attributes `model`, the model that the error is for, and `failed_aspects` and `failed_concepts`, the names of the aspects or concepts of the failed call, so that code no longer has to read them from the message or the note.
- Serialized data (`to_dict()`, `to_json()`, `to_disk()`) has the version of ContextGem that wrote it, under the `__version__` key at its top level. When data that another version wrote does not load, the error has a note that names both versions. If you validate serialized data against a schema of your own, or compare it between versions, allow for the key.

### Changed

- Upgraded pinned dependency versions: `litellm==1.113.5`, `openai==3.69.1`, `genai-prices==0.3.0`. With `auto_pricing_refresh=True`, the pricing data is now fetched from `genai-prices.pydantic.dev`, no longer from `raw.githubusercontent.com`: allow the new host if your application restricts its outbound connections.
- The `docling` extra now requires docling-core 2.110.0 or later, which reads the Docling documents that the current Docling saves. With an older docling-core, `Document.from_docling()` raises `ImportError`: upgrade it, e.g. with `uv add "contextgem[docling]"`.
- With a decision model of Ollama (`ollama/` or `ollama_chat/`), `OLLAMA_API_BASE` no longer has to be set next to `api_base`: this `litellm` looks up the model at the address of `api_base`.
- With `auto_pricing=True`, the input tokens that a decision model reads from the cache are priced at their own price where `genai-prices` has one, e.g. for `openai/gpt-6-luna`, not at the price of the other input tokens.
- A `JsonObjectConcept` structure with a class in a union, in a mapping or in a list inside another type, e.g. `Person | Company`, `list[Person | None]` or `dict[str, list[Person]]`, is rejected with `ValueError` when the concept is created. It was accepted, but the concept could not be serialized ("Unsupported type hint") and its extracted items were not validated against the class. Use a class as the type of a field or in `list[Person]`, e.g. with a field for each class.
- A `JsonObjectConcept` structure with a `Literal` of the members of a `str` or `int` enum, e.g. `Literal[Color.RED]`, is rejected with `ValueError` when the concept is created: no extracted value was valid for it. List the values themselves, e.g. `Literal["red"]`.
- `from_dict()`, `from_json()` and `from_disk()` raise `ValueError` for data with a key that starts with an underscore and is not a private attribute of the class, e.g. `__dict__`. Such a key was set on the instance without validation and could replace its fields or methods.
- With `overwrite_existing=True`, an extraction method removes what was extracted before for everything it is to extract, before its first request: an aspect or a concept whose call then fails, or whose aspect has no paragraphs any more, no longer keeps its earlier items. Extracting aspects again also removes the items of their sub-aspects and of their concepts: extract the concepts again with `extract_concepts_from_aspect()` or `extract_all()`.
- The error messages and log lines of failed requests no longer include the response of the model, which could contain text of your document, and are cut at 1,000 characters. The whole error of `litellm` is in `original_error` of the exception.
- ContextGem no longer hides the deprecation warnings of `pydantic` for the whole process: this `litellm` causes none. Those on your own `pydantic` models, which were hidden too, are shown again.
- With `from_concepts`, `extract_concepts_from_aspect()` extracts only the concepts listed. It also extracted all the concepts of the sub-aspects of the aspect, so that a second call for other concepts raised `ValueError`, and `overwrite_existing=True` extracted them again. To have the concepts of the sub-aspects extracted, call it without `from_concepts`, or with the sub-aspect as `aspect`.
- The error for aspects or concepts in `from_aspects` or `from_concepts` that are not assigned to the document or the aspect names them and says how to get the assigned ones. The log line for an answer of an LLM with an invalid ID, e.g. of a reference paragraph, has the ID, the aspect or concept it was returned for, and the valid IDs.
- The errors for a wrong value of `aspect`, `from_aspects` or `from_concepts` name the parameter and say what is wrong: a value that is not a list, an empty list, an item of another type, or a sub-aspect or a concept of another aspect, with where it is extracted. An `aspect` that is not an aspect raises `TypeError`. It raised `AttributeError`.
- The `ModelAPIError` of an extraction has a note that names the aspects or concepts of the failed request, e.g. `Failed concepts: ['Location', 'Amount']`, which Python prints in a traceback, and the warning logged instead with `raise_exception_on_extraction_error=False` names them too. The `ValueError` for a prompt that exceeds the context window of an LLM has the same note. The messages of the errors are unchanged.
- The message of the `ModelExtractionError` of an LLM, and the warning logged instead of it, end with the model and what is wrong with its last answer, e.g. ``LLM `openai/gpt-6-luna` returned invalid data: LLM returned no entry for the concepts ['Amount']``, as for a decision model. They have no values of the answer except an ID that is not valid. Code that matches the exact end of the old message has to be changed.
- A list of a document that is changed in place, e.g. with `document.images.append(image)` or `document.paragraphs[0] = paragraph`, is validated when the document is next extracted from, serialized or cloned: `ValueError` names the list and says what is wrong, e.g. an image that is in it twice or a paragraph whose text is not in `raw_text`. Such a list was sent to the model, and the document was saved but could not be loaded. The same applies to the aspects and concepts of a document, an aspect or a pipeline, and to the sentences of a paragraph. An aspect or a concept that is put in two lists of a document in place, e.g. a sub-aspect in two aspects, is rejected too: add it with `add_aspects()` or `add_concepts()`, which add a copy of it. Any other change that leaves the list valid works as before.
- The errors for an image that a document has twice and for paragraphs that are not in the order of the text give the indexes of the images or paragraphs, and the error for assigning `raw_text` or `paragraphs` again says to create a new `Document`.
- `import contextgem` no longer imports LiteLLM, which is now imported when the first model is created: the import takes a fraction of the time and memory, and the first model takes a few seconds longer to create. LiteLLM also loads the `.env` file of a project when it is imported: if your code reads the variables of that file before it creates a model, load the file yourself, e.g. with `uv run --env-file .env`.
- The error for the name of an aspect or a concept that is not found, e.g. of `get_concept_by_name()`, lists the names, which are case-sensitive, and the error for aspects or concepts with the same name or description says which they are.

### Fixed

- A `JsonObjectConcept` whose structure has a union of several types, e.g. `str | int | float`, keeps the order of the types when it is serialized. They were saved sorted by name, so that a concept that was saved and loaded listed them in another order in its prompt, i.e. sent another request, than the one it was saved from. Data saved by an earlier version loads as before, in the sorted order.
- With `strict_structured_output=True`, an answer of an LLM that is JSON but not the object of the response format, e.g. the array of the answers without the object around it, is no longer reported as an output that is not JSON: the logged error says that it does not match the answer format.
- The errors logged on an answer of an LLM that cannot be used no longer give a key of the answer that is not the name of a field, e.g. a key of a mapping in a `JsonObjectConcept`, which can hold text of the document as its values can: `*` is logged in its place.
- `from_dict()`, `from_json()` and `from_disk()` raise `ValueError` or `TypeError` for any data that is not valid, as documented. Data with a value of another kind, or without a key, raised the `AttributeError` or `KeyError` of the code that read it, and an object of a class that the installed version does not have raised `RuntimeError`: it now raises `TypeError`, which names the class.
- `to_disk()` no longer empties an existing file when the instance cannot be written, e.g. with a string that UTF-8 cannot encode: the file is left as it was.
- `remove_aspects_by_names()` and `remove_concepts_by_names()` no longer remove the aspects or concepts named before a name that is not found: the error leaves them all in place.
- `DocumentModelGroup.group_update_output_language()` now also updates the fallback LLMs of the LLMs of the group, for which it raised `ValueError`, and leaves the group as it was when the language is not valid.
- A model used in several threads at the same time, e.g. with its sync methods in a thread pool, no longer fails with `RuntimeError` ("... is bound to a different event loop") or waits forever when two threads record the results of their calls at the same moment.
- In a chat with tools, a parameter typed as `Optional` without a default value is now `None` when the LLM leaves it out, which stopped the chat with `TypeError`, or passes null for it, which was rejected, also in a `TypedDict`. An argument that the tool does not have, and a number that is not finite (`NaN`), are reported to the LLM as invalid arguments, where the first stopped the chat with `TypeError`. A call without any arguments is a call of a tool without parameters.
- `Document.from_docling()` lists the header of each column in the header paragraph of a table. It left out a header whose text equals that of the column before it, as it does for a header that spans several columns.
- When the extraction of the sub-aspects of one aspect fails, the sub-aspects that were extracted for the other aspects are kept, as the aspects themselves are. They were left without their items.
- A document with images only is created with `pre_segment_sentences=True`, and a multimodal concept with references to sentences is extracted from it without references, with a warning, as one with references to paragraphs is. Both raised `RuntimeError`.
- A `JsonObjectConcept` structure with a list type hint of a `JsonObjectClassStruct` class (`list[Person]`) whose fields have classes of their own, e.g. a dataclass, is converted as `[Person]` is. Each valid item was rejected, so that the extraction failed, and the concept could not be serialized ("Unsupported type hint").
- A `JsonObjectConcept` structure whose field names differ only by the whitespace around them, e.g. `"total"` and `"total "`, is rejected: it silently lost one of the fields. A field of a nested object without a name is rejected too, as one of the structure itself is.
- A paragraph of replacement characters only (U+FFFD), which a broken encoding leaves, is one sentence: the sentence segmentation of the whole document failed with `AssertionError`. With `paragraph_segmentation_mode="sat"`, the paragraphs of invisible characters only are left out, as with `"newlines"`: a text that ended in one was rejected ("raw_text cannot be empty").
- A sync method called where an event loop is running, e.g. `chat()` in a notebook or in an async web handler, runs with the context variables of the calling code (`contextvars`), as it does elsewhere: the tool functions of a chat saw none of them.
- With `use_concurrency=True`, the fallback decision model of a decision model that refused to answer on several aspects of a call is sent one request for each paragraph refused, with the questions of these aspects, as without concurrency. It was sent a request for each aspect on each of these paragraphs.
- `extract_all()` raises the error for a concept of the document that has already been processed, or that is extracted from images in a document without images, before any request is sent. It raised it after the requests for the aspects.
- In a chat with tools, a tool call whose arguments are not a JSON object, e.g. cut off, is kept in the conversation with an empty object as its arguments. The LLM still receives the error for the call. Kept as they were, the arguments made the next request fail with providers that read them, e.g. Anthropic and Google Gemini, in the same turn and in the later turns of a chat session.
- The extraction prompts no longer contradict their own answer format in three places: for aspects with references to sentences and without justifications, an aspect without paragraphs gets an empty `paragraphs` array (the prompt named `paragraph_ids`); for aspects with justifications, the checklist given to reasoning models names the `paragraphs` objects (it named `paragraph_ids`); and the value of a `LabelConcept` is described as the object with `labels` that the answer format asks for (it was called a list).
- A `JsonObjectConcept` with a `Literal` of a string with a bracket and a `|`, e.g. `"x] | y"`, or of a number that Python writes with an exponent, e.g. `1e-05`, is restored from its serialized data with the same values. They were changed, so that the restored concept rejected correct answers.
- `create_image()` takes a photo saved as MPO, as phones and cameras save some `.jpg` files, as a JPEG image. It raised `ValueError` ("Unsupported image format: MPO").
- `create_image()` takes a PIL image in a mode that PNG cannot hold, e.g. CMYK, and converts it to RGB, or to a mode with an alpha channel if it has one. It raised `OSError`. For a mode whose values have no defined range from black to white, e.g. `F`, it raises `ValueError`, which says how to convert the image.
- An `Image` created with the MIME type `image/jpg` has the registered one, `image/jpeg`, which is also what is sent to the LLM.
- In a chat with tools, the items of a parameter typed as a tuple of a fixed length, e.g. `tuple[int, str]`, are checked by their position, and the LLM receives the error. Only the length was checked.
- In a chat with tools, a parameter typed `int` receives an `int` when the LLM writes the number as `3.0`, also inside a collection or a `TypedDict`. The tool received a float.
- `Document.from_docling()` converts the texts, tables and pictures that a Docling document has under a form or a key-value region, after its fields. They were left out.
- `Document.from_docling()` gives the form fields in a table cell, e.g. of a DocLang file, with each value after its key and without the number of the field, as elsewhere. The key-value pairs of a form in a cell were left out.
- Each paragraph that `Document.from_docling()` makes of a table has its own list of pages and bounding boxes in its custom data. The rows shared one, so that a change to that of one row changed all of them.
- `Document.from_docling()` no longer fails with `SystemError` with Pillow 11.3 on a picture whose bounding box has no width or height. The picture is left out, as one without image data is.
- The sentences of a local SaT model (`sat_model_id` with a path) depend on the name of its folder, not on the rest of the path: a path with "sm" in it, e.g. in a user name, changed how readily a text was split. Give the folder the name of the model, e.g. `models/sat-3l-sm`.
- `from_aspects` and `from_concepts` work with the objects that you added to the document, which holds copies of them, also once the document's own are extracted, and with a copy or an object created again with the same parameters: the document's own aspects and concepts with the same definition are extracted and returned, and the object passed is left as it is. The object passed received the items, and the document's own stayed empty. Read the items from the returned instances or from the document.
- After aspects or concepts are assigned to a document that was already extracted from, added to it or removed from it, the references of the extracted items are still the document's own paragraphs and sentences. They were equal copies until the next extraction, which a change to a paragraph, e.g. of its `custom_data`, did not reach.
- With a warning filter that makes `UnknownPricesWarning` an error, the usage of each request is recorded once. The usage of a request was counted twice for a call whose content is sent in parts, and that of most requests was lost with `use_concurrency=True`.
- A document created with aspects or concepts that were extracted before, and with their paragraphs, has its own paragraphs and sentences as the references of the extracted items, as a document restored with `from_dict()` has. They were equal copies until the next extraction.
- Extractions that overlap, e.g. in several threads or tasks, no longer remove or change the warning filters of your application. The warnings that `litellm` causes in `pydantic` and `httpx` are hidden for the whole process once ContextGem is imported, also on your own `pydantic` models, and no longer make `chat_async()` fail where all warnings are errors.
- A decision model with `auto_pricing=True` and `auto_pricing_refresh=True` is rejected with `ValueError` when the refreshed pricing data has only the chat prices of its model, as it is without the refresh. It was created, and its costs were calculated with these prices.
- `extract_concepts_from_aspect()` works with an aspect that has the same definition as the document's own, e.g. the object that you added to the document, which holds a copy of it: the concepts of the document's own aspect are extracted and returned. The object passed received the items, and the document's own aspect stayed without them. An aspect that is defined as none of the document's is raises `ValueError`, and so does one that is not the document's own and is defined as several of them are, e.g. a sub-aspect added to two aspects: get the document's own with `get_aspect_by_name()`.
- The costs of a decision model with `auto_pricing=True` are no longer calculated with the chat prices of a model of the same name when the pricing data gets them after the model is created, e.g. as another model refreshes it. The costs of these requests are not counted, and an `UnknownPricesWarning` says so: set `pricing_details` for such a model.
- With a warning filter that makes `UnknownPricesWarning` an error, a rejected assignment of a model without prices leaves the model with its prices. The costs of the next calls were looked up for the rejected model and stayed at zero.
- `create_image()` takes an image opened from a JPEG file that was given an alpha channel or a palette, e.g. with `putalpha()`, and saves it as PNG. It raised `OSError`.
- `create_image()` saves a photo opened with `PIL.Image.open()` upright, as the orientation in its EXIF data says, e.g. a portrait photo of a phone. It was sent lying on its side. For an image that you derive from a photo, e.g. with `resize()`, apply `PIL.ImageOps.exif_transpose()` to the photo first.
- In a chat with tools, the LLM receives the error for an argument with a number too large to be checked against `multiple_of`, or with a value nested too deeply in a `set`. The chat failed with `ModelAPIError`.
- An LLM keeps its tools when a value assigned to one of its parameters is rejected because `ContextGemWarning` is made an error. After a rejected assignment to `tools`, a chat sent the rejected tools.
- The answers of a fallback decision model on the paragraphs that a decision model refused to answer on are now used also when it refuses to answer about another aspect on all of them. It was asked again up to `max_retries_invalid_data` times, and then all its answers were dropped, which left these paragraphs out of each aspect.
- `add_aspects()`, `add_concepts()` and the methods that remove aspects or concepts leave the other aspects and concepts of a document, an aspect or a pipeline as the same objects, so that one that you hold has what is extracted for it later, and the sub-aspects of an aspect stay the same objects when they are extracted. They were replaced by copies.
- When the paragraphs that a decision model refused to answer on exceed the context window of a fallback LLM, the next fallback model is now asked about them, as when a call fails, where `ValueError` stopped the extraction. If no other fallback model is left, the answers on the other paragraphs are kept, and a warning names the paragraphs left out.
- `extract_concepts_from_aspect()` returns the concepts of a sub-aspect unprocessed, without a request, when nothing was found in the document for the aspect it belongs to. It raised `ValueError`, so that a loop over the sub-aspects of all aspects failed on a document that lacks a section.
- A failed request is sent again after the time that the provider asks for with the `Retry-After` header, e.g. on a rate limit, instead of after a few seconds. If this is more than 60 seconds, the request is not retried: the next fallback model is tried, or the error is raised, with a note on its `original_error` that says how long the provider asks to wait.
- The callbacks registered with LiteLLM, e.g. for tracing, now run also for the sync methods, which wait for them up to 5 seconds before they return. The sync methods also no longer leave each request and response in memory until the program exits.

## [1.7.0] - 2026-12-01

### Added

- `DocumentLLM(strict_structured_output=True)` sends the JSON schema of each extraction of aspects and concepts as a strict response format, so that the provider returns JSON that matches it. It is off by default, and needs a model whose provider supports strict JSON schemas. ContextGem still checks each answer, and never drops the schema from a request: with it, a request raises `ValueError` while `litellm.drop_params` is `True`. JSON object concepts with arbitrary keys, e.g. `dict[str, str]`, cannot be extracted with it. See "Strict Structured Output" in the documentation.
- Decision models of Ollama and LM Studio can be used with the prefixes of their LLMs, `ollama/` or `ollama_chat/` and `lm_studio/`, e.g. `ollama/nimble`. `strands_decider/` still works. With `ollama/` and `ollama_chat/`, if Ollama is not at its default address, set `OLLAMA_API_BASE` to its address too (see "Local Decision Models" of the decision models page).
- Decision models of Parallel (`parallel_ai/`), Nace (`nace/`), EU Jev (`eu_jev/`) and EmpirioLabs (`empiriolabs/`) are supported (see "Supported Providers and Models" of the decision models page).

### Changed

- Upgraded pinned dependency versions: `litellm==1.110.3`, `openai==3.58.0`, `genai-prices==0.2.5`.
- An answer of a decision model without the probability of an option offered is now an invalid response, which is retried (`max_retries_invalid_data`): this `litellm` no longer fills in a missing probability with zero.
- The message of `ModelExtractionError` for a decision model now also names the model, the aspect or concept, and what is wrong with the response, e.g. the options without a probability, which was only logged.
- The error on `auto_pricing=True` for a local or self-hosted model now names the model, and the error on the identifier of a decision model without a provider or a model name links to the providers of decision models.

## [1.6.0] - 2026-11-21

### Added

- `Document.from_docling()` supports calendar files (iCalendar, `.ics`), which Docling reads from 2.148.0: the calendar is the title, and each event or to-do is a heading with its times, place, organizer, status and description as paragraphs, and its attendees and reminders as lists.

### Changed

- Upgraded pinned dependency versions: `litellm==1.108.8`, `openai==3.51.0`, `genai-prices==0.2.3`. ContextGem now requires openai 3: code of your own that uses the OpenAI SDK in the same environment must work with it. This `litellm` no longer holds installs on `filelock` 3, whose known vulnerabilities are fixed in `filelock` 4.
- Decision models of Azure OpenAI (`azure/<deployment_name>`), Fireworks AI, Databricks, Bespoke and Laya are supported, which this `litellm` serves through its Decisions API (see "Supported Providers and Models" of the decision models page).
- In a stand-in for `litellm.acompletion` in your tests, mock the refusal of an OpenAI model with `refusal` on the message, instead of `provider_specific_fields={"refusal": ...}`: this `litellm` keeps the refusal field of OpenAI there, where ContextGem now reads it.
- The `docling` extra now requires Docling 2.148.0 or later, which reads calendar files, and docling-core 2.106.0 or later, whose formatted text keeps the whitespace between its parts.
- `Document.from_docling()` gives the state of a checkbox as Markdown does, with a box before its text: `[x] Express delivery`, `I agree to the terms: [x]` and `Options: [x] Tea [ ] Coffee`, instead of `checked` and `unchecked` after it. The additional context of the paragraph of a checkbox is `Checkbox`, without its state. A checkbox in a line of formatted text, which lost its state, now has its box too.

### Fixed

- `Document.from_docling()` joins the parts of formatted text as Docling gives them, with their own whitespace, e.g. a word with a subscript or a superscript in it, which got a space inside it: `H2O` and `x2` instead of `H 2 O` and `x 2`. A Docling document saved with Docling before 2.147.0 has a space between all the parts of its formatted text, also before punctuation, e.g. `Ltd .`: convert the file again with a current Docling. Formatted text of Docling's VLM pipeline, from DocTags, has no whitespace between its parts, so the words around a formatted part run together (see "What the Document Is Made Of" of the Docling page).
- `Document.from_docling()` keeps all the text of a form field, as a DocLang file can have it: a key or a value with formatted text, e.g. a word in bold or a link, the state of a checkbox in it, and a form field inside the value of another one, which becomes a paragraph of its own after it. Such text was left out, e.g. `I agree to the terms` instead of `I agree to the terms: [x]`, and a field whose key and value were both formatted had no paragraph.

## [1.5.1] - 2026-11-09

### Changed

- Upgraded pinned dependency versions: `litellm==1.105.7`, `genai-prices==0.2.1`. `openai` remains pinned to `2.54.0`, the latest version supported by `litellm`. With the prices of more models in `genai-prices`, `auto_pricing=True` now calculates the costs of e.g. `typesafe/jev-1.14.0` and `perplexity/pplx-decider-v1.2`, which stayed at zero with a warning.
- The `docling` extra now requires Docling 2.144.0 or later, which reads HTML blocks in Markdown files correctly again: `Document.from_docling()` gives their text, e.g. a paragraph for each row of an HTML table, instead of one paragraph of HTML markup (see "Known issues" of 1.2.1).

## [1.5.0] - 2026-10-28

### Added

- `output_language` of `DocumentLLM` and `DocumentModelGroup` now takes a BCP 47 language tag of any language, with its script or region where they matter, e.g. `"ja"`, `"zh-Hant"` or `"pt-BR"`, besides `"en"` and `"adapt"`: string values are translated into that language and justifications are written in it, whatever the languages of the document, and the default system message tells the LLM to answer in it. It took `"en"` or `"adapt"` only, so the output of a document in several languages could be in English or in the language that appears most often in it. The tag is stored in its standard form, e.g. `"zh-TW"` for `"zh_tw"` and `"en-GB"` for `"en-uk"`, and a value that is not a tag of a language raises `ValueError`, with the tag that a language name or a region code likely stands for, e.g. `"ja"` for `"Japanese"` or `"jp"`. The prompts of `"en"` and `"adapt"` are unchanged. See [Choosing the output language](https://contextgem.shcherbak.ai/llms/llm_config/#choosing-the-output-language).
- New dependency: `langcodes`, with its `data` extra (`language-data` and `marisa-trie`), which validates the tags and gives the names of their languages in the prompts.

## [1.4.1] - 2026-10-26

### Fixed

- A sync method, e.g. `extract_all()` or `chat()`, now closes the connections that it opened to the API of the model before it returns. A sync method runs in an event loop of its own, and the HTTP clients that `litellm` keeps for each event loop stayed open with their connections after the method returned, for ten minutes or more, often until the program exited, when Python reported them as unclosed sockets and transports if its warnings were shown, e.g. with `-W default`. A program that called sync methods one after another kept a connection open for each call. The clients given to `litellm`, e.g. `litellm.aclient_session`, are left open. The async methods are not affected.

## [1.4.0] - 2026-10-26

### Added

- Added `ToolCallError`, which can be imported from `contextgem`: the exception that a tool function raises to tell the LLM why a call failed, e.g. that no record has the ID that the LLM passed. Its message is sent to the LLM as the result of the tool call, and the LLM can call the tool again (see "Changed"). See [Errors in tool calls](https://contextgem.shcherbak.ai/llms/chat_with_tools/#errors-in-tool-calls).

### Changed

- An exception that a tool function raises, other than `ToolCallError`, now stops the chat: it is raised from `chat()` and `chat_async()` as it is, with a note that names the tool, no further requests are sent, and no fallback LLM is tried. Its message was sent to the LLM, as the result of the tool call, and the chat went on, so that a bug in a tool, e.g. an error of a database, went unnoticed but in the answer, and its message, which can hold anything, reached the LLM. To send an error to the LLM, raise `ToolCallError` with a message written for it, e.g. `raise ToolCallError(f"No order has the ID {order_id!r}")`, where the function raised another exception for the LLM. The result of the tool call that the LLM receives for it has `"error": "ToolCallError"`, where it had `"error": "ToolExecutionError"`: change a stand-in for the LLM in your tests that checks it.
- A sync tool function now runs in a worker thread, as `asyncio.to_thread()` runs it, where it ran in the event loop of the chat and blocked it: in `chat_async()`, the other tasks of the event loop of your code now run while it does, and with `parallel_tool_calls=True`, the sync tool calls of a response now run at the same time, where they ran one after another. No event loop runs in its thread, so that it can use a library that refuses to run where one is running, e.g. the ORM of Django, which raised `SynchronousOnlyOperation` in a tool. The function no longer runs in the thread of the code that calls `chat()`: it does not see what that code keeps for its thread, e.g. an open database transaction, while it gets its context variables. A function that changes state that parallel tool calls share must be thread-safe. See [Sync and async tool functions](https://contextgem.shcherbak.ai/llms/chat_with_tools/#sync-and-async-tool-functions).
- A message sent on a `ChatSession` while it answers another, e.g. from another task with `asyncio.gather()` or from another thread, now raises `ValueError`, before any request is sent. Such turns were answered at the same time: the turn sent second was also sent the message of the first, which had no answer yet, the history kept the two messages one after the other and then the two answers, and the tool calls of one turn were lost, or kept in the history with the answer of the other. Where two messages of a conversation can come at once, e.g. in a server, wait for the answer to one before sending the next, e.g. with a lock for each session: an `asyncio.Lock` where the messages come from the tasks of one event loop, a `threading.Lock` where they come from threads.

### Fixed

- The description of a tool no longer splits a first sentence that goes on in the next line of the docstring: the first line was taken as the summary and the rest as the description, which were joined with a blank line, so that the LLM was sent e.g. `Looks up an order: its status and\n\ndelivery date.`. The first paragraph is now kept together. Only the tool descriptions of such docstrings change.
- `register_tool()` now raises `TypeError` for a bound method or a `functools.partial`, which cannot be registered, with what to do instead: a function that uses the object, e.g. a closure. A bound method raised `AttributeError` (`'method' object has no attribute '__contextgem_tool__'`), and a partial an error on its parameters or on the name of the tool.

## [1.3.0] - 2026-10-25

### Added

- Added `ModelRefusalError`, a subclass of `ModelExtractionError`, raised when the last model tried, or its provider, declines to answer, after its retries and the fallback models: the refusal of a model (e.g. OpenAI's `refusal` field, or a refused answer of a decision model), an answer stopped with the `content_filter` finish reason (e.g. the refusal of a Claude model, the safety filters of Gemini and Azure OpenAI, or the guardrails of Amazon Bedrock), or a request or an answer that the provider blocks. Its message names the model and what declined to answer, never the answer or the text of the document. See [Refusals](https://contextgem.shcherbak.ai/llms/llm_config/#refusals).
- Added `max_retries_invalid_data` to `DocumentDecisionModel`: how many times a call whose response cannot be used, or that the model or its provider declines to answer, is made again, as for an LLM (see "Changed").
- Added `supports_vision`, `supports_reasoning`, `supports_tools` and `supports_parallel_tool_calls` to `DocumentLLM`, which declare a capability of the model where the detection of `litellm` is wrong for it, e.g. for a local model: `None` by default, i.e. detected with `litellm.supports_vision()`, `litellm.supports_reasoning()`, `litellm.supports_function_calling()` and `litellm.supports_parallel_function_calling()`, as before. They replace the private attributes `_supports_vision`, `_supports_reasoning`, `_supports_tools` and `_supports_parallel_tool_calls`, which the documentation and the messages told you to set (see "Changed"). The messages on a capability that an LLM lacks name the function of `litellm` that it was detected with, or the parameter if it is set to `False`. See [Explicit capability declaration](https://contextgem.shcherbak.ai/llms/llm_config/#explicit-capability-declaration).
- Added `UnknownPricesWarning`, a subclass of `ContextGemWarning` that can be imported from `contextgem`: the category of the warning on a model with `auto_pricing=True` that `genai-prices` has no prices for, whose costs stay at zero. A warning filter on it, `warnings.filterwarnings("error", category=UnknownPricesWarning)`, makes such a model raise where it is created, e.g. for a budget of your own. See [Stopping a model whose prices are unknown](https://contextgem.shcherbak.ai/llms/llm_config/#stopping-a-model-whose-prices-are-unknown).
- A `ContextGemWarning` is now issued when `reasoning_effort` is set for an LLM that does not send it: for a model that does not support reasoning, as detected or set with `supports_reasoning`, and for a model whose parameters `litellm` does not list it among. The parameter was left out of the requests without a word.
- [Before you build on ContextGem](https://contextgem.shcherbak.ai/before_you_build/), a new page of the documentation: what ContextGem already does that is easy to build again, or to get wrong, when you build on it, or when a coding agent does, each with a link to the page that describes it. The summary of `llms.txt` points to it first. The page on optimizing for cost now says what each request to an LLM sends.
- The documentation now says that a document holds copies of the aspects and concepts given to it, which extraction parameters put aspects and concepts in the same request, where the log goes (standard output, not the root logger) and that the loggers of `litellm` log the prompts at the `DEBUG` level, that the call history of a model keeps the prompts until `reset_usage_and_cost()`, how to stub an empty answer, a refusal and a blocked request in a test, with a stand-in that builds its responses with `litellm.mock_completion` and sends no request whatever it is given, and which download the counting of the input tokens can make.
- [Testing without API calls](https://contextgem.shcherbak.ai/testing/), a new page of the documentation: `litellm.acompletion` and `litellm.adecisions`, which ContextGem looks up at each request, are the supported points for replacing the requests to the models in your tests, with examples of a stand-in for an LLM and for a decision model.
- The docstring of each public class now names all its public attributes and properties, the inherited ones included, e.g. `custom_data`, where your own data goes, such as an ID of your own for a paragraph, and `unique_id`. The docstrings of `Paragraph` and `Sentence` say that the references of aspects and extracted items are the document's own paragraphs and sentences. A docstring that shows a usage example now gives the address of the API page that shows it, as the installed package has no usage examples.
- The docstring of the package, the description on PyPI and the project URLs now point to [llms.txt](https://contextgem.shcherbak.ai/llms.txt), the index of the documentation for coding agents and LLMs, with a Markdown copy of each page. The docstring of the package says that the documentation describes the latest release, and the docstrings the installed version.

### Changed

- The prompts of LLMs list the paragraphs of a document, and their sentences, more compactly: a paragraph on one line, `<paragraph id="P0">text</paragraph>`, with its additional context in an `<additional_context>` element before the text, where a paragraph took several lines with its ID given twice. With sentence-level references (`reference_depth="sentences"`), each sentence of a paragraph is on a line of its own, `<sentence id="P0-S0">text</sentence>`, within the `<paragraph>` element. On the evaluation cases, this cut the input tokens of a run by 10% to 42%, most on documents of many short paragraphs such as table rows, with no measured loss of quality, and halved the retries for invalid data. The prompts of aspects, and of concepts with references, change, as does one line of the instructions of every extraction prompt.
- A refusal of a model or of its provider is now told apart from invalid data: its answer is not used, also if it is valid JSON, each refusal is logged as one, and `ModelRefusalError` is raised when the last model tried still declines to answer after its retries, where an LLM's refusal was reported as invalid JSON. As before, a refused answer of an LLM is requested again up to `max_retries_invalid_data` times and then sent to the fallback models, as the verdict of a model or of a content filter can differ on another request.
- A request that the provider blocks for its content, or whose answer it blocks, which `litellm` raises as `ContentPolicyViolationError` for both (e.g. Vertex AI and Anthropic for a blocked answer), is now a refusal: it is requested again up to `max_retries_invalid_data` times, as another refusal is, where it was not sent again to the same model, then sent to the fallback models, and raises `ModelRefusalError` instead of `ModelAPIError` if none of them answers, with the error of `litellm` as its `original_error`. To handle such a request, catch `ModelRefusalError` (or `ModelExtractionError`, its base) where you caught `ModelAPIError`. Set `max_retries_invalid_data=0` to send it to each model once.
- A decision model now asks again for a response that cannot be used, e.g. an answer without valid probabilities, and after a refusal of the model or of its provider, up to its new `max_retries_invalid_data` times (3 by default, as for an LLM), before the fallback models are tried, where it was asked once. Only the requests whose answers cannot be used are sent again, with those that were not sent after them: e.g. for an aspect, the requests on the paragraphs that were answered are not. A refused answer on some of the paragraphs of an aspect is accepted as before, and not asked for again of the model itself (see the next entry). A model that gives the same answers to the same request gains nothing from the retries, which then only add requests: set `max_retries_invalid_data=0` for it, which also keeps the requests of earlier versions. See [Errors](https://contextgem.shcherbak.ai/decision_models/decision_models/#errors).
- The paragraphs, and the sentences, that a decision model refuses to answer on for an aspect while it answers on the others, which are left out of the aspect, are now sent to its fallback models, if it has any, where none of them was asked. In their order, each extracts the aspect from a document of what is still undecided, with its own retries, and its decisions on it are added to the aspect, in the order of the document: an item of a fallback LLM has no probabilities. What a fallback decision model refuses to answer on in turn goes to the next fallback model, and a fallback model that fails decides nothing. What none of them decides is left out, as before, and the warning on it names only that. See [Errors](https://contextgem.shcherbak.ai/decision_models/decision_models/#errors).
- A refused answer of a decision model to a question of a concept, or to the question of an aspect on every paragraph, now raises `ModelRefusalError` instead of `ModelExtractionError` when the retries and the fallback models are used up. `litellm` also gives a refused answer for a question that a decision model leaves unanswered, or answers with an answer of another kind.
- A failed request whose error has no HTTP status code is no longer retried as a transient error, unless it is a `TimeoutError` or a `ConnectionError` of Python: the next fallback model is tried, and `ModelAPIError` is raised if none is left, with the error as its `original_error`. `litellm` gives a status code to each error of a request, also to one that it cannot classify (`APIConnectionError`), i.e. such an error comes from elsewhere, e.g. from a stand-in for `litellm.acompletion` or `litellm.adecisions` in a test, and would fail again in the same way: retrying it only delayed the error.
- The messages on an extraction that fails for an answer of an LLM that cannot be used now say that the LLM returned invalid data, not invalid JSON: such an answer can be valid JSON that does not match the answer format, or a value that a concept does not accept. The line logged at the `ERROR` level for such a call is now `LLM returned invalid data for aspects` (or `concepts`), where it was `LLM did not return valid JSON for aspects`: change a log filter or an alert that matches the old text.
- In a chat, a request whose answer is empty, a refused answer without a text, and a request or an answer that the provider blocks, are now sent again up to `max_retries_invalid_data` times (3 by default), as the same data is asked for again in extraction, where the next fallback LLM was tried at once. After a round of tool calls, only that request is sent again, with the results of the tool calls: the tools are not called again. A refused answer with a text is returned with a warning logged, and an answer cut off at the max output tokens is not sent again. A refused answer without a text, or a blocked request, raises `ModelRefusalError` instead of `ModelAPIError` once the retries and the fallback LLMs are used up. To handle such an answer or request, catch `ModelRefusalError` (or `ModelExtractionError`, its base) where you caught `ModelAPIError`. Set `max_retries_invalid_data=0` to send each request of a chat once.
- The private attributes `_supports_vision`, `_supports_reasoning`, `_supports_tools` and `_supports_parallel_tool_calls` of `DocumentLLM` can no longer be set: setting one raises `AttributeError`. Pass the parameter of the same name without the underscore instead, e.g. `DocumentLLM(..., supports_vision=True)`, or assign it (`llm.supports_vision = True`). Reading one still gives the capability that applies. An LLM serialized with an earlier version, and a model group that holds one, can no longer be loaded as is: the serialized data holds the four private attributes, which raise `AttributeError` (`property '_supports_vision' of 'DocumentLLM' object has no setter`). Remove the `_supports_vision`, `_supports_reasoning`, `_supports_tools` and `_supports_parallel_tool_calls` keys from the data of each LLM, its fallback LLMs included, before loading it, and set with its parameter a capability that you had set, e.g. `"supports_vision": true`: the others are detected.
- The line logged at the `ERROR` level for an answer of an LLM that is not JSON is now `LLM output is not JSON: it cannot be parsed as a JSON array or object`, where it was `Error when validating parsed JSON: parsed_json is None`: change a log filter or an alert that matches the old text. The lines on a model created without `api_key` or `api_base` (`API key was not provided`, `API base was not provided`) are no longer logged: a key is often read from an environment variable, and most providers need no API base. The line logged by `get_cost()` for a model without prices now says that its costs are not calculated, and how to have them calculated.
- The warning that the context window or the max output of a model cannot be checked, e.g. for a model that `litellm` does not know (`Could not validate max input tokens`), is now logged once for the LLM and its model, where it was logged for each request, and says to register such a model with `litellm.register_model()`. See [Explicit capability declaration](https://contextgem.shcherbak.ai/llms/llm_config/#explicit-capability-declaration).

### Removed

- A multi-class `LabelConcept` no longer logs a message at the `INFO` level when it is created, which suggested a catch-all label such as `"other"` for every such concept, also one whose labels already cover all cases. The docstring of `LabelConcept` gives the advice.
- A model created with `auto_pricing=True`, or assigned it, no longer issues a `ContextGemWarning` that the prices of `genai-prices` are not 100% accurate. It was issued for every such model, i.e. such a model raised where it was created when the warnings of ContextGem were made errors, e.g. in tests, as the [logging page](https://contextgem.shcherbak.ai/logging_config/#warnings) suggests. The documentation of `auto_pricing` says that the prices are approximate. The warning on a model that `genai-prices` has no prices for stays, as an `UnknownPricesWarning` (see "Added").
- Additional context of a paragraph or a sentence with line breaks no longer logs a warning at the `WARNING` level when it is created: its line breaks are sent to the models as spaces, as the text of a paragraph is, which the docstrings of `Paragraph` and `Sentence` now say.

### Fixed

- Classes of the same name that inherit from `JsonObjectClassStruct`, e.g. an `Address` in each of two modules of an application, are no longer mixed up in the structure of a `JsonObjectConcept`. The base class registered its subclasses by their names, and a class of a structure was replaced with the subclass of the same name defined last, also a class that did not inherit from it, so that the structure got the fields of another class, without an error. A class is now converted by itself, and a name in the string annotations of a subclass, e.g. in a module with `from __future__ import annotations`, is looked up as Python looks up such names: among the classes defined in the body of the class, e.g. a nested class, among the subclasses defined in the same function or in a function that encloses it, and in its module.
- The documentation said that all the classes of a nested class structure of a `JsonObjectConcept` must inherit from `JsonObjectClassStruct`. They need no base class: a dataclass, a Pydantic model or another class with type annotations is converted with its nested classes, at any depth. Only classes defined inside a function, in a module with `from __future__ import annotations`, whose annotations are strings that name classes local to the function, are to inherit from it. The page on `JsonObjectConcept`, the docstrings and the examples now say so, and the `ValueError` for such classes without the base class says what to do. The errors on the structure of a `JsonObjectConcept` now name the concept, where they named its class (`JsonObjectConcept`).
- A request that the client of the OpenAI SDK rejects before sending it, e.g. for a missing API key of an OpenAI or Azure OpenAI model, is no longer retried as a transient error: `litellm` raises it as a server error (`InternalServerError` or `APIError`, 500), as it no longer recognizes the message of the SDK (litellm 1.105.2 with openai 2.54.0), and each such request was sent again 3 times, about 6 seconds in all, with each retry logged as a transient error, before the next fallback model was tried or `ModelAPIError` was raised. It now fails at once, e.g. in tests run without API keys.
- The input tokens of the requests of a model are no longer counted again in the process once `tiktoken` cannot download the token encodings of the model, e.g. without network access, or on Windows behind a proxy that refuses the download: each request tried the download again, which took about 12 seconds a request behind such a proxy, before the check of the context window was skipped. The check is now skipped for the next requests of that model, with one warning, which links to the [way to prepare the encodings](https://contextgem.shcherbak.ai/testing/#no-api-keys-in-tests) without network access.
- The log no longer has the escape codes of its colors where it is not written to a terminal, e.g. to a file or to the log of a CI job, which showed them as text. Set `FORCE_COLOR` to keep the colors there, e.g. in a Jupyter notebook, and `NO_COLOR` to have no colors at all.
- `create_image()` now accepts a PIL image without a format, e.g. one created in memory with `PIL.Image.new()`, and saves it as PNG: it raised `ValueError`, while its docstring said that it takes a PIL image.
- The log level `OFF` no longer removes the handlers that your application added to the `contextgem` logger: only the handler of ContextGem is removed, and your handlers get the messages again once the level is set to another one with `reload_logger_settings()`.
- The capabilities of an LLM are now detected again when its `model` is changed, unless they are set with their parameters. The LLM kept those of the model it was created with, e.g. was not sent images after its model was changed to one with vision.
- The warnings on the parameters of an LLM created without a system message, e.g. on tools set for a model without tool calls, are now issued once: they were issued twice when the LLM was created, which Python's default warning filter shows once, but a filter that shows each warning, or a test that counts them, did not. The LLM was validated twice: the input that a validation error of such an LLM reports for a check of several params, e.g. of its fallback LLMs, is now all the params that it is created with, with the API key redacted, as for an LLM with a system message of its own, where it was the LLM.
- In a chat with tools, the list of messages that a request is sent with is no longer changed after the request is sent. The messages of the next requests of the turn were added to it, so that a stand-in for `litellm.acompletion` that keeps the requests, e.g. in a test, saw each request with the messages of the requests after it.
- The extraction prompt of a multi-class `LabelConcept` no longer contradicts itself: it said that the concept may have no extracted items, and that its items must never be empty, as a label is always selected. It now asks for one or more items, or for exactly one with `singular_occurrence=True`. Only the prompts with multi-class label concepts change.
- The warnings issued during an extraction or a chat are now attributed to the line of your code that calls the extraction method or `chat()`, as the warnings issued when a model is created are: that `genai-prices` has no prices for the model, issued when the usage of each call is recorded, that the references of a multimodal concept are added only for its text, that tools are ignored in the extraction of an LLM or a model group, that an `ollama_chat/` model is sent images, and that a chat uses the default system message. They were attributed to the code of ContextGem or of `asyncio`, which a warning filter by the module of your code does not match. When a warning filter makes the warning on unknown prices an error, the extraction method now stops after the call is recorded in the usage: its tokens were recorded, but not the call. [Stopping a model whose prices are unknown](https://contextgem.shcherbak.ai/llms/llm_config/#stopping-a-model-whose-prices-are-unknown), new in the documentation, gives such a filter, e.g. for a budget, which makes the model raise where it is created.
- A model identifier with an empty provider or model name, e.g. `typesafe/` or `/gpt-6-luna`, is now rejected with `ValueError`, as an identifier without `/` is: such a model was created.

### Security

- The errors logged when the output of a model cannot be used no longer give its values, which can hold text of the document: they say where the output is invalid and how, e.g. `` `0.extracted_items.1.title`: Extra inputs are not permitted `` for a field of an item that an LLM wrote beside its value. The text of a validation error of pydantic gives the input of each error, of which such a log line held up to about 50 characters, e.g. of an extracted string, and the messages on a date that cannot be parsed and on a label that is not a label of the concept gave the whole value. These errors are logged at the `ERROR` level, which the default level (`INFO`) shows. The `ValueError` raised for a label or a rating that a concept does not accept, e.g. in extracted items assigned to it, no longer gives the value either, and names the concept. The messages on an answer of a decision model that cannot be used no longer give what the model returned either, e.g. an option that was not offered, the option it picked, or a probability that is not within [0, 1]: they name the question and what is wrong with the answer, with the options offered.

## [1.2.1] - 2026-10-23

### Security

- ContextGem now requires certifi 2026.10.19 or later. Earlier versions trust the emSign root of eMudhra, whose intermediate certificate authorities were compromised ([GHSA-6q48-6c7w-9gw2](https://github.com/certifi/python-certifi/security/advisories/GHSA-6q48-6c7w-9gw2)), and litellm verifies the connections to the model providers, as huggingface_hub does the downloads of SaT models, against the root certificates of certifi, unless `SSL_CERT_FILE` names others: with an older certifi, a forged certificate is accepted, e.g. to read the API key that a request sends. An environment keeps its installed certifi until a package requires a newer one, so upgrading ContextGem now upgrades it.
- ContextGem now allows Pillow 13 (`pillow>=11.3.0,<14.0.0`), which fixes the 39 advisories of Pillow 12.3.0, 4 of them critical, e.g. a heap buffer overflow when a JPEG image is decoded. Pillow was capped below 13, as the packages of Docling were, so that ContextGem installs only with the Pillow versions that its tests run on: the tests now run on Pillow 13, with Docling 2.142.0, the first release of Docling that allows it.

### Known issues

- With docling-core 2.104.0, the first version that allows Pillow 13 (above), an HTML block in a Markdown file converted with Docling, e.g. a `<table>`, comes out as its markup: `Document.from_docling()` gives one paragraph of the HTML text, where it gave the text of the block, e.g. a table header and a paragraph for each row. Docling passes an HTML block through a code block, whose text docling-core now escapes ([docling-project/docling-core#894](https://github.com/docling-project/docling-core/pull/894)). Markdown files without HTML blocks are not affected. The issue is reported to Docling ([docling-project/docling#4982](https://github.com/docling-project/docling/issues/4982)). `Document.from_docling()` gives what Docling reads: upgrading to a release of Docling that reads the HTML blocks as before brings back the earlier paragraphs, without a new release of ContextGem.

## [1.2.0] - 2026-10-22

### Added

- Added `Document.from_docling()`, which creates a document from a file converted with [Docling](https://github.com/docling-project/docling), from the `DoclingDocument` of the conversion. See [Converting files with Docling](https://contextgem.shcherbak.ai/documents/docling/).
  - **Formats**: all the input formats of Docling 2.141, each covered by test files, e.g. PDF, also scanned, DOCX, PPTX, XLSX, HTML, email, images, audio and video. The [supported formats](https://contextgem.shcherbak.ai/documents/docling/#supported-formats) give the extensions, and what some formats need, e.g. LibreOffice for DOC, PPT, XLS and RTF.
  - **Paragraphs**: each text of the body of the file is a paragraph, in reading order, and each row of a table is a paragraph with each value after the header of its column. The additional context of a paragraph says what it is, e.g. `List item` or `Table row`, with the headings of its section, and its sheet, slide or speaker where the file has them. Page headers and footers, comments, speaker notes, hidden slides and sheets, and the text inside pictures are left out. On the 219 converted documents of Docling's own tests, no text and no table cell of their bodies was lost.
  - **Sentences**: a paragraph that is not running text, e.g. a heading, a table row, a form field or code, is one sentence, its whole text, so that a reference sentence of a table row is the whole row. A SaT model, which is made for running text, split 26 of the 324 table rows of the test files into parts, often within the text of a cell. The other paragraphs are split into sentences by the SaT model when sentences are needed.
  - **Pages and positions**: the `page_numbers` of each paragraph are the pages that its text is on (see below), and its custom data holds the reference of its Docling item and the page and the bounding box of each part of its text, e.g. to highlight it in the file, or the times of a cue or a segment of a transcript.
  - **Images**: the pictures that the Docling document has image data for are attached as images, and so are the frames of a video and the images of the pages of an image file, e.g. a scan. The other pictures are counted, with the reason, in a message at the `INFO` level.
  - **Installation**: the new `docling` extra installs Docling 2.141 or later (`uv add "contextgem[docling]"`), except on an Intel Mac: `docling-parse`, the PDF parser of Docling, has no packages for it from version 7, which Docling needs. A Docling document converted elsewhere, e.g. loaded from JSON, needs only `docling-core`.
- Added `page_numbers` to paragraphs and sentences: the numbers of the pages of the document that the text is on, which `Document.from_docling()` sets for the formats with pages, e.g. PDF, and which can be set on the paragraphs that you create. Sentences segmented from a paragraph inherit them. They are not sent to the models. Added `reference_page_numbers` to aspects and extracted items: the pages of their reference paragraphs and sentences, e.g. to cite the pages of an extracted item without looking them up in its references.

### Changed

- Upgraded pinned dependency version: `litellm==1.105.2`. Versions remain pinned to maintain stability and avoid occasional breaking changes and API inconsistencies observed in previous unpinned releases. `openai` remains pinned to `2.54.0`, the latest version supported by `litellm`.
- The prompts of LLMs with sentence-level references (`reference_depth="sentences"`) now give the additional context that a sentence shares with its paragraph once, with the paragraph, as the requests to decision models already did. A sentence segmented from a paragraph inherits its additional context, which the prompts gave again under each sentence: for documents created from four files converted with Docling, whose paragraphs all have additional context, the prompts were 7% to 19% longer, and more for a longer document. The additional context of a sentence that differs from that of its paragraph is still given with the sentence.
- A decision model that extracts an aspect with sentence-level references (`reference_depth="sentences"`) no longer asks about the sentence of a paragraph that is one sentence as a whole, e.g. a table row of a document created with `Document.from_docling()`, or a short paragraph: the sentence takes the answer on the paragraph. Such a request repeated the text of the paragraph, and its answer could differ from the one on the paragraph, which left the paragraph out of the aspect. This saves one request for each such paragraph that belongs to the aspect. A sentence with additional context of its own is still asked about.
- Splitting the paragraphs of a document into sentences now runs the SaT model only on the paragraphs that have no sentences. Previously it ran on all of them, and the sentences of the paragraphs that had sentences, e.g. given with them, were not used.

### Removed

- Removed the names that the `__init__.py` files under `contextgem.internal` imported from their modules. A name that was imported from one of these packages, e.g. `from contextgem.internal import ReasoningEffort`, is now imported from its module: `from contextgem.internal.typings.types import ReasoningEffort`, the path the API reference shows. The public API (`contextgem`) is unchanged.
- Removed the `trace()` method that `import contextgem` added to the `logging.Logger` class, i.e. to every logger of the process. ContextGem never logged with it. The `TRACE` level of `CONTEXTGEM_LOGGER_LEVEL` works as before.

### Fixed

- An extraction with sentence-level references (`reference_depth="sentences"`) now splits into sentences the paragraphs that have none in a document whose other paragraphs have sentences, e.g. a document created with some paragraphs given with their sentences. Previously, such a document was taken as split, and the paragraphs without sentences gave no items and no references to an aspect or a concept with sentence-level references. `pre_segment_sentences=True` split them already.
- Each sentence segmented from a paragraph now gets a copy of the custom data of the paragraph of its own. Previously, the values nested in the custom data, e.g. a dict, were shared by the paragraph and all its sentences, so that a change to them on one sentence changed them on the paragraph and on the other sentences, until the document was serialized and loaded again.
- The items extracted for an aspect now get a copy of the custom data of their reference paragraph or sentence of their own, as the sentences of a paragraph do (above). Previously, the values nested in the custom data were shared by the item and its reference, so that a change to them on one changed them on the other.
- `extract_all()` with `raise_exception_on_extraction_error=False` now extracts the concepts of the other aspects and of the document when the extraction of an aspect fails, and leaves out the concepts of that aspect, with a warning that names them. Previously, it raised `ValueError` (the aspect "is not yet processed"), and the concepts of the document were not extracted. `extract_concepts_from_aspect()` called on an aspect that is not extracted still raises `ValueError`.

## [1.1.0] - 2026-10-17

### Added

- Added a documentation page on [agentic workflows](https://contextgem.shcherbak.ai/agentic_workflows/), with an example for each of the three points where ContextGem runs in them: extracting the metadata of documents at ingestion, extracting on demand in a tool that an agent calls (also served over MCP), and deciding the next step of a workflow with a decision model, which can also choose the tools that an agent gets for its turn. The README links to it.
- Added `release_sat_model()`, which releases the SaT model that is kept loaded (see "Changed"), to free its memory, e.g. in a long-running process that segments no more documents. A document that needs the model then loads it again. See [Releasing a SaT model](https://contextgem.shcherbak.ai/documents/document_config/#sat-models-memory).

### Changed

- The async extraction methods of LLMs, decision models and model groups (`extract_all_async()`, `extract_aspects_from_document_async()`, `extract_concepts_from_aspect_async()` and `extract_concepts_from_document_async()`) now split the paragraphs of a document into sentences with the SaT model in a worker thread, instead of in the event loop, which the segmentation blocked: the other tasks of the loop, e.g. the requests of other extractions or of a web server, go on while the model runs. For a document of 353 KB, another task of the loop was stopped for about 5 s during the extraction, and is now stopped for about 0.3 s at most, on the machine it was measured on. The segmentation takes as long as before, as the model uses all the cores of the CPU for a document. The sentences are assigned in the event loop, to the paragraphs that have none by then: when two tasks segment the same document at the same time, each paragraph keeps the sentences of the task that finishes first.
- Splitting the paragraphs of a document into sentences with a SaT model is now several times faster for a document with many paragraphs, and takes less memory. The model pads the texts that it processes in a batch to the longest of them, and runs on the padding as well: the paragraphs were passed to it in their order, so that most of them, which are short, were padded to the longest paragraph of each 1,000. They are now passed sorted by length, in batches of 16, and the sentences are the same. For a document of 1,818 paragraphs (353 KB), the segmentation took about 6 s instead of about 57 s, with a peak memory of about 2.2 GB instead of about 3.8 GB, and for a document of 62 paragraphs (7.5 KB) about 0.8 s instead of about 1.1 s, including the loading of the model, on the machine it was measured on. The segmentation of a text into paragraphs (`paragraph_segmentation_mode="sat"`) is unchanged.
- A SaT model is now loaded once in a process, for the first document that needs it, and kept loaded for the documents that follow, instead of being loaded for each document and released after it. The model used last is kept: a document with another `sat_model_id` loads its model, which is then kept in place of the one before. For 10 short documents (7.5 KB each) segmented into sentences one after another, each document after the first took about 0.16 s instead of about 0.8 s, on the machine it was measured on. A loaded model holds a large amount of memory: about a gigabyte for the default model, and more once it has segmented a long document, or several documents at the same time, as it keeps the memory that it used for them. The peak memory is the same, as a model is loaded while a document is segmented either way, but the process holds it also between documents: about 1.8 GB of committed memory after those 10 documents, and about 2.2 GB after a document of 353 KB, against about 1.2 GB once the model is released with `release_sat_model()` (see "Added").
- Documents that are segmented with the same SaT model at the same time, e.g. in threads, now share one model, which is loaded once, instead of each loading a model of its own. The paths of a folder with a model refer to one model in any form, e.g. relative or absolute, and a thread that loads a model, which can take minutes when it is downloaded, keeps no thread that needs another model waiting. For 8 short documents (7.5 KB each) segmented into sentences in 8 threads at once, the peak memory of the process was about 4.8 GB instead of about 10.7 GB, and the segmentation took about 6 s instead of about 29 s, on the machine it was measured on.
- Creating a long document, adding aspects or concepts to it, and loading it from serialized data are now faster. A document checks that its paragraphs are found in its text in their order when it is created and on each assignment to it, e.g. in each `add_aspects()` and `add_concepts()` call. The check looked for each paragraph from the start of the text, i.e. took time proportional to the number of paragraphs times the length of the text, and now reads the text once. Also, `add_aspects()` and `add_concepts()` no longer check the new list on a copy of the whole document, pipeline or aspect first: a rejected list leaves the instance unchanged, as before. For a document of 1,818 paragraphs (353 KB of text), creating it takes about 30 ms instead of about 180 ms, each `add_aspects()` or `add_concepts()` call about 2 ms instead of about 160 ms, and `Document.from_dict()` about 90 ms instead of about 145 ms, on the machine it was measured on. The errors for paragraphs that are not found in the text, or not in their order, are unchanged.
- `import contextgem` no longer imports wtpsplit-lite, with ONNX Runtime and NumPy, which is now imported when a SaT model is first loaded, i.e. for the segmentation of paragraphs in the `"sat"` mode or of sentences. A process that uses no SaT model imports ContextGem about 0.13 s faster.

## [1.0.0] - 2026-10-16

ContextGem 1.0 adds **decision models** next to LLMs. A decision model answers typed questions about a text (yes/no, pick one option, rate on a scale) with the probability of each possible answer, and generates no text. It extracts aspects, and Boolean, label and rating concepts, on its own, in a model group together with LLMs, or in a fallback chain, so that each aspect and concept can go to the model that suits it. The names in the API that are not specific to LLMs now refer to models in general, which is one of the breaking changes of this release: see the [migration guide](https://contextgem.shcherbak.ai/migration_v1/) before you upgrade.

### Breaking changes

See the [migration guide](https://contextgem.shcherbak.ai/migration_v1/) for updating the code and the serialized data.

- Renamed the classes, parameters, and attributes that are not specific to LLMs, so that their names refer to models in general. `DocumentLLM` and `LLMToolLoopLimitError` keep their names. The old names are removed, and using them raises an error. See the [migration guide](https://contextgem.shcherbak.ai/migration_v1/) for updating the code and the serialized data.
  - `DocumentLLMGroup` is renamed to `DocumentModelGroup`, and its `llms` parameter and attribute to `models`.
  - The `llm_role` parameter and attribute of aspects and concepts is renamed to `model_role`, as is the `llm_role` argument of `get_usage()`, `get_cost()`, and `reset_usage_and_cost()` of `DocumentModelGroup`.
  - The `llm_roles` property of documents, pipelines, and aspects is renamed to `model_roles`.
  - `LLMPricing` is renamed to `ModelPricing`.
  - `LLMAPIError` is renamed to `ModelAPIError`, and `LLMExtractionError` to `ModelExtractionError`.
- Serialized data uses the new names: the `model_role` key of aspects and concepts, the `models` key and the `DocumentModelGroup` class name of model groups, the `ModelPricing` class name of pricing details, and the class names of the usage and cost containers stored in serialized LLMs (always empty, as the usage and cost statistics are not serialized). Aspects, concepts, LLMs, and model groups serialized by earlier versions, as well as the documents and pipelines that have aspects or concepts, can no longer be deserialized as is. Update the serialized data as described in the [migration guide](https://contextgem.shcherbak.ai/migration_v1/).
- Model roles are now free-form labels. The `role` parameter of `DocumentLLM` and the `model_role` parameter of aspects and concepts accept any label of up to 64 printable characters (the surrounding whitespace is removed; line breaks, tabs, and other control or invisible characters are not allowed) and default to `None` (no role), instead of one of the six predefined role names (`"extractor_text"`, `"reasoner_text"`, `"extractor_vision"`, `"reasoner_vision"`, `"extractor_multimodal"`, `"reasoner_multimodal"`; for aspects, one of the two `*_text` names), with `"extractor_text"` as the default. A role only routes aspects and concepts to the models of a `DocumentModelGroup`: an aspect or concept is extracted by the model with the `role` equal to its `model_role`, and an aspect or concept without `model_role` is extracted by the model without `role`. A role no longer implies the capabilities of the model or the content it can process, so the same model no longer needs to be added to a group several times, with different roles, to process both text and images. Each model in a group must still have a unique role, i.e. only one model in a group can have no role. The predefined role names have no special meaning anymore: if still used, they are treated as any other role labels, and no longer determine the content a concept is extracted from. See the [migration guide](https://contextgem.shcherbak.ai/migration_v1/) for updating the code and the serialized data.
- A `DocumentLLM` used on its own (not in a group) now extracts all the aspects and concepts it is given, regardless of their `model_role`. Previously, it skipped the aspects and concepts with a `model_role` different from its `role`, with a warning. To extract only some of the aspects or concepts with a single LLM, use the `from_aspects` / `from_concepts` parameters of the extraction methods.
- A `DocumentModelGroup` now raises `ValueError` if an aspect or concept to be extracted has a `model_role` that no model in the group has. This is checked before sending any requests for that extraction method, including for the nested aspects and concepts that the method processes. Previously, such aspects and concepts were skipped: with a warning in `extract_all()`, and silently in the other extraction methods. Set the `model_role` of each aspect and concept to the `role` of a model in the group, or leave it unset for the model without a role.
- The content a concept is extracted from is now determined by the `modality` of the concept instead of the role of the LLM. Concepts with different modalities can be extracted by the same LLM, in separate calls. Set `modality` on the concepts to be extracted from images, as described in the [migration guide](https://contextgem.shcherbak.ai/migration_v1/).
- The `model_role` argument of `get_usage()`, `get_cost()`, and `reset_usage_and_cost()` of `DocumentModelGroup` is now validated in the same way as the roles assigned to models: the surrounding whitespace is removed, and an invalid role, e.g. an empty string, raises `ValueError`. Previously, the argument was compared as passed, an empty string selected all LLMs, and the model without a role was selected with `"extractor_text"`. The model without a role cannot be selected with `model_role`, as `None` selects all models: filter the returned entries by `role is None`, or call the method on that model.
- The `model_roles` property of documents, pipelines, and aspects now also includes the roles assigned to sub-aspects and their concepts, and contains `None` if there are aspects or concepts without a role, where it contained `"extractor_text"` before. Code that expects a set of strings, e.g. sorts the roles, has to handle `None`.
- The `list_roles` property of `DocumentLLM` and `DocumentModelGroup`, and the `role` of the entries returned by `get_usage()` and `get_cost()`, are now `None` for a model without a role. Previously, they were `"extractor_text"` for an LLM created without a role. Check for `None` where code compares these roles with `"extractor_text"`.
- Serialized `DocumentLLM` data now stores fallback models under the `fallback_models` key instead of the `fallback_llm` key. An LLM or model group serialized by earlier versions has the `fallback_llm` key in each LLM, even if no fallback LLM was assigned, and can no longer be deserialized as is. Update the serialized data as described in the [migration guide](https://contextgem.shcherbak.ai/migration_v1/), or create the LLMs anew.
- A tool for chat is now defined in a single way: as a function decorated with `@register_tool`, which is passed to `tools` of `DocumentLLM`. `tools` no longer accepts tool definitions as dictionaries in the OpenAI-compatible schema, and `llm.tools` returns the functions instead of the tool schemas. The schema of a tool is always generated from the function. To update the tools defined with dictionaries, see the [migration guide](https://contextgem.shcherbak.ai/migration_v1/).
- `@register_tool` now raises an error for a function that has no docstring, or that accepts `*args` or `**kwargs`. A parameter without a type hint is now reported when the function is decorated, rather than when the LLM is created. Previously, such a function was accepted: a tool without a docstring was sent to the LLM without a description, and `*args` and `**kwargs` were ignored. Give each tool function a docstring, and parameters with names and type hints.
- Tools with the same name are now rejected when they are set on an LLM. Previously, the last of them silently replaced the others. Give each tool of an LLM a name of its own.
- A fallback LLM must now have the same `system_message` as the primary LLM, which is checked when the fallback LLMs are set and when the system message of the primary LLM is changed. If the primary LLM is created with `system_message`, e.g. with an empty string to disable it for a chat, pass the same value to each of its fallback LLMs. Previously, a fallback LLM could have another system message: a fallback LLM created without `system_message` used the default system message, which is written for extraction, also in a chat for which the primary LLM had another system message or none. In a chat with a `ChatSession`, a fallback LLM was sent the system message of the session instead of its own, or, if the session had none, added its own system message to the session, which was then sent with the later requests of the primary LLM as well. See the [migration guide](https://contextgem.shcherbak.ai/migration_v1/).
- In chat, an empty response of an LLM is now handled as a failure of that LLM: the next fallback LLM is tried, and `ModelAPIError` is raised if there is no fallback LLM left to try. Previously, a response without a text was passed to the fallback LLM or raised `RuntimeError`, while a response with an empty text was returned as the answer, or failed with a validation error when a chat session was used. Where code handled an empty answer, catch `ModelAPIError` instead.
- A function used as a tool in chat must return a non-empty string: for an empty string, `ValueError` is now raised from `chat()`. Previously, an empty string failed the request with a validation error reported as `ModelAPIError`. Return a text from a tool that has nothing to report, e.g. `"No results"`.
- The output tokens of a response are now limited by a single parameter of `DocumentLLM`, `max_tokens`, which applies to all models and is not set by default: no limit is sent with the requests, and the default of the model applies, which for most providers is the maximum output of the model. Previously, `max_tokens` (4096 by default) applied to the models without reasoning support, and `max_completion_tokens` (16000 by default, removed in this version, see below) to reasoning (CoT-capable) models, while the other of the two parameters was ignored. A `max_tokens` value set for a reasoning model, which was ignored before, now limits the output of the model, including its reasoning tokens. `max_tokens` is checked against the maximum output of the model only if it is set, so the default no longer raises `ValueError` for the models with a maximum output below the previous default limits. See the [migration guide](https://contextgem.shcherbak.ai/migration_v1/).
- A response cut off at the max output tokens is no longer requested again during extraction, as the same request would be cut off in the same way: the next fallback model is tried, and `ModelAPIError` is raised if there is no fallback model left to try, with a message telling that the response was cut off and how to get a complete one (or a warning is logged, if `raise_exception_on_extraction_error=False` is passed). Previously, such a response was handled as invalid data: it was requested again up to `max_retries_invalid_data` times, and the extraction failed with `ModelExtractionError` reporting invalid JSON. To get a complete response, increase `max_tokens` or leave it unset, as the message says, or catch `ModelAPIError` where `ModelExtractionError` was caught for it.
- The `temperature` of `DocumentLLM` is no longer set by default: the parameter is not sent, and the default of the model applies. Previously, it defaulted to 0.3, which was sent to the models without reasoning support only. To keep the previous behavior for such a model, e.g. a local model, set `temperature=0.3`. See the [migration guide](https://contextgem.shcherbak.ai/migration_v1/).
- `DocumentModelGroup` is moved from the `contextgem.public.llms` module to the new `contextgem.public.models` module, as a model group is not specific to LLMs. It can no longer be imported from `contextgem.public.llms`. Importing it from `contextgem` works as before. Serialized data is not affected, as it stores the class names without the module paths. See the [migration guide](https://contextgem.shcherbak.ai/migration_v1/).
- Removed the `fallback_llm` parameter and attribute of `DocumentLLM`. Passing `fallback_llm` to `DocumentLLM`, or reading or assigning the attribute, now raises an error. Use `fallback_models` instead, e.g. `fallback_models=[fallback_llm]`.
- Removed `DocumentPipeline`, deprecated since v0.14.1. Use `ExtractionPipeline` instead, which has the same parameters and methods. A pipeline serialized as `DocumentPipeline` can no longer be deserialized as is: replace the class name in the serialized data, as described in the [migration guide](https://contextgem.shcherbak.ai/migration_v1/).
- Removed `RatingScale`, deprecated since v0.10.0. Pass the rating scale of a `RatingConcept` as a tuple of `(start, end)` integers instead, e.g. `rating_scale=(1, 5)`. Documents, pipelines, aspects, and concepts serialized with a rating scale defined as a `RatingScale` object can no longer be deserialized as is: update the serialized data as described in the [migration guide](https://contextgem.shcherbak.ai/migration_v1/).
- Removed `DocxConverter`, deprecated since v0.22.0, together with the DOCX converter exceptions (`DocxConverterError` and its subclasses). Use a dedicated document conversion library (e.g. [Docling](https://github.com/docling-project/docling), [MarkItDown](https://github.com/microsoft/markitdown)) to convert files to text, then pass the result to `Document(raw_text=...)`.
- Removed the Markdown text that `DocxConverter` attached to documents and paragraphs and that was sent to the LLM instead of the plain text. Text is now always extracted from `raw_text`. Documents converted from DOCX and serialized by earlier versions need no update for this removal: when they are deserialized, their Markdown text is ignored, and it is not kept when they are serialized again, while the additional context of their paragraphs is preserved.
- Removed the `max_completion_tokens` parameter and attribute of `DocumentLLM`. Use `max_tokens` instead, which now applies to all models (see above). Passing `max_completion_tokens` to `DocumentLLM`, or reading or assigning the attribute, now raises an error. An LLM or model group serialized by earlier versions has the `max_completion_tokens` key in each LLM, and can no longer be deserialized as is: update the serialized data as described in the [migration guide](https://contextgem.shcherbak.ai/migration_v1/).
- Removed support for Python 3.10, which has reached its end of life. ContextGem now requires Python 3.11–3.14. The `onnxruntime<1.24.0` constraint, which applied to Python 3.10 only, is removed as well. On Python 3.10, package installers such as `pip` and `uv` do not install this version, and resolve to the latest earlier one: upgrade to Python 3.11 or later to use it.
- `to_disk()` and `from_disk()` now raise the error of a file that cannot be written or read as it is, e.g. `FileNotFoundError` or `PermissionError`, and `from_disk()` raises the error of what the file holds as `from_json()` raises it, e.g. `json.JSONDecodeError` or pydantic's `ValidationError` (subclasses of `ValueError`), or `TypeError` for the data of another class, with a note that names the file. Previously, each of these errors was raised as `RuntimeError`, with the error as its cause, so the calling code could not handle e.g. a missing file by its type. Catch these errors where `RuntimeError` was caught. See the [migration guide](https://contextgem.shcherbak.ai/migration_v1/).
- `assign_pipeline()` now raises `ValueError` for a document that already has aspects or concepts, unless `overwrite_existing=True` is passed, as for the other invalid arguments. Previously, it raised `RuntimeError`.

### Added

- Added `DocumentDecisionModel`, a class for decision models, next to `DocumentLLM`. A decision model takes a text and typed questions (yes/no, pick one option, rate on a scale) and returns the probabilities of the answers; it generates no text. A `DocumentDecisionModel` extracts `BooleanConcept`, `LabelConcept`, and `RatingConcept`, from a document or from an aspect: the questions of the concepts extracted in one call are sent in one request, with the text of the document or of the paragraphs of the aspect. It also extracts aspects, including sub-aspects: each paragraph is sent in a request of its own, with one yes/no question per aspect, and becomes an extracted item of each aspect that it belongs to with a probability of the decision threshold (0.5 by default) or more. For an aspect with `reference_depth="sentences"`, the sentences of the paragraphs that belong to the aspect are then asked about in the same way, and the sentences that belong to the aspect become its extracted items (see below). It has the extraction methods of `DocumentLLM` and no `chat()`, and can be used on its own, in a `DocumentModelGroup`, and in fallback chains together with LLMs (see "Changed"). Requests are sent through the Decisions API of `litellm`, which serves OpenAI, TypeSafe, Microsoft Foundry (as `azure_ai/<deployment name>`, with the endpoint of the Foundry resource as `api_base`), Perplexity, OpenRouter, Cloudflare, and local or self-hosted servers: such as Ollama and LM Studio under the `strands_decider/` prefix, and vLLM under the `hosted_vllm/` prefix, with the address of the server as `api_base`. `ValueError` is raised before any requests are sent for what a decision model cannot extract: concepts with open values (`StringConcept`, `NumericalConcept`, `DateConcept`, `JsonObjectConcept`), concepts with the `"image"` or `"multimodal"` modality, justifications, references for concepts, and concepts with more labels or rating levels than `litellm` accepts in a question. A model of a provider that `litellm` serves no decision models of is rejected when the decision model is created. Failed requests are retried as for LLMs. A response that cannot be used, e.g. with a refused answer to a question of a concept, is not requested again: the next fallback model is tried, and `ModelExtractionError` is raised if there is no fallback model left to try. In aspect extraction, a paragraph or a sentence that the model refuses to answer on is not included in the aspect, and a warning logged names the aspect and what was refused: the call fails only if the model refuses to answer on every paragraph for an aspect. Usage and cost are tracked as for LLMs. `auto_pricing` works for the models whose prices of decision requests `genai-prices` has (e.g. the TypeSafe, Perplexity and Cloudflare models, and `openai/gpt-6-luna`, whose prices of decision requests `genai-prices` has apart from those of its chat requests), and is rejected for a decision model for which `genai-prices` has the prices of a text-generating model, i.e. a price of output tokens (e.g. `openrouter/openai/gpt-6-luna`, for which the prices found under its provider are the chat prices), and for self-hosted ones (`strands_decider/`): set `pricing_details` to get their costs calculated. Set it also for a model deployed in Microsoft Foundry, which `genai-prices` has no prices for. See the [documentation](https://contextgem.shcherbak.ai/decision_models/decision_models/).
- Added `decision_threshold`, the lowest probability of "yes" with which a decision model takes a yes/no question as answered "yes": a paragraph or a sentence belongs to an aspect, a `BooleanConcept` is `True`, a label of a multi-label `LabelConcept` is selected. It is a parameter of `DocumentDecisionModel` (0.5 by default), which applies to everything that the model extracts, and of `Aspect`, `BooleanConcept` and `LabelConcept` (not set by default), where it applies instead of the threshold of the decision model. It must be above 0 and not above 1. It does not apply to single-label and rating concepts, for which the most probable option is taken, and cannot be set for a `LabelConcept` with `classification_type="multi_class"`. A sub-aspect does not get the threshold of its aspect. It does not change the `probabilities` of the extracted items, and is ignored when an LLM extracts the aspect or the concept. The serialized data of aspects, `BooleanConcept` and `LabelConcept` now includes the `decision_threshold` key (`null` if not set); data serialized by earlier versions has no such key, which needs no update.
- `max_paragraphs_to_analyze_per_call` applies to the concepts that a `DocumentDecisionModel` extracts. When it is set and the text has more paragraphs, the paragraphs are split into consecutive parts of at most that many paragraphs, as for an LLM, and one request is sent for each part, so that a long document can be used with a model that has a small context, e.g. a local one. Each concept gets one extracted item for each part, in the order of the parts, each with its own `probabilities`: the answers are not merged across the parts, i.e. combining them is up to the calling code, and a multi-label `LabelConcept` gets no item for a part in which no label reaches the decision threshold. With `use_concurrency=True`, the requests for the parts are sent concurrently, at the rate of the `async_limiter` of the model. Without the parameter, the text is sent as a whole in one request. For aspects, the parameter changes nothing, as each paragraph is sent in a request of its own.
- A concept with `singular_occurrence=True` cannot be extracted by a `DocumentDecisionModel` in parts: with `max_paragraphs_to_analyze_per_call` set, `ValueError` is raised before any requests are sent, also when the decision model is a fallback of the model that the concept is routed to. A decision model answers on every part of a text, so it cannot stop at the first part that gives an item, as an LLM does. Without `max_paragraphs_to_analyze_per_call`, such a concept is extracted, with one item at most.
- When a `DocumentDecisionModel` extracts aspects, including sub-aspects, a paragraph that has `additional_context` is sent with it, as an LLM is given it: the text of the request has the paragraph and its additional context, each with a label, and the question says that the paragraph is what is to be judged. A paragraph without additional context is sent as its text alone. Concepts are not affected.
- A `DocumentDecisionModel` extracts aspects with `reference_depth="sentences"`, including sub-aspects, in two stages. First, each paragraph is sent in a request of its own, as for `reference_depth="paragraphs"`. Then, each sentence of each paragraph that belongs to the aspect is sent in a request of its own, with the sentence, the paragraph that it is from as its context, and the `additional_context` of the sentence and of the paragraph, if set. A sentence with a probability of the decision threshold or more becomes an extracted item, with the sentence in `reference_sentences`, its paragraph in `reference_paragraphs`, and the `probabilities` of the sentence: the same threshold applies at both stages. A paragraph that belongs to the aspect while none of its sentences does gives no items. The number of requests is the number of paragraphs plus the number of sentences in the paragraphs that belong to the aspect.
- Added the `probabilities` attribute to extracted items: a dictionary that maps each possible answer to its probability, as returned by a decision model. The keys are the answers as they appear as item values: `True` and `False` for an item of a `BooleanConcept` and for an item of an aspect (whether the paragraph, or the sentence for an aspect with `reference_depth="sentences"`, belongs to the aspect), the labels for an item of a `LabelConcept`, and the integers of the rating scale for an item of a `RatingConcept`. For a multi-label `LabelConcept`, each label has the probability of its own yes/no question, so the probabilities do not sum to 1. `probabilities` is `None` for every item extracted by an LLM. Two items that differ only in their probabilities are not equal.
- Added the `modality` parameter to concepts, which sets the document content a concept is extracted from: `"text"` (default), `"image"`, or `"multimodal"` (text and/or images, whichever the document has). `"image"` and `"multimodal"` are supported for document-level concepts only. Previously, the content was determined by the role of the LLM (see "Breaking changes").
- Added the `fallback_models` parameter to `DocumentLLM`, which accepts a list of fallback models and replaces the `fallback_llm` parameter, which accepted a single one (see "Breaking changes"). Fallback LLMs are tried in the given order until one of them succeeds, for both extraction and chat, e.g. to fall back across several providers during an outage. Each fallback LLM must have `is_fallback=True` and the same role, output language, system message, and tool configuration as the primary LLM, must differ in configuration from the primary LLM and from the other fallback LLMs, and cannot have fallback models of its own. Usage and cost are tracked for the primary LLM and each of its fallback models.
- Added tracking of cached input tokens. The usage returned by `get_usage()` now includes `cache_read` and `cache_write`: the number of input tokens that the LLM provider reports as read from, and written to, its prompt cache. Both are a part of the `input` token count, and are zero if the provider does not report such tokens.
- Added the optional `cache_read_per_1m_tokens` and `cache_write_per_1m_tokens` parameters to `ModelPricing` (previously `LLMPricing`, see "Changed"), which set the prices of the input tokens read from and written to the prompt cache of the LLM provider. If a cache price is not set, such tokens are priced as regular input tokens, as before. Serialized `ModelPricing` data now includes these keys.
- Added support for `Annotated` type hints in the functions used as tools in chat. A string in `Annotated`, or pydantic's `Field(description=...)`, describes a parameter and takes precedence over the description in the docstring. The constraints set with `Field` (`gt`, `ge`, `lt`, `le`, `multiple_of` for numbers; `min_length`, `max_length` for strings and collections; `pattern` for strings) are added to the tool schema sent to the LLM, and are enforced when the LLM calls the tool: for an invalid value, the tool is not called, and the LLM receives the validation error. `Annotated` is also supported for the items of collections and the fields of a `TypedDict`.
- Added `ModelAPIError`, `ModelExtractionError` and `LLMToolLoopLimitError` to the public API: the exceptions can now be imported from `contextgem`, and are documented in the API reference. Previously, they could be imported only from the internal `contextgem.internal.exceptions` module, which still works.
- Added `ContextGemError`, the base class of `ModelAPIError`, `ModelExtractionError` and `LLMToolLoopLimitError`, to the public API: `except ContextGemError` catches any of them. It can be imported from `contextgem`. An error in the calling code, e.g. an invalid argument, is still raised as `ValueError` or `TypeError`.
- Added [`llms.txt`](https://contextgem.shcherbak.ai/llms.txt) at the root of the documentation site: the index of the documentation for LLMs and coding agents, with a one-sentence description of each page, and a Markdown copy of each page next to its HTML one. It takes the place of the raw documentation file `docs/source/llms.txt`, which was removed in 0.22.0.
- In chat, the thinking blocks that an LLM returns with its tool calls and answers, e.g. those of Claude when `reasoning_effort` is set, are now sent back to it unchanged: in the next tool rounds of the same chat call and, in a chat session, in the next turns. The LLM thus keeps its reasoning across tool rounds and turns, as Anthropic recommends. A chat session keeps the thinking blocks in its history, and sends them back only to the same model with the same tools and system message, as a provider may reject them otherwise: they are left out when a session is continued by another LLM, or after the tools of the LLM are changed. Extraction is not affected.
- Added `ContextGemWarning`, a subclass of `UserWarning`, as the category of the Python warnings that ContextGem issues, which are about something in the calling code that will not have the expected effect, e.g. tools set on an LLM used for extraction. It can be imported from `contextgem`. Filter the warnings of ContextGem by it, e.g. `warnings.filterwarnings("ignore", category=ContextGemWarning)`, or make them errors in the tests of the calling code: such a warning is attributed to the line of the calling code that caused it, so a filter by the module of ContextGem does not match it.

### Changed

- Vision and reasoning capabilities of a model are no longer checked against the role of the LLM when the LLM is created, i.e. the related warnings are no longer issued. Instead, `ValueError` is raised before any requests are sent, if the LLM that is to extract concepts from images, or any of its fallback LLMs, is not detected as vision-capable (unless `_supports_vision=True` is set on the LLM). The same applies to the fallback LLMs when images are passed to `chat()`. Previously, such error was raised only when the images were sent to the model, i.e. for a fallback LLM only after the primary LLM failed. As before, the reasoning-specific prompt instructions are used based on the detected reasoning support of the model. The warning about the `ollama_chat/` prefix not supporting image inputs is now issued when images are sent to such a model, instead of when the LLM is created.
- Serialized concept data now includes the `modality` key. Documents and pipelines serialized by earlier versions store the predefined role names and no modality, and need to be updated as described in the [migration guide](https://contextgem.shcherbak.ai/migration_v1/).
- Failed LLM API requests are now retried by ContextGem instead of litellm, with `num_retries_failed_request` keeping its meaning. Only transient errors (request timeout, rate limit, server or connection error) are retried; non-transient errors (e.g. invalid request, failed authentication, exceeded context window) fail right away or are passed to a fallback model, instead of being retried as before. Retries are performed with exponential backoff and jitter (about 1, 2, 4, 8 seconds, capped at 10 seconds, each randomly shortened by up to a half); previously, only rate limit errors were retried with a backoff, without jitter, and other errors were retried immediately.
- `ModelAPIError.retry_count`, as well as the corresponding warning messages, now report the number of retries actually attempted for the failed request, rather than the configured number of retries.
- The warning issued when the pricing data of a model is not found with `auto_pricing=True` now also suggests setting `auto_pricing_refresh=True`, unless it is already set, as the pricing data bundled with `genai-prices` may not include a recently released model.
- Upgraded pinned dependency versions: `litellm==1.105.1`, `genai-prices==0.1.13`. Versions remain pinned to maintain stability and avoid occasional breaking changes and API inconsistencies observed in previous unpinned releases. `openai` remains pinned to `2.54.0`, the latest version supported by `litellm`. As of this version, `litellm` installs `boto3` as a required dependency.
- ContextGem can now be installed with `pillow` 12 and `python-ulid` 4: the supported ranges are `pillow>=11.3.0,<13.0.0` and `python-ulid>=3.0.0,<5.0.0`.
- Functions decorated with `@register_tool` can now be assigned to the `tools` of an existing `DocumentLLM` (`llm.tools = [my_tool]`), as a list or a tuple. Previously, functions were accepted only when the LLM was created.
- A prompt that is found to exceed the context window of an LLM before the request is sent is now handled as any other non-transient failure of that LLM: the next fallback LLM, which may have a larger context window, is tried, and `ValueError` is raised only if there is no fallback LLM left to try. Previously, `ValueError` was raised right away, and the fallback LLMs were not tried. This applies to both extraction and chat.
- In chat, the request parameters of the fallback LLMs are now checked before any request is sent: `ValueError` is raised if `parallel_tool_calls` is set for a fallback LLM that is not detected as supporting parallel tool calls, or if the max output tokens of a fallback LLM exceed the limit of its model. Previously, this was checked only when the fallback LLM was to be used, i.e. after the primary LLM failed.
- A fallback LLM can now have the same tools as the primary LLM in a different order. Previously, it was rejected as having a different tool configuration.
- In chat, a response cut off at the max output tokens is now returned with a warning logged. If such a response has no text, the `ModelAPIError` raised for the empty response tells that the response was cut off. Previously, a cut-off response was returned without a warning.
- `temperature` and `top_p` are now sent to any model if they are set, including reasoning (CoT-capable) models, for which they were ignored before. Whether a value is supported for the model is left to `litellm` and the LLM provider: if `litellm` reports a parameter as not supported for the model (e.g. a temperature for OpenAI's GPT-5 and GPT-6 models, which accept only their default one), the request is sent without it. The message logged in this case is now a warning instead of an error.
- The default `timeout` of `DocumentLLM` is raised from 120 to 600 seconds. Responses are not streamed, so a response has to be received in full within the timeout, and a long response of a reasoning model may take more than 120 seconds. A request that times out is retried as a transient error, so a request to an unresponsive endpoint now takes longer to fail, unless a lower `timeout` is set.
- The default `async_limiter` of `DocumentLLM`, which paces the requests sent with `use_concurrency=True`, now allows 10 requests per 10 seconds instead of 3. Set the limiter explicitly if this exceeds the rate limits of your LLM provider account.
- The `models` of a `DocumentModelGroup` and the `fallback_models` of a `DocumentLLM` now accept decision models (`DocumentDecisionModel`) as well as LLMs. In a group, aspects and concepts are routed to a decision model by its role in the same way as to an LLM, and the `output_language` of the group applies to its LLMs only. An LLM can have a decision model as a fallback only if the decision model can extract everything that is given or routed to the LLM, which is checked when an extraction method is called, before any requests are sent. A decision model can always have an LLM as a fallback. The requirement that a fallback LLM has the same output language, system message, and tool configuration as the primary LLM applies between two LLMs. In `chat()`, a decision model among the fallback models of an LLM is skipped.
- Serialized data of extracted items now includes the `probabilities` key: a list of `[answer, probability]` pairs, or `null` for an item without probabilities. Data serialized by earlier versions has no such key, which needs no update: its items are loaded with `probabilities=None`. Data serialized by this version cannot be loaded by earlier versions.
- The parameters that `DocumentLLM` has in common with other kinds of models (`model`, `api_key`, `api_base`, `role`, `num_retries_failed_request`, `timeout`, the pricing and the fallback parameters) now come first in the `repr()` of an LLM and in the key order of its serialized data. Serialized data is loaded regardless of the order of its keys.
- A fallback model is now compared with the primary model, and with the other fallback models, by its class as well as by its configuration parameters: an instance of a subclass of `DocumentLLM` with the same parameters as the primary LLM is no longer rejected as its exact copy.
- Creating a `DocumentLLM` is now much faster, as the built-in prompt templates are compiled once per process and shared by the LLMs: about 1 ms instead of about 130 ms on the machine it was measured on, and about 2 ms instead of about 260 ms with a fallback LLM. Previously, the templates were compiled for each LLM that was created, and the template of the default system message was compiled again for each change of a parameter of an LLM and for each `chat()` call. The first LLM created in a process still compiles the templates. The prompts sent to the LLMs are unchanged.
- A call whose content is sent to an LLM in parts (`max_paragraphs_to_analyze_per_call` or `max_images_to_analyze_per_call`) is now continued from the part that the LLM returned invalid data for when the call is made again: the parts that were answered with valid data are not sent again, and what was extracted from them is kept. Previously, each retry sent all the parts of the call again, from the first one, so that e.g. invalid data for the last of ten parts cost ten more requests. The retries are still those of the call, not of each part, and a fallback LLM still extracts from all the parts.
- The documentation is now at [contextgem.shcherbak.ai](https://contextgem.shcherbak.ai/): the links of the package, the README and the package description lead there, and the links to `contextgem.dev`, including those of earlier versions, lead to the same pages there.
- What happens while ContextGem runs is now reported in the log only, and what in the calling code will not have the expected effect as a Python warning only (`ContextGemWarning`, see "Added"). The failure of an extraction with `raise_exception_on_extraction_error=False`, a chat response cut off at the max output tokens and the answers that a decision model refuses to give in aspect extraction are logged at the `WARNING` level, and are no longer issued as Python warnings as well: each occurrence is logged, while Python shows a warning with the same message only once for a line of code, and `CONTEXTGEM_LOGGER_LEVEL` controls them as any other log message. Previously, such a message was both logged and issued as a Python warning, i.e. it was shown twice, and was shown also with the logger disabled. A response cut off at the max output tokens in extraction, which was logged as an error and issued as a warning, is now logged as an error and, without a fallback model left to try, as a warning that the call failed, as other failed calls are. Code that checked these messages with `pytest.warns()` or a warning filter is to read the log instead.
- The request params of the fallback LLMs, such as `max_tokens`, are now checked before any request of an extraction is sent, as before a chat: a fallback LLM with `max_tokens` above the max output of its model raises `ValueError` before the requests to the primary model are sent. Previously, the params of a fallback LLM were checked only when the fallback LLM was tried, i.e. after the requests to the primary model, and the error ended the extraction there.
- `None` assigned to `system_message` of a `DocumentLLM` now sets the default system message, as `None` passed when the LLM is created does. Previously, the system message stayed `None`, and no system message was sent. To send no system message, set an empty string, as before.

### Removed

- Removed the `lxml` dependency, which was used only by the DOCX converter.
- Removed the special handling of system messages for the retired OpenAI `o1-preview` and `o1-mini` models, for which the system message was left out of the request, with a warning. The system message is now sent to any model.
- Removed the warning issued when `parallel_tool_calls=True` was set for a model with the `openai/gpt-5` or `azure/gpt-5` name prefix. The warning was hardcoded for the first GPT-5 models, and was also issued for the later models with the same prefix.
- Removed the `typing-extensions` dependency, which was used only for the typing features that are in the standard library as of Python 3.11.
- Removed the Colab notebooks generated from the usage examples (`dev/notebooks/`), together with the "Open in Colab" links in the README and in the documentation. The examples are shown in full on the documentation pages, and their sources are in `dev/usage_examples/`. Links to the notebooks in the `main` branch no longer work once this version is released.
- Removed the `tethered` dependency, together with the network egress scopes around the download of SaT models and around the refresh of the pricing data of `genai-prices`. Neither scope applied to the requests it was meant for: `genai-prices` refreshes its data in a thread of its own, which a scope does not follow, and `huggingface_hub` downloads the model files through `hf_xet`, outside Python's sockets. ContextGem connects to the same hosts as before: if your application or network restricts outbound connections, allow Hugging Face (`huggingface.co`, `hf.co` and their subdomains) for the SaT models, and `raw.githubusercontent.com` for `auto_pricing_refresh=True`. If your code imports `tethered`, declare it as a dependency of your own.

### Fixed

- A `DocumentModelGroup` now also checks that its models have unique roles when extraction starts, and raises `ValueError` before sending any requests if they do not. Previously, the roles were checked only when a group was created or its LLMs were reassigned, so changing the role of an LLM that was already in a group could leave several LLMs with the same role. The same aspects and concepts were then routed to each of these LLMs, and the extraction failed with an unrelated error (that they are already processed) after requests were sent.
- Fallback LLMs now apply their own `num_retries_failed_request` and `max_retries_failed_request` during extraction. Previously, these were ignored for the fallback LLM, which failed the extraction on its first API error, e.g. a single rate limit error.
- A request that is sent again because the LLM returned invalid data (`max_retries_invalid_data`) is now retried on transient API errors as any other request, up to `num_retries_failed_request` times. Previously, such a request was sent without retries, so a single transient error on it, e.g. a rate limit error, failed the extraction with an API error.
- A request that failed with an API error is no longer sent to the same LLM again during extraction. Previously, when a fallback LLM was configured or `raise_exception_on_extraction_error=False` was passed, such a request was repeated up to `max_retries_invalid_data` times without a delay, e.g. right after a rate limit error. `max_retries_invalid_data` now applies only when the LLM returns invalid data.
- With concurrency enabled, an API error that fails the extraction is now raised as `ModelAPIError` right away. Previously, the failed request was sent again first, and the error was raised as `ModelExtractionError` if `max_retries_invalid_data=0` was set.
- With `raise_exception_on_extraction_error=False`, an LLM that has `max_retries_invalid_data=0` and no fallback models now issues a single warning for a call that fails because its API request failed, or because its response was cut off at the max output tokens: the warning about that failure. The warning that the LLM returned invalid JSON, which is wrong for such a call, is no longer issued for it.
- With concurrency enabled, requests to a fallback model are now paced by the `async_limiter` of that fallback model. Previously, the `async_limiter` set on a fallback LLM had no effect: requests to the fallback LLM shared the limiter of the primary LLM.
- With concurrency enabled, all the requests to a model that are sent in the same event loop are now paced by the same limiter, at the rate of the `async_limiter` of the model. Previously, each extraction call had a limiter of its own, so the calls that run concurrently, e.g. for the sub-aspects and for the concepts of different aspects in `extract_all()`, each sent requests at the full rate, and together exceeded the rate several times. The same applied to the extractions run concurrently with the async methods, e.g. from several documents. An extraction with concurrency may take longer now: set `async_limiter` to the rate limits of your provider account.
- With `auto_pricing=True`, the input tokens read from and written to the prompt cache of the LLM provider are now priced at the cache prices of the model. Previously, all input tokens were priced as regular input tokens, which overestimated the cost of the requests served from the cache, e.g. with the automatic prompt caching of OpenAI.
- With `auto_pricing=True`, each LLM request is now priced on its own. Previously, the tokens of several requests were summed up before being priced, e.g. when a document was processed in chunks or a chat response took several tool rounds. For the models priced higher above a certain number of input tokens per request (e.g. 200K), the sum could exceed that number even though no single request did, in which case all the tokens were priced at the higher prices.
- With `auto_pricing=True`, the costs of a model are now calculated with the prices of the model that is set when its requests are sent. Previously, the prices were looked up only when the model was created: after another model was assigned to `model`, the costs were still calculated with the prices of the previous one, and a model that was assigned `auto_pricing=True` after it was created had its costs left at zero, without a warning. The warning that the automatically looked-up prices are not exact is now also issued when `auto_pricing=True` is assigned.
- The warning that `output_language` takes no effect with a custom system message is now issued only when `output_language` is set to another value than its default (`"en"`). Previously, it was issued for every LLM with a custom system message, including `system_message=""`, which the warning on the default system message suggests for chat.
- The warnings on the configuration of a model (the output language, the tools and the automatic pricing) are now attributed to the line of the calling code that creates the model, assigns a value to its parameter, or deserializes it. Previously, they were attributed to a line of Pydantic or of ContextGem, which was shown with the warning instead of the line that caused it, and which a warning filter by module had to name.
- Importing ContextGem on Python 3.14 no longer issues a `DeprecationWarning` for `asyncio.iscoroutinefunction()`, which is to be removed in Python 3.16, e.g. in the output of a test run.
- Token usage is now tracked for every model. Previously, `get_usage()` reported zero input and output tokens for an LLM that had neither `pricing_details` nor `auto_pricing` set, while the calls of that LLM were still recorded.
- A model can now be deserialized if its fallback models differ from it, or from each other, only in `api_key` or `api_base`, e.g. the same model served from another endpoint. Previously, such an LLM could be created and serialized, but deserializing it failed with a validation error: as the API credentials are not included in the serialized data, the fallback LLM was taken for an exact copy of the primary LLM. A fallback model with the same configuration as the primary model or as another fallback model is still rejected when the fallback models are set, i.e. when the primary model is created with them or `fallback_models` is assigned. This is no longer checked when another parameter of the primary model is assigned, so that the API credentials of a deserialized model and of its fallback models can be set again in any order.
- An instance is now left unchanged when a value assigned to one of its parameters is rejected by a check that involves its other parameters. Previously, the error was raised but the rejected value was kept, i.e. the instance was left in the state that the error reported as invalid. This affected, among others, the role, output language, and fallback LLMs of a `DocumentLLM`, the output language of a `DocumentModelGroup`, the examples of a `JsonObjectConcept`, the sentences of a paragraph, and the sub-aspects of an aspect.
- In chat with tools, tool calls that the LLM returns together with a text in the same response are now executed for the models that litellm calls through the OpenAI Responses API, e.g. OpenAI reasoning models (`gpt-5.4` and later) that are given function tools. Previously, such tool calls were ignored, and `chat()` returned the text that came with them as the final answer, without calling the remaining tools.
- In chat with tools, an assistant turn in which the LLM requests tool calls without returning a text is now sent back to the LLM without a text. Previously, the placeholder text `<tool_call_response>` was sent as the text of such turns. Some LLMs repeated it in their responses, and with some chat templates (e.g. Mistral models on Ollama) it replaced the tool calls in the conversation rendered for the LLM, so that the LLM stopped calling the remaining tools. The `content` of a chat message is therefore optional: it is `None` only for such assistant turns, which are stored separately from `ChatSession.messages`.
- The function passed to `tools` is now the one that is called when the LLM uses the tool. Previously, the function was looked up by its name in the calling code, so a tool passed as a module attribute (`tools=[my_tools.search]`) or imported under another name was rejected with "No registered handler found".
- In the schema of a tool, a `TypedDict` field marked as `NotRequired` is no longer listed as required when the annotations of the module are evaluated lazily (`from __future__ import annotations`).
- The documentation no longer describes passing a custom tool schema to `@register_tool(schema=...)`: this was not supported, and raised `TypeError`.
- A tool whose type hints cannot be resolved, e.g. because they use a type defined inside a function in a module with `from __future__ import annotations`, is now reported with an error that names the type that was not found and how to fix it. Previously, the error stated that a supported type hint, e.g. `list[...]`, was not supported.
- The tools of an LLM are no longer used during extraction. Previously, the tools, together with `tool_choice` and `parallel_tool_calls`, were sent with the requests of an extraction, and the tool calls returned by the LLM were executed, although tools are documented, and warned about, as ignored by the extraction methods.
- In chat with tools, an error in a tool function is no longer handled as an error of the LLM API. A tool that returns a value other than a string now raises `TypeError` from `chat()` right away. Previously, `ModelAPIError` was raised instead ("Exception occurred while calling LLM API"), and if fallback LLMs were configured, each of them was tried first, calling the tool again.
- In chat with tools, when the LLM calls a tool that does not exist, it now receives an error with the names of the available tools, and can correct the call. Previously, such a call failed the request with `ModelAPIError`, or passed the request to a fallback LLM.
- In chat with tools, no tool is called when a response of the LLM has a tool call that cannot be answered, i.e. a tool call without the name of the tool or without the ID of the call. Previously, the tools of the other tool calls in that response, and the tool of a call without an ID, were called before the request failed.
- In a chat session, the tool calls of each answered turn and their results are now kept in the history of the session, between the prompt of the turn and its answer, and are sent to the LLM with the next turns. Previously, they were left out of the history: in the next turns, the LLM saw its earlier answers without the tool results they were based on, so it could call the tools again to check an answer, and could not answer a question about an intermediate result. The tool calls of a turn that ends without an answer, e.g. on an error of the LLM API, are not kept, i.e. the turn is started over when it is sent again, as is the case when a fallback LLM takes over a turn. `ChatSession.messages` still lists only the messages of the user and the answers of the LLM, and the history, with the tool calls, is kept when the session is serialized or cloned.
- The usage and cost of the requests already sent are now recorded when a chat with tools, or an extraction that takes several requests (e.g. with `max_paragraphs_to_analyze_per_call` set), ends with an error: when `tool_max_rounds` is reached, when a request fails after other requests succeeded, or when a chat is cancelled, e.g. on a timeout set by the calling code. Previously, the tokens used by such requests were not counted. The request that failed is now recorded as a call without a response also when the error is raised, rather than only when a warning is logged instead or a fallback LLM is tried. A request that failed after a round of tool calls no longer records the first request of the chat twice.
- A `seed` of `0` set for `DocumentLLM` is now sent with the requests. Previously, it was left out, as if no seed was set.
- An aspect that is extracted again with `overwrite_existing=True` now has the reference paragraphs and sentences of its newly extracted items only. Previously, the references of the earlier extraction were kept, so the sub-aspects and the concepts of the aspect that were extracted afterwards were also given the paragraphs that were no longer extracted for the aspect.
- An aspect or a concept that is passed to an extraction method more than once, e.g. `from_concepts=[concept, concept]`, is now extracted once, and is returned once. Previously, without concurrency, it was listed in the prompt as many times as it was passed, and got the items of each listing, i.e. the same items several times. With concurrency, a request was sent for each time it was passed, and the extraction then failed with a `ValueError` on the aspect or the concept being already processed. The sub-aspects of an aspect passed more than once were extracted for each time as well.
- With concurrency enabled, when the extraction with one model of a `DocumentModelGroup` fails, the extraction with the other models of the group is now stopped before the error is raised: their requests in flight are cancelled, and no requests are sent afterwards. Previously, the other models kept sending requests, and updating the aspects and concepts, in the background after the calling code received the error. The same applies to whatever else is run concurrently, e.g. the extraction of the sub-aspects of several aspects, and the tools of a chat called in parallel: when a tool fails the chat by returning a value other than a string, the tools still running are cancelled. The usage of the requests completed by then is recorded.
- The `api_key` of a model is no longer shown when the model is printed (`repr()`, `str()`), on its own or as a part of another object, e.g. in logs, or when what the `errors()` method of a validation error returns is printed, for an input that includes the model, such as the `fallback_models` of another model or the `models` of a `DocumentModelGroup`. The `json()` method of such an error writes the model out without the key. Previously, the key was shown and written there in clear text.
- The text of a validation error of a `DocumentLLM`, a `DocumentDecisionModel` or a `DocumentModelGroup` no longer shows the values that failed the validation (`input_value=..., input_type=...`), so that no part of an `api_key` can appear there, e.g. in logs. The error still names the invalid parameter and the reason, and the values are still returned by the `errors()` and `json()` methods of the error, unless `include_input=False` is passed. A model that is among the values is returned by `errors()` as it is, i.e. with its `api_key` as an attribute, and is written out by `json()` with all its parameters except the `api_key`. An `api_key` that is among the values as it was passed, and not as a part of a model, is returned by both methods as `'**********'`: a key that was rejected itself, e.g. one of a wrong type, and the key among the parameters that a model is created with or deserialized from, which are the value that the error reports when a required parameter is missing or a check that involves several parameters fails. The value of a parameter that a model or a group does not have is replaced in the same way, whatever it is, as it may be the key passed or assigned under a misspelled name (`apikey=key`), or passed to a `DocumentModelGroup`, which has no such parameter. A parameter that is set to `None` is reported as `None`, the other values are returned as they were passed, and the rest of the error (the number and the order of the errors, their types, locations and messages) is not changed. A key that is passed as the value of another parameter, e.g. of `model`, cannot be told from any other value and is returned as it is. Previously, the text of the error showed an `api_key` that was rejected itself, and the beginning or the end of the key passed as the first or the last parameter of a model, when a check that involves several parameters failed, and `errors()` and `json()` returned the key in clear text in all these cases.
- A tab, a line break or another whitespace character between two words is now replaced with a space when a text is prepared for a prompt of an LLM or for a request to a decision model. Previously, such a character was removed together with the control characters, and the words around it were joined: `Fee:<tab>5,000 EUR` was sent as `Fee:5,000 EUR`, and a paragraph or a sentence with a line break inside it, e.g. one segmented with a SaT model or passed as a `Paragraph`, was sent with the last word of a line joined to the first word of the next line. The same applies to the form feed, the Unicode line and paragraph separators, and the narrow no-break space. Line breaks are kept, as before, in the text of a document that is sent as a whole. A text is sent unchanged where no words were joined.
- A negative `max_paragraphs_to_analyze_per_call` or `max_images_to_analyze_per_call` passed to an extraction method now raises `ValueError` before any requests are sent. Previously, an LLM was sent no requests and extracted nothing, without an error, when such a value applied to what it was to extract (`extract_all()` then failed with an unrelated error on an aspect that is not yet processed).
- A concept with references to sentences (`add_references=True` with `reference_depth="sentences"`) is now extracted from an aspect also when the sentences of the document are segmented only after the aspects were extracted, e.g. when the concept is attached to the aspect after `extract_aspects_from_document()` was called. Previously, for such a concept of a sub-aspect, `extract_concepts_from_aspect()` failed with an error that the sub-aspect must be assigned to the document, and succeeded when called again. For such a concept of an aspect of a document restored from its serialized form (`from_dict()`, `from_json()`, `from_disk()`), the prompt had no text of the paragraphs of the aspect. The paragraphs of a sub-aspect, and of the aspects of a restored document, were copies of the paragraphs of the document, and they did not get the sentences.
- The reference paragraphs and reference sentences of the aspects of a document, of their sub-aspects, and of the extracted items of the aspects and concepts, are now the paragraphs and sentences of the document itself, i.e. the same objects as in `document.paragraphs`, after each extraction method and in a document restored from its serialized form (`from_dict()`, `from_json()`, `from_disk()`). Previously, this held only for what was extracted directly from the document: the sub-aspects, the extracted items of the concepts of sub-aspects, everything in a restored document, and the aspects and concepts that a processed document already had when others were assigned to it (e.g. with `add_aspects()`) referenced equal copies with the same unique IDs. The copies took memory, as a restored document held a separate copy of a paragraph, with its sentences, for each reference to it, and went stale: what was changed in a paragraph of the document afterwards, e.g. its `custom_data`, did not reach them. Aspects and concepts are still copied when they are assigned, so what is assigned to a processed document or aspect references copies until an extraction method is called on the document. The serialized data is not changed. See the [migration guide](https://contextgem.shcherbak.ai/migration_v1/).
- The references of the extracted items of an aspect are now added to the references of the aspect by their unique IDs. Previously, a paragraph or a sentence that the aspect already referenced as an object with the same unique ID and other content, e.g. a copy without the sentences that were segmented later, was taken for another reference: `ValueError` was raised for duplicates, and the duplicate was left among the references of the aspect.
- The concepts of a sub-aspect are no longer replaced by copies when they are extracted: a concept taken from `sub_aspect.concepts` before `extract_concepts_from_aspect()` or `extract_all()` is the one that has the extracted items afterwards, as for the concepts of an aspect.
- With concurrency enabled, an error raised in one of the calls of an extraction, other than a failure of the model itself (a failed API request, a response cut off at the max output tokens, invalid data), is now raised as it is, as without concurrency. Such an error is e.g. the `ValueError` for a prompt that exceeds the context window of an LLM with no fallback LLM left to try, for `max_tokens` above the limit of the model, or for text concepts of a document that has no text. The other calls are stopped before the error is raised: their requests in flight are cancelled, no requests are sent afterwards, and the usage of the requests completed by then is recorded. Previously, when the aspects or concepts were extracted in several calls, such an error was handled as invalid data returned by the LLM: the call was made again, by the LLM or by its fallback LLM, before the error was raised. An LLM with `max_retries_invalid_data=0` and no fallback LLM failed with `ModelExtractionError` reporting invalid JSON instead, or only issued a warning about invalid JSON if `raise_exception_on_extraction_error=False` was passed, even when no request had been sent.
- The `reference_sentences` of an aspect with `reference_depth="sentences"` are now the sentences extracted for the aspect, i.e. the reference sentences of its extracted items, in the order of the items, each once. Previously, they were all the sentences of each reference paragraph of the aspect, including the sentences that were not extracted: a paragraph of five sentences of which one was extracted gave five reference sentences. The `reference_sentences` of the extracted items and the `reference_paragraphs` of the aspect are not affected, and the sub-aspects and the concepts of the aspect are extracted from its reference paragraphs, as before.
- An ID of a sentence that is not a number, in the output of an LLM for an aspect with `reference_depth="sentences"`, is now handled as any other invalid data returned by the LLM: the call is made again, up to `max_retries_invalid_data` times, and `ModelExtractionError` is raised, or a warning is logged, if the data stays invalid. Previously, such output raised `ValueError` right away, without the call being made again, unless the aspects were extracted in several concurrent calls.
- An ID of a paragraph or of a sentence that an LLM lists more than once, among those of an aspect or among the references of an extracted item of a concept, is now used once, as the LLM is instructed to list each ID once: the aspect gets one extracted item for the paragraph or the sentence, and the item of the concept references it once. Previously, an aspect got an extracted item for each time that the ID was listed, and for a concept, `ValueError` was raised.
- The usage and cost of a request to an LLM are now recorded also when an error is raised after the response to it was received, e.g. the `ValueError` for an aspect or a concept that another extraction of the same document processed while the request was in flight. This applies with and without concurrency, to the requests that are sent again because the LLM returned invalid data, to the requests to fallback LLMs, and to the LLMs of a model group. Previously, such a request was not recorded: `get_usage()` and `get_cost()` had neither its call, nor its tokens, nor its cost, although the request was sent and answered.
- With concurrency enabled, when one of the calls of an extraction fails for good, the other calls of the same model are now stopped before the error is raised: their requests in flight are cancelled, no requests are sent afterwards, the aspects and concepts extracted by then keep their items, and the usage of the requests completed by then is recorded. A call fails for good when its API request fails, or its response is cut off at the max output tokens, and there is no fallback model left to try (`ModelAPIError`), or when the model returned invalid data for it and the call is not made again (`ModelExtractionError`): the data is still invalid after the last retry, or the model has no fallback model and is not asked again for invalid data, i.e. it is an LLM with `max_retries_invalid_data=0` or a decision model. Previously, the other calls were completed before the error was raised, including the calls whose requests were not sent yet, e.g. as they waited for the `async_limiter`, so that e.g. with an invalid API key a request was still sent for each aspect or concept. Nothing changes when the failure does not fail the extraction: the other calls go on when a fallback model is yet to be tried, and when `raise_exception_on_extraction_error=False` is passed.
- A request to an LLM that is cancelled while it waits for the `async_limiter`, e.g. on a timeout set by the calling code, no longer leaves a coroutine that was never awaited. Previously, Python issued a `RuntimeWarning` for each such request ("coroutine ... was never awaited").
- The log of an extraction now tells what happened to a call that failed: a failed API request, a prompt that exceeds the context window of the LLM, and a response cut off at the max output tokens are each reported as such, and once. Previously, when the API request of an LLM failed, and a fallback LLM was configured or `raise_exception_on_extraction_error=False` was passed, the log also reported `LLM did not return valid JSON`, although the LLM returned nothing. The first call of a fallback LLM was logged as a retry for invalid data (e.g. `Retrying concepts with invalid JSON (1/3)`), whatever the failure it was tried for, and a request that still failed for unsupported params after they were dropped was not logged as failed. The retries of a fallback LLM for invalid data are now numbered among its own retries. Only log lines are changed: the exceptions and the warnings are the same.
- The `prompt_type` parameter of `DocumentLLM._update_default_prompt()` is now typed with the values that the method accepts, `"aspect"` and `"concept"`. Previously, it was typed with `"aspects"` and `"concepts"`, which the method rejects with `ValueError`, so that a type checker reported the calls that work.
- A request that still fails for its params when it is sent again with the unsupported params dropped is now reported as any other failed request is: one warning is logged for it when `raise_exception_on_extraction_error=False` is passed and there is no fallback model left to try. Previously, a warning was issued for it also when a fallback LLM took over and when `ModelAPIError` was raised, and two warnings when they were issued instead of the exception.
- The `json.JSONDecodeError` that `from_json()` raises for a string that is not a valid JSON, and `from_disk()` for a file that holds one, no longer holds the string. Previously, the whole string was kept in the `doc` attribute of the error, e.g. the data of an LLM with an API key that was added to it. The message of the error, with the position of what is invalid, is unchanged.
- `from_dict()` and `from_json()` now raise `ValueError` for data without the class name, e.g. an empty JSON object or a JSON array, as for the class names of the nested objects. Previously, they raised `KeyError`, or `TypeError` for a JSON value other than an object.
- The concepts of a sub-aspect are now extracted also when it takes more than one call. Previously, `extract_concepts_from_aspect()` and `extract_all()` raised `ValueError: Aspect ... must be assigned to the document` when a second call was made for the same sub-aspect: without concurrency, when `max_items_per_call` put its concepts into several calls or the concepts differed in their extraction params, e.g. one of them was extracted with justifications; with concurrency, when a call was made again, e.g. as the LLM returned invalid data for it.
- A fallback LLM that returns invalid data during extraction is now asked again up to its `max_retries_invalid_data` times after its first call, i.e. it is called up to `1 + max_retries_invalid_data` times, as a primary LLM is. Previously, the first call of a fallback LLM was counted as one of its retries: with `max_retries_invalid_data=3` (the default), it was called three times, while a primary LLM was called four times, and with `max_retries_invalid_data=1` it was not asked again at all. A fallback LLM with `max_retries_invalid_data=0` is called once, as before, and so is a fallback decision model. The number of retries reported when the data stays invalid, in `ModelExtractionError.retry_count`, in the text of the error (`(after N retries)`) and in the warning logged instead with `raise_exception_on_extraction_error=False`, is now the number of times that the last model tried was called again. Previously, the first call of a fallback LLM was counted there as a retry, so that one retry was reported for a fallback LLM with `max_retries_invalid_data=0`, which was called once. Nothing changes for the primary LLM, nor for a failed API request or a response cut off at the max output tokens, which are not requested again. See the [migration guide](https://contextgem.shcherbak.ai/migration_v1/).
- With the logger disabled (`CONTEXTGEM_LOGGER_LEVEL=OFF`), the non-actionable log messages of `litellm` are now hidden, as they are at any other level. Previously, the filter that hides them was installed only when the logger was enabled, so with the logger disabled before ContextGem was imported such messages were shown, e.g. a warning of `litellm` on each call of a sync method after the first one.
- `CONTEXTGEM_SUPPRESS_LITELLM_NOISE=0`, which disables the filter that hides the non-actionable log messages of `litellm`, now also takes effect when it is set after ContextGem was imported and `reload_logger_settings()` is called: the filter is removed, and is installed again once the variable is no longer set to `0`. Previously, the variable only kept the filter from being installed, and a filter that was already installed stayed.
- An ID of an aspect, a concept, a paragraph or a sentence in the output of an LLM is now read only if it is one of the IDs that the prompt shows, e.g. `A0`, `C1`, `P3` or `P3-S1`, with or without surrounding whitespace, and a sentence ID only for its own paragraph. Any other ID is handled as any other invalid data returned by the LLM: the call is made again, up to `max_retries_invalid_data` times, and `ModelExtractionError` is raised, or a warning is logged, if the data stays invalid. Previously, an ID was read by removing its prefix and converting the rest to a number, which also read IDs that the prompt does not show: `P1_0` was taken for the paragraph `P10`, `PP3`, `P+3`, `P03` and `P٣` (with an Arabic-Indic digit) for `P3`, and `0` for the aspect `A0`, while an ID with whitespace before it, e.g. `A0` after a space, was rejected. A sentence ID of another paragraph than the one that the LLM listed it for, e.g. `P4-S1` listed for the paragraph `P3`, was taken for the sentence of the listed paragraph with that number (`P3-S1`). An LLM that writes the IDs in another form than the prompt shows, e.g. `P03` or `3` for `P3`, is now asked again.
- A value of another type than the concept expects, returned by an LLM for a date concept (e.g. a number or `null` instead of a date string) or for a rating concept (e.g. the string `"3"` instead of the number 3), is now handled as any other invalid data returned by the LLM: the call is made again, up to `max_retries_invalid_data` times, and `ModelExtractionError` is raised, or a warning is logged, if the data stays invalid. Previously, such a value failed the extraction with `AttributeError` or `TypeError`, without the call being made again.
- The output of an LLM must now be valid JSON also in its numbers: `NaN`, `Infinity` and `-Infinity`, which JSON does not have, and a number too large for a float (e.g. `1e400`) make the output invalid data, for which the call is made again, up to `max_retries_invalid_data` times. Previously, they were read as floats that are not finite, so that e.g. a numerical concept could get an item with the value `nan` or `inf`, which `to_json()` then wrote as `NaN` or `Infinity`. An integer with more digits than Python converts (4,300 by default), and arrays or objects nested deeper than the JSON parser of Python can recurse, in the output of an LLM, are handled in the same way. Previously, they failed the extraction with `ValueError` or `RecursionError`.
- The `additional_context` of paragraphs and sentences is now cleaned before it is sent to an LLM, as their text is, and as it already was for decision models: control characters are removed, and whitespace, line breaks included, is collapsed to single spaces. Additional context of which nothing is left is not sent. Previously, it was put in the prompt as it was, so that e.g. a line break in it could break the structure of the prompt. The prompt now also tells the LLM about additional context only when it shows some. Previously, it did so also for additional context that it did not show: that of sentences when the sentences are not listed (`reference_depth="paragraphs"`), and that of a paragraph without text to show. The warning for additional context with line breaks now says that they are replaced with spaces.
- An output of an LLM that leaves out an aspect or a concept of the prompt is now handled as any other invalid data returned by the LLM: the call is made again, up to `max_retries_invalid_data` times, and `ModelExtractionError` is raised, or a warning is logged, if the data stays invalid. The prompt asks for an entry for each aspect and concept, with an empty list if nothing is extracted for it, which stays a valid answer. Previously, an aspect or a concept that the output left out was left unprocessed, without items and without a warning or an error, so that it could not be told from one for which nothing was found, other than by its being extracted again by the next extraction call.
- A concept with `singular_occurrence=True` now has one extracted item at most, as documented: an output of an LLM with more than one item for such a concept, in one entry or in several entries for it, is handled as any other invalid data returned by the LLM, i.e. the call is made again. No item, when there is nothing to extract, stays a valid answer. Previously, all the items that the LLM returned for the concept in one response were kept. The documentation of `singular_occurrence` now says "at most one item" where it said that a single item will be extracted.
- A `JsonObjectConcept` with a field named like an attribute of a Pydantic model, e.g. `json`, `copy`, `schema`, `dict` or `validate`, no longer issues a Pydantic warning ("Field name ... shadows an attribute in parent BaseModel") each time a value is validated, i.e. for each extracted item and each example. A field named `model_config` is now validated as any other field. Previously, no value was accepted for it, so that the concept could not be extracted.
- A `JsonObjectConcept` with a mapping whose keys are not strings, e.g. `dict[int, str]`, at any depth of its structure, is now rejected with `ValueError` when it is created, as the keys of a JSON object are strings. Previously, such a structure was accepted, while the LLM output for it, from JSON, was always rejected as invalid data, except for an empty mapping. A mapping with keys of a `Literal` of strings, e.g. `dict[Literal["a", "b"], int]`, is now also accepted in a structure given as classes (`JsonObjectClassStruct`), as it already was in a structure given as a dictionary.
- A `Literal` in the structure of a `JsonObjectConcept` now accepts a value only of the type of its own value: e.g. `Literal[1]` no longer accepts `true` or `1.0`, and `Literal[True]` no longer accepts `1`. Previously, Pydantic accepted a value that is equal to a value of the `Literal`, and the extracted item kept the value of the other type.
- A value of a `JsonObjectConcept` may now have an empty object nested in it where the structure allows it: the value of a mapping field with no entries (e.g. `{"scores": {}}` for `dict[str, int]`), or of a nested structure whose fields are all optional. Previously, such a value was rejected as invalid data, so that the LLM was asked again, and the extraction failed when it returned it each time. The value itself must still not be empty.
- The distributions declare `LICENSE` and `NOTICE` as their license files, and no other file. Previously, the default pattern of the build backend also took `LICENSES.md`, the license audit of the dependencies, and `licenseal.review.toml`, the review file of the audit tool, which are not licenses of the package, into the sdist and into the license files of the wheel.
- The default system message of a `DocumentLLM` now follows a change of `output_language` after the LLM is created, also through `DocumentModelGroup.group_update_output_language()`: it is rendered for the new output language, as for an LLM created with it. Previously, it kept the output language that the LLM was created with: changed to `"adapt"`, the LLM was not told by its system message to write in the language of the document, as the extraction prompts did tell it, and a warning wrongly said that `output_language` would take no effect; changed back to `"en"`, the system message still told the LLM to write in the language of the document, while the extraction prompts told it to write in English. A custom system message, including an empty one, is kept as it is.
- The warning issued when `output_language` is set together with a system message that is not the default one now says what is the case: the output language applies to the extraction prompts, while the system message gives no instruction on it, and in a chat it has no effect. Previously, the warning said that `output_language` would take no effect, and the documentation that it applies only with the default system message, while the extraction prompts follow it whatever the system message is.
- A SaT model in a local folder (`sat_model_id` set to the path of the folder) is now loaded without network access, as the documentation said, if the folder also has the tokenizer of the model (`tokenizer.json`). Previously, the tokenizer was always taken from Hugging Face, also for a local model, so that without network access and with no tokenizer in the cache of `huggingface_hub` the model failed to load, with an error that the folder does not contain a valid SaT model. A folder without `tokenizer.json` takes the tokenizer from Hugging Face, or from the cache, as before, and the error now names the tokenizer as a possible cause. The [documentation](https://contextgem.shcherbak.ai/documents/document_config/#sat-models-offline) now describes when a SaT model is used, and how to use one where Hugging Face cannot be reached: from a cache filled in advance, e.g. when a container image is built, or from a local folder.

## [0.27.0] - 2026-08-13

### Added

- Added `Document.get_paragraph_index()` and `Document.get_sentence_index()` for locating paragraph and sentence objects within a document. Lookups are keyed by unique ID rather than text equality, so paragraphs/sentences with identical text (e.g. duplicate clauses in a contract) resolve to their specific occurrences. This makes the methods suitable for locating `reference_paragraphs`/`reference_sentences` returned during extraction, including after serialization round-trips, which preserve unique IDs. Lookups are O(1) on average via lazily built internal caches that are validated against the live document state and do not affect document equality, serialization, or cloning.

### Changed

- Upgraded pinned dependency versions: `litellm==1.96.2`, `openai==2.54.0`, `genai-prices==0.1.2`. Versions remain pinned to maintain stability and avoid occasional breaking changes and API inconsistencies observed in previous unpinned releases.

## [0.26.0] - 2026-07-28

### Added

- Added `"none"` and `"max"` reasoning effort values, extending the accepted set to the full vocabulary supported by litellm. `"none"` explicitly disables reasoning on models that support this value (e.g. newer gpt-5.x models, where omitting the parameter no longer disables reasoning), which differs from the default `None` (parameter not sent, provider default applies). `"max"` maps to the top effort level on Anthropic Claude models.

### Changed

- Model-specific support for `reasoning_effort` values is no longer validated by ContextGem: the hardcoded per-model checks (`"minimal"` only for gpt-5 models, `"xhigh"` only for gpt-5.2 models) were removed, as such hardcoded checks go stale with new model releases (e.g. gpt-5.3 and later gpt-5.x models, as well as newer Anthropic Claude models, also support `"xhigh"`). Validation is delegated to litellm / the provider API, which rejects unsupported model/effort combinations at request time. Configurations that previously raised `ValueError` at initialization now construct successfully and fail at request time if unsupported.
- Upgraded pinned dependency versions: `litellm==1.93.0`, `openai==2.49.0`, `genai-prices==0.0.72`. Versions remain pinned to maintain stability and avoid occasional breaking changes and API inconsistencies observed in previous unpinned releases.

### Fixed

- Fixed missing quotes in the aspect extraction prompt's JSON answer format. (PR [#96](https://github.com/shcherbak-ai/contextgem/pull/96))
- `top_p` now defaults to `None` (only `temperature` is sent) for compatibility with providers that reject requests setting both `temperature` and `top_p` (e.g. Claude 4.x models). (PR [#97](https://github.com/shcherbak-ai/contextgem/pull/97))

## [0.25.1] - 2026-06-06

### Added

- Added licenseal-based dependency license audit artifacts (`LICENSES.md`, `licenseal.review.toml`) and CI workflow.

### Fixed

- Fixed `Literal` type-hint serialization/deserialization so booleans, `None`, quoted strings, commas, and backslashes round-trip without being coerced or truncated.
- Fixed JSON Schema generation for mixed-type `Literal` enums and self-/mutually-referential class annotations, avoiding invalid `type` declarations and recursion failures.
- Fixed stale aspect nesting levels when reusing a sub-aspect as a document-level aspect via construction, assignment, `add_aspects()`, or pipeline assignment.
- Fixed deserialization paths that restored private attributes directly and could bypass property validation or validation that depends on restored private state.

## [0.25.0] - 2026-05-07

### Changed

- Concurrent fan-out for sub-aspect/sub-concept extraction and failed-chunk retries: when `use_concurrency=True`, these now run via `asyncio.gather` instead of awaiting per item, reducing wall-clock latency for documents whose aspects contain sub-aspect groups, and for retry batches when several chunks return invalid data at once.
- Upgraded pinned dependency version: `genai-prices==0.0.59`. Versions remain pinned to maintain stability and avoid occasional breaking changes and API inconsistencies observed in previous unpinned releases.

## [0.24.0] - 2026-05-05

### Added

- Runtime network egress scopes via [tethered](https://github.com/shcherbak-ai/tethered) on the two non-LLM paths ContextGem controls: SaT model downloads (HuggingFace) in `_load_sat_model`, and genai-prices pricing-data refresh (raw.githubusercontent.com) in `_calculate_auto_pricing_costs`. Each scope carries a `hint=` so that, if a host application's `tethered.activate()` blocks the call, the resulting `EgressBlocked` traceback names the host and the escape hatch (e.g. `paragraph_segmentation_mode='newlines'`, `auto_pricing_refresh=False`). LLM API calls are deliberately **not** scoped — endpoints are user-configured and remain governed by the host application's own policy.

### Changed

- Promoted `tethered` from a development-only dependency to a runtime dependency to support the production scopes above.

## [0.23.0] - 2026-05-04

### Changed

- Upgraded pinned dependency versions: `litellm==1.83.14`, `openai==2.24.0`, `genai-prices==0.0.57`. Versions remain pinned to maintain stability and avoid occasional breaking changes and API inconsistencies observed in previous unpinned releases.

### Docs

- Updated docs.

## [0.22.0] - 2026-03-16

### Added

- Network egress control in tests using [tethered](https://github.com/shcherbak-ai/tethered): enforces socket-level blocking of unauthorized outbound connections during VCR cassette replay, recording, and non-VCR tests.

### Changed

- Upgraded pinned dependency versions: `litellm==1.82.2`, `genai-prices==0.0.55`. Versions remain pinned to maintain stability and avoid occasional breaking changes and API inconsistencies observed in previous unpinned releases.

### Deprecated

- `DocxConverter` is deprecated and will be removed in v1.0.0. Use dedicated document conversion libraries (e.g., [Docling](https://github.com/docling-project/docling), [MarkItDown](https://github.com/microsoft/markitdown)) to convert files to text, then pass the result to `Document(raw_text=...)`.

### Removed

- Removed `llms.txt` generation (build script, pre-commit hook, and Sphinx integration). Use `AGENTS.md` and `CLAUDE.md` for AI assistant context instead.
- Removed `tests/url_security.py` cassette URL validation — replaced by tethered egress control.

## [0.21.0] - 2026-02-22

### Added

- Python 3.14 support.

### Fixed

- Fixed `Union.__getitem__()` incompatibility on Python 3.14, which caused `JsonObjectConcept` structure validation to fail when using complex union/optional type annotations (e.g., `Optional[Literal[...] | Literal[...]]`).
- Fixed incomplete `types.UnionType` detection in type normalization and validation, ensuring union types created with the `|` operator (Python 3.10+) are handled consistently across Python 3.10–3.14.

## [0.20.0] - 2026-02-22

### Added

- Auto-generate tool schemas from `@register_tool` decorated functions. Pass functions directly to `tools=[...]` — schemas are built automatically from type hints and docstrings. Explicit OpenAI-compatible schema dicts remain supported for full backward compatibility.
- Added `docstring-parser` dependency for extracting tool parameter descriptions from Sphinx/reST, Google, and NumPy style docstrings.

### Fixed

- Deterministic tool schema generation: `required` field ordering in auto-generated schemas is now sorted, preventing non-deterministic output from `frozenset` iteration across Python process invocations.
- Pinned `onnxruntime<1.24.0` for Python 3.10, as `onnxruntime` 1.24+ dropped Python 3.10 wheels. Python 3.11+ is unaffected and uses the latest version.

### Changed

- Upgraded pinned dependency versions: `litellm==1.81.14`, `openai==2.21.0`, `genai-prices==0.0.54`. Versions remain pinned to maintain stability and avoid occasional breaking changes and API inconsistencies observed in previous unpinned releases.

### Docs

- Added dedicated "Chat with Tools" documentation page with examples for auto-schema generation, supported type hints, `TypedDict` usage, custom schema overrides, and tool configuration options.
- Simplified quickstart tools example using the new `@register_tool` function-passing syntax.
- Updated `CONTRIBUTING.md` with AI assistant guidance and Fabric commands.

## [0.19.4] - 2025-12-19

### Fixed

- Applied fix for missing quote in JSON example format within prompt template. (PR [#86](https://github.com/shcherbak-ai/contextgem/pull/86))

### Added

- Added support for `reasoning_effort="xhigh"` for gpt-5.2 models.

### Changed

- Upgraded pinned dependency versions: `litellm==1.80.10`, `openai==2.13.0`, `genai-prices==0.0.49`. Versions remain pinned to maintain stability and avoid occasional breaking changes and API inconsistencies observed in previous unpinned releases.

## [0.19.3] - 2025-11-16

### Changed

- Upgraded pinned dependency versions: `litellm==1.80.0`, `openai==2.8.0`, `genai-prices==0.0.39`. Versions remain pinned to maintain stability and avoid occasional breaking changes and API inconsistencies observed in previous unpinned releases.

### Note

- The litellm 1.80.0 upgrade introduces Pydantic serialization warnings during async cleanup phases. These warnings are non-actionable and do not affect functionality. This is a known upstream issue tracked at [litellm PR #16299](https://github.com/BerriAI/litellm/pull/16299). ContextGem suppresses these warnings within its execution contexts; warnings may appear only during cleanup phases after operations complete.

## [0.19.2] - 2025-09-30

### Fixed

- Logging system refactored to use Python's standard library logging with namespaced logger (`contextgem`) for production-ready integration. Eliminates global state pollution, prevents conflicts with host application logging, and enables independent configuration. Replaced Loguru with colorlog for colored output.

## [0.19.1] - 2025-09-19

### Changed

- Enhanced documentation with pretty URLs (removing `.html` extensions) for improved SEO and user experience
- Added official documentation source notice to prevent confusion with unauthorized copies or mirrors

## [0.19.0] - 2025-09-08

### Added

- Tool calling support in `DocumentLLM.chat(...)`.

## [0.18.0] - 2025-09-01

### Added

- Chat: Added optional `chat_session` parameter (accepts a `ChatSession`) to preserve message history across turns in `DocumentLLM.chat(...)`. When this parameter is omitted, chat is single-turn, without message history.

## [0.17.1] - 2025-08-26

### Changed

- `DocxConverter`: Conversion speed improved by ~2X, significantly reducing processing time for DOCX files.

## [0.17.0] - 2025-08-24

### Added

- Multimodal LLM roles (`"extractor_multimodal"` and `"reasoner_multimodal"`) to support extraction of multimodal document-level concepts from both text and images. Previously, only text and vision roles were supported, requiring choosing either text or image context for extraction, not both.

## [0.16.1] - 2025-08-19

### Fixed

- Added support for `"minimal"` reasoning effort for gpt-5 models.

## [0.16.0] - 2025-08-19

### Added

- Reasoning-aware extraction prompts: Automatically enables private chain-of-thought guidance on models that support reasoning, yielding higher-quality outputs (no change for other models).

## [0.15.0] - 2025-08-14

### Added

- Auto-pricing for LLMs: enable via `auto_pricing=True` to automatically estimate costs using pydantic's `genai-prices`; optional `auto_pricing_refresh=True` refreshes cached price data at runtime.

### Refactor

- Public API made more consistent and stable: user-facing classes are now thin, well-documented facades over internal implementations. No behavior changes.
- Internal reorganization for maintainability and future-proofing.

### Docs

- Added guidance for configuring auto-pricing for LLMs.

## [0.14.4] - 2025-08-08

### Fixed

- Suppressed noisy LiteLLM proxy missing-dependency error logs (prompting to install `litellm[proxy]`) emitted by `litellm>=1.75.2` during LLM API calls. ContextGem does not require LiteLLM proxy features. Suppression is scoped to LiteLLM loggers.

## [0.14.3] - 2025-08-08

### Fixed

- Enabled `reasoning_effort` parameter for gpt-5 models by explicitly forwarding it via `allowed_openai_params`, since `litellm.get_supported_openai_params()` does not yet include this parameter for gpt-5 models.

## [0.14.2] - 2025-08-06

### Added

- Added warning for `gpt-oss` models used with `lm_studio/` provider due to performance issues (according to tests), with a recommendation to use Ollama as a working alternative (e.g., `ollama_chat/gpt-oss:20b`).

## [0.14.1] - 2025-08-06

### Added

- Added step-by-step usage guide in README, with brief descriptions of core components.
- Added new documentation on documents, extraction pipelines, and logging configuration.

### Changed

- Renamed `DocumentPipeline` to `ExtractionPipeline` to better reflect its purpose and scope. `DocumentPipeline` is maintained as a deprecated wrapper class for backwards compatibility until v1.0.0.
- Simplified logging config to use a single environment variable.

## [0.14.0] - 2025-08-02

### Added

- Added utility function `create_image()` for flexible image creation from various sources (file paths, PIL objects, file-like objects, raw bytes) with automatic MIME type detection.

### Changed

- Updated `image_to_base64()` utility function to accept more image source types (file-like objects and raw bytes) in addition to file paths.
- Made `temperature` and `top_p` parameters for DocumentLLM optional.

## [0.13.0] - 2025-07-30

### Changed

- Enhanced LLM prompts with XML tags for improved instruction clarity and higher-quality extraction outputs.
- Updated LabelConcept documentation with clearer distinction between multi-label and multi-class classification types.

### Fixed

- Fixed a bug where LabelConcept with multi-class classification type did not always return a label, as expected for multi-class classification tasks.

## [0.12.1] - 2025-07-27

### Added

- Explicit declaration of model vision capabilities: Added support for explicitly declaring vision capability when `litellm.supports_vision()` does not correctly identify a model's vision support. If a LLM is configured as a vision model and genuinely supports vision, but litellm fails to detect this capability, a warning will be issued. Users can manually set `_supports_vision=True` on the model instance to declare the capability and allow the model to accept image inputs.
- Warning for Ollama vision models: Added a warning prompting users to use the `ollama/` prefix instead of `ollama_chat/` for vision models, as `ollama_chat/` does not currently support image inputs.

### Changed

- Updated documentation to address vision capability detection issues and provide guidance on manual overrides.

## [0.12.0] - 2025-07-22

### Fixed

- BooleanConcept extraction for valid False values: Improved instructions in the concepts extraction prompt to fix a bug where no items were extracted for BooleanConcept with expected valid False values. The concept could be incorrectly considered "not addressed", resulting in empty extraction results.

### Changed

- Enhanced documentation: Added more details to parameter tables for Aspects API, Concepts API, and LLM config documentation.

## [0.11.1] - 2025-07-11

### Fixed

- Allow disabling system message (e.g. for basic chat interactions): Added support for omitting system messages in DocumentLLM by allowing empty strings, which prevents sending any system message to the LLM. Introduced a warning in `llm.chat()/llm.chat_async()` when the default system message (optimized for extraction tasks) is used. Updated initialization to set default system message only when needed, ensuring flexibility for basic chat without a system message.

## [0.11.0] - 2025-07-10

### Added

- Support for litellm versions >1.71.1: ContextGem now supports newer litellm versions that were previously incompatible with tests due to underlying transport changes (removal of httpx-aiohttp dependency) introduced after v1.71.1, which affected VCR recording used in testing.

## [0.10.0] - 2025-07-07

### Added

- RatingConcept now supports tuple format for rating scales: Use `(start, end)` tuples instead of `RatingScale` objects for simpler API. Example: `rating_scale=(1, 5)` instead of `rating_scale=RatingScale(start=1, end=5)`.

### Deprecated

- RatingScale class is deprecated and will be removed in v1.0.0. Use tuple format `(start, end)` instead for rating scales in RatingConcept.

## [0.9.0] - 2025-07-02

### Added

- New exception handling for LLM extraction methods: Added `raise_exception_on_extraction_error` parameter (default is True) to LLM extraction methods. Controls whether to raise an exception when LLM returns invalid data (`LLMExtractionError`) or when there is an error calling LLM API (`LLMAPIError`). When False, warnings are issued and no extracted items are returned.

## [0.8.2] - 2025-06-25

### Changed

- Improved prompts

## [0.8.1] - 2025-06-23

### Added

- Documentation on troubleshooting issues with small models.

## [0.8.0] - 2025-06-22

### Changed

- Deferred SaT segmentation: SaT segmentation is now performed only when actually needed, improving both document initialization and extraction performance, as some extraction workflows may not require SaT segmentation.

## [0.7.0] - 2025-06-16

### Added

- DocxConverter upgrade: migrated to high-performance lxml library for parsing DOCX document structure, added processing of links and inline formatting, improved conversion accuracy.
- Integrated Bandit security scanning across development pipeline.

### Changed

- Updated documentation to reflect the above changes.

## [0.6.1] - 2025-06-04

### Changed

- Updated documentation for LM Studio models to clarify dummy API key requirement

## [0.6.0] - 2025-06-03

### Added

- LabelConcept - a classification concept type that categorizes content using predefined labels.

## [0.5.0] - 2025-05-29

### Fixed

- Params handling for reasoning (CoT-capable) models other than OpenAI o-series. Enabled automatic retry of LLM calls with dropping unsupported params if such unsupported params were set for the model. Improved handling and validation of LLM call params.

### Changed

- Migrated to wtpsplit-lite - a lightweight version of wtpsplit that only retains accelerated ONNX inference of SaT models with minimal dependencies.

## [0.4.1] - 2025-05-26

### Added

- Comprehensive docs on extracting aspects, extracting concepts, and LLM extraction methods

## [0.4.0] - 2025-05-20

### Added

- Support for local SaT model paths in Document's `sat_model_id` parameter

## [0.3.0] - 2025-05-19

### Added

- Expanded JsonObjectConcept to support nested class hierarchies, nested dictionary structures, lists containing objects, and literal types.

## [0.2.4] - 2025-05-09

### Fixed

- Removed 'think' tags and content from LLM outputs (e.g. when using DeepSeek R1 via Ollama) which was breaking JSON parsing and validation

### Added

- Documentation for cloud/local LLMs and LLM configuration guide

## [0.2.3] - 2025-05-04

### Changed

- Updated litellm dependency version after encoding bug has been fixed upstream

## [0.2.2] - 2025-05-02

### Refactor

- Refactored DOCX converter internals for better maintainability

## [0.2.1] - 2025-04-30

### Fixed

- Fixed litellm dependency issue, pinning to version ==1.67.1 to avoid encoding bug in newer versions of litellm

## [0.2.0] - 2025-04-21

### Added

- Added DocxConverter for converting DOCX files into ContextGem Document objects

[Unreleased]: https://github.com/shcherbak-ai/contextgem/compare/v1.7.0...HEAD
[1.7.0]: https://github.com/shcherbak-ai/contextgem/compare/v1.6.0...v1.7.0
[1.6.0]: https://github.com/shcherbak-ai/contextgem/compare/v1.5.1...v1.6.0
[1.5.1]: https://github.com/shcherbak-ai/contextgem/compare/v1.5.0...v1.5.1
[1.5.0]: https://github.com/shcherbak-ai/contextgem/compare/v1.4.1...v1.5.0
[1.4.1]: https://github.com/shcherbak-ai/contextgem/compare/v1.4.0...v1.4.1
[1.4.0]: https://github.com/shcherbak-ai/contextgem/compare/v1.3.0...v1.4.0
[1.3.0]: https://github.com/shcherbak-ai/contextgem/compare/v1.2.1...v1.3.0
[1.2.1]: https://github.com/shcherbak-ai/contextgem/compare/v1.2.0...v1.2.1
[1.2.0]: https://github.com/shcherbak-ai/contextgem/compare/v1.1.0...v1.2.0
[1.1.0]: https://github.com/shcherbak-ai/contextgem/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/shcherbak-ai/contextgem/compare/v0.27.0...v1.0.0
[0.27.0]: https://github.com/shcherbak-ai/contextgem/compare/v0.26.0...v0.27.0
[0.26.0]: https://github.com/shcherbak-ai/contextgem/compare/v0.25.1...v0.26.0
[0.25.1]: https://github.com/shcherbak-ai/contextgem/compare/v0.25.0...v0.25.1
[0.25.0]: https://github.com/shcherbak-ai/contextgem/compare/v0.24.0...v0.25.0
[0.24.0]: https://github.com/shcherbak-ai/contextgem/compare/v0.23.0...v0.24.0
[0.23.0]: https://github.com/shcherbak-ai/contextgem/compare/v0.22.0...v0.23.0
[0.22.0]: https://github.com/shcherbak-ai/contextgem/compare/v0.21.0...v0.22.0
[0.21.0]: https://github.com/shcherbak-ai/contextgem/compare/v0.20.0...v0.21.0
[0.20.0]: https://github.com/shcherbak-ai/contextgem/compare/v0.19.4...v0.20.0
[0.19.4]: https://github.com/shcherbak-ai/contextgem/compare/v0.19.3...v0.19.4
[0.19.3]: https://github.com/shcherbak-ai/contextgem/compare/v0.19.2...v0.19.3
[0.19.2]: https://github.com/shcherbak-ai/contextgem/compare/v0.19.1...v0.19.2
[0.19.1]: https://github.com/shcherbak-ai/contextgem/compare/v0.19.0...v0.19.1
[0.19.0]: https://github.com/shcherbak-ai/contextgem/compare/v0.18.0...v0.19.0
[0.18.0]: https://github.com/shcherbak-ai/contextgem/compare/v0.17.1...v0.18.0
[0.17.1]: https://github.com/shcherbak-ai/contextgem/compare/v0.17.0...v0.17.1
[0.17.0]: https://github.com/shcherbak-ai/contextgem/compare/v0.16.1...v0.17.0
[0.16.1]: https://github.com/shcherbak-ai/contextgem/compare/v0.16.0...v0.16.1
[0.16.0]: https://github.com/shcherbak-ai/contextgem/compare/v0.15.0...v0.16.0
[0.15.0]: https://github.com/shcherbak-ai/contextgem/compare/v0.14.4...v0.15.0
[0.14.4]: https://github.com/shcherbak-ai/contextgem/compare/v0.14.3...v0.14.4
[0.14.3]: https://github.com/shcherbak-ai/contextgem/compare/v0.14.2...v0.14.3
[0.14.2]: https://github.com/shcherbak-ai/contextgem/compare/v0.14.1...v0.14.2
[0.14.1]: https://github.com/shcherbak-ai/contextgem/compare/v0.14.0...v0.14.1
[0.14.0]: https://github.com/shcherbak-ai/contextgem/compare/v0.13.0...v0.14.0
[0.13.0]: https://github.com/shcherbak-ai/contextgem/compare/v0.12.1...v0.13.0
[0.12.1]: https://github.com/shcherbak-ai/contextgem/compare/v0.12.0...v0.12.1
[0.12.0]: https://github.com/shcherbak-ai/contextgem/compare/v0.11.1...v0.12.0
[0.11.1]: https://github.com/shcherbak-ai/contextgem/compare/v0.11.0...v0.11.1
[0.11.0]: https://github.com/shcherbak-ai/contextgem/compare/v0.10.0...v0.11.0
[0.10.0]: https://github.com/shcherbak-ai/contextgem/compare/v0.9.0...v0.10.0
[0.9.0]: https://github.com/shcherbak-ai/contextgem/compare/v0.8.2...v0.9.0
[0.8.2]: https://github.com/shcherbak-ai/contextgem/compare/v0.8.1...v0.8.2
[0.8.1]: https://github.com/shcherbak-ai/contextgem/compare/v0.8.0...v0.8.1
[0.8.0]: https://github.com/shcherbak-ai/contextgem/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/shcherbak-ai/contextgem/compare/v0.6.1...v0.7.0
[0.6.1]: https://github.com/shcherbak-ai/contextgem/compare/v0.6.0...v0.6.1
[0.6.0]: https://github.com/shcherbak-ai/contextgem/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/shcherbak-ai/contextgem/compare/v0.4.1...v0.5.0
[0.4.1]: https://github.com/shcherbak-ai/contextgem/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/shcherbak-ai/contextgem/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/shcherbak-ai/contextgem/compare/v0.2.4...v0.3.0
[0.2.4]: https://github.com/shcherbak-ai/contextgem/compare/v0.2.3...v0.2.4
[0.2.3]: https://github.com/shcherbak-ai/contextgem/compare/v0.2.2...v0.2.3
[0.2.2]: https://github.com/shcherbak-ai/contextgem/compare/v0.2.1...v0.2.2
[0.2.1]: https://github.com/shcherbak-ai/contextgem/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/shcherbak-ai/contextgem/compare/v0.1.2...v0.2.0
