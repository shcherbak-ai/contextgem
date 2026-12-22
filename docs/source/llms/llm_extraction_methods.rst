.. meta::
   :description: The methods that extract aspects and concepts from a document or from its aspects with DocumentLLM, DocumentModelGroup and DocumentDecisionModel, their parameters, and how to resume an extraction that failed.


Extraction Methods
==================

This guide documents the extraction methods provided by the :class:`~contextgem.public.llms.DocumentLLM` and :class:`~contextgem.public.models.DocumentModelGroup` classes for extracting aspects and concepts from documents using large language models.

The same methods, with the same parameters, are provided by the :class:`~contextgem.public.decision_models.DocumentDecisionModel` class, for the aspects and concepts that a decision model can extract. With a decision model, ``max_paragraphs_to_analyze_per_call`` applies to concepts, which are then extracted from the text in parts, with one extracted item for each part (a concept with ``singular_occurrence=True`` is then rejected), and changes nothing for aspects, while ``max_images_to_analyze_per_call`` is not applied. See :doc:`../decision_models/decision_models`.

.. _llm-extraction-params-label:

The aspects, or the concepts, that one call extracts have the same extraction parameters: ``add_justifications``, ``justification_depth``, ``justification_max_sents``, ``add_references`` and ``reference_depth``, and, for concepts, ``modality``. Those that differ in any of them are extracted in separate calls, each with its own prompt, and ``max_items_per_call`` splits each group further. In a model group, each model extracts the aspects and concepts of its role.

|

📄🧠 Complete Document Processing
-----------------------------------

:meth:`~contextgem.public.llms.DocumentLLM.extract_all`
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Performs comprehensive extraction by processing a :class:`~contextgem.public.documents.Document` for all :class:`~contextgem.public.aspects.Aspect` and :class:`~contextgem.internal.base.concepts._Concept` instances. This is the most commonly used method for complete document analysis.

.. note::
   See supported concept types in :doc:`../concepts/supported_concepts`. All public concept types inherit from the internal :class:`~contextgem.internal.base.concepts._Concept` base class.

**Method Signature:**

.. code-block:: python

   def extract_all(
       self,
       document: Document,
       *,
       overwrite_existing: bool = False,
       skip_processed: bool = False,
       max_items_per_call: int = 0,
       use_concurrency: bool = False,
       max_paragraphs_to_analyze_per_call: int = 0,
       max_images_to_analyze_per_call: int = 0,
       raise_exception_on_extraction_error: bool = True,
   ) -> Document

.. note::
   An async equivalent :meth:`~contextgem.public.llms.DocumentLLM.extract_all_async` is also available.

**Parameters:**

.. list-table::
   :header-rows: 1
   :widths: 15 15 10 60

   * - Parameter
     - Type
     - Default
     - Description
   * - ``document``
     - ``Document``
     - (Required)
     - The document with attached :class:`~contextgem.public.aspects.Aspect` and/or :class:`~contextgem.internal.base.concepts._Concept` instances to extract.
   * - ``overwrite_existing``
     - ``bool``
     - ``False``
     - Whether to extract already processed :class:`~contextgem.public.aspects.Aspect` and :class:`~contextgem.internal.base.concepts._Concept` instances again. This is particularly useful when reprocessing documents with updated models or extraction parameters. With ``True``, what was extracted for all the aspects and concepts of the document is removed before the first request: an aspect or a concept that is then not extracted, e.g. as its call fails, or as its aspect has no paragraphs any more, has no items, and not the earlier ones. To keep the earlier results in case the new extraction fails, extract from a copy of the document (``document.clone()``) and go on with the copy when it succeeds. With ``False``, instances that were already processed raise ``ValueError``, unless ``skip_processed=True`` is set.
   * - ``skip_processed``
     - ``bool``
     - ``False``
     - Whether to leave the :class:`~contextgem.public.aspects.Aspect` and :class:`~contextgem.internal.base.concepts._Concept` instances that are already processed as they are, and to extract only the others, e.g. to complete an extraction that failed half way. The sub-aspects and the concepts of a processed aspect are extracted if they are not processed themselves, unless nothing was found for the aspect, i.e. there is no text to extract them from. With ``overwrite_existing=True`` as well, ``ValueError`` is raised. See :ref:`llm-resume-extraction-label`.
   * - ``max_items_per_call``
     - ``int``
     - ``0``
     - Maximum number of :class:`~contextgem.public.aspects.Aspect` and/or :class:`~contextgem.internal.base.concepts._Concept` instances with the same extraction parameters to process in a single LLM call (single LLM prompt). ``0`` (default) means all aspect and/or concept instances with the same extraction params in one call, or, with ``use_concurrency=True``, each of them in a call of its own. This is particularly useful for complex tasks or long documents to prevent prompt overloading and allow the LLM to focus on a smaller set of extraction tasks at once.
   * - ``use_concurrency``
     - ``bool``
     - ``False``
     - Enable concurrent processing of multiple :class:`~contextgem.public.aspects.Aspect` and/or :class:`~contextgem.internal.base.concepts._Concept` instances. Can significantly reduce processing time by executing multiple extraction tasks in parallel, especially beneficial for documents with many aspects and concepts. However, it might cause rate limit errors with LLM providers. When enabled, adjust the ``async_limiter`` on your :class:`~contextgem.public.llms.DocumentLLM` to control request frequency (default is 10 acquisitions per 10 seconds). With concurrency enabled, each aspect/concept is processed in a separate LLM call (LLM prompt), unless ``max_items_per_call`` is set to a higher number: as each call is sent the text, separate calls increase the LLM API costs. See :doc:`../optimizations/optimization_speed` for examples of concurrency configuration.
   * - ``max_paragraphs_to_analyze_per_call``
     - ``int``
     - ``0``
     - Maximum paragraphs to include in a single LLM call (single LLM prompt). ``0`` means all paragraphs. A negative value raises ``ValueError``. This parameter is crucial when working with long documents that exceed the LLM's context window. By limiting the number of paragraphs per call, you can ensure the LLM processes the document in manageable segments while maintaining semantic coherence. This prevents token limit errors and often improves extraction quality by allowing the model to focus on smaller portions of text at a time. For more details on handling long documents, see :doc:`../optimizations/optimization_long_docs`.
   * - ``max_images_to_analyze_per_call``
     - ``int``
     - ``0``
     - Maximum :class:`~contextgem.public.images.Image` instances to analyze in a single LLM call (single LLM prompt). ``0`` means all images. A negative value raises ``ValueError``. This parameter is crucial when working with documents containing multiple images that might exceed the LLM's context window. By limiting the number of images per call, you can ensure the LLM processes the document's visual content in manageable batches. Relevant only when extracting document-level concepts with the ``"image"`` or ``"multimodal"`` modality from document images. See :ref:`vision-concept-extraction-label` for an example of extracting concepts from document images.
   * - ``raise_exception_on_extraction_error``
     - ``bool``
     - ``True``
     - Whether to raise an exception if the extraction fails due to invalid data returned by a model or an error in the model API. If True (default): if the model returns invalid data, :class:`~contextgem.public.exceptions.ModelExtractionError` will be raised, and if the model API call fails or the response is cut off at the max output tokens, :class:`~contextgem.public.exceptions.ModelAPIError` will be raised, and if the model or its provider declines to answer, :class:`~contextgem.public.exceptions.ModelRefusalError` will be raised (see :ref:`llm-refusals-label`). All can be imported from ``contextgem``. If False, a warning is logged instead: the aspects or concepts of the call that failed get no items, and their ``is_processed`` is ``False`` (see :ref:`llm-is-processed-label`), while the others are extracted. The concepts of an aspect that could not be extracted are then left out, with a warning that names them, and the concepts of the other aspects and of the document are extracted.

|

**Return Value:**

Returns the same :class:`~contextgem.public.documents.Document` instance passed as input, but with all attached :class:`~contextgem.public.aspects.Aspect` and :class:`~contextgem.internal.base.concepts._Concept` instances populated with their extracted items. The document's aspects and concepts will have their ``extracted_items`` field populated with the extracted information, and if applicable, ``reference_paragraphs``/ ``reference_sentences`` will be set based on the extraction parameters. The exact structure of references depends on the ``reference_depth`` setting of each aspect and concept.

**Example Usage:**

.. literalinclude:: ../../../dev/usage_examples/docs/llms/llm_extraction_methods/extract_all.py
   :language: python
   :caption: Extracting all aspects and concepts from a document

|

📄 Aspect Extraction Methods
-----------------------------

:meth:`~contextgem.public.llms.DocumentLLM.extract_aspects_from_document`
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Extracts :class:`~contextgem.public.aspects.Aspect` instances from a :class:`~contextgem.public.documents.Document`.

**Method Signature:**

.. code-block:: python

   def extract_aspects_from_document(
       self,
       document: Document,
       *,
       from_aspects: list[Aspect] | None = None,
       overwrite_existing: bool = False,
       skip_processed: bool = False,
       max_items_per_call: int = 0,
       use_concurrency: bool = False,
       max_paragraphs_to_analyze_per_call: int = 0,
       raise_exception_on_extraction_error: bool = True,
   ) -> list[Aspect]

.. note::
   An async equivalent :meth:`~contextgem.public.llms.DocumentLLM.extract_aspects_from_document_async` is also available.

**Parameters:**

.. list-table::
   :header-rows: 1
   :widths: 15 15 10 60

   * - Parameter
     - Type
     - Default
     - Description
   * - ``document``
     - ``Document``
     - (Required)
     - The document with attached :class:`~contextgem.public.aspects.Aspect` instances to be extracted.
   * - ``from_aspects``
     - ``list[Aspect] | None``
     - ``None``
     - Specific aspects to extract from the document. If ``None``, extracts all aspects attached to the document. This allows you to selectively process only certain aspects rather than the entire set. Each aspect listed stands for the aspect of the document that it is, or else for the one with the same definition, i.e. with the same parameters, its concepts and sub-aspects included, and ``custom_data`` left out, e.g. for the copy that the document made of it when you added it. It makes no difference what is already extracted for either. The document's own aspect is extracted and returned, and the object you pass is not changed. An aspect that stands for none raises ``ValueError``, e.g. one with another description, or the object you added once a concept is added to the document's own: get the document's own with ``get_aspect_by_name()``. An aspect that is listed more than once is extracted once.
   * - ``overwrite_existing``
     - ``bool``
     - ``False``
     - Whether to extract already processed aspects again. This is particularly useful when reprocessing documents with updated models or extraction parameters. With ``True``, what was extracted for the aspects of the call is removed before its first request: an aspect that is then not extracted, e.g. as its call fails, has no items, and not the earlier ones. To keep the earlier results in case the new extraction fails, extract from a copy of the document (``document.clone()``) and go on with the copy when it succeeds. What was extracted from the earlier paragraphs of these aspects is removed as well: for their sub-aspects, which the call extracts again, and for the concepts of both, which it does not extract. These concepts have no items until you extract them again, with :meth:`~contextgem.public.llms.DocumentLLM.extract_concepts_from_aspect`. To extract everything again in one call, use :meth:`~contextgem.public.llms.DocumentLLM.extract_all`. With ``False``, instances that were already processed raise ``ValueError``, unless ``skip_processed=True`` is set.
   * - ``skip_processed``
     - ``bool``
     - ``False``
     - Whether to leave the aspects that are already processed as they are, and to extract only the others, e.g. to complete an extraction that failed half way. The sub-aspects of a processed aspect are extracted if they are not processed themselves, e.g. one that you added to the aspect after it was extracted, unless nothing was found for the aspect, i.e. there is no text to extract them from. All the aspects of the call are returned. With ``overwrite_existing=True`` as well, ``ValueError`` is raised. See :ref:`llm-resume-extraction-label`.
   * - ``max_items_per_call``
     - ``int``
     - ``0``
     - Maximum number of :class:`~contextgem.public.aspects.Aspect` instances with the same extraction parameters to process in a single LLM call (single LLM prompt). ``0`` (default) means all aspect instances with the same extraction params in one call, or, with ``use_concurrency=True``, each of them in a call of its own. This is particularly useful for complex tasks or long documents to prevent prompt overloading and allow the LLM to focus on a smaller set of extraction tasks at once.
   * - ``use_concurrency``
     - ``bool``
     - ``False``
     - Enable concurrent processing of multiple :class:`~contextgem.public.aspects.Aspect` instances. Can significantly reduce processing time by executing multiple extraction tasks concurrently, especially beneficial for documents with many aspects. However, it might cause rate limit errors with LLM providers. When enabled, adjust the ``async_limiter`` on your :class:`~contextgem.public.llms.DocumentLLM` to control request frequency (default is 10 acquisitions per 10 seconds). With concurrency enabled, each aspect is processed in a separate LLM call (LLM prompt), unless ``max_items_per_call`` is set to a higher number: as each call is sent the text, separate calls increase the LLM API costs. See :doc:`../optimizations/optimization_speed` for examples of concurrency configuration.
   * - ``max_paragraphs_to_analyze_per_call``
     - ``int``
     - ``0``
     - Maximum paragraphs to include in a single LLM call (single LLM prompt). ``0`` means all paragraphs. A negative value raises ``ValueError``. This parameter is crucial when working with long documents that exceed the LLM's context window. By limiting the number of paragraphs per call, you can ensure the LLM processes the document in manageable segments while maintaining semantic coherence. This prevents token limit errors and often improves extraction quality by allowing the model to focus on smaller portions of text at a time. For more details on handling long documents, see :doc:`../optimizations/optimization_long_docs`.
   * - ``raise_exception_on_extraction_error``
     - ``bool``
     - ``True``
     - Whether to raise an exception if the extraction fails due to invalid data returned by a model or an error in the model API. If True (default): if the model returns invalid data, :class:`~contextgem.public.exceptions.ModelExtractionError` will be raised, and if the model API call fails or the response is cut off at the max output tokens, :class:`~contextgem.public.exceptions.ModelAPIError` will be raised, and if the model or its provider declines to answer, :class:`~contextgem.public.exceptions.ModelRefusalError` will be raised (see :ref:`llm-refusals-label`). All can be imported from ``contextgem``. If False, a warning is logged instead: the aspects or concepts of the call that failed get no items, and their ``is_processed`` is ``False`` (see :ref:`llm-is-processed-label`), while the others are extracted.

|

**Return Value:**

Returns a list of the document's own :class:`~contextgem.public.aspects.Aspect` instances that were processed during extraction, i.e. the same objects as in ``document.aspects``. If ``from_aspects`` was specified, returns only those aspects; otherwise returns all aspects attached to the document. Each aspect in the returned list will have its ``extracted_items`` field populated with the extracted information, and its ``reference_paragraphs`` field will always be set. The ``reference_sentences`` field will only be populated when the aspect's ``reference_depth`` is set to ``"sentences"``: it then has the sentences extracted for the aspect, i.e. the reference sentences of its extracted items, and not the other sentences of its reference paragraphs.

**Example Usage:**

.. literalinclude:: ../../../dev/usage_examples/docs/llms/llm_extraction_methods/extract_aspects_from_document.py
   :language: python
   :caption: Extracting aspects from a document

|

🧠 Concept Extraction Methods
------------------------------

:meth:`~contextgem.public.llms.DocumentLLM.extract_concepts_from_document`
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Extracts :class:`~contextgem.internal.base.concepts._Concept` instances from a :class:`~contextgem.public.documents.Document` object.

**Method Signature:**

.. code-block:: python

   def extract_concepts_from_document(
       self,
       document: Document,
       *,
       from_concepts: list[_Concept] | None = None,
       overwrite_existing: bool = False,
       skip_processed: bool = False,
       max_items_per_call: int = 0,
       use_concurrency: bool = False,
       max_paragraphs_to_analyze_per_call: int = 0,
       max_images_to_analyze_per_call: int = 0,
       raise_exception_on_extraction_error: bool = True,
   ) -> list[_Concept]

.. note::
   An async equivalent :meth:`~contextgem.public.llms.DocumentLLM.extract_concepts_from_document_async` is also available.

**Parameters:**

.. list-table::
   :header-rows: 1
   :widths: 15 15 10 60

   * - Parameter
     - Type
     - Default
     - Description
   * - ``document``
     - ``Document``
     - (Required)
     - The document from which concepts are to be extracted.
   * - ``from_concepts``
     - ``list[_Concept] | None``
     - ``None``
     - Specific concepts to extract from the document. If ``None``, extracts all concepts attached to the document. This allows you to selectively process only certain concepts rather than the entire set. Each concept listed stands for the concept of the document that it is, or else for the one with the same definition, i.e. of the same type and with the same parameters, ``custom_data`` left out, e.g. for the copy that the document made of it when you added it. It makes no difference what is already extracted for either. The document's own concept is extracted and returned, and the object you pass is not changed. A concept that stands for none raises ``ValueError``, e.g. one with another description: get the document's own with ``get_concept_by_name()``. A concept that is listed more than once is extracted once.
   * - ``overwrite_existing``
     - ``bool``
     - ``False``
     - Whether to extract already processed concepts again. This is particularly useful when reprocessing documents with updated models or extraction parameters. With ``True``, what was extracted for the concepts of the call is removed before its first request: a concept that is then not extracted, e.g. as its call fails, has no items, and not the earlier ones. To keep the earlier results in case the new extraction fails, extract from a copy of the document (``document.clone()``) and go on with the copy when it succeeds. With ``False``, instances that were already processed raise ``ValueError``, unless ``skip_processed=True`` is set.
   * - ``skip_processed``
     - ``bool``
     - ``False``
     - Whether to leave the concepts that are already processed as they are, and to extract only the others, e.g. to complete an extraction that failed half way. All the concepts of the call are returned. With ``overwrite_existing=True`` as well, ``ValueError`` is raised. See :ref:`llm-resume-extraction-label`.
   * - ``max_items_per_call``
     - ``int``
     - ``0``
     - Maximum number of :class:`~contextgem.internal.base.concepts._Concept` instances with the same extraction parameters to process in a single LLM call (single LLM prompt). ``0`` (default) means all concept instances with the same extraction params in one call, or, with ``use_concurrency=True``, each of them in a call of its own. This is particularly useful for complex tasks or long documents to prevent prompt overloading and allow the LLM to focus on a smaller set of extraction tasks at once.
   * - ``use_concurrency``
     - ``bool``
     - ``False``
     - Enable concurrent processing of multiple :class:`~contextgem.internal.base.concepts._Concept` instances. Can significantly reduce processing time by executing multiple extraction tasks concurrently, especially beneficial for documents with many concepts. However, it might cause rate limit errors with LLM providers. When enabled, adjust the ``async_limiter`` on your :class:`~contextgem.public.llms.DocumentLLM` to control request frequency (default is 10 acquisitions per 10 seconds). With concurrency enabled, each concept is processed in a separate LLM call (LLM prompt), unless ``max_items_per_call`` is set to a higher number: as each call is sent the text, separate calls increase the LLM API costs. See :doc:`../optimizations/optimization_speed` for examples of concurrency configuration.
   * - ``max_paragraphs_to_analyze_per_call``
     - ``int``
     - ``0``
     - Maximum paragraphs to include in a single LLM call (single LLM prompt). ``0`` means all paragraphs. A negative value raises ``ValueError``. This parameter is crucial when working with long documents that exceed the LLM's context window. By limiting the number of paragraphs per call, you can ensure the LLM processes the document in manageable segments while maintaining semantic coherence.
   * - ``max_images_to_analyze_per_call``
     - ``int``
     - ``0``
     - Maximum images to include in a single LLM call (single LLM prompt). ``0`` means all images. A negative value raises ``ValueError``. This parameter is crucial when extracting concepts from documents with multiple images using vision-capable LLMs. It helps prevent overwhelming the model with too many visual inputs at once, manages token usage more effectively, and enables more focused concept extraction from visual content. Relevant only for concepts with the ``"image"`` or ``"multimodal"`` modality. See :ref:`vision-concept-extraction-label` for an example of extracting concepts from document images.
   * - ``raise_exception_on_extraction_error``
     - ``bool``
     - ``True``
     - Whether to raise an exception if the extraction fails due to invalid data returned by a model or an error in the model API. If True (default): if the model returns invalid data, :class:`~contextgem.public.exceptions.ModelExtractionError` will be raised, and if the model API call fails or the response is cut off at the max output tokens, :class:`~contextgem.public.exceptions.ModelAPIError` will be raised, and if the model or its provider declines to answer, :class:`~contextgem.public.exceptions.ModelRefusalError` will be raised (see :ref:`llm-refusals-label`). All can be imported from ``contextgem``. If False, a warning is logged instead: the aspects or concepts of the call that failed get no items, and their ``is_processed`` is ``False`` (see :ref:`llm-is-processed-label`), while the others are extracted.

|

**Return Value:**

Returns a list of the document's own :class:`~contextgem.internal.base.concepts._Concept` instances that were processed during extraction, i.e. the same objects as in ``document.concepts``. If ``from_concepts`` was specified, returns only those concepts; otherwise returns all concepts attached to the document. Each concept in the returned list will have its ``extracted_items`` field populated with the extracted information, and if applicable, ``reference_paragraphs``/ ``reference_sentences`` will be set based on the extraction parameters.

**Example Usage:**

.. literalinclude:: ../../../dev/usage_examples/docs/llms/llm_extraction_methods/extract_concepts_from_document.py
   :language: python
   :caption: Extracting concepts from a document

:meth:`~contextgem.public.llms.DocumentLLM.extract_concepts_from_aspect`
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Extracts :class:`~contextgem.internal.base.concepts._Concept` instances associated with a given :class:`~contextgem.public.aspects.Aspect` in a :class:`~contextgem.public.documents.Document`.

The aspect must be previously processed before concept extraction can occur. This means that the aspect should have already gone through extraction, which identifies the relevant context (text segments) in the document that match the aspect's description. This extracted context is then used as the foundation for concept extraction, allowing concepts to be identified specifically within the scope of the aspect. If nothing was found for the aspect, or, for a sub-aspect, for the aspect that it belongs to, there is no text to extract the concepts from: they are returned not processed, without a request and without an error.

The same call extracts the concepts of the aspect's sub-aspects, each from the paragraphs of its sub-aspect, unless you select concepts of the aspect with ``from_concepts``: only the selected ones are then extracted. For the concepts of one sub-aspect only, or for some of them, give the sub-aspect as ``aspect``, e.g. ``extract_concepts_from_aspect(aspect.get_aspect_by_name("Late Fees"), document)``. A call that is to extract a concept that is already extracted, e.g. one for the aspect after one for its sub-aspect, raises ``ValueError`` before its first request, unless it has ``skip_processed=True``, with which it extracts only the others, or ``overwrite_existing=True``, with which it extracts all its concepts again.

**Method Signature:**

.. code-block:: python

   def extract_concepts_from_aspect(
       self,
       aspect: Aspect,
       document: Document,
       *,
       from_concepts: list[_Concept] | None = None,
       overwrite_existing: bool = False,
       skip_processed: bool = False,
       max_items_per_call: int = 0,
       use_concurrency: bool = False,
       max_paragraphs_to_analyze_per_call: int = 0,
       raise_exception_on_extraction_error: bool = True,
   ) -> list[_Concept]

.. note::
   An async equivalent :meth:`~contextgem.public.llms.DocumentLLM.extract_concepts_from_aspect_async` is also available.

**Parameters:**

.. list-table::
   :header-rows: 1
   :widths: 15 15 10 60

   * - Parameter
     - Type
     - Default
     - Description
   * - ``aspect``
     - ``Aspect``
     - (Required)
     - The aspect from which to extract concepts: an aspect of the document, or a sub-aspect, whose concepts are extracted in the same way, from its own paragraphs. Must be previously processed through aspect extraction before concepts can be extracted. It stands for the aspect or sub-aspect of the document that it is, or else for the one with the same definition, as in ``from_aspects`` of :meth:`~contextgem.public.llms.DocumentLLM.extract_aspects_from_document`, e.g. when you pass a copy, or the object you added to the document: the concepts of the document's own aspect are extracted, and the object you pass is not changed. An aspect that stands for none raises ``ValueError``, and so does one that is not the document's own and stands for several, e.g. for a sub-aspect that you added to more than one aspect: get the document's own with ``get_aspect_by_name()``, of the document for an aspect and of the aspect for a sub-aspect.
   * - ``document``
     - ``Document``
     - (Required)
     - The document that contains the aspect with the attached concepts to be extracted.
   * - ``from_concepts``
     - ``list[_Concept] | None``
     - ``None``
     - Specific concepts to extract from the aspect. If ``None``, extracts all concepts attached to the aspect. This allows you to selectively process only certain concepts rather than the entire set. Each concept listed stands for the concept of the aspect that it is, or else for the one with the same definition, i.e. of the same type and with the same parameters, ``custom_data`` left out, e.g. for the copy that the aspect made of it when you added it. It makes no difference what is already extracted for either. The aspect's own concept is extracted and returned, and the object you pass is not changed. A concept that stands for none raises ``ValueError``, e.g. one with another description: get the aspect's own with ``get_concept_by_name()``. A concept that is listed more than once is extracted once. Only the concepts listed are extracted: those of the aspect's sub-aspects are left as they are, also with ``overwrite_existing=True``. To select concepts of a sub-aspect, give the sub-aspect as ``aspect``.
   * - ``overwrite_existing``
     - ``bool``
     - ``False``
     - Whether to extract already processed concepts again. This is particularly useful when reprocessing documents with updated models or extraction parameters. With ``True``, what was extracted for the concepts of the call, which include those of the sub-aspects unless ``from_concepts`` is given, is removed before its first request: a concept that is then not extracted, e.g. as its call fails, has no items, and not the earlier ones. To keep the earlier results in case the new extraction fails, extract from a copy of the document (``document.clone()``) and go on with the copy when it succeeds. With ``False``, instances that were already processed raise ``ValueError``, unless ``skip_processed=True`` is set.
   * - ``skip_processed``
     - ``bool``
     - ``False``
     - Whether to leave the concepts that are already processed as they are, and to extract only the others, which include those of the sub-aspects unless ``from_concepts`` is given, e.g. to complete an extraction that failed half way. All the concepts of the aspect that the call is for are returned. With ``overwrite_existing=True`` as well, ``ValueError`` is raised. See :ref:`llm-resume-extraction-label`.
   * - ``max_items_per_call``
     - ``int``
     - ``0``
     - Maximum number of :class:`~contextgem.internal.base.concepts._Concept` instances with the same extraction parameters to process in a single LLM call (single LLM prompt). ``0`` (default) means all concept instances with the same extraction params in one call, or, with ``use_concurrency=True``, each of them in a call of its own. This is particularly useful for complex tasks to prevent prompt overloading and allow the LLM to focus on a smaller set of extraction tasks at once.
   * - ``use_concurrency``
     - ``bool``
     - ``False``
     - Enable concurrent processing of multiple :class:`~contextgem.internal.base.concepts._Concept` instances. Can significantly reduce processing time by executing multiple extraction tasks concurrently, especially beneficial for aspects with many concepts. However, it might cause rate limit errors with LLM providers. When enabled, adjust the ``async_limiter`` on your :class:`~contextgem.public.llms.DocumentLLM` to control request frequency (default is 10 acquisitions per 10 seconds). With concurrency enabled, each concept is processed in a separate LLM call (LLM prompt), unless ``max_items_per_call`` is set to a higher number: as each call is sent the text, separate calls increase the LLM API costs. See :doc:`../optimizations/optimization_speed` for examples of concurrency configuration.
   * - ``max_paragraphs_to_analyze_per_call``
     - ``int``
     - ``0``
     - Maximum number of the aspect's paragraphs to analyze in a single LLM call (single LLM prompt). ``0`` means all the aspect's paragraphs. A negative value raises ``ValueError``. This parameter is crucial when working with long documents or aspects that cover extensive portions of text that might exceed the LLM's context window. By limiting the number of paragraphs per call, you can break down analysis into manageable chunks or allow the LLM to focus more deeply on smaller sections of text at a time. For more details on handling long documents, see :doc:`../optimizations/optimization_long_docs`.
   * - ``raise_exception_on_extraction_error``
     - ``bool``
     - ``True``
     - Whether to raise an exception if the extraction fails due to invalid data returned by a model or an error in the model API. If True (default): if the model returns invalid data, :class:`~contextgem.public.exceptions.ModelExtractionError` will be raised, and if the model API call fails or the response is cut off at the max output tokens, :class:`~contextgem.public.exceptions.ModelAPIError` will be raised, and if the model or its provider declines to answer, :class:`~contextgem.public.exceptions.ModelRefusalError` will be raised (see :ref:`llm-refusals-label`). All can be imported from ``contextgem``. If False, a warning is logged instead: the aspects or concepts of the call that failed get no items, and their ``is_processed`` is ``False`` (see :ref:`llm-is-processed-label`), while the others are extracted.

|

**Return Value:**

Returns a list of the :class:`~contextgem.internal.base.concepts._Concept` instances of the document's own aspect that were processed during extraction, i.e. the same objects as in the ``concepts`` of that aspect. If ``from_concepts`` was specified, returns only those concepts; otherwise returns all concepts attached to the aspect. The concepts of its sub-aspects are not in the list: read them from ``aspect.aspects``. Each concept in the returned list will have its ``extracted_items`` field populated with the extracted information, and if applicable, ``reference_paragraphs``/ ``reference_sentences`` will be set based on the extraction parameters.

**Example Usage:**

.. literalinclude:: ../../../dev/usage_examples/docs/llms/llm_extraction_methods/extract_concepts_from_aspect.py
   :language: python
   :caption: Extracting concepts from an aspect

|

.. _llm-is-processed-label:

🔎 Nothing Found, or Not Extracted
------------------------------------

An aspect or a concept for which nothing was found has no ``extracted_items``, and neither has one whose extraction failed with ``raise_exception_on_extraction_error=False``. The ``is_processed`` property of the aspect or concept, which is read-only, tells them apart:

- ``True`` once an extraction assigned its results, also if nothing was found.
- ``False`` before the extraction, and after an extraction that failed for the aspect or concept.
- ``False`` also for the sub-aspects and the concepts of an aspect in which nothing was found: there is no text to extract them from, so no model is asked about them. ``is_processed`` of the aspect itself is then ``True``.

``is_processed`` does not tell an aspect or a concept whose extraction failed from one that no extraction was run for: it is ``False`` for both.

No request is sent for the concepts of an aspect in which nothing was found, or for those of its sub-aspects: ``extract_concepts_from_aspect()`` logs it and returns the concepts, not processed, also for a sub-aspect that is not processed itself for that reason, so a loop over the sub-aspects of all aspects needs no check for a section that the document lacks. Any other aspect or sub-aspect that is not processed is rejected with a ``ValueError`` that says why it is not processed and what to do. A sub-aspect is extracted with a call for its aspect only: for one that could not be extracted, or that you added to the aspect later, call ``extract_aspects_from_document()`` with ``skip_processed=True``, which leaves the aspect itself as it is.

.. _llm-resume-extraction-label:

⏯️ Resuming an Extraction That Failed
---------------------------------------

What the calls of an extraction extracted before one of them failed is kept, also when the failure raised an error. With ``skip_processed=True``, an extraction method leaves what is already processed as it is, and extracts only the rest:

.. code-block:: python
   :caption: Extracting only what is not extracted yet

   try:
       llm.extract_all(document)
   except ContextGemError:
       # E.g. later, or with another model
       llm.extract_all(document, skip_processed=True)

- **What counts as processed** is what ``is_processed`` tells: an aspect or a concept that an extraction assigned its results to, also if nothing was found. One whose extraction failed is not processed, whether the failure raised an error or, with ``raise_exception_on_extraction_error=False``, logged a warning.
- **The error names what its call failed on**: ``failed_aspects`` and ``failed_concepts`` of the error have the names of the aspects or concepts of that call, and ``model`` has the model (see :ref:`llm-retries-label`), e.g. to log them. They do not cover the calls that the error stopped, which ``is_processed`` does.
- **An error stops the calls that come after it**, also in a resumed extraction: an aspect or a concept whose request fails each time keeps what comes after it from being extracted. To extract everything that can be extracted, resume with ``raise_exception_on_extraction_error=False``, which logs the failures and goes on, and then read ``is_processed`` of the aspects and concepts: it is ``False`` for the ones that failed, and for the sub-aspects and concepts of an aspect in which nothing was found.
- **The requests are those for the rest alone**, i.e. the same as when you select it with ``from_aspects`` or ``from_concepts``. What is skipped is in no request, apart from an aspect, whose paragraphs are the text that its sub-aspects and concepts are extracted from. The model does not have to be able to extract what is skipped.
- **The document can be saved in between**, e.g. with ``to_disk()``: ``is_processed`` is saved with it (see :doc:`../serialization`).
- **If nothing is left to extract**, no request is sent: the method logs it, and returns what it returns otherwise. No check is needed before the call.
- **With** ``overwrite_existing=True`` **as well**, ``ValueError`` is raised: the two contradict each other.
