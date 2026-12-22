.. meta::
   :description: How to extract from long documents: segmentation into paragraphs and sentences instead of chunks, long-context models, limits per call, and concurrency.

Dealing with Long Documents
============================

ContextGem offers specialized configuration options for efficiently processing lengthy documents.

✂️ Segmentation Approach
--------------------------

Unlike many systems that rely on chunking (e.g. RAG), ContextGem intelligently segments documents into natural semantic units like paragraphs and sentences. This preserves the contextual integrity of the content while allowing you to configure:

- Maximum number of paragraphs per call
- Maximum number of aspects/concepts to analyze per call
- Maximum number of images per LLM call (if the document contains images)

⚙️ Effective Optimization Strategies
--------------------------------------

- **🔄 Use Long-Context Models**: Select models with large context windows. (See :doc:`optimization_choosing_llm` for guidance on choosing the right model.)
- **📏 Limit Paragraphs Per Call**: This will reduce each prompt's length and ensure a more focused analysis.
- **🔢 Limit Aspects/Concepts Per Call**: Process a smaller number of aspects or concepts in each LLM call, preventing prompt overloading.
- **⚠️ Use Sentence-Level Reference Depth Sparingly**: Only use sentence-level reference depth for aspects or concepts when absolutely necessary, as it requires loading a SaT model and running sentence segmentation on text, which can be slow for long documents.
- **⚡ Optional: Enable Concurrency**: Enable running extractions concurrently if your API setup permits. This will reduce the overall processing time. (See :doc:`optimization_speed` for guidance on configuring concurrency.)

.. note::
   With a decision model, the maximum number of paragraphs per call changes nothing for aspects, as each paragraph is sent in a request of its own. For concepts, it splits the text into parts, and each concept gets one extracted item for each part: the answers on the parts are not combined. Leave it unset for a decision model unless the text is too long for it, or attach the concepts to aspects, whose text is shorter. A concept with ``singular_occurrence=True`` cannot be extracted by a decision model in parts, also when the decision model is a fallback model: ``ValueError`` is raised before any requests are sent. See :ref:`sending a long text in parts <decision-models-parts-label>`.

.. warning::
   With an LLM and a maximum number of paragraphs per call, a concept with ``singular_occurrence=True`` gets the item of the first part of the text that gives one: the later parts are not asked about it, so the item is an answer on that part, not on the whole text. That suits a value that is stated once, e.g. the date of a contract. It does not suit a judgment on the whole document, e.g. a ``BooleanConcept`` "contains confidential information": a ``False`` for the first part stands, whatever the later parts hold. Extract such a concept from the text in one call, or without ``singular_occurrence=True``, so that each part can give an item, and combine the items yourself. The same holds for the images of a document with ``max_images_to_analyze_per_call``, and for a concept with the ``"multimodal"`` modality, for which the text is one part and the images are the next: if the text gives its item, the images are not sent for it.

Since each use case has unique requirements, experiment with different configurations to find your optimal setup.

.. literalinclude:: ../../../dev/usage_examples/docs/optimizations/optimization_long_docs.py
    :language: python
    :caption: Example of configuring LLM extraction for long documents
