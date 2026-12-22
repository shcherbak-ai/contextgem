.. meta::
   :description: How to speed up extraction: concurrency, smaller models, decision models for closed questions, a fallback model, default parameters, sparing use of justifications and sentence-level references, and creating the models at start-up.

Optimizing for Speed
=====================

For large-scale processing or time-sensitive applications, optimize your pipeline for speed:

- **🚀 Enable and Configure Concurrency**: Process multiple extractions concurrently. Adjust the async limiter to adapt to your model API setup.
- **📦 Use Smaller Models**: Select smaller/distilled LLMs that perform faster. (See :doc:`optimization_choosing_llm` for guidance on choosing the right model.)
- **⚖️ Consider a Decision Model for Closed Questions**: Boolean, label and rating concepts, as well as aspects, can be extracted with a decision model, which generates no text. For aspects, it sends a request for each paragraph: pass ``use_concurrency=True``, set ``max_items_per_call`` to the number of the aspects or concepts, so that each text is sent once, and set the ``async_limiter`` of the model to the rate limits of your provider account. A sentence-level reference depth adds a request for each sentence of the paragraphs that belong to the aspect. (See :ref:`decision-models-aspects-label`.)
- **🔄 Use a Fallback Model**: Configure a fallback model to retry extractions that failed due to rate limits.
- **⚙️ Use Default Parameters**: Without concurrency, all the extractions are processed in as few model calls as possible. With concurrency enabled, each aspect/concept is processed in a call of its own by default.
- **📉 Enable Justifications Only When Necessary**: Do not use justifications for simple aspects or concepts. This will reduce the number of tokens generated.
- **⏱️ Create the Models When Your Application Starts**: ``litellm``, through which ContextGem sends the requests, is imported with the first model that you create, or with its first request, which takes a few seconds once, and longer the first time after an installation, when Python compiles its modules. ``import contextgem`` does not import it, nor does code that only builds documents and pipelines, or reads documents that were extracted before.
- **⚠️ Use Sentence-Level Reference Depth Sparingly**: Only use sentence-level reference depth for aspects or concepts when absolutely necessary, as it requires loading a SaT model and running sentence segmentation on text, which can be slow for long documents. The model is loaded once, for the first document that needs it, and kept loaded for the documents that follow. (See :ref:`sat-models-memory`.)


.. literalinclude:: ../../../dev/usage_examples/docs/optimizations/optimization_speed.py
    :language: python
    :caption: Example of optimizing extraction for speed
