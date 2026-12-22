.. meta::
   :description: The concept types of ContextGem, each for one kind of data to extract: text, true/false values, numbers, dates, ratings, labels and JSON objects.

Supported Concepts
===================

In ContextGem, Concepts are building blocks for defining the structured data you want to extract from documents.
Each concept type is designed for different kinds of information, allowing you to build complex extraction schemas.

Available Concept Types
------------------------

ContextGem provides several types of concepts, each tailored for specific extraction needs:

- 📝 :doc:`StringConcept <string_concept>`: For extracting text values
- ✅ :doc:`BooleanConcept <boolean_concept>`: For extracting boolean (True/False) values
- 🔢 :doc:`NumericalConcept <numerical_concept>`: For extracting numerical values (integers or floats)
- 📅 :doc:`DateConcept <date_concept>`: For extracting date objects
- ⭐ :doc:`RatingConcept <rating_concept>`: For extracting numerical ratings within a defined scale
- 📊 :doc:`JsonObjectConcept <json_object_concept>`: For extracting structured data with multiple fields
- 🏷️ :doc:`LabelConcept <label_concept>`: For classification using predefined labels (multi-class or multi-label)

This section provides detailed documentation for each concept type, including usage examples and best practices.

.. _concept-values-label:

Reading the Extracted Values
-----------------------------

Every concept has its results in ``extracted_items``: a list of items, each with its ``value`` and, where these apply, its justification, references and probabilities. When you need the values only, read them from the concept itself:

.. code-block:: python
   :caption: Values of the extracted items

   # The value of the first extracted item, or None if there is none
   total = document.get_concept_by_name("Total amount").value

   # The values of all the extracted items, an empty list if there are none
   parties = document.get_concept_by_name("Parties").values

- ``value`` returns the first value also when the concept has several items, without a warning. Use it for a concept with one value, i.e. with ``singular_occurrence=True``, and ``values`` otherwise.
- ``value`` is ``None`` when nothing was extracted, whether nothing was found or the concept is not extracted yet, which ``is_processed`` tells apart. ``False`` and ``0`` are values: compare with ``None`` (``if concept.value is not None``) before you use the value of a Boolean, numerical or rating concept as a condition.
- The value of an item of a :doc:`LabelConcept <label_concept>` is the list of its labels, so ``value`` is such a list, e.g. ``["NDA"]``, also for a single label, and ``values`` is a list of such lists.
- Both are read-only and are not in the serialized concept, which has the extracted items.

.. note::
   Every concept type can be extracted with an LLM. :doc:`BooleanConcept <boolean_concept>`, :doc:`LabelConcept <label_concept>` and :doc:`RatingConcept <rating_concept>` can also be extracted with a decision model, which returns the probabilities of the possible values instead of generating text. See :doc:`../decision_models/decision_models`.
