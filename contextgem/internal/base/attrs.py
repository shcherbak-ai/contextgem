# SPDX-FileCopyrightText: Shcherbak AI AS
# SPDX-License-Identifier: Apache-2.0

"""
Module defining base classes for attribute processing in the ContextGem framework.

This module provides foundational classes that handle various attribute types including:
- Assigned instances (aspects and concepts)
- Property validation and processing
- Extracted items management
- Reference paragraphs and sentences

These base classes implement common functionality for attribute validation,
manipulation, and access control that is inherited by higher-level components.
"""

from __future__ import annotations

from abc import abstractmethod
from copy import deepcopy
from typing import TYPE_CHECKING, Any, ClassVar, Self, cast

from pydantic import Field, StrictBool, StrictInt

from contextgem.internal.base.instances import (
    _InstanceBase,
    _keeping_instances,
)
from contextgem.internal.base.paras_and_sents import _Paragraph, _Sentence
from contextgem.internal.decorators import (
    _post_init_method,
)
from contextgem.internal.typings.types import (
    AssignedInstancesAttrName,
    JustificationDepth,
)


if TYPE_CHECKING:
    from collections.abc import Sequence

    from contextgem.internal.base.aspects import _Aspect
    from contextgem.internal.base.concepts import _Concept
    from contextgem.internal.items import _ExtractedItem


class _AssignedInstancesAttributeProcessor(_InstanceBase):
    """
    Handles assigned instances-related attributes of a subclass' instance.
    """

    @property
    @abstractmethod
    def model_roles(self) -> set[str | None]:
        """
        Abstract property, to be implemented by subclasses.

        Returns a set of model roles associated with the object's assigned instances.
        None in the set stands for the instances without a model role.

        :return: set
        """

    def _add_instances(
        self,
        attr_name: AssignedInstancesAttrName,
        instances: list[_Aspect] | list[_Concept],
    ) -> Self:
        """
        Adds a list of new instances to an existing attribute's collection:
        appends deep copies of the provided instances. The existing instances stay
        the same objects, so that a reference to one that the calling code holds has
        what is extracted for it later. The whole list is validated.

        :param attr_name: Name of the attribute which holds the instances.
        :type attr_name: AssignedInstancesAttrName
        :param instances: List of instances to be added to the attribute.
        :type instances: list[_Aspect] | list[_Concept]
        :return: Updated object for method chaining.
        :rtype: Self
        """
        current_instances = getattr(self, attr_name)
        new_instances = [deepcopy(i) for i in instances]
        combined_instances = current_instances + new_instances
        # A rejected list leaves the instance unchanged (see
        # `_AssignmentRollbackMixin`), so it is not tried on a copy of the instance
        # first, which would copy e.g. all the paragraphs of a document
        with _keeping_instances():
            setattr(self, attr_name, combined_instances)
        return self

    def _get_instance_by_name(
        self, attr_name: AssignedInstancesAttrName, instance_name: str
    ) -> _Aspect | _Concept:
        """
        Retrieves and returns a specific instance from a collection
        of instances managed by an attribute of the class.

        :param attr_name: Name of the attribute that holds the collection of instances.
        :type attr_name: AssignedInstancesAttrName
        :param instance_name: Name of the instance to retrieve from the list.
        :type instance_name: str
        :return: The instance with the specified name if found.
        :rtype: _Aspect | _Concept
        :raises ValueError: If no instance with the specified name is found.
        """
        instances = getattr(self, attr_name)
        try:
            return next(i for i in instances if i.name == instance_name)
        except StopIteration:
            names = ", ".join(f"`{i.name}`" for i in instances) or "none"
            raise ValueError(
                f"{attr_name.title()[:-1]} with name {instance_name} not found. "
                f"The names of the {attr_name}, which are case-sensitive: {names}."
            ) from None

    def _remove_instance_by_name(
        self, attr_name: AssignedInstancesAttrName, instance_name: str
    ) -> Self:
        """
        Removes an instance from an attribute containing a list of instances by its name.
        The instances that stay are the same objects, as when instances are added.

        :param attr_name: The name of the attribute containing the list of
            instances to operate on.
        :type attr_name: AssignedInstancesAttrName
        :param instance_name: The name of the instance to be removed from the
            list of instances.
        :type instance_name: str

        :return: The object itself after the instance has been removed,
            enabling method chaining.
        :rtype: Self
        """
        instances = getattr(self, attr_name)
        self._get_instance_by_name(
            attr_name=attr_name, instance_name=instance_name
        )  # Validate item exists
        with _keeping_instances():
            setattr(self, attr_name, [i for i in instances if i.name != instance_name])
        return self

    def _remove_instances_by_names(
        self, attr_name: AssignedInstancesAttrName, instance_names: list[str]
    ) -> Self:
        """
        Removes instances from an attribute containing a list of instances by their
        names. If a name is not found, no instance is removed.

        :param attr_name: The name of the attribute containing the list of
            instances to operate on.
        :type attr_name: AssignedInstancesAttrName
        :param instance_names: The names of the instances to be removed from the
            list of instances.
        :type instance_names: list[str]

        :return: The object itself after the instances have been removed,
            enabling method chaining.
        :rtype: Self
        :raises ValueError: If no instance has one of the names.
        """
        instances = list(getattr(self, attr_name))
        # All the names first, so that the error for one that is not found lists
        # the names of all the instances, also of those named before it
        for instance_name in instance_names:
            self._get_instance_by_name(attr_name=attr_name, instance_name=instance_name)
        try:
            for instance_name in instance_names:
                self._remove_instance_by_name(
                    attr_name=attr_name, instance_name=instance_name
                )
        except ValueError:
            # The instances removed before the name that was not found are put back
            with _keeping_instances():
                setattr(self, attr_name, instances)
            raise
        return self

    def _remove_all_instances(
        self,
        attr_name: AssignedInstancesAttrName,
    ) -> Self:
        """
        Removes all instances from the specified attribute and returns
        the modified object.

        :param attr_name: Specifies the name of the attribute where all instances
            need to be removed. The attribute identified by this name must
            be a list.
        :return: The updated object with the specified attribute cleared.
        """
        setattr(self, attr_name, [])
        return self


class _AssignedAspectsProcessor(_AssignedInstancesAttributeProcessor):
    """
    Base class to be inherited by subclasses with assigned aspects.
    """

    if TYPE_CHECKING:
        aspects: Sequence[_Aspect]

    @_post_init_method
    def _post_init(self, context: Any, /):
        """
        Post-initialization method that validates the presence of the aspects attribute.

        :param context: Pydantic context (unused).
        :type context: Any
        :raises AttributeError: If the instance does not have an 'aspects' attribute.
        """
        if not hasattr(self, "aspects"):
            raise AttributeError("Instance has no `aspects` attribute.")

    @property
    def model_roles(self) -> set[str | None]:
        """
        A set of model roles associated with the object's aspects, as well as
        with the sub-aspects and concepts of such aspects. None in the set
        stands for the instances without a model role.

        :return: A set containing unique model roles gathered from aspects,
            their sub-aspects and concepts.
        :rtype: set[str | None]
        """
        model_roles: set[str | None] = set()
        for aspect in self.aspects:
            model_roles.add(aspect.model_role)
            # Roles of the aspect's sub-aspects and concepts
            model_roles |= aspect.model_roles
        return model_roles

    def add_aspects(
        self,
        aspects: list[_Aspect],
    ) -> Self:
        """
        Adds copies of the given aspects to the aspects of the instance, and returns
        the instance. The aspects given are left as they are, so that they can be
        added to other documents too: what is extracted is in the copies, e.g. in
        ``document.aspects``. The aspects that the instance already has stay the same
        objects, with what was extracted for them, while assigning a list to
        ``aspects`` copies all of it.

        :param aspects: A list of aspects to be added. Each aspect is deeply copied
            to ensure the original list remains unaltered.
        :type aspects: list[_Aspect]

        :return: Updated instance containing the newly added aspects.
        :rtype: Self
        :raises ValueError: If the list is empty or has other objects than aspects,
            or if two of all the aspects would have the same name or description.
            No aspect is then added.
        """

        from contextgem.internal.base.aspects import _Aspect

        if (
            not isinstance(aspects, list)
            or not all(isinstance(item, _Aspect) for item in aspects)
            or not aspects
        ):
            raise ValueError("Aspects must be a non-empty list of `Aspect` objects")

        return self._add_instances(attr_name="aspects", instances=aspects)

    def get_aspect_by_name(self, name: str) -> _Aspect:
        """
        Finds and returns an aspect with the specified name from the list of available aspects,
        if the instance has `aspects` attribute.

        :param name: The name of the aspect to find.
        :type name: str
        :return: The aspect with the specified name.
        :rtype: _Aspect
        :raises ValueError: If no aspect with the specified name is found.
        """
        # Safe cast: _get_instance_by_name returns _Aspect | _Concept, but we know it will
        # return an Aspect since we're passing "aspects" as attr_name
        return cast(
            "_Aspect",
            self._get_instance_by_name(attr_name="aspects", instance_name=name),
        )

    def get_aspects_by_names(self, names: list[str]) -> list[_Aspect]:
        """
        Retrieve a list of _Aspect objects corresponding to the provided list of names.

        :param names: List of aspect names to retrieve. The names must be provided
                      as a list of strings.
        :returns: A list of _Aspect objects corresponding to provided names.
        :rtype: list[_Aspect]
        """
        return [self.get_aspect_by_name(name) for name in names]

    def remove_aspect_by_name(self, name: str) -> Self:
        """
        Removes an aspect from the assigned aspects by its name.

        :param name: The name of the aspect to be removed
        :type name: str
        :return: Updated instance with the aspect removed.
        :rtype: Self
        """
        return self._remove_instance_by_name(attr_name="aspects", instance_name=name)

    def remove_aspects_by_names(self, names: list[str]) -> Self:
        """
        Removes multiple aspects from an object based on the provided list of names.

        :param names: A list of names identifying the aspects to be removed.
        :type names: list[str]
        :return: The updated object after the specified aspects have been removed.
        :rtype: Self
        :raises ValueError: If no aspect has one of the names. No aspect is then
            removed.
        """
        return self._remove_instances_by_names(
            attr_name="aspects", instance_names=names
        )

    def remove_all_aspects(self) -> Self:
        """
        Removes all aspects from the instance and returns the updated instance.

        This method clears the `aspects` attribute of the instance by resetting it to
        an empty list. It returns the same instance, allowing for method chaining.

        :return: The updated instance with all aspects removed
        """
        return self._remove_all_instances(attr_name="aspects")


class _AssignedConceptsProcessor(_AssignedInstancesAttributeProcessor):
    """
    Base class to be inherited by subclasses with assigned concepts.
    """

    if TYPE_CHECKING:
        concepts: Sequence[_Concept]

    @_post_init_method
    def _post_init(self, context: Any, /):
        """
        Post-initialization method that validates the presence of the concepts attribute.

        :param context: Pydantic context (unused).
        :type context: Any
        :raises AttributeError: If the instance does not have a 'concepts' attribute.
        """
        if not hasattr(self, "concepts"):
            raise AttributeError("Instance has no `concepts` attribute.")

    @property
    def model_roles(self) -> set[str | None]:
        """
        A set of model roles associated with the object's concepts. None in the set
        stands for the concepts without a model role.

        :return: A set containing unique model roles gathered from concepts.
        :rtype: set[str | None]
        """
        model_roles: set[str | None] = set()
        for concept in self.concepts:
            model_roles.add(concept.model_role)
        return model_roles

    def add_concepts(
        self,
        concepts: list[_Concept],
    ) -> Self:
        """
        Adds copies of the given concepts to the concepts of the instance, and returns
        the instance. The concepts given are left as they are, so that they can be
        added to other documents too: what is extracted is in the copies, e.g. in
        ``document.concepts``. The concepts that the instance already has stay the same
        objects, with what was extracted for them, while assigning a list to
        ``concepts`` copies all of it.

        :param concepts: A list of concepts to be added. It will be deep-copied before being added
            to the instance's `concepts` attribute.
        :type concepts: list[_Concept]
        :return: Returns the instance itself after the modification.
        :rtype: Self
        :raises ValueError: If the list is empty or has other objects than concepts,
            or if two of all the concepts would have the same name or description.
            No concept is then added.
        """
        from contextgem.internal.base.concepts import _Concept

        if (
            not isinstance(concepts, list)
            or not all(isinstance(item, _Concept) for item in concepts)
            or not concepts
        ):
            raise ValueError("Concepts must be a non-empty list of concept objects")

        return self._add_instances(attr_name="concepts", instances=concepts)

    def get_concept_by_name(self, name: str) -> _Concept:
        """
        Retrieves a concept from the list of concepts based on the provided name,
        if the instance has `concepts` attribute.

        :param name: The name of the concept to search for.
        :type name: str
        :return: The `_Concept` object with the specified name.
        :rtype: _Concept
        :raises ValueError: If no concept with the specified name is found.
        """
        # Safe cast: _get_instance_by_name returns _Aspect | _Concept, but we know it will
        # return a _Concept since we're passing "concepts" as attr_name
        return cast(
            "_Concept",
            self._get_instance_by_name(attr_name="concepts", instance_name=name),
        )

    def get_concepts_by_names(self, names: list[str]) -> list[_Concept]:
        """
        Retrieve a list of _Concept objects corresponding to the provided list of names.

        :param names: List of concept names to retrieve. The names must be provided
                      as a list of strings.
        :returns: A list of _Concept objects corresponding to provided names.
        :rtype: list[_Concept]
        """
        return [self.get_concept_by_name(name) for name in names]

    def remove_concept_by_name(self, name: str) -> Self:
        """
        Removes a concept from the assigned concepts by its name.

        :param name: The name of the concept to be removed
        :type name: str
        :return: Updated instance with the concept removed.
        :rtype: Self
        """
        return self._remove_instance_by_name(attr_name="concepts", instance_name=name)

    def remove_concepts_by_names(self, names: list[str]) -> Self:
        """
        Removes concepts from the object by their names.

        :param names: A list of concept names to be removed.
        :type names: list[str]
        :return: Returns the updated instance after removing the specified concepts.
        :rtype: Self
        :raises ValueError: If no concept has one of the names. No concept is then
            removed.
        """
        return self._remove_instances_by_names(
            attr_name="concepts", instance_names=names
        )

    def remove_all_concepts(self) -> Self:
        """
        Removes all concepts from the instance and returns the updated instance.

        This method clears the `concepts` attribute of the instance by resetting it to
        an empty list. It returns the same instance, allowing for method chaining.

        :return: The updated instance with all concepts removed
        """
        return self._remove_all_instances(attr_name="concepts")


class _AssignedInstancesProcessor(
    _AssignedAspectsProcessor, _AssignedConceptsProcessor
):
    """
    Base class to be inherited by subclasses with all assigned instance types.
    """

    # Validated again before an extraction from the document that they belong to, and
    # before the instance is serialized or cloned, if they were changed in place
    _lists_validated_where_used: ClassVar[tuple[str, ...]] = ("aspects", "concepts")

    @property
    def model_roles(self) -> set[str | None]:
        """
        A set of model roles associated with the object's aspects and concepts.
        None in the set stands for the instances without a model role.

        :return: A set containing unique model roles gathered from aspects and concepts.
        :rtype: set[str | None]
        """
        aspects_roles = _AssignedAspectsProcessor.model_roles.__get__(self)
        concepts_roles = _AssignedConceptsProcessor.model_roles.__get__(self)
        return aspects_roles | concepts_roles

    def remove_all_instances(self) -> Self:
        """
        Removes all assigned instances from the object and resets
        them as empty lists. Returns the modified instance.

        :return: The modified object with all assigned instances removed.
        :rtype: Self
        """
        return self.remove_all_aspects().remove_all_concepts()


class _PropertyProcessor(_InstanceBase):
    """
    Base class for processing and managing properties.
    """

    def _validate_and_assign_list_property(
        self, value: list, expected_type: type, attr_name: str, error_message: str
    ) -> None:
        """
        Validates and assigns a list property to an object.

        Ensures that the provided `value` is a list where all elements are instances of
        the specified `expected_type` and their IDs are unique. If valid, assigns the
        list to the specified object attribute. Otherwise, raises a `ValueError` with
        the given error message.

        :param value: The value to validate and assign. Must be a list of elements of
            type `expected_type`.
        :param expected_type: The expected type of elements in the list.
        :param attr_name: The name of the attribute to assign the value to.
        :param error_message: The error message to raise in case of a validation error.
        :return: None.
        """
        if not isinstance(value, list) or not all(
            isinstance(item, expected_type) for item in value
        ):
            raise ValueError(error_message)
        self._validate_list_uniqueness(value)
        setattr(self, attr_name, value)


class _ExtractedItemsAttributeProcessor(_PropertyProcessor):
    """
    Base class for managing extracted items and related options.
    """

    add_justifications: StrictBool = Field(
        default=False,
        description="Whether to include justifications for each extracted item.",
    )
    justification_depth: JustificationDepth = Field(
        default="brief", description="Level of detail for justifications."
    )
    justification_max_sents: StrictInt = Field(
        default=2, description="Maximum number of sentences per justification."
    )

    if TYPE_CHECKING:
        _extracted_items: list[_ExtractedItem]
        _is_processed: StrictBool

    @_post_init_method
    def _post_init(self, context: Any, /):
        """
        Post-initialization method that validates the presence of the _extracted_items attribute.

        :param context: Pydantic context (unused).
        :type context: Any
        :raises AttributeError: If the instance does not have an '_extracted_items' attribute.
        """
        if not hasattr(self, "_extracted_items"):
            raise AttributeError("Instance has no `_extracted_items` attribute.")

    @property
    @abstractmethod
    def _item_class(self) -> type[_ExtractedItem]:
        """
        Abstract property, to be implemented by subclasses.

        Returns the specific extracted class type for the instance.

        :rtype: type[_ExtractedItem]
        :return: The extracted class type for the instance.
        """

    @property
    def extracted_items(self) -> list[_ExtractedItem]:
        """
        Provides access to extracted items.

        :return: A list containing the extracted items as `_ExtractedItem` objects.
        :rtype: list[_ExtractedItem]
        """
        return self._extracted_items

    @extracted_items.setter
    def extracted_items(self, value: list[_ExtractedItem]) -> None:
        """
        Sets the extracted_items property of the object. Ensures that the value provided
        is a list where all elements are instances of the relevant _ExtractedItem subclass
        and their IDs are unique.

        :param value: The new list of extracted items to be set.
        :type value: list[_ExtractedItem]
        :raises ValueError: If the value is not a list or if any elements in the list
            are not instances of the relevant _ExtractedItem subclass.
        :return: None
        """
        self._validate_and_assign_list_property(
            value,
            self._item_class,
            "_extracted_items",
            f"Extracted items must be a list of `{self._item_class.__name__}` objects",
        )

    @property
    def is_processed(self) -> bool:
        """
        Tells whether an extraction assigned its results to the instance, also if
        it found nothing: an instance for which nothing was found has no extracted
        items, and neither has one that could not be extracted, e.g. as its request
        failed with ``raise_exception_on_extraction_error=False``.

        :return: True once an extraction assigned its results to the instance. False
            before that, after an extraction that failed for the instance, and for
            a sub-aspect or a concept of an aspect in which nothing was found, which
            has no text to be extracted from, i.e. no model is asked about it.
        :rtype: bool
        """
        return self._is_processed

    def _reset_extraction(self) -> None:
        """
        Removes what was extracted for the instance, which is then as one that is
        not extracted yet: without extracted items, and not processed. The items
        themselves are not changed.

        :return: None
        :rtype: None
        """
        self.extracted_items = []
        self._is_processed = False


class _RefParasAndSentsAttrituteProcessor(_PropertyProcessor):
    """
    Base class that handles processing and validation of reference paragraphs and reference sentences attributes.
    """

    if TYPE_CHECKING:
        _reference_paragraphs: list[_Paragraph]
        _reference_sentences: list[_Sentence]

    @_post_init_method
    def _post_init(self, context: Any, /):
        """
        Post-initialization method that validates the presence of reference attributes.

        :param context: Pydantic context (unused).
        :type context: Any
        :raises AttributeError: If the instance does not have
            '_reference_paragraphs' or '_reference_sentences' attributes.
        """
        for attr_name in ("_reference_paragraphs", "_reference_sentences"):
            if not hasattr(self, attr_name):
                raise AttributeError(f"Instance has no `{attr_name}` attribute.")

    @property
    def reference_paragraphs(self) -> list[_Paragraph]:
        """
        Provides access to the instance's reference paragraphs, assigned during extraction.

        :return: A list containing the paragraphs as `_Paragraph` objects.
        :rtype: list[_Paragraph]
        """
        return self._reference_paragraphs

    @reference_paragraphs.setter
    def reference_paragraphs(self, value: list[_Paragraph]) -> None:
        """
        Sets the `reference_paragraphs` property of the instance.

        :param value: The new list of paragraphs to be set.
        :type value: list[_Paragraph]
        :raises ValueError: If the value is not a list or if any elements in the list
            are not instances of the _Paragraph class.
        :return: None
        """
        self._validate_and_assign_list_property(
            value,
            _Paragraph,
            "_reference_paragraphs",
            "Paragraphs must be a list of `_Paragraph` objects",
        )

    @property
    def reference_sentences(self) -> list[_Sentence]:
        """
        Provides access to the instance's reference sentences, assigned during extraction.

        :return: A list containing the sentences as `_Sentence` objects.
        :rtype: list[_Sentence]
        """
        return self._reference_sentences

    @reference_sentences.setter
    def reference_sentences(self, value: list[_Sentence]) -> None:
        """
        Sets the `reference_sentences` property of the instance.

        :param value: The new list of sentences to be set.
        :type value: list[_Sentence]
        :raises ValueError: If the value is not a list or if any elements in the list
            are not instances of the _Sentence class.
        :return: None
        """
        self._validate_and_assign_list_property(
            value,
            _Sentence,
            "_reference_sentences",
            "Sentences must be a list of `_Sentence` objects",
        )

    @property
    def reference_page_numbers(self) -> list[int]:
        """
        Provides the numbers of the pages that the instance's reference paragraphs
        and sentences are on, e.g. to cite the pages of an extracted item.

        The pages come from the ``page_numbers`` of the paragraphs and sentences,
        which a document created from a file converted with Docling has (see
        ``Document.from_docling()``).

        :return: The page numbers in ascending order, each once. Empty if the
            references have no page numbers.
        :rtype: list[int]
        """
        return sorted(
            {
                page_number
                for reference in (
                    *self._reference_paragraphs,
                    *self._reference_sentences,
                )
                for page_number in reference.page_numbers
            }
        )
