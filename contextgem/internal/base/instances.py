# SPDX-FileCopyrightText: Shcherbak AI AS
# SPDX-License-Identifier: Apache-2.0

"""
Module defining the base classes for all instance-specific subclasses.

This module provides foundational classes that serve as the building blocks for
various instance types in the ContextGem framework. It includes the _InstanceBase class
which implements core functionality such as unique ID generation, serialization,
custom data storage, and instance cloning capabilities.
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from copy import copy, deepcopy
from operator import is_
from typing import TYPE_CHECKING, Any, ClassVar, Self, get_args

from pydantic import ValidationError, field_validator

from contextgem.internal.base.abstract import _AbstractInstanceBase
from contextgem.internal.decorators import _post_init_method
from contextgem.internal.utils import _is_text_content_empty


if TYPE_CHECKING:
    from contextgem.internal.base.aspects import _Aspect
    from contextgem.internal.base.concepts import _Concept


# Instance-dict key for the items that the lists of an instance had when they were
# last validated, by the names of the lists. Stored as a plain entry of the instance
# dict, as the position lookup caches of a document are, and for the same reasons
# (see `_PARA_POS_CACHE_KEY`): it does not affect equality or serialization.
_VALIDATED_LISTS_KEY = "_validated_lists"

# Set while the list of aspects or concepts of an instance is assigned with its own
# items, some added or removed: the items are then kept as they are by the validator
# that copies those of an assigned list (see
# `_validate_text_and_description_uniqueness()`)
_KEEPING_INSTANCES: ContextVar[bool] = ContextVar("_KEEPING_INSTANCES", default=False)


@contextmanager
def _keeping_instances() -> Generator[None]:
    """
    Makes the lists of aspects or concepts that are assigned in its block keep their
    items, i.e. the same objects, where an assigned list holds deep copies of them.

    For the lists that the package itself assigns with the items that the instance
    already has, so that an aspect or a concept that the calling code holds stays
    the one of the document, with what is extracted for it later. The items that are
    new to the instance are copied before by the code that adds them.

    :return: A context manager.
    :rtype: Generator[None]
    """
    token = _KEEPING_INSTANCES.set(True)
    try:
        yield
    finally:
        _KEEPING_INSTANCES.reset(token)


def _get_changed_in_place_msg(path: str, reason: str) -> str:
    """
    Returns the message of the error for a list that was changed in place and is
    no longer valid.

    :param path: Where the list is, e.g. ``Document.paragraphs[2].sentences``.
    :type path: str
    :param reason: What is wrong with the list.
    :type reason: str
    :return: The error message.
    :rtype: str
    """
    return f"`{path}` was changed in place, and is no longer valid: {reason}"


def _have_same_definition(first: Any, second: Any) -> bool:
    """
    Checks whether two aspects or concepts are defined in the same way: they are of
    the same class, and their public fields are equal, also those of the instances
    that these hold, e.g. the concepts of an aspect, or the examples of a concept.

    What an instance is not defined by makes no difference: its private state, i.e.
    its unique ID, what was extracted for it and its nesting level, and its
    ``custom_data``, which is the calling code's own and can change at any time.
    The equality of instances (``==``) compares all of these.

    Values of different types are different, also where Python has them equal, e.g.
    ``True`` and ``1``, or ``1`` and ``1.0``, in the content of an example: they
    are other values in a prompt.

    :param first: An aspect or a concept, or the value of a field of one.
    :type first: Any
    :param second: What to compare it with.
    :type second: Any
    :return: True if both have the same definition, False otherwise.
    :rtype: bool
    """
    if isinstance(first, (list, tuple)) and type(first) is type(second):
        return len(first) == len(second) and all(
            map(_have_same_definition, first, second)
        )
    if isinstance(first, dict) and isinstance(second, dict):
        return first.keys() == second.keys() and all(
            _have_same_definition(value, second[key]) for key, value in first.items()
        )
    if isinstance(first, _InstanceBase) and type(first) is type(second):
        return all(
            _have_same_definition(getattr(first, name), getattr(second, name))
            for name in type(first).model_fields
            if name != "custom_data"
        )
    return type(first) is type(second) and first == second


class _InstanceBase(_AbstractInstanceBase):
    """
    Base class that provides reusable methods for all instance-specific subclasses.

    This class implements core functionality such as unique ID generation, serialization,
    custom data storage, and instance cloning capabilities. It serves as the foundation
    for various instance types in the ContextGem framework.

    A list of an instance is validated when it is assigned, which a change of the list
    in place, e.g. with ``append()``, is not. The lists that a subclass names in
    ``_lists_validated_where_used`` are validated again before they are used, if they
    were changed since (see ``_check_lists_changed_in_place()``).
    """

    # The names of the list fields to validate again where they are used, in the order
    # in which their errors are reported. The type of their items is read from the field
    _lists_validated_where_used: ClassVar[tuple[str, ...]] = ()

    def __setattr__(self, name: str, value: Any) -> None:
        """
        Sets the attribute of an instance. A list that is assigned is validated by
        the assignment, i.e. not again where it is used, unless it is then changed.

        :param name: The name of the attribute to set.
        :type name: str
        :param value: The value to assign to the attribute.
        :type value: Any
        :return: None
        :rtype: None
        """
        super().__setattr__(name, value)
        if name in self._lists_validated_where_used:
            self._note_validated_list(name)

    @_post_init_method
    def _post_init(self, context: Any, /):
        """
        Post-initialization method that notes the lists that the instance is created
        with, which are validated by then.

        :param context: Pydantic context (unused).
        :type context: Any
        """
        for name in self._lists_validated_where_used:
            self._note_validated_list(name)

    def _note_validated_list(self, name: str) -> None:
        """
        Notes the items of a list that is valid as it is. The items themselves are
        kept, and not their ``id()``, which a new item can get from a removed one.

        :param name: The name of the list.
        :type name: str
        :return: None
        :rtype: None
        """
        items = tuple(getattr(self, name))
        validated_lists = self.__dict__.get(_VALIDATED_LISTS_KEY, {})
        # A list that is not noted is an empty one
        if items or name in validated_lists:
            self.__dict__[_VALIDATED_LISTS_KEY] = {**validated_lists, name: items}

    def _check_lists_changed_in_place(self, path: str | None = None) -> None:
        """
        Validates the lists of the instance that were changed in place since they were
        last validated, by the rules of an assignment, and the lists of their items,
        e.g. the sentences of the paragraphs of a document.

        A list has changed if it has other items, or the same in another order. They
        are told by identity, which takes a small part of the time of the validation:
        a document is checked by each of its extractions, and most never change.

        :param path: Where the instance is, for the error message, e.g.
            ``Document.paragraphs[2]``. Defaults to None, i.e. the name of its class.
        :type path: str | None
        :return: None
        :rtype: None
        :raises ValueError: If a list was changed in place and is no longer valid.
        """
        names = self._lists_validated_where_used
        if not names:
            return
        path = path or type(self).__name__
        validated_lists = self.__dict__.get(_VALIDATED_LISTS_KEY, {})
        changed = []
        for name in names:
            items = getattr(self, name)
            validated_items = validated_lists.get(name, ())
            if len(items) != len(validated_items) or not all(
                map(is_, items, validated_items)
            ):
                changed.append(name)
        if changed:
            self._validate_lists_changed_in_place(changed, path)
        for name in names:
            items = getattr(self, name)
            # The items of a list are of the same kind, with or without such lists
            if items and items[0]._lists_validated_where_used:
                for position, item in enumerate(items):
                    item._check_lists_changed_in_place(f"{path}.{name}[{position}]")

    def _validate_lists_changed_in_place(self, names: list[str], path: str) -> None:
        """
        Validates lists of the instance that were changed in place, with the validators
        that run when they are assigned.

        The validators run on a shallow copy of the instance, as an assignment gives
        the instance the validated list, i.e. another one than the calling code may
        hold, and is not to be made while another thread reads the instance.

        :param names: The names of the lists.
        :type names: list[str]
        :param path: Where the instance is, for the error message.
        :type path: str
        :return: None
        :rtype: None
        :raises ValueError: If one of the lists is not valid.
        """
        # The types of the items first, in all the lists: the validators of the instance,
        # which run for each list, read the others too. The type is not left to
        # the validator of the field, which takes a dict for the data of an item, and
        # raises `TypeError`, as the internal class of the item cannot be instantiated.
        for name in names:
            item_class = get_args(type(self).model_fields[name].annotation)[0]
            for position, item in enumerate(getattr(self, name)):
                if not isinstance(item, item_class):
                    raise ValueError(  # noqa: TRY004 - as for the other rules
                        _get_changed_in_place_msg(
                            f"{path}.{name}",
                            f"the item at index {position} is of the type "
                            f"`{type(item).__name__}`, not "
                            f"`{item_class.__name__.removeprefix('_')}`.",
                        )
                    )
        for name in names:
            try:
                type(self).__pydantic_validator__.validate_assignment(
                    copy(self), name, getattr(self, name)
                )
            except ValidationError as error:
                reasons = [
                    details["msg"].removeprefix("Value error, ")
                    for details in error.errors(include_url=False, include_input=False)
                ]
                raise ValueError(
                    _get_changed_in_place_msg(f"{path}.{name}", " ".join(reasons))
                ) from None
            self._note_validated_list(name)

    def to_dict(self) -> dict[str, Any]:
        """
        Transforms the current object into a dictionary representation, with all its
        data, also the data of the objects that it holds, e.g. the paragraphs,
        the aspects and the concepts of a document, with their extracted items.
        ``from_dict()`` creates an equal object from it. Its ``__version__`` key gives
        the version of ContextGem that serialized the object.

        :return: A dictionary representation of the current object with all the data
            that is needed to restore it.
        :rtype: dict[str, Any]
        :raises ValueError: If a list of the object, e.g. ``document.paragraphs``, was
            changed in place, e.g. with ``append()``, and is no longer valid, i.e.
            ``from_dict()`` would reject it.
        """
        self._check_lists_changed_in_place()
        return super().to_dict()

    def clone(self) -> Self:
        """
        Creates and returns a deep copy of the current instance: an object of its own
        with all the data of the instance, e.g. its unique ID, its custom data and
        its extracted items, and for a document its paragraphs and sentences with
        theirs. Changing one does not change the other, e.g. an extraction from
        the copy of a document leaves the document as it is.

        :return: A deep copy of the current instance.
        :raises ValueError: If a list of the instance, e.g. ``document.paragraphs``, was
            changed in place, e.g. with ``append()``, and is no longer valid.
        """
        self._check_lists_changed_in_place()
        return deepcopy(self)

    def model_copy(self, *args, **kwargs):
        """
        Raises NotImplementedError to redirect users to use clone() method instead.

        This method is intentionally disabled in favor of the clone() method which
        provides clearer semantics for creating deep copies of instances.

        :param args: Positional arguments (ignored).
        :param kwargs: Keyword arguments (ignored).
        :raises NotImplementedError: Always raised to direct users to use clone().
        """
        raise NotImplementedError("Use `clone()` instead")

    @field_validator("raw_text", check_fields=False)
    @classmethod
    def _validate_raw_text(cls, raw_text: str | None) -> str | None:
        """
        Validates that the raw text is not empty.

        This validation goes beyond Pydantic's standard string constraints by also
        checking for invisible Unicode characters and other control characters that
        would make the text effectively empty despite having a non-zero length.

        :param raw_text: The raw text to validate.
        :type raw_text: str | None. None is allowed for Document instances,
            e.g. when a document has only images.
        :return: The original raw text if it is not empty.
        :rtype: str | None
        :raises ValueError: If the raw text is empty or contains only whitespace/control characters.
        """
        if raw_text is not None and _is_text_content_empty(raw_text):
            raise ValueError(
                "`raw_text` cannot be empty or contain only whitespace/control characters. "
                "This includes text with only spaces, tabs, newlines, invisible Unicode characters, "
                "or other control characters."
            )
        return raw_text

    @field_validator(
        "aspects",
        "concepts",
        "paragraphs",
        "sentences",
        "reference_paragraphs",
        "reference_sentences",
        "images",
        "examples",
        check_fields=False,
    )
    @classmethod
    def _validate_list_uniqueness(
        cls, instances: list[_AbstractInstanceBase]
    ) -> list[_AbstractInstanceBase]:
        """
        Validates that all elements in the provided list have unique IDs.

        :param instances: List of `_AbstractInstanceBase` objects to validate.
        :type instances: list[_AbstractInstanceBase]
        :return: The original list if all elements have unique IDs.
        :rtype: list[_AbstractInstanceBase]
        :raises ValueError: If duplicate elements based on unique IDs are found in the list.
        """
        ids: list[str] = [i.unique_id for i in instances]
        if instances and len(set(ids)) < len(ids):
            raise ValueError(
                f"List elements of class {instances[0].__class__.__name__} contain duplicates."
            )
        return instances

    @field_validator("aspects", "concepts", check_fields=False)
    @classmethod
    def _validate_text_and_description_uniqueness(
        cls, instances: list[_Aspect] | list[_Concept]
    ) -> list[_Aspect] | list[_Concept]:
        """
        Validates the list field to ensure that the instances on the list have
        unique names and descriptions (case-insensitive).

        Outputs a deepcopy of the input list to prevent any modifications to the state of
        the original instances that may be reusable across multiple documents. While
        instances are added to the list or removed from it, it is output as it is:
        the added ones are copied already, and the others are the instance's own,
        which stay the same objects (see ``_keeping_instances()``).

        :param instances: The list of `_Aspect` or `_Concept` objects to validate.
        :type instances: list[_Aspect] | list[_Concept]
        :return: The validated list of `_Aspect` or `_Concept` objects if all conditions pass.
        :rtype: list[_Aspect] | list[_Concept]
        :raises ValueError: If there are duplicate names or descriptions in the objects
            (case-insensitive).
        """

        for attr_name in ("name", "description"):
            names_by_value: dict[str, str] = {}
            for instance in instances:
                value = getattr(instance, attr_name).lower()
                if value in names_by_value:
                    raise ValueError(
                        f"{instances[0].__class__.__name__}s of the document must have "
                        f"unique names and unique descriptions (case-insensitive): "
                        + (
                            f"more than one has the name `{instance.name}`."
                            if attr_name == "name"
                            else f"`{names_by_value[value]}` and `{instance.name}` "
                            f"have the same description."
                        )
                    )
                names_by_value[value] = instance.name
        return instances if _KEEPING_INSTANCES.get() else deepcopy(instances)
