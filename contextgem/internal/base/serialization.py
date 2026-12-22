# SPDX-FileCopyrightText: Shcherbak AI AS
# SPDX-License-Identifier: Apache-2.0

"""
Module providing serialization and deserialization functionality for document instances.

This module defines constants, classes, and utilities for converting document objects
(such as aspects, concepts, examples, and other extracted items) between their native
Python representation and serialized formats like dictionaries and JSON. It handles
the preservation of object relationships and special attributes during the serialization
and deserialization process.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

from aiolimiter import AsyncLimiter
from pydantic import BaseModel

from contextgem import __version__
from contextgem.internal.loggers import logger
from contextgem.internal.registry import _resolve_public_type
from contextgem.internal.typings.strings_to_types import _deserialize_type_hint
from contextgem.internal.typings.types_normalization import _normalize_type_annotation
from contextgem.internal.typings.types_to_strings import _serialize_type_hint


if TYPE_CHECKING:
    from contextgem.internal.data_models import _ModelCost


# Public attrs
KEY_ASPECTS_PUBLIC = "aspects"
KEY_CONCEPTS_PUBLIC = "concepts"
KEY_STRUCTURE_PUBLIC = "structure"
KEY_RATING_SCALE_PUBLIC = "rating_scale"
KEY_EXAMPLES_PUBLIC = "examples"
KEY_IMAGES_PUBLIC = "images"
KEY_PARAGRAPHS_PUBLIC = "paragraphs"
KEY_SENTENCES_PUBLIC = "sentences"
KEY_PROBABILITIES_PUBLIC = "probabilities"
# Model attrs
KEY_API_KEY_PUBLIC = "api_key"  # always redacted
KEY_API_BASE_PUBLIC = "api_base"  # always redacted
KEY_FALLBACK_MODELS_PUBLIC = "fallback_models"
KEY_MODEL_PRICING_PUBLIC = "pricing_details"
KEY_MODELS_PUBLIC = "models"
KEY_TOOLS_PUBLIC = "tools"

# Private attrs
KEY_UNIQUE_ID_PRIVATE = "_unique_id"
KEY_EXTRACTED_ITEMS_PRIVATE = "_extracted_items"
KEY_REFERENCE_PARAGRAPHS_PRIVATE = "_reference_paragraphs"
KEY_REFERENCE_SENTENCES_PRIVATE = "_reference_sentences"
KEY_IS_PROCESSED_PRIVATE = "_is_processed"
KEY_NESTING_LEVEL_PRIVATE = "_nesting_level"
KEY_CLASS_PRIVATE = "__class__"
KEY_VERSION_PRIVATE = "__version__"  # only of the object serialized, not nested ones
# Model attrs
KEY_ASYNC_LIMITER_PRIVATE = "_async_limiter"
KEY_MODEL_USAGE_PRIVATE = "_usage"
KEY_MODEL_COST_PRIVATE = "_cost"
KEY_PRIVATE_ATTRS_INITIALIZED_PRIVATE = "_private_attrs_initialized"
# Chat message attrs
KEY_TIME_CREATED_PRIVATE = "_time_created"
KEY_RESPONSE_SUCCEEDED_PRIVATE = "_response_succeeded"
# Chat session attrs
KEY_MESSAGES_PRIVATE = "_messages"


# Private attrs whose validation lives on a public property of the same name
# (without the leading underscore). During deserialization these are assigned
# through the public property setter so that its validation (e.g. element-type
# and uniqueness checks) runs, instead of writing the backing attribute directly
# and silently bypassing those invariants.
_PRIVATE_ATTR_PUBLIC_PROPERTY: dict[str, str] = {
    KEY_EXTRACTED_ITEMS_PRIVATE: "extracted_items",
    KEY_REFERENCE_PARAGRAPHS_PRIVATE: "reference_paragraphs",
    KEY_REFERENCE_SENTENCES_PRIVATE: "reference_sentences",
}

# Set while an instance is being created from its serialized data, for the
# validation that cannot be applied to such data (see the function below)
_DESERIALIZATION_IN_PROGRESS: ContextVar[bool] = ContextVar(
    "_DESERIALIZATION_IN_PROGRESS", default=False
)


def _is_deserialization_in_progress() -> bool:
    """
    Checks whether an instance is currently being created from its serialized data.

    Serialized data is the data of an instance that was valid when it was serialized,
    but not all of that data is serialized, e.g. the API credentials of a model are
    removed. The validation that relies on the removed data gives a wrong result
    for the serialized data, and is to be skipped while such data is deserialized.

    :return: True if called while an instance is being deserialized, False otherwise.
    :rtype: bool
    """
    return _DESERIALIZATION_IN_PROGRESS.get()


def _get_version_note(data: Any) -> str | None:
    """
    Returns the note for the error of serialized data that does not load, if
    the data was written by another version of ContextGem than the installed one,
    or does not say by which version.

    :param data: Data that does not load, as passed by the calling code.
    :type data: Any
    :return: The note, or None if the installed version wrote the data, or if
        the data has neither a version nor a class name, i.e. no version wrote it.
    :rtype: str | None
    """
    if not isinstance(data, dict):
        return None
    version = data.get(KEY_VERSION_PRIVATE)
    if version == __version__ or (version is None and KEY_CLASS_PRIVATE not in data):
        return None
    written_by = (
        f"The serialized data was written by ContextGem {version}"
        if version is not None
        else (
            "The serialized data does not say which version of ContextGem wrote it, "
            "like all data written by 1.7.0 or an earlier version"
        )
    )
    return (
        f"{written_by}. The installed version is {__version__}. Serialized data is "
        "only guaranteed to load in the version that wrote it."
    )


@contextmanager
def _noting_version_on_failure(data: Any) -> Generator[None, None, None]:
    """
    Adds the note on the version that wrote the serialized data, if there is one
    (see the function above), to an error raised while the data is being loaded.
    The error is raised as it is, with the note.

    Data that is not what an instance is serialized to, e.g. with a value of
    another kind or without a key, fails where it is read, with the error of that
    code: such an ``AttributeError``, ``KeyError`` or ``IndexError`` is raised as
    a ``ValueError``, which is what data that is not valid raises, with the error
    as its cause.

    :param data: Data that is being loaded, as passed by the calling code.
    :type data: Any
    :return: Context manager for the code that loads the data.
    :rtype: Generator[None, None, None]
    """
    try:
        yield
    except (AttributeError, LookupError) as e:
        error = ValueError(f"The serialized data is not valid: {type(e).__name__}: {e}")
        version_note = _get_version_note(data)
        if version_note is not None:
            error.add_note(version_note)
        raise error from e
    except Exception as e:
        version_note = _get_version_note(data)
        if version_note is not None:
            e.add_note(version_note)
        raise


class _InstanceSerializer(BaseModel):
    """
    Base class that provides reusable methods for serialization and deserialization of instances.

    This class serves as a foundation for converting document objects between their native Python
    representation and serialized formats like dictionaries and JSON. It implements common
    serialization and deserialization logic that can be inherited by various document components
    and models.
    """

    def to_dict(self) -> dict[str, Any]:
        """
        Transforms the current object into a dictionary representation.

        Converts the object to a dictionary that includes:
        - All public attributes
        - Special handling for specific public and private attributes

        The dictionary also gives the class of the object, and the version of ContextGem
        that serialized it under its ``__version__`` key. The objects nested in it give
        only their class.

        When a model or model group is serialized, its API credentials and usage/cost stats are removed.

        :return: A dictionary representation of the current object with all necessary data for serialization
        :rtype: dict[str, Any]
        """

        from contextgem.internal.base.llms import _DocumentLLM
        from contextgem.internal.base.models import _DocumentModel, _DocumentModelGroup
        from contextgem.internal.data_models import _ModelCost, _ModelUsage

        if isinstance(self, _DocumentModel | _DocumentModelGroup):
            # A model of another kind than an LLM is named by its kind
            serialized_instance = (
                "LLM/model group"
                if isinstance(self, _DocumentLLM | _DocumentModelGroup)
                else self._kind_name
            )
            logger.info(
                f"API credentials and usage/cost stats are removed from the serialized {serialized_instance}."
            )

        # Start with normal public fields serialization
        base_dict = super().model_dump()
        if isinstance(self, _DocumentModel):
            # The API key of a model is excluded from that serialization (see
            # the field). The serialized data has the key as not set, in the place
            # of the field, as it has the API base (see below).
            base_dict = {
                key: None if key == KEY_API_KEY_PUBLIC else base_dict[key]
                for key in type(self).model_fields
            }

        # Transform relevant public attributes
        for key in base_dict:
            val = getattr(self, key)

            if key in [
                KEY_ASPECTS_PUBLIC,
                KEY_CONCEPTS_PUBLIC,
                KEY_EXAMPLES_PUBLIC,
                KEY_IMAGES_PUBLIC,
                KEY_PARAGRAPHS_PUBLIC,
                KEY_SENTENCES_PUBLIC,
                KEY_MODELS_PUBLIC,
                KEY_FALLBACK_MODELS_PUBLIC,
            ]:
                base_dict[key] = [self._serialize_nested(i) for i in val]

            elif key == KEY_STRUCTURE_PUBLIC:
                # Handle structure serialization for JsonObjectConcept structure
                base_dict[key] = self._serialize_structure_dict(val)

            elif key == KEY_RATING_SCALE_PUBLIC:
                # Convert the tuple to a list for JSON serialization
                base_dict[key] = list(val)

            elif key == KEY_PROBABILITIES_PUBLIC:
                # Convert the dict of an extracted item to a list of pairs for
                # JSON serialization, only when provided
                base_dict[key] = (
                    self._serialize_probabilities(val) if val is not None else val
                )

            elif key == KEY_MODEL_PRICING_PUBLIC:
                # Serialize only when provided
                base_dict[key] = self._serialize_nested(val) if val is not None else val

            elif key in [KEY_API_KEY_PUBLIC, KEY_API_BASE_PUBLIC]:
                # Reset API credentials when model is serialized
                base_dict[key] = None

            elif key == KEY_TOOLS_PUBLIC and isinstance(self, _DocumentLLM):
                # The functions passed as tools cannot be serialized: the tool
                # definitions generated from them are stored instead. When the LLM
                # is deserialized, the functions are found by the names of the tools.
                base_dict[key] = (
                    [
                        registration["definition"]
                        for registration in self._tool_registry.values()
                    ]
                    if val is not None
                    else None
                )

        # Include relevant private attributes
        for key in self.__private_attributes__:
            val = getattr(self, key)

            if key in [
                KEY_EXTRACTED_ITEMS_PRIVATE,
                KEY_REFERENCE_PARAGRAPHS_PRIVATE,
                KEY_REFERENCE_SENTENCES_PRIVATE,
                KEY_MESSAGES_PRIVATE,
            ]:
                base_dict[key] = [self._serialize_nested(i) for i in val]

            elif key in [
                KEY_UNIQUE_ID_PRIVATE,
                KEY_IS_PROCESSED_PRIVATE,
                KEY_NESTING_LEVEL_PRIVATE,
                KEY_PRIVATE_ATTRS_INITIALIZED_PRIVATE,
            ]:
                base_dict[key] = val

            elif key == KEY_ASYNC_LIMITER_PRIVATE:
                # Store only the limiter config, not the limiter object
                base_dict[key] = {
                    "max_rate": val.max_rate,
                    "time_period": val.time_period,
                }

            elif key == KEY_MODEL_USAGE_PRIVATE:
                # Reset usage stats when model is serialized
                base_dict[key] = self._serialize_nested(_ModelUsage())

            elif key == KEY_MODEL_COST_PRIVATE:
                # Reset cost stats when model is serialized
                cost_dict = self._serialize_nested(_ModelCost())
                # Convert Decimal objects to floats in the cost dictionary
                base_dict[key] = self._convert_decimal_to_float(cost_dict)

            elif key == KEY_TIME_CREATED_PRIVATE:
                # Relevant for _Message instances.
                # Convert time created to ISO format for serialization
                base_dict[key] = val.isoformat()

            elif key == KEY_RESPONSE_SUCCEEDED_PRIVATE:
                # Relevant for _Message instances.
                # Only serialize the value for user messages.
                # For messages with other roles, value cannot be set
                # (default value None will be set on instance creation).
                if base_dict["role"] == "user":
                    base_dict[key] = val
                else:
                    pass

        # Add class name for deserialization
        base_dict[KEY_CLASS_PRIVATE] = self.__class__.__name__

        # Add the version, which the error of data that does not load names. Where
        # this object is nested in the one serialized, it is taken out again.
        base_dict[KEY_VERSION_PRIVATE] = __version__

        return {**base_dict}

    @staticmethod
    def _serialize_nested(instance: _InstanceSerializer) -> dict[str, Any]:
        """
        Serializes an object that is a part of the object being serialized, without
        the version, which the serialized data has once, at its top level.

        :param instance: Object to serialize, e.g. a paragraph of a document.
        :type instance: _InstanceSerializer
        :return: Dictionary representation of the object, without the version.
        :rtype: dict[str, Any]
        """
        nested_dict = instance.to_dict()
        del nested_dict[KEY_VERSION_PRIVATE]
        return nested_dict

    def _serialize_structure_dict(
        self, structure_dict: dict[str, Any]
    ) -> dict[str, Any]:
        """
        Relevant for JsonObjectConcept structure serialization.

        Recursively serializes a dictionary containing type hints to ensure proper serialization.
        Handles nested dictionaries, lists of dictionaries, and various type hints.

        :param structure_dict: Dictionary containing type hints to serialize
        :type structure_dict: dict[str, Any]
        :return: Dictionary with serialized type hints
        :rtype: dict[str, Any]
        """
        result = {}
        for key, value in structure_dict.items():
            # Normalize the value for consistent type representation
            value = _normalize_type_annotation(value)

            # Handle nested dictionaries
            if isinstance(value, dict):
                # Class structs (if passed) are already converted to a dict structure
                # during JsonObjectConcept initialization.
                result[key] = self._serialize_structure_dict(value)
            # Handle list of dictionaries (only need to serialize the first item)
            elif (
                isinstance(value, list)
                and len(value) == 1
                and isinstance(value[0], dict)
            ):
                # Class structs (if passed) are already converted to a dict structure
                # during JsonObjectConcept initialization.
                result[key] = [self._serialize_structure_dict(value[0])]
            # Other cases
            else:
                # Safe cast: After normalization, value should be a type hint
                # Type checker needs help to recognize this is a valid type hint format
                result[key] = _serialize_type_hint(value)

        return result

    @staticmethod
    def _serialize_probabilities(
        probabilities: dict[bool | int | str, float],
    ) -> list[list[bool | int | str | float]]:
        """
        Relevant for the serialization of the probabilities of an extracted item.

        Converts the probabilities of the options to a list of [option, probability]
        pairs, in the order of the options. The keys of a JSON object can only be
        strings, i.e. as such keys the options ``True``, ``1`` and ``"1"`` could not
        be told apart, while as the elements of a list they keep their types.

        :param probabilities: Options mapped to their probabilities.
        :type probabilities: dict[bool | int | str, float]
        :return: List of [option, probability] pairs.
        :rtype: list[list[bool | int | str | float]]
        """
        return [[option, probability] for option, probability in probabilities.items()]

    @staticmethod
    def _deserialize_probabilities(pairs: Any) -> dict[bool | int | str, float]:
        """
        Relevant for the deserialization of the probabilities of an extracted item.

        Converts a list of [option, probability] pairs back to the options mapped
        to their probabilities, with the types and the order of the options kept.
        The probabilities are validated by the item that is created from them.

        :param pairs: List of [option, probability] pairs.
        :type pairs: Any
        :return: Options mapped to their probabilities.
        :rtype: dict[bool | int | str, float]
        :raises ValueError: If the data is not a list of [option, probability] pairs,
            if an option is not a boolean, an integer or a string, or if an option
            is repeated.
        """
        if not isinstance(pairs, list) or not all(
            isinstance(pair, list) and len(pair) == 2 for pair in pairs
        ):
            raise ValueError(
                "Serialized probabilities must be a list of [option, probability] "
                f"pairs. Got: {pairs!r}"
            )
        probabilities: dict[bool | int | str, float] = {}
        for option, probability in pairs:
            if not isinstance(option, bool | int | str):
                raise ValueError(  # noqa: TRY004 - pydantic and the callers handle ValueError
                    "An option in serialized probabilities must be a boolean, "
                    f"an integer or a string. Got: {option!r}"
                )
            # The options that are equal as dict keys, e.g. `True` and `1`,
            # cannot be restored as separate options
            if option in probabilities:
                raise ValueError(
                    f"Serialized probabilities repeat the option {option!r}."
                )
            probabilities[option] = probability
        return probabilities

    def _convert_decimal_to_float(self, obj: Any) -> Any:
        """
        Recursively converts Decimal objects to floats for JSON serialization.

        :param obj: The object to convert.
        :type obj: Any
        :return: The converted object.
        :rtype: Any
        """
        if isinstance(obj, Decimal):
            return float(obj)
        elif isinstance(obj, dict):
            return {k: self._convert_decimal_to_float(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._convert_decimal_to_float(i) for i in obj]
        return obj

    def to_json(self) -> str:
        """
        Converts the object to its JSON string representation.

        Serializes the object into a JSON-formatted string using the dictionary
        representation provided by the `to_dict()` method, which gives the version of
        ContextGem that serialized the object under its ``__version__`` key.

        :return: A JSON string representation of the object.
        :rtype: str
        """
        return json.dumps(self.to_dict(), ensure_ascii=False)

    def to_disk(self, file_path: str | Path) -> None:
        """
        Saves the serialized instance to a JSON file at the specified path.

        This method converts the instance to a dictionary representation using `to_dict()`,
        then writes it to disk as a formatted JSON file with UTF-8 encoding. The file
        gives the version of ContextGem that wrote it under its ``__version__`` key.

        :param file_path: Path where the JSON file should be saved (must end with '.json').
            Can be a string or a Path object.
        :type file_path: str | Path
        :return: None
        :raises ValueError: If the file path doesn't end with '.json', or if a string
            of the instance cannot be encoded in UTF-8, e.g. one with half of
            a surrogate pair (``UnicodeEncodeError``). An existing file is then
            left as it was.
        :raises OSError: If the file cannot be written, e.g. its directory does not
            exist. The error is the one raised by the file operation, e.g.
            ``FileNotFoundError`` or ``PermissionError``.
        """
        # Convert to Path for consistent handling
        path_obj = Path(file_path)
        if path_obj.suffix.lower() != ".json":
            raise ValueError("The file path must end with '.json'")
        # The JSON representation is built and checked before the file is opened,
        # which empties an existing file: a failure leaves that file as it was
        content = json.dumps(self.to_dict(), ensure_ascii=False, indent=2)
        content.encode("utf-8")
        with open(path_obj, "w", encoding="utf-8") as file:
            file.write(content)

    @classmethod
    def from_disk(cls, file_path: str | Path) -> Self:
        """
        Loads an instance of the class from a JSON file stored on disk.

        This method reads the JSON content from the specified file path and
        deserializes it into an instance of the class using the `from_json`
        method.

        A file is only guaranteed to load in the version of ContextGem that wrote it.
        If what it holds does not load, the error raised has a note that names the
        file and, for a file that another version wrote, a note that names that
        version, where the file has it, and the installed one.

        :param file_path: Path to the JSON file to load (must end with '.json').
            Can be a string or a Path object.
        :type file_path: str | Path
        :return: An instance of the class populated with the data from the file.
        :rtype: Self
        :raises ValueError: If the file path doesn't end with '.json', or if the file
            does not hold valid serialized data, e.g. it is not a valid UTF-8 text
            (``UnicodeDecodeError``) or JSON (``json.JSONDecodeError``), or the data
            fails validation (pydantic's ``ValidationError``). These errors are
            subclasses of ``ValueError``.
        :raises TypeError: If the serialized data is of another class.
        :raises OSError: If the file cannot be read, e.g. it does not exist.
            The error is the one raised by the file operation, e.g.
            ``FileNotFoundError`` or ``PermissionError``.
        """
        # Convert to Path for consistent handling
        path_obj = Path(file_path)
        if path_obj.suffix.lower() != ".json":
            raise ValueError("The file path must end with '.json'")
        try:
            with open(path_obj, encoding="utf-8") as file:
                # We do not use json.load() here as we need to transform specific attributes,
                # which are serialized in the JSON string, by using cls.from_json().
                json_data = file.read()
            # Deserialize the JSON content into an instance
            return cls.from_json(json_data)
        except Exception as e:
            # The error is raised as it is, so that the calling code can handle it
            # by its type. An error of the file operation names the file itself,
            # and an error of the content gets a note that names it.
            if not isinstance(e, OSError):
                e.add_note(f"Failed to load the instance from {path_obj}")
            raise

    @classmethod
    def from_dict(cls, obj_dict: dict[str, Any]) -> Self:
        """
        Reconstructs an instance of the class from a dictionary representation.

        This method deserializes a dictionary containing the object's attributes and values
        into a new instance of the class. It handles complex nested structures like aspects,
        concepts, and extracted items, properly reconstructing each component.

        A deserialized model or model group has no API credentials, as they are not
        included in the serialized data, i.e. they are to be set again.

        Serialized data is only guaranteed to load in the version of ContextGem that
        wrote it. Data of another version loads if it is valid for this one; if it is
        not, the error raised has a note that names the version that wrote the data,
        where the data has it, and the installed one.

        :param obj_dict: Dictionary containing the serialized object data.
        :type obj_dict: dict[str, Any]
        :return: A new instance of the class with restored attributes.
        :rtype: Self
        :raises ValueError: If the data has no class name, has a key that starts with
            an underscore and is not a private attribute of the class, fails
            validation (pydantic's ``ValidationError``), or is not what an instance
            is serialized to in another way, e.g. lacks a key.
        :raises TypeError: If the data is of another class, has an object of a class
            that this version does not have, or has a value of another type than
            the one that is serialized.
        """
        with _noting_version_on_failure(obj_dict):
            return cls._restore_from_dict(obj_dict)

    @classmethod
    def _restore_from_dict(cls, obj_dict: dict[str, Any]) -> Self:
        """
        Reconstructs an instance of the class from its serialized data: that passed
        to ``from_dict()``, and that of each instance nested in it. A class whose data
        needs more to be restored overrides this method, not ``from_dict()``.

        :param obj_dict: Dictionary containing the serialized object data.
        :type obj_dict: dict[str, Any]
        :return: A new instance of the class with restored attributes.
        :rtype: Self
        :raises ValueError: If the data is not valid (see ``from_dict()``).
        :raises TypeError: If the data is of another class.
        """

        from contextgem.internal.base.data_models import _ModelPricing
        from contextgem.internal.data_models import _ModelUsage

        # Create a copy of the object dict due to further modification
        obj_dict = deepcopy(obj_dict)

        # The version is not a part of the instance: it is only for the error
        # of data that does not load
        obj_dict.pop(KEY_VERSION_PRIVATE, None)

        object_class_name = obj_dict.pop(KEY_CLASS_PRIVATE, None)
        if object_class_name is None:
            raise ValueError("Missing class name in serialized dictionary")
        if object_class_name != cls.__name__:
            raise TypeError(f"Class {object_class_name} does not match {cls.__name__}")

        def reconstruct_entity_from_dict(
            entity_d: dict[str, Any],
        ) -> Any:
            """
            Reconstructs an entity object from its dictionary representation.

            :param entity_d: Dictionary containing the serialized entity data.
            :type entity_d: dict[str, Any]
            :return: Reconstructed entity object.
            :rtype: Any
            :raises ValueError: If class name is missing from the dictionary.
            :raises TypeError: If class name is not a string or class not found.
            """
            class_name = entity_d.get(KEY_CLASS_PRIVATE)
            if class_name is None:
                raise ValueError("Missing class name in serialized dictionary")
            if not isinstance(class_name, str):
                raise TypeError(
                    f"Class name must be a string, got {type(class_name).__name__}"
                )
            try:
                entity_class = _resolve_public_type(class_name)
            except RuntimeError:
                raise TypeError(
                    f"The serialized data has an object of the class `{class_name}`, "
                    f"which this version of ContextGem does not have."
                ) from None
            return entity_class._restore_from_dict(entity_d)

        def lambda_list_val() -> Callable[[Any], Any]:
            """
            Creates a lambda function to reconstruct a list of objects from dictionaries.

            :return: Lambda function that reconstructs objects from a list of dictionaries.
            :rtype: Callable[[Any], Any]
            """
            return lambda val: [reconstruct_entity_from_dict(d) for d in val]

        def _deserialize_structure_dict(
            structure_dict: dict[str, Any],
        ) -> dict[str, Any]:
            """
            Relevant for JsonObjectConcept structure deserialization.

            Recursively deserializes a dictionary containing string representations of type hints
            into actual Python type objects. Handles nested dictionaries, lists of dictionaries,
            and various type hint formats.

            :param structure_dict: Dictionary containing serialized type hints to deserialize
            :type structure_dict: dict[str, Any]
            :return: Dictionary with deserialized type hints
            :rtype: dict[str, Any]
            """

            result = {}
            for k, v in structure_dict.items():
                # Class structs (if passed) are already converted to a dict structure
                # during JsonObjectConcept initialization.
                if isinstance(v, dict):
                    result[k] = _deserialize_structure_dict(v)
                elif isinstance(v, list) and len(v) == 1 and isinstance(v[0], dict):
                    result[k] = [_deserialize_structure_dict(v[0])]
                elif isinstance(v, str):
                    try:
                        # Deserialize the type hint
                        type_hint = _deserialize_type_hint(v)

                        # Normalize the type hint for consistent representation
                        # This converts between typing module generics and built-in equivalents
                        normalized_type = _normalize_type_annotation(type_hint)

                        result[k] = normalized_type
                    except ValueError:
                        # Keep as string if can't deserialize
                        result[k] = v
                else:
                    result[k] = v
            return result

        # Create a map for known keys → reconstruction logic
        rebuild_map: dict[str, Callable[[Any], Any]] = {
            # Public attrs
            KEY_ASPECTS_PUBLIC: lambda_list_val(),
            KEY_CONCEPTS_PUBLIC: lambda_list_val(),
            KEY_EXAMPLES_PUBLIC: lambda_list_val(),
            KEY_PARAGRAPHS_PUBLIC: lambda_list_val(),
            KEY_SENTENCES_PUBLIC: lambda_list_val(),
            KEY_IMAGES_PUBLIC: lambda_list_val(),
            KEY_STRUCTURE_PUBLIC: lambda val: (
                # JsonObjectConcept structure is always converted to a dict
                _deserialize_structure_dict(val)
            ),
            KEY_RATING_SCALE_PUBLIC: lambda val: tuple(val),
            KEY_PROBABILITIES_PUBLIC: lambda val: (
                cls._deserialize_probabilities(val) if val is not None else val
            ),
            # Model attrs
            KEY_MODEL_PRICING_PUBLIC: lambda val: (
                _resolve_public_type(_ModelPricing)._restore_from_dict(val)
                if val is not None
                else val
            ),
            KEY_FALLBACK_MODELS_PUBLIC: lambda_list_val(),
            KEY_MODELS_PUBLIC: lambda_list_val(),
            # Private attrs
            KEY_EXTRACTED_ITEMS_PRIVATE: lambda_list_val(),
            KEY_REFERENCE_PARAGRAPHS_PRIVATE: lambda_list_val(),
            KEY_REFERENCE_SENTENCES_PRIVATE: lambda_list_val(),
            # Model attrs
            KEY_MODEL_USAGE_PRIVATE: lambda val: _ModelUsage._restore_from_dict(val),
            KEY_MODEL_COST_PRIVATE: lambda val: cls._convert_model_cost_dict(val),
            KEY_ASYNC_LIMITER_PRIVATE: lambda val: AsyncLimiter(
                max_rate=val["max_rate"], time_period=val["time_period"]
            ),
            # Chat message attrs
            KEY_TIME_CREATED_PRIVATE: lambda val: datetime.fromisoformat(val),
            # Chat session attrs
            KEY_MESSAGES_PRIVATE: lambda_list_val(),
        }

        constructor_kwargs: dict[str, Any] = {}
        private_attrs: dict[str, Any] = {}

        for k, v in obj_dict.items():
            # The private attrs are set on the instance after it is created, without
            # validation: any other name, e.g. `__dict__` or the name of a method,
            # would replace the validated fields or a part of the class
            is_private = k.startswith("_")
            if is_private and k not in cls.__private_attributes__:
                raise ValueError(
                    f"Unexpected key {k!r} in the serialized data of "
                    f"{cls.__name__}: it is not a private attribute of the class"
                )
            final_val = rebuild_map[k](v) if k in rebuild_map else v
            # If it's a private attr, collect for assignment separately
            if is_private:
                private_attrs[k] = final_val
            else:
                constructor_kwargs[k] = final_val

        # Let the validation know that the instance is created from serialized data
        token = _DESERIALIZATION_IN_PROGRESS.set(True)
        try:
            new_instance = cls(**constructor_kwargs)
        finally:
            _DESERIALIZATION_IN_PROGRESS.reset(token)

        # Set private attrs separately. Where a private attr is exposed through a
        # public property carrying validation, assign via that property so the
        # validation runs (instead of writing the backing attr directly and
        # bypassing it); otherwise set the private attr directly.
        for priv_k, priv_v in private_attrs.items():
            public_name = _PRIVATE_ATTR_PUBLIC_PROPERTY.get(priv_k)
            if public_name is not None and isinstance(
                getattr(type(new_instance), public_name, None), property
            ):
                setattr(new_instance, public_name, priv_v)
            else:
                setattr(new_instance, priv_k, priv_v)

        return new_instance

    @classmethod
    def _convert_model_cost_dict(cls, cost_dict: dict[str, Any]) -> _ModelCost:
        """
        Converts a dictionary containing _ModelCost data to an _ModelCost instance,
        ensuring float values are converted to Decimal.

        :param cost_dict: Dictionary containing _ModelCost data
        :type cost_dict: dict[str, Any]
        :return: An _ModelCost instance
        :rtype: _ModelCost
        """
        from contextgem.internal.data_models import _ModelCost

        # Convert float values to Decimal
        cost_dict["input"] = Decimal(str(cost_dict["input"]))
        cost_dict["output"] = Decimal(str(cost_dict["output"]))
        cost_dict["total"] = Decimal(str(cost_dict["total"]))

        return _ModelCost._restore_from_dict(cost_dict)

    @classmethod
    def from_json(cls, json_string: str) -> Self:
        """
        Creates an instance of the class from a JSON string representation.

        This method deserializes the provided JSON string into a dictionary and uses
        the `from_dict` method to construct the class instance. It validates that the
        class name in the serialized data matches the current class.

        Serialized data is only guaranteed to load in the version of ContextGem that
        wrote it. If data of another version does not load, the error raised has
        a note that names that version, where the data has it, and the installed one.

        :param json_string: JSON string containing the serialized object data.
        :type json_string: str
        :return: A new instance of the class with restored state.
        :rtype: Self
        :raises json.JSONDecodeError: If the string is not a valid JSON. The error
            gives the position of what is invalid, and does not hold the string.
        :raises ValueError: If the JSON value is not an object with a class name,
            i.e. not serialized data.
        :raises TypeError: If the class name in the serialized data doesn't match.
        """
        try:
            obj_dict = json.loads(json_string)
        except json.JSONDecodeError as e:
            # The error holds the whole string that failed to be parsed, as its
            # `doc` attribute: the data of a model, with an API key if one was
            # added to the data, or of a document, with all its text. The error
            # is raised without it, e.g. for the code that reports the attributes
            # of an error. Its message, with the position of what is invalid
            # in the string, and its other attributes stay as they are.
            e.doc = ""
            raise
        with _noting_version_on_failure(obj_dict):
            if not isinstance(obj_dict, dict) or KEY_CLASS_PRIVATE not in obj_dict:
                raise ValueError(
                    "Missing class name in serialized data: a JSON object "
                    "with the class name is expected"
                )
            if obj_dict[KEY_CLASS_PRIVATE] != cls.__name__:
                raise TypeError(
                    f"Class {obj_dict[KEY_CLASS_PRIVATE]} does not match {cls.__name__}"
                )
        return cls.from_dict(obj_dict)

    def model_dump(self, *args, **kwargs):
        """
        Raises NotImplementedError to redirect users to use to_dict() method instead.

        This method is intentionally disabled in favor of the to_dict() method which
        provides proper serialization logic for ContextGem objects.

        :param args: Positional arguments (ignored).
        :param kwargs: Keyword arguments (ignored).
        :raises NotImplementedError: Always raised to direct users to use to_dict().
        """
        raise NotImplementedError("Use `to_dict()` instead")

    def model_dump_json(self, *args, **kwargs):
        """
        Raises NotImplementedError to redirect users to use to_json() method instead.

        This method is intentionally disabled in favor of the to_json() method which
        provides proper JSON serialization logic for ContextGem objects.

        :param args: Positional arguments (ignored).
        :param kwargs: Keyword arguments (ignored).
        :raises NotImplementedError: Always raised to direct users to use to_json().
        """
        raise NotImplementedError("Use `to_json()` instead")
