# SPDX-FileCopyrightText: Shcherbak AI AS
# SPDX-License-Identifier: Apache-2.0

"""
Module for generating OpenAI-compatible tool schemas from Python function signatures.

Converts Python type hints to JSON Schema and generates complete tool definitions
for use with LLM tool calling. Converts the arguments of a tool call to the types
of the schema where JSON Schema takes another type for them.
"""

from __future__ import annotations

import inspect
import json
import re
import types
import warnings
from collections.abc import Callable, Sequence
from functools import lru_cache
from itertools import chain, repeat
from typing import (
    Annotated,
    Any,
    Literal,
    Union,
    get_args,
    get_origin,
    get_type_hints,
    is_typeddict,
)

from fastjsonschema import JsonSchemaValueException
from fastjsonschema import compile as _compile_json_schema
from pydantic.fields import FieldInfo

from contextgem.internal.exceptions import ContextGemWarning
from contextgem.internal.tools.docstring_parser import _ParsedDocstring


# Constraints that can be given in the metadata of ``Annotated``, e.g. with pydantic's
# ``Field(ge=1)``, mapped to the JSON Schema keywords for the type they apply to.
# The constraints are read by attribute name, which covers the constraint objects
# stored by ``Field`` as well as the grouped ones (e.g. ``StringConstraints``).
_NUMERIC_CONSTRAINT_KEYWORDS: dict[str, str] = {
    "gt": "exclusiveMinimum",
    "ge": "minimum",
    "lt": "exclusiveMaximum",
    "le": "maximum",
    "multiple_of": "multipleOf",
}
_LENGTH_CONSTRAINT_KEYWORDS: dict[str, dict[str, str]] = {
    "string": {"min_length": "minLength", "max_length": "maxLength"},
    "array": {"min_length": "minItems", "max_length": "maxItems"},
    "object": {"min_length": "minProperties", "max_length": "maxProperties"},
}
_CONSTRAINT_NAMES: tuple[str, ...] = (
    *_NUMERIC_CONSTRAINT_KEYWORDS,
    "min_length",
    "max_length",
    "pattern",
)

# Qualifiers of TypedDict fields, which wrap the type of a field
_TYPEDDICT_QUALIFIER_NAMES: frozenset[str] = frozenset(
    {"Required", "NotRequired", "ReadOnly"}
)


def _resolve_type_hints(
    obj: Any, raw_annotations: dict[str, Any], obj_description: str
) -> dict[str, Any]:
    """
    Returns the type hints of a function or a class, with the references
    to the types resolved and the metadata of ``Annotated`` kept.

    :param obj: The function or the class.
    :type obj: Any
    :param raw_annotations: The annotations as they are defined, used if the type
        hints cannot be evaluated for a reason other than a type that is not found.
    :type raw_annotations: dict[str, Any]
    :param obj_description: What the type hints belong to, for the error message,
        e.g. "the tool `search`".
    :type obj_description: str
    :returns: The type hints by name.
    :rtype: dict[str, Any]
    :raises TypeError: If a type that the type hints refer to by name is not found.
    """
    try:
        return get_type_hints(obj, include_extras=True)
    except NameError as e:
        raise TypeError(
            f"Cannot resolve the type hints of {obj_description}: {e}. "
            "A type that is referred to by its name has to be defined at module level, "
            "not inside a function. This applies to all type hints in a module with "
            "`from __future__ import annotations`."
        ) from e
    except Exception:  # noqa: BLE001 - falls back to the raw annotations
        return raw_annotations


def _strip_annotated(type_hint: Any) -> Any:
    """
    Returns the type hint without the ``Annotated`` wrappers around it.

    :param type_hint: The type hint to unwrap.
    :type type_hint: Any
    :returns: The underlying type hint.
    :rtype: Any
    """
    while get_origin(type_hint) is Annotated:
        type_hint = get_args(type_hint)[0]
    return type_hint


def _read_annotated_metadata(
    metadata: Sequence[Any],
) -> tuple[str | None, dict[str, Any]]:
    """
    Reads the description and the constraints from the metadata of ``Annotated``.

    Supported metadata:
    - a string: the description
    - pydantic's ``Field(...)``: the description and the constraints
    - constraint objects, e.g. ``annotated_types.Ge(1)`` or pydantic's
      ``StringConstraints(...)``

    Any other metadata is ignored, as ``Annotated`` may carry metadata intended
    for other tools.

    :param metadata: The metadata items of ``Annotated``.
    :type metadata: Sequence[Any]
    :returns: The description (None if not given) and the constraints by name.
    :rtype: tuple[str | None, dict[str, Any]]
    """
    description: str | None = None
    constraints: dict[str, Any] = {}
    for item in metadata:
        if isinstance(item, str):
            if item.strip():
                description = item.strip()
        elif isinstance(item, FieldInfo):
            if item.description and item.description.strip():
                description = item.description.strip()
            constraints.update(_read_annotated_metadata(item.metadata)[1])
        else:
            for name in _CONSTRAINT_NAMES:
                value = getattr(item, name, None)
                if value is not None:
                    constraints[name] = value
    return description, constraints


def _get_schema_type(schema: dict[str, Any]) -> str | None:
    """
    Returns the type of a JSON Schema, without the null that ``_accept_null()`` adds.

    :param schema: The JSON Schema.
    :type schema: dict[str, Any]
    :returns: The JSON Schema type name (e.g. ``"integer"``), or None if the schema
        has none, e.g. that of a union.
    :rtype: str | None
    """
    schema_type = schema.get("type")
    return schema_type[0] if isinstance(schema_type, list) else schema_type


def _accept_null(schema: dict[str, Any]) -> None:
    """
    Makes the JSON Schema of a type accept null as well, for ``Optional[X]``.

    Null is added to the schema itself, whose other keywords, e.g. ``minimum`` or
    ``properties``, do not apply to it, and not as an alternative to the schema with
    ``anyOf``: for a value that no alternative takes, the validator does not say why,
    e.g. that the value must be bigger than or equal to 1, and the LLM that receives
    the message could not correct its call.

    :param schema: The JSON Schema. Modified in place. A schema that accepts any
        value, or null already, is left as it is.
    :type schema: dict[str, Any]
    """
    schema_type = schema.get("type")
    if isinstance(schema_type, str) and schema_type != "null":
        schema["type"] = [schema_type, "null"]
    if "enum" in schema and None not in schema["enum"]:
        schema["enum"] = [*schema["enum"], None]
    # A union of several types, which are alternatives already
    if "anyOf" in schema and {"type": "null"} not in schema["anyOf"]:
        schema["anyOf"] = [*schema["anyOf"], {"type": "null"}]


def _apply_constraints(
    schema: dict[str, Any], constraints: dict[str, Any], type_hint: Any
) -> None:
    """
    Adds the constraints to the JSON Schema of the type they are given for. Those
    of ``Optional[X]`` apply to X, also in the schema that accepts null for it.

    :param schema: The JSON Schema of the annotated type. Modified in place.
    :type schema: dict[str, Any]
    :param constraints: The constraints by name, as read from the metadata.
    :type constraints: dict[str, Any]
    :param type_hint: The annotated type hint, for the error message.
    :type type_hint: Any
    :raises TypeError: If a constraint cannot be applied to the type, or if
        a pattern is not a valid regular expression.
    """
    schema_type = _get_schema_type(schema)
    for name, value in constraints.items():
        if name in _NUMERIC_CONSTRAINT_KEYWORDS:
            keyword = (
                _NUMERIC_CONSTRAINT_KEYWORDS[name]
                if schema_type in ("integer", "number")
                else None
            )
        elif name == "pattern":
            keyword = "pattern" if schema_type == "string" else None
            value = value.pattern if isinstance(value, re.Pattern) else value
            try:
                re.compile(value)
            except (re.error, TypeError) as e:
                raise TypeError(
                    f"Invalid `pattern` constraint in the type hint {type_hint}: {e}"
                ) from e
        else:
            keyword = _LENGTH_CONSTRAINT_KEYWORDS.get(str(schema_type), {}).get(name)
        if keyword is None:
            raise TypeError(
                f"Constraint `{name}` cannot be applied to the type hint {type_hint}. "
                "Numeric constraints (gt, ge, lt, le, multiple_of) apply to int and "
                "float, length constraints (min_length, max_length) to str, list, "
                "tuple, set and dict, and pattern to str."
            )
        schema[keyword] = value


def _contains_collection_type(
    type_hint: Any,
    target_types: tuple[type, ...],
) -> bool:
    """
    Recursively check if a type hint contains any of the target collection types.

    :param type_hint: The type hint to check.
    :type type_hint: Any
    :param target_types: Tuple of types to look for (e.g., (set, frozenset, tuple)).
    :type target_types: tuple[type, ...]
    :returns: True if any target type is found in the type hint.
    :rtype: bool
    """
    origin = get_origin(type_hint)

    # Check if the origin is one of the target types
    if origin in target_types:
        return True

    # Recursively check type arguments
    args = get_args(type_hint)
    return any(_contains_collection_type(arg, target_types) for arg in args)


# Type mapping from Python types to JSON Schema types
_JSON_SCHEMA_TYPE_MAP: dict[type, dict[str, Any]] = {
    str: {"type": "string"},
    int: {"type": "integer"},
    float: {"type": "number"},
    bool: {"type": "boolean"},
    type(None): {"type": "null"},
}


def _json_schema_type_of_value(value: Any) -> str | None:
    """
    Returns the JSON Schema ``type`` name for a concrete ``Literal`` value, or
    ``None`` if the value has no single corresponding JSON Schema scalar type.

    Booleans are checked before integers because ``bool`` is a subclass of
    ``int``.

    :param value: The literal value to classify.
    :type value: Any
    :returns: The JSON Schema type name (e.g. ``"integer"``), or ``None``.
    :rtype: str | None
    """
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if value is None:
        return "null"
    return None


def _python_type_to_json_schema(
    type_hint: Any,
    description: str | None = None,
    *,
    _seen: frozenset[int] = frozenset(),
    _for_validation: bool = False,
) -> dict[str, Any]:
    """
    Convert a Python type hint to a JSON Schema object.

    Supports:
    - Primitive types (str, int, float, bool, None)
    - list[X] -> array with items
    - dict[str, X] -> object with additionalProperties
    - dict -> object
    - tuple[X, ...] -> array with items
    - tuple[X, Y] -> array of this length with prefixItems
    - Optional[X] -> schema for X (optional handling at parameter level)
    - Union[X, Y] -> anyOf
    - Literal["a", "b"] -> enum
    - TypedDict -> nested object with properties
    - Annotated[X, ...] -> schema for X with the description and the constraints
      given in the metadata, e.g. Annotated[int, Field(description="...", ge=1)]

    :param type_hint: The Python type hint to convert.
    :type type_hint: Any
    :param description: Optional description to include in the schema. A description
        given in the metadata of ``Annotated`` takes precedence over it.
    :type description: str | None
    :param _seen: Identities (``id()``) of class/TypedDict types currently being
        expanded on the recursion stack. Used to break cycles in self- or
        mutually-referential types; on revisit a generic ``{"type": "object"}``
        is emitted instead of recursing without bound. Internal use only.
    :type _seen: frozenset[int]
    :param _for_validation: Whether the schema is the one that the arguments of
        a tool call are validated against, not the one sent to the LLM. It also
        accepts null for ``Optional[X]``, the ``None`` of the type, where the schema
        sent to the LLM is the schema for X, and has the types of the items of
        ``tuple[X, Y]`` in a form that the validator checks. Internal use only.
    :type _for_validation: bool
    :returns: JSON Schema object.
    :rtype: dict[str, Any]
    :raises TypeError: If the type hint is not supported, or if a constraint given
        in the metadata of ``Annotated`` cannot be applied to the annotated type.
    """
    schema: dict[str, Any] = {}

    # Handle Annotated[X, ...]: the schema for X with the description and
    # the constraints given in the metadata
    if get_origin(type_hint) is Annotated:
        annotated_type, *metadata = get_args(type_hint)
        annotated_description, constraints = _read_annotated_metadata(metadata)
        schema = _python_type_to_json_schema(
            annotated_type,
            annotated_description or description,
            _seen=_seen,
            _for_validation=_for_validation,
        )
        _apply_constraints(schema, constraints, type_hint)
        return schema

    # Handle the qualifiers of TypedDict fields, e.g. NotRequired[X]: the schema for X
    # (whether a field is required is taken from the TypedDict itself)
    if getattr(get_origin(type_hint), "_name", None) in _TYPEDDICT_QUALIFIER_NAMES:
        return _python_type_to_json_schema(
            get_args(type_hint)[0],
            description,
            _seen=_seen,
            _for_validation=_for_validation,
        )

    # Handle basic types
    if type_hint in _JSON_SCHEMA_TYPE_MAP:
        schema = _JSON_SCHEMA_TYPE_MAP[type_hint].copy()
        if description:
            schema["description"] = description
        return schema

    # Handle Any type
    if type_hint is Any:
        schema = {}
        if description:
            schema["description"] = description
        return schema

    origin = get_origin(type_hint)
    args = get_args(type_hint)

    # Handle list[X]
    if origin is list:
        item_type = args[0] if args else Any
        schema = {
            "type": "array",
            "items": _python_type_to_json_schema(
                item_type, _seen=_seen, _for_validation=_for_validation
            ),
        }
        if description:
            schema["description"] = description
        return schema

    # Handle tuple[X, ...] as array
    if origin is tuple:
        if args:
            # For tuple[X, Y, Z], use items with prefixItems if different types
            # For tuple[X, ...] use array
            if len(args) == 2 and args[1] is ...:
                schema = {
                    "type": "array",
                    "items": _python_type_to_json_schema(
                        args[0], _seen=_seen, _for_validation=_for_validation
                    ),
                }
            else:
                # The validator (fastjsonschema) ignores prefixItems, the keyword
                # of JSON Schema 2020-12: it checks the items by their position
                # when they are given as a list of items, as in the earlier drafts
                items_keyword = "items" if _for_validation else "prefixItems"
                schema = {
                    "type": "array",
                    items_keyword: [
                        _python_type_to_json_schema(
                            a, _seen=_seen, _for_validation=_for_validation
                        )
                        for a in args
                    ],
                    "minItems": len(args),
                    "maxItems": len(args),
                }
        else:
            schema = {"type": "array"}
        if description:
            schema["description"] = description
        return schema

    # Handle set[X] as array with uniqueItems
    if origin is set or origin is frozenset:
        item_type = args[0] if args else Any
        schema = {
            "type": "array",
            "items": _python_type_to_json_schema(
                item_type, _seen=_seen, _for_validation=_for_validation
            ),
            "uniqueItems": True,
        }
        if description:
            schema["description"] = description
        return schema

    # Handle dict[K, V]
    if origin is dict:
        if len(args) == 2:
            value_type = args[1]
            schema = {
                "type": "object",
                "additionalProperties": _python_type_to_json_schema(
                    value_type, _seen=_seen, _for_validation=_for_validation
                ),
            }
        else:
            schema = {"type": "object"}
        if description:
            schema["description"] = description
        return schema

    # Handle Union types (including Optional which is Union[X, None])
    # Check for types.UnionType (X | Y syntax in Python 3.10+)
    is_union = origin is Union or isinstance(type_hint, types.UnionType)

    if is_union:
        # Check if this is Optional[X] (Union with None)
        non_none_types = [a for a in args if a is not type(None)]
        has_none = type(None) in args

        if len(non_none_types) == 1 and has_none:
            # This is Optional[X] - return schema for X
            # The "required" handling happens at the parameter level
            schema = _python_type_to_json_schema(
                non_none_types[0],
                description,
                _seen=_seen,
                _for_validation=_for_validation,
            )
            if _for_validation:
                _accept_null(schema)
            return schema

        # Multiple types: use anyOf
        schema = {
            "anyOf": [
                _python_type_to_json_schema(
                    a, _seen=_seen, _for_validation=_for_validation
                )
                for a in args
            ]
        }
        if description:
            schema["description"] = description
        return schema

    # Handle Literal types
    if origin is Literal:
        literal_values = list(args)
        if not literal_values:
            raise TypeError("Literal type must have at least one value")

        # Only assign a JSON Schema "type" when every literal value maps to the
        # same scalar type; a mixed-type Literal (e.g. Literal[1, "a"]) would
        # otherwise produce an invalid/mislabeled schema (a string under
        # "type": "integer"), so emit a bare enum in that case.
        value_types = {_json_schema_type_of_value(v) for v in literal_values}
        if len(value_types) == 1 and None not in value_types:
            schema = {"type": value_types.pop(), "enum": literal_values}
        else:
            schema = {"enum": literal_values}

        if description:
            schema["description"] = description
        return schema

    # Handle TypedDict
    if is_typeddict(type_hint):
        # Break cycles in self-/mutually-referential TypedDicts
        if id(type_hint) in _seen:
            schema = {"type": "object"}
            if description:
                schema["description"] = description
            return schema
        # type_hint is guaranteed to be a TypedDict type here
        return _typeddict_to_json_schema(
            type_hint,  # type: ignore[arg-type]
            description,
            _seen | {id(type_hint)},
            _for_validation,
        )

    # Handle plain classes that might be dict-like or have annotations
    if isinstance(type_hint, type):
        # If it's a basic class without special handling, treat as object
        if hasattr(type_hint, "__annotations__") and type_hint.__annotations__:
            # Break cycles in self-/mutually-referential classes
            if id(type_hint) in _seen:
                schema = {"type": "object"}
                if description:
                    schema["description"] = description
                return schema
            # Class with annotations - try to convert
            return _class_to_json_schema(
                type_hint, description, _seen | {id(type_hint)}, _for_validation
            )

        # Fallback: treat as generic object
        schema = {"type": "object"}
        if description:
            schema["description"] = description
        return schema

    # Unsupported type
    raise TypeError(
        f"Unsupported type hint for tool schema: {type_hint}. "
        "Supported types: str, int, float, bool, None, list[T], dict[K,V], "
        "tuple[T, ...], set[T], Optional[T], Union[...], Literal[...], TypedDict"
    )


def _typeddict_to_json_schema(
    td_type: type,
    description: str | None = None,
    _seen: frozenset[int] = frozenset(),
    _for_validation: bool = False,
) -> dict[str, Any]:
    """
    Convert a TypedDict to a JSON Schema object.

    :param td_type: The TypedDict type to convert.
    :type td_type: type
    :param description: Optional description to include in the schema.
    :type description: str | None
    :param _seen: Identities of class/TypedDict types currently being expanded,
        used for cycle detection. Internal use only.
    :type _seen: frozenset[int]
    :param _for_validation: Whether the schema is the one that the arguments of
        a tool call are validated against. Internal use only.
    :type _for_validation: bool
    :returns: JSON Schema object.
    :rtype: dict[str, Any]
    """
    hints = _resolve_type_hints(
        td_type,
        getattr(td_type, "__annotations__", {}),
        f"`{getattr(td_type, '__name__', td_type)}`",
    )

    properties: dict[str, Any] = {}
    for name, hint in hints.items():
        properties[name] = _python_type_to_json_schema(
            hint, _seen=_seen, _for_validation=_for_validation
        )

    # Get required keys (TypedDict has __required_keys__ and __optional_keys__)
    required_keys = getattr(td_type, "__required_keys__", frozenset())
    optional_keys = getattr(td_type, "__optional_keys__", frozenset())

    # If neither is set, all keys are required by default
    if not required_keys and not optional_keys:
        required_names = set(hints)
    else:
        required_names = set(required_keys)

    # The qualifier of a field takes precedence: with postponed evaluation of
    # annotations (`from __future__ import annotations`), the qualifiers are
    # not reflected in the required and optional keys of the TypedDict
    for name, hint in hints.items():
        qualifier = getattr(get_origin(hint), "_name", None)
        if qualifier == "NotRequired":
            required_names.discard(name)
        elif qualifier == "Required":
            required_names.add(name)
    required = sorted(required_names)

    schema: dict[str, Any] = {
        "type": "object",
        "properties": properties,
    }
    if required:
        schema["required"] = required
    if description:
        schema["description"] = description

    return schema


def _class_to_json_schema(
    cls_type: type,
    description: str | None = None,
    _seen: frozenset[int] = frozenset(),
    _for_validation: bool = False,
) -> dict[str, Any]:
    """
    Convert a class with annotations to a JSON Schema object.

    :param cls_type: The class type to convert.
    :type cls_type: type
    :param description: Optional description to include in the schema.
    :type description: str | None
    :param _seen: Identities of class/TypedDict types currently being expanded,
        used for cycle detection. Internal use only.
    :type _seen: frozenset[int]
    :param _for_validation: Whether the schema is the one that the arguments of
        a tool call are validated against. Internal use only.
    :type _for_validation: bool
    :returns: JSON Schema object.
    :rtype: dict[str, Any]
    """
    hints = _resolve_type_hints(
        cls_type,
        getattr(cls_type, "__annotations__", {}),
        f"`{getattr(cls_type, '__name__', cls_type)}`",
    )

    properties: dict[str, Any] = {}
    for name, hint in hints.items():
        properties[name] = _python_type_to_json_schema(
            hint, _seen=_seen, _for_validation=_for_validation
        )

    schema: dict[str, Any] = {
        "type": "object",
        "properties": properties,
        "required": sorted(hints.keys()),
    }
    if description:
        schema["description"] = description

    return schema


def _generate_tool_schema(
    func: Callable[..., Any],
    parsed_docstring: _ParsedDocstring,
    *,
    for_validation: bool = False,
) -> dict[str, Any]:
    """
    Generate an OpenAI-compatible tool schema from a Python function.

    :param func: The function to generate a schema for.
    :type func: Callable[..., Any]
    :param parsed_docstring: Parsed docstring with summary and parameter descriptions.
    :type parsed_docstring: _ParsedDocstring
    :param for_validation: Whether the schema is the one that the arguments of
        a tool call are validated against, not the one sent to the LLM. Its
        parameters accept null for ``Optional[X]``, the ``None`` of the type, where
        the schema sent to the LLM describes X alone, and no argument other than
        the parameters of the function, and the items of ``tuple[X, Y]`` are checked
        by their position. No warning is issued for it. Defaults to False.
    :type for_validation: bool
    :returns: OpenAI-compatible tool schema.
    :rtype: dict[str, Any]
    :raises TypeError: If a parameter has no type annotation, or if a type that
        the type hints refer to by name is not found.
    """
    # Get function name
    func_name = getattr(func, "__name__", None) or ""
    if not func_name:
        raise ValueError("Function must have a name")

    # Get function signature
    sig = inspect.signature(func)

    # Get type hints, keeping the metadata of Annotated
    hints = _resolve_type_hints(
        func,
        {
            param_name: param.annotation
            for param_name, param in sig.parameters.items()
            if param.annotation is not param.empty
        },
        f"the tool `{func_name}`",
    )

    # Build properties and required list
    properties: dict[str, Any] = {}
    required: list[str] = []

    for param_name, param in sig.parameters.items():
        # Skip *args and **kwargs
        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
            continue

        # Get type hint
        if param_name in hints:
            type_hint = hints[param_name]
        elif param.annotation is not param.empty:
            type_hint = param.annotation
        else:
            raise TypeError(
                f"Tool parameter '{param_name}' has no type annotation. "
                "All tool parameters must have type hints."
            )

        # Warn if parameter uses set or tuple (received as list at runtime due to JSON)
        if for_validation:
            pass
        elif _contains_collection_type(type_hint, (set, frozenset)):
            warnings.warn(
                f"Tool parameter '{param_name}' uses 'set' type hint. "
                "Since tool arguments are transmitted as JSON, this parameter will be "
                "received as a Python 'list' at runtime. Convert inside your function "
                "if you need set behavior: `{} = set({})`".format(
                    param_name, param_name
                ),
                ContextGemWarning,
                stacklevel=4,
            )
        elif _contains_collection_type(type_hint, (tuple,)):
            warnings.warn(
                f"Tool parameter '{param_name}' uses 'tuple' type hint. "
                "Since tool arguments are transmitted as JSON, this parameter will be "
                "received as a Python 'list' at runtime. Convert inside your function "
                "if you need tuple behavior: `{} = tuple({})`".format(
                    param_name, param_name
                ),
                ContextGemWarning,
                stacklevel=4,
            )

        # Check if this is Optional (has default or is Optional[X])
        is_optional = param.default is not param.empty
        bare_type_hint = _strip_annotated(type_hint)
        origin = get_origin(bare_type_hint)
        args = get_args(bare_type_hint)

        # Check for Union with None (Optional)
        is_union_with_none = False
        if origin is Union or isinstance(bare_type_hint, types.UnionType):
            is_union_with_none = type(None) in args

        if is_union_with_none:
            is_optional = True

        # Get parameter description from docstring. A description given
        # in the metadata of Annotated takes precedence over it.
        param_description = parsed_docstring.params.get(param_name)

        # Convert type to JSON Schema
        param_schema = _python_type_to_json_schema(
            type_hint, param_description, _for_validation=for_validation
        )
        properties[param_name] = param_schema

        # Add to required list if not optional
        if not is_optional:
            required.append(param_name)

    # Build the full tool schema
    tool_description = parsed_docstring.summary
    if parsed_docstring.description:
        tool_description = (
            f"{parsed_docstring.summary}\n\n{parsed_docstring.description}"
        )

    schema: dict[str, Any] = {
        "type": "function",
        "function": {
            "name": func_name,
            "parameters": {
                "type": "object",
                "properties": properties,
            },
        },
    }

    if tool_description:
        schema["function"]["description"] = tool_description

    if required:
        schema["function"]["parameters"]["required"] = required  # ty: ignore[invalid-assignment]

    if for_validation:
        # An argument that the function does not have, e.g. one that the LLM made
        # up, is reported to the LLM, as the function cannot be called with it
        schema["function"]["parameters"]["additionalProperties"] = False  # ty: ignore[invalid-assignment]

    return schema


@lru_cache(maxsize=128)
def _get_validator(schema_json: str) -> Callable[[Any], Any]:
    """
    Returns the validator of a JSON Schema, compiled once for the values that
    are validated against it.

    :param schema_json: The JSON Schema as JSON.
    :type schema_json: str
    :returns: The function that raises ``JsonSchemaValueException`` for a value that
        is not valid.
    :rtype: Callable[[Any], Any]
    """
    return _compile_json_schema(json.loads(schema_json))


def _convert_whole_floats(value: Any, schema: Any) -> Any:
    """
    Converts the whole floats in the arguments of a tool call to integers where
    their type is an integer.

    JSON Schema takes a float without a fractional part for an integer, and LLMs write
    some integers so, e.g. ``3.0``, while a function with a parameter typed ``int``
    is to be called with an ``int``. In a union, a type that takes the value as it is
    goes first, e.g. ``3.0`` stays a float for ``int | float``.

    :param value: The arguments, or a part of them, which are valid against the schema.
    :type value: Any
    :param schema: The JSON Schema of the value, as generated for validation. A value
        without one is returned as it is.
    :type schema: Any
    :returns: The value itself if it has nothing to convert, otherwise a copy with
        the integers.
    :rtype: Any
    """
    if not schema or not isinstance(value, (float, list, dict)):
        return value

    if "anyOf" in schema:
        candidates: list[Any] = []
        for type_schema in schema["anyOf"]:
            try:
                _get_validator(json.dumps(type_schema))(value)
            except JsonSchemaValueException:
                continue
            candidates.append(_convert_whole_floats(value, type_schema))
        return next((c for c in candidates if c is value), candidates[0])

    if isinstance(value, float):
        # An enum of values of several types has no type of its own
        is_integer = _get_schema_type(schema) == "integer" or any(
            type(member) is int and member == value for member in schema.get("enum", ())
        )
        return int(value) if is_integer else value

    if isinstance(value, list):
        items = schema.get("items")
        # The items of a tuple of a fixed length have a schema each
        item_schemas = (
            chain(items, repeat(None)) if isinstance(items, list) else repeat(items)
        )
        converted_items = [
            _convert_whole_floats(item, item_schema)
            for item, item_schema in zip(value, item_schemas, strict=False)
        ]
        if all(new is old for new, old in zip(converted_items, value, strict=True)):
            return value
        return converted_items

    properties = schema.get("properties", {})
    other_schema = schema.get("additionalProperties")
    converted_fields = {
        name: _convert_whole_floats(field, properties.get(name, other_schema))
        for name, field in value.items()
    }
    if all(converted_fields[name] is field for name, field in value.items()):
        return value
    return converted_fields
