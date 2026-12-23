# SPDX-FileCopyrightText: Shcherbak AI AS
# SPDX-License-Identifier: Apache-2.0

"""
Example-based unit tests for pure internal helpers.

Targets utilities that transform Python types and structured data without
touching LLMs, the network, or any I/O. These tests pin specific
input/output contracts that property-based tests in
:mod:`tests.test_properties` are not well suited to express, including
error branches (which must raise the right exception with the right
message), JSON schema shape for tool calling, and edge cases of
type-hint serialization/normalization.
"""

from __future__ import annotations

import ast
import contextlib
import functools
import inspect
import json
import os
import re
import subprocess  # nosec B404 - runs the Python of the tests, no shell
import sys
import textwrap
import warnings
from dataclasses import dataclass
from pathlib import Path, PurePath, PurePosixPath, PureWindowsPath
from typing import (  # noqa: UP035
    Annotated,
    Any,
    Dict,
    List,
    Literal,
    NotRequired,
    Optional,
    TypedDict,
    Union,
    get_args,
)
from unittest.mock import patch

import fastjsonschema
import litellm
import pytest
from dotenv import dotenv_values
from pydantic import BaseModel, Field, StringConstraints
from vcr.request import Request as VCRRequest

import contextgem
from contextgem import (
    Aspect,
    ContextGemWarning,
    Document,
    DocumentLLM,
    JsonObjectConcept,
    StringConcept,
    UnknownPricesWarning,
)
from contextgem.internal.base import llms as llms_module
from contextgem.internal.base.concepts import _Concept
from contextgem.internal.items import _StringItem
from contextgem.internal.litellm_loader import _remove_litellm_warning_filters
from contextgem.internal.tools.docstring_parser import (
    _parse_docstring,
    _ParsedDocstring,
)
from contextgem.internal.tools.schema_generator import (
    _class_to_json_schema,
    _contains_collection_type,
    _convert_whole_floats,
    _generate_tool_schema,
    _python_type_to_json_schema,
    _typeddict_to_json_schema,
)
from contextgem.internal.typings import validators as validators_module
from contextgem.internal.typings.strings_to_types import _deserialize_type_hint
from contextgem.internal.typings.types_normalization import (
    _make_union,
    _normalize_type_annotation,
)
from contextgem.internal.typings.types_to_strings import (
    _is_json_serializable_type,
    _raise_json_serializable_type_error,
    _serialize_type_hint,
)
from tests.conftest import (
    _FOUNDRY_API_BASE_ENV_VAR_NAME,
    _TETHERED_RECORDING_ALLOW,
    VCR_DUMMY_ENDPOINT_PREFIX,
    VCR_REDACTION_MARKER,
    _get_tethered_recording_allow,
)
from tests.utils import (
    DUMMY_API_ENV_VARS,
    TestUtils,
    get_project_root_path,
    redact_home_dir,
    vcr_before_record_request,
)


# ---------------------------------------------------------------------------
# schema_generator: _contains_collection_type
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "type_hint,target,expected",
    [
        (set[int], (set,), True),
        (frozenset[str], (set, frozenset), True),
        (list[set[int]], (set,), True),  # nested
        (dict[str, tuple[int, ...]], (tuple,), True),  # nested in dict value
        (list[int], (set, frozenset), False),
        (str, (tuple,), False),
        (Optional[set[int]], (set,), True),  # noqa: UP045
    ],
)
def test_contains_collection_type(
    type_hint: Any, target: tuple[type, ...], expected: bool
) -> None:
    """Recursive detection of forbidden collection types in nested generics."""
    assert _contains_collection_type(type_hint, target) is expected


# ---------------------------------------------------------------------------
# schema_generator: _python_type_to_json_schema
# ---------------------------------------------------------------------------


def test_json_schema_primitive_with_description() -> None:
    """Primitives produce the mapped schema with description appended."""
    assert _python_type_to_json_schema(str, "a name") == {
        "type": "string",
        "description": "a name",
    }


def test_json_schema_any_type_returns_empty_schema() -> None:
    """``Any`` produces an empty schema (with description if provided)."""
    assert _python_type_to_json_schema(Any) == {}
    assert _python_type_to_json_schema(Any, "anything") == {"description": "anything"}


def test_json_schema_list_of_int() -> None:
    """``list[int]`` becomes an array schema with int items."""
    assert _python_type_to_json_schema(list[int]) == {
        "type": "array",
        "items": {"type": "integer"},
    }


def test_json_schema_bare_list_falls_through_to_class_fallback() -> None:
    """Bare ``list`` (no subscript) has no ``get_origin`` and lands in the class
    fallback branch, producing ``{"type": "object"}``. Pinned to detect future
    behavioural changes — use ``list[Any]`` to get an array schema instead."""
    assert _python_type_to_json_schema(list) == {"type": "object"}


def test_json_schema_variadic_tuple() -> None:
    """``tuple[int, ...]`` becomes an array of int."""
    assert _python_type_to_json_schema(tuple[int, ...]) == {
        "type": "array",
        "items": {"type": "integer"},
    }


def test_json_schema_fixed_length_tuple_uses_prefix_items() -> None:
    """``tuple[int, str, bool]`` becomes a prefix-typed fixed-length array."""
    assert _python_type_to_json_schema(tuple[int, str, bool]) == {
        "type": "array",
        "prefixItems": [
            {"type": "integer"},
            {"type": "string"},
            {"type": "boolean"},
        ],
        "minItems": 3,
        "maxItems": 3,
    }


def test_json_schema_bare_tuple_falls_through_to_class_fallback() -> None:
    """Bare ``tuple`` (no subscript) lands in the class fallback branch.

    Same caveat as bare ``list``: use ``tuple[X, ...]`` for an array schema.
    """
    assert _python_type_to_json_schema(tuple) == {"type": "object"}


def test_json_schema_set_has_unique_items_flag() -> None:
    """``set[int]`` becomes an array of int with ``uniqueItems``."""
    assert _python_type_to_json_schema(set[int]) == {
        "type": "array",
        "items": {"type": "integer"},
        "uniqueItems": True,
    }


def test_json_schema_frozenset_treated_like_set() -> None:
    """``frozenset[str]`` mirrors ``set[str]``."""
    assert _python_type_to_json_schema(frozenset[str]) == {
        "type": "array",
        "items": {"type": "string"},
        "uniqueItems": True,
    }


def test_json_schema_dict_with_str_int_args() -> None:
    """``dict[str, int]`` becomes object with int additionalProperties."""
    assert _python_type_to_json_schema(dict[str, int]) == {
        "type": "object",
        "additionalProperties": {"type": "integer"},
    }


def test_json_schema_bare_dict_is_plain_object() -> None:
    """``dict`` without args becomes a plain object."""
    assert _python_type_to_json_schema(dict) == {"type": "object"}


def test_json_schema_optional_unwraps_to_inner_type() -> None:
    """``Optional[int]`` returns the schema for ``int`` (None handled at param level)."""
    assert _python_type_to_json_schema(Optional[int]) == {  # noqa: UP045
        "type": "integer"
    }


def test_json_schema_optional_accepts_null_for_validation() -> None:
    """
    The schema that validates the arguments of a tool call accepts null for
    ``Optional[X]``, also for the field of a TypedDict and the items of a list.
    """

    class _Filters(TypedDict):
        limit: float | None
        tags: list[str | None]

    assert _python_type_to_json_schema(Optional[int], _for_validation=True) == {  # noqa: UP045
        "type": ["integer", "null"]
    }
    assert _python_type_to_json_schema(_Filters, _for_validation=True) == {
        "type": "object",
        "properties": {
            "limit": {"type": ["number", "null"]},
            "tags": {"type": "array", "items": {"type": ["string", "null"]}},
        },
        "required": ["limit", "tags"],
    }
    # ... while the schema sent to the LLM describes X alone
    assert _python_type_to_json_schema(_Filters)["properties"] == {
        "limit": {"type": "number"},
        "tags": {"type": "array", "items": {"type": "string"}},
    }


class _Box(TypedDict):
    """A box, with fields that are tuples of a fixed length."""

    corner: tuple[int, int]
    label: tuple[str, float | None] | None


def test_json_schema_fixed_length_tuple_is_checked_by_position() -> None:
    """
    The schema that validates the arguments of a tool call checks the type of each
    item of a fixed-length tuple, also of one in a list, in a TypedDict or in
    another tuple, or that is optional, while the definition of the tool that is
    sent to the LLM keeps them as ``prefixItems``.
    """

    def draw(
        point: tuple[int, str],
        boxes: list[_Box],
        segment: tuple[tuple[int, int], tuple[int, int]] | None = None,
        path: tuple[int, ...] = (),
    ) -> str:
        """Draws."""
        return "ok"

    docstring = _ParsedDocstring(summary="Draws.", params={"point": "The point"})
    with pytest.warns(ContextGemWarning, match="tuple"):
        definition = _generate_tool_schema(draw, docstring)
    integers = [{"type": "integer"}, {"type": "integer"}]
    corner = {"type": "array", "prefixItems": integers, "minItems": 2, "maxItems": 2}
    assert json.dumps(definition) == json.dumps(
        {
            "type": "function",
            "function": {
                "name": "draw",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "point": {
                            "type": "array",
                            "prefixItems": [{"type": "integer"}, {"type": "string"}],
                            "minItems": 2,
                            "maxItems": 2,
                            "description": "The point",
                        },
                        "boxes": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "corner": corner,
                                    "label": {
                                        "type": "array",
                                        "prefixItems": [
                                            {"type": "string"},
                                            {"type": "number"},
                                        ],
                                        "minItems": 2,
                                        "maxItems": 2,
                                    },
                                },
                                "required": ["corner", "label"],
                            },
                        },
                        "segment": {
                            "type": "array",
                            "prefixItems": [corner, corner],
                            "minItems": 2,
                            "maxItems": 2,
                        },
                        "path": {"type": "array", "items": {"type": "integer"}},
                    },
                    "required": ["point", "boxes"],
                },
                "description": "Draws.",
            },
        }
    )

    schema = _generate_tool_schema(draw, docstring, for_validation=True)["function"][
        "parameters"
    ]
    valid = {
        "point": [1, "a"],
        "boxes": [
            {"corner": [1, 2], "label": ["b", None]},
            {"corner": [3, 4], "label": None},
        ],
        "segment": [[1, 2], [3, 4]],
        "path": [1, 2, 3],
    }
    assert fastjsonschema.validate(schema, valid) == valid
    assert fastjsonschema.validate(schema, valid | {"segment": None, "path": []})
    for invalid, message in (
        ({"point": ["a", "b"]}, r"data\.point\[0\] must be integer"),
        ({"point": ["a", 1]}, r"data\.point\[0\] must be integer"),
        ({"point": [1, 2]}, r"data\.point\[1\] must be string"),
        ({"point": [1]}, r"data\.point must contain at least 2 items"),
        ({"point": [1, "a", 2]}, r"data\.point must contain less than or equal to 2"),
        (
            {"boxes": [{"corner": [1, "2"], "label": None}]},
            r"data\.boxes\[0\]\.corner\[1\] must be integer",
        ),
        ({"boxes": [{"corner": [1, 2], "label": [None, 1.5]}]}, r"\.label"),
        ({"segment": [[1, 2], [3, "4"]]}, r"data\.segment"),
        ({"path": [1, "2"]}, r"data\.path\[1\] must be integer"),
    ):
        with pytest.raises(fastjsonschema.JsonSchemaException, match=message):
            fastjsonschema.validate(schema, valid | invalid)


@dataclass
class _Corner:
    """A corner, with fields that are integers."""

    x: int
    y: int


@pytest.mark.parametrize(
    ("type_hint", "value", "expected"),
    [
        (int, 3.0, 3),
        (float, 3.0, 3.0),
        (int | None, 3.0, 3),
        (int | None, None, None),
        (Annotated[int, Field(ge=1)], 3.0, 3),
        (Literal[1, 2], 2.0, 2),
        (Literal[1, "a"], 1.0, 1),
        (list[int], [1.0, 2, 3.0], [1, 2, 3]),
        (set[int], [1.0, 2.0], [1, 2]),
        (list[int | None], [1.0, None], [1, None]),
        (list[float], [1.0, 2], [1.0, 2]),
        (tuple[int, ...], [1.0, 2.0], [1, 2]),
        (tuple[int, float, int], [1.0, 2.0, 3.0], [1, 2.0, 3]),
        (dict[str, int], {"a": 1.0}, {"a": 1}),
        (dict[str, list[int]], {"a": [1.0], "b": []}, {"a": [1], "b": []}),
        (_Corner, {"x": 1.0, "y": 2}, {"x": 1, "y": 2}),
        (
            _Box,
            {"corner": [1.0, 2.0], "label": ["a", 3.0]},
            {"corner": [1, 2], "label": ["a", 3.0]},
        ),
        # A field that the type does not have, and values without a type
        (_Corner, {"x": 1.0, "y": 2, "z": 3.0}, {"x": 1, "y": 2, "z": 3.0}),
        (Any, [1.0, {"a": 2.0}], [1.0, {"a": 2.0}]),
        (dict, {"a": 1.0}, {"a": 1.0}),
        # A union: the type that takes the value as it is, otherwise the first one
        (int | str, 3.0, 3),
        (int | float, 3.0, 3.0),
        (list[int] | list[float], [1.0, 2.0], [1.0, 2.0]),
        (list[int] | list[str], [1.0, 2.0], [1, 2]),
        (list[str] | dict[str, int] | None, {"a": 1.0}, {"a": 1}),
        (list[_Corner | str], ["a", {"x": 1.0, "y": 2.0}], ["a", {"x": 1, "y": 2}]),
    ],
)
def test_whole_floats_are_converted_for_integers(
    type_hint: Any, value: Any, expected: Any
) -> None:
    """
    A whole float in the arguments of a tool call is converted to an integer where
    the type is an integer, and is kept elsewhere. The value itself is not changed.
    """
    schema = _python_type_to_json_schema(type_hint, _for_validation=True)
    fastjsonschema.validate(schema, value)
    value_before = repr(value)
    converted = _convert_whole_floats(value, schema)
    # `repr()` tells 3 and 3.0 apart, which are equal
    assert repr(converted) == repr(expected)
    assert repr(value) == value_before
    if repr(expected) == value_before:
        assert converted is value


def test_json_schema_constraints_of_optional_for_validation() -> None:
    """
    The constraints of ``Annotated[Optional[X], ...]`` apply to X, in the schema
    sent to the LLM and in the one that validates the arguments, which accepts null.
    """
    limit = Annotated[int | None, Field(description="A limit", ge=1)]
    tags = Annotated[Optional[list[str]], Field(max_length=2)]  # noqa: UP045
    assert _python_type_to_json_schema(limit) == {
        "type": "integer",
        "description": "A limit",
        "minimum": 1,
    }
    assert _python_type_to_json_schema(limit, _for_validation=True) == {
        "type": ["integer", "null"],
        "description": "A limit",
        "minimum": 1,
    }
    assert _python_type_to_json_schema(tags, _for_validation=True) == {
        "type": ["array", "null"],
        "items": {"type": "string"},
        "maxItems": 2,
    }
    # A constraint that does not apply to X is still refused, as is one of a union
    # of several types
    for type_hint in (
        Annotated[bool | None, Field(ge=1)],
        Annotated[int | str | None, Field(ge=1)],
    ):
        for nullable in (False, True):
            with pytest.raises(TypeError, match="`ge` cannot be applied"):
                _python_type_to_json_schema(type_hint, _for_validation=nullable)


class _OrderLine(TypedDict):
    """A line of an order, with optional fields that have constraints."""

    quantity: Annotated[int, Field(ge=1)] | None
    codes: list[Annotated[str, Field(pattern="^[A-Z]+$")] | None]


@pytest.mark.parametrize(
    ("type_hint", "valid", "invalid"),
    [
        (
            Annotated[int, Field(ge=1, le=9)],
            [1, 9, 3.0],
            {
                0: "must be bigger than or equal to 1",
                10: "must be smaller than or equal to 9",
                "1": "must be integer or null",
                True: "must be integer or null",
                1.5: "must be integer or null",
            },
        ),
        (
            Annotated[float, Field(gt=0, multiple_of=0.5)],
            [0.5, 2],
            {0: "must be bigger than 0", 0.7: "must be multiple of 0.5"},
        ),
        (
            Annotated[str, Field(min_length=2, max_length=3, pattern="^[a-z]+$")],
            ["ab", "abc"],
            {
                "a": "must be longer than or equal to 2 characters",
                "abcd": "must be shorter than or equal to 3 characters",
                "A1": "must match pattern ^[a-z]+$",
                1: "must be string or null",
            },
        ),
        (
            Literal["up", "down"],
            ["up", "down"],
            {
                "left": "must be one of ['up', 'down', None]",
                1: "must be string or null",
            },
        ),
        # Values of several types, which have no type in common
        (
            Literal[1, "a"],
            [1, 1.0, "a"],
            {True: "must be one of [1, 'a', None]", "b": "one of [1, 'a', None]"},
        ),
        (bool, [True, False], {0: "must be boolean or null"}),
    ],
)
def test_json_schema_optional_says_what_is_wrong(
    type_hint: Any, valid: list[Any], invalid: dict[Any, str]
) -> None:
    """
    The schema that validates the arguments of a tool call says what is wrong with
    an invalid value of an optional type, as for a type that is not optional, at any
    depth, and accepts null for it. The schema sent to the LLM describes the type
    alone.
    """
    optional = type_hint | None
    for hint, wrap, name in (
        (optional, lambda value: value, "data"),
        # The constraints next to the type, and an optional type in another
        (Annotated[optional, "A value"], lambda value: value, "data"),
        (Annotated[optional, "A value"] | None, lambda value: value, "data"),
        (list[optional], lambda value: [None, value], "data[1]"),
        (list[optional] | None, lambda value: [None, value], "data[1]"),
        (dict[str, optional] | None, lambda value: {"a": value}, "data.a"),
        (tuple[int, optional] | None, lambda value: [1, value], "data[1]"),
    ):
        schema = _python_type_to_json_schema(hint, _for_validation=True)
        for value in (*valid, None):
            fastjsonschema.validate(schema, wrap(value))
        for value, message in invalid.items():
            with pytest.raises(fastjsonschema.JsonSchemaException) as exc_info:
                fastjsonschema.validate(schema, wrap(value))
            assert str(exc_info.value).startswith(f"{name} must")
            assert message in str(exc_info.value)
    assert _python_type_to_json_schema(optional) == _python_type_to_json_schema(
        type_hint
    )


def test_json_schema_optional_object_says_what_is_wrong() -> None:
    """
    The schema that validates the arguments of a tool call says what is wrong in
    the fields and the length of an optional collection or object. For a value that
    no type of a union takes, it says only that, as for a union without None.
    """

    def order(
        line: _OrderLine | None = None,
        lines: Annotated[list[_OrderLine], Field(min_length=1, max_length=2)]
        | None = None,
        corner: _Corner | None = None,
        note: Annotated[int | str, "A note"] | None = None,
        anything: Any | None = None,
    ) -> str:
        """Orders."""
        return "ok"

    schema = _generate_tool_schema(
        order, _ParsedDocstring(summary="Orders."), for_validation=True
    )["function"]["parameters"]
    line = {"quantity": 1, "codes": ["A", None]}
    for valid in (
        {},
        dict.fromkeys(("line", "lines", "corner", "note", "anything")),
        {"line": line, "lines": [line, {"quantity": None, "codes": []}]},
        {"corner": {"x": 1, "y": 2.0}, "note": "a", "anything": [None]},
        {"note": 1},
    ):
        fastjsonschema.validate(schema, valid)
    for invalid, message in (
        (
            {"line": line | {"quantity": 0}},
            "data.line.quantity must be bigger than or equal to 1",
        ),
        (
            {"line": line | {"codes": [None, "a"]}},
            "data.line.codes[1] must match pattern ^[A-Z]+$",
        ),
        (
            {"line": {"quantity": 1}},
            "data.line must contain ['codes'] properties",
        ),
        ({"line": [line]}, "data.line must be object or null"),
        ({"lines": []}, "data.lines must contain at least 1 items"),
        (
            {"lines": [line] * 3},
            "data.lines must contain less than or equal to 2 items",
        ),
        (
            {"lines": [line, line | {"quantity": -1}]},
            "data.lines[1].quantity must be bigger than or equal to 1",
        ),
        ({"corner": {"x": 1, "y": None}}, "data.corner.y must be integer"),
        ({"note": 1.5}, "data.note cannot be validated by any definition"),
    ):
        with pytest.raises(fastjsonschema.JsonSchemaException) as exc_info:
            fastjsonschema.validate(schema, invalid)
        assert str(exc_info.value) == message


def test_json_schema_union_uses_anyof() -> None:
    """A union with multiple non-None types uses ``anyOf``."""
    assert _python_type_to_json_schema(Union[int, str]) == {  # noqa: UP007
        "anyOf": [{"type": "integer"}, {"type": "string"}]
    }


def test_json_schema_literal_strings_become_string_enum() -> None:
    """``Literal["a", "b"]`` becomes a string enum."""
    assert _python_type_to_json_schema(Literal["a", "b"]) == {
        "type": "string",
        "enum": ["a", "b"],
    }


def test_json_schema_literal_ints_become_integer_enum() -> None:
    """``Literal[1, 2, 3]`` becomes an integer enum."""
    assert _python_type_to_json_schema(Literal[1, 2, 3]) == {
        "type": "integer",
        "enum": [1, 2, 3],
    }


def test_json_schema_literal_booleans_become_boolean_enum() -> None:
    """``Literal[True, False]`` becomes a boolean enum.

    Note: ``Literal`` deduplicates ``True``/``False``-equivalent ints, so this
    pins the boolean-detection branch via two distinct booleans.
    """
    schema = _python_type_to_json_schema(Literal[True, False])
    assert schema["type"] == "boolean"
    assert set(schema["enum"]) == {True, False}


def test_json_schema_unsupported_type_raises_typeerror() -> None:
    """A non-type, non-typing-construct value raises ``TypeError``.

    Note: built-in classes like ``complex`` are accepted by the class-fallback
    branch (returning ``{"type": "object"}``). To trigger the unsupported-type
    error we pass a value that is not a type, not a typing construct, and not
    in the primitive map — here, a plain string sentinel.
    """
    with pytest.raises(TypeError, match="Unsupported type hint"):
        _python_type_to_json_schema("not a type")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# schema_generator: _typeddict_to_json_schema
# ---------------------------------------------------------------------------


class _AllRequiredTD(TypedDict):
    """All keys required (default TypedDict behavior)."""

    name: str
    age: int


class _AllOptionalTD(TypedDict, total=False):
    """All keys optional via ``total=False``."""

    name: str
    nickname: str


def test_typeddict_all_required_keys_listed() -> None:
    """All annotated keys are listed as required in alphabetic order."""
    schema = _typeddict_to_json_schema(_AllRequiredTD)
    assert schema["type"] == "object"
    assert schema["required"] == ["age", "name"]
    assert set(schema["properties"]) == {"age", "name"}


def test_typeddict_total_false_omits_required_field() -> None:
    """A ``total=False`` TypedDict has no required keys, so 'required' is omitted."""
    schema = _typeddict_to_json_schema(_AllOptionalTD)
    assert schema["type"] == "object"
    assert "required" not in schema
    assert set(schema["properties"]) == {"name", "nickname"}


# ---------------------------------------------------------------------------
# schema_generator: _class_to_json_schema
# ---------------------------------------------------------------------------


@dataclass
class _PointDC:
    """A point with x and y."""

    x: int
    y: int


def test_class_to_json_schema_dataclass() -> None:
    """A dataclass is converted to an object schema with all fields required."""
    schema = _class_to_json_schema(_PointDC)
    assert schema == {
        "type": "object",
        "properties": {"x": {"type": "integer"}, "y": {"type": "integer"}},
        "required": ["x", "y"],
    }


# ---------------------------------------------------------------------------
# schema_generator: _generate_tool_schema (end-to-end)
# ---------------------------------------------------------------------------


def test_generate_tool_schema_basic_function() -> None:
    """End-to-end shape for a simple function with two parameters and a default."""

    def my_tool(name: str, count: int = 0) -> str:
        """Do a thing.

        :param name: the name
        :param count: how many times
        """
        return ""

    docstring = _ParsedDocstring(
        summary="Do a thing.",
        params={"name": "the name", "count": "how many times"},
    )
    schema = _generate_tool_schema(my_tool, docstring)

    assert schema["type"] == "function"
    fn = schema["function"]
    assert fn["name"] == "my_tool"
    assert fn["description"] == "Do a thing."
    params = fn["parameters"]
    assert params["type"] == "object"
    assert params["properties"]["name"] == {
        "type": "string",
        "description": "the name",
    }
    assert params["properties"]["count"] == {
        "type": "integer",
        "description": "how many times",
    }
    assert params["required"] == ["name"]  # count has a default → optional


def test_generate_tool_schema_concatenates_summary_and_description() -> None:
    """Summary + description are joined with a blank line in the tool description."""

    def f(x: int) -> int:
        """Sample tool."""
        return x

    docstring = _ParsedDocstring(summary="Short.", description="Longer text.")
    schema = _generate_tool_schema(f, docstring)
    assert schema["function"]["description"] == "Short.\n\nLonger text."


@pytest.mark.parametrize(
    "docstring, summary, description",
    [
        ("Short.\n\nLonger text.", "Short.", "Longer text."),
        ("Short.\n:param x: The value", "Short.", ""),
        # A first sentence that goes on in the next line is kept together
        (
            (
                "Looks up an order: its status, carrier and\ndelivery date.\n\n"
                "Longer text.\n\n:param x: The value"
            ),
            "Looks up an order: its status, carrier and\ndelivery date.",
            "Longer text.",
        ),
        (
            (
                "Looks up an order: its status, carrier and\ndelivery date.\n\n"
                ":param x: The value"
            ),
            "Looks up an order: its status, carrier and\ndelivery date.",
            "",
        ),
        (
            "Looks up an order.\n\nArgs:\n    x: The value",
            "Looks up an order.",
            "",
        ),
    ],
)
def test_parse_docstring_summary_and_description(
    docstring: str, summary: str, description: str
) -> None:
    """The summary is the first paragraph of the docstring, also when it spans several
    lines, and the description the paragraphs after it, without the parameters."""
    parsed = _parse_docstring(docstring)
    assert (parsed.summary, parsed.description) == (summary, description)


def test_generate_tool_schema_set_param_emits_warning() -> None:
    """A ``set`` parameter triggers a UserWarning about JSON list runtime behaviour."""

    def f(items: set[int]) -> int:
        """Sample tool with a set parameter."""
        return len(items)

    docstring = _ParsedDocstring(summary="…")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _generate_tool_schema(f, docstring)
    messages = [str(w.message) for w in caught]
    assert any("'set' type hint" in m for m in messages)


def test_generate_tool_schema_tuple_param_emits_warning() -> None:
    """A ``tuple`` parameter triggers a distinct UserWarning."""

    def f(values: tuple[int, ...]) -> int:
        """Sample tool with a tuple parameter."""
        return sum(values)

    docstring = _ParsedDocstring(summary="…")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _generate_tool_schema(f, docstring)
    messages = [str(w.message) for w in caught]
    assert any("'tuple' type hint" in m for m in messages)


def test_generate_tool_schema_missing_annotation_raises_typeerror() -> None:
    """A parameter without a type annotation raises ``TypeError``."""

    def f(x):  # type: ignore[no-untyped-def]
        """Sample tool missing an annotation."""
        return x

    with pytest.raises(TypeError, match="no type annotation"):
        _generate_tool_schema(f, _ParsedDocstring(summary="…"))


def test_generate_tool_schema_optional_via_union_with_none_marks_param_optional() -> (
    None
):
    """``Optional[T]`` parameter is excluded from the required list even without default."""

    def f(maybe: Optional[int]) -> int:  # noqa: UP045
        """Sample tool with an optional parameter."""
        return maybe or 0

    schema = _generate_tool_schema(f, _ParsedDocstring(summary="…"))
    # When the only param is Optional, ``required`` is omitted entirely.
    assert "maybe" not in schema["function"]["parameters"].get("required", [])


def test_generate_tool_schema_skips_var_args_and_kwargs() -> None:
    """``*args`` and ``**kwargs`` are skipped silently and never appear in properties."""

    def f(name: str, *args: int, **kwargs: str) -> str:
        """Sample tool with var-positional and var-keyword args."""
        return name

    schema = _generate_tool_schema(f, _ParsedDocstring(summary="…"))
    properties = schema["function"]["parameters"]["properties"]
    assert "name" in properties
    assert "args" not in properties and "kwargs" not in properties


# ---------------------------------------------------------------------------
# schema_generator: Annotated descriptions and constraints
# ---------------------------------------------------------------------------


class _AnnotatedItemTD(TypedDict):
    """TypedDict whose fields have descriptions and constraints."""

    qty: Annotated[int, Field(description="Quantity of the item", ge=1)]
    price: Annotated[float, "Unit price"]
    note: NotRequired[Annotated[str, Field(max_length=20)]]


def test_json_schema_annotated_string_is_description() -> None:
    """A string in the metadata of ``Annotated`` becomes the description."""
    assert _python_type_to_json_schema(Annotated[str, "Text to search for"]) == {
        "type": "string",
        "description": "Text to search for",
    }


def test_json_schema_annotated_description_takes_precedence() -> None:
    """A description in the metadata of ``Annotated`` overrides the passed one."""
    schema = _python_type_to_json_schema(
        Annotated[int, Field(description="From the annotation")],
        "From the docstring",
    )
    assert schema == {"type": "integer", "description": "From the annotation"}

    # Without a description in the metadata, the passed description is used
    schema = _python_type_to_json_schema(
        Annotated[int, Field(ge=1)], "From the docstring"
    )
    assert schema == {
        "type": "integer",
        "description": "From the docstring",
        "minimum": 1,
    }


@pytest.mark.parametrize(
    "type_hint, expected",
    [
        (
            Annotated[int, Field(ge=1, le=10)],
            {"type": "integer", "minimum": 1, "maximum": 10},
        ),
        (
            Annotated[float, Field(gt=0, lt=1, multiple_of=0.25)],
            {
                "type": "number",
                "exclusiveMinimum": 0,
                "exclusiveMaximum": 1,
                "multipleOf": 0.25,
            },
        ),
        (
            Annotated[str, Field(min_length=1, max_length=5, pattern="^[a-z]+$")],
            {"type": "string", "minLength": 1, "maxLength": 5, "pattern": "^[a-z]+$"},
        ),
        (
            Annotated[str, Field(pattern=re.compile("^a"))],
            {"type": "string", "pattern": "^a"},
        ),
        (
            Annotated[str, StringConstraints(min_length=2, pattern="^a")],
            {"type": "string", "minLength": 2, "pattern": "^a"},
        ),
        (
            Annotated[list[str], Field(min_length=1, max_length=3)],
            {
                "type": "array",
                "items": {"type": "string"},
                "minItems": 1,
                "maxItems": 3,
            },
        ),
        (
            Annotated[dict[str, int], Field(max_length=2)],
            {
                "type": "object",
                "additionalProperties": {"type": "integer"},
                "maxProperties": 2,
            },
        ),
        # The constraints of an optional value apply to the value
        (
            Annotated[Optional[int], Field(ge=0)],  # noqa: UP045
            {"type": "integer", "minimum": 0},
        ),
        (
            Optional[Annotated[int, Field(ge=0)]],  # noqa: UP045
            {"type": "integer", "minimum": 0},
        ),
        # Annotated can be nested in a collection
        (
            list[Annotated[int, Field(ge=0)]],
            {"type": "array", "items": {"type": "integer", "minimum": 0}},
        ),
        (
            Annotated[Literal["a", "b"], "Choice"],
            {"type": "string", "enum": ["a", "b"], "description": "Choice"},
        ),
        # Metadata that is not a description or a constraint is ignored
        (Annotated[int, object()], {"type": "integer"}),
    ],
)
def test_json_schema_annotated_constraints(
    type_hint: Any, expected: dict[str, Any]
) -> None:
    """The constraints in the metadata of ``Annotated`` become JSON Schema keywords
    of the annotated type."""
    assert _python_type_to_json_schema(type_hint) == expected


@pytest.mark.parametrize(
    "type_hint, constraint",
    [
        (Annotated[str, Field(ge=1)], "ge"),
        (Annotated[int, Field(pattern="a")], "pattern"),
        (Annotated[int, Field(min_length=1)], "min_length"),
        (Annotated[Union[int, str], Field(ge=1)], "ge"),  # noqa: UP007
        (Annotated[bool, Field(le=1)], "le"),
    ],
)
def test_json_schema_annotated_constraint_on_wrong_type_raises(
    type_hint: Any, constraint: str
) -> None:
    """A constraint that does not apply to the annotated type raises ``TypeError``."""
    with pytest.raises(TypeError, match=f"Constraint `{constraint}` cannot be applied"):
        _python_type_to_json_schema(type_hint)


def test_json_schema_annotated_invalid_pattern_raises() -> None:
    """A pattern that is not a valid regular expression raises ``TypeError``."""
    with pytest.raises(TypeError, match="Invalid `pattern` constraint"):
        _python_type_to_json_schema(Annotated[str, Field(pattern="(")])


def test_typeddict_fields_with_annotated_and_not_required() -> None:
    """The fields of a TypedDict can have descriptions and constraints, and a field
    marked with ``NotRequired`` is not listed as required."""
    assert _typeddict_to_json_schema(_AnnotatedItemTD) == {
        "type": "object",
        "properties": {
            "qty": {
                "type": "integer",
                "description": "Quantity of the item",
                "minimum": 1,
            },
            "price": {"type": "number", "description": "Unit price"},
            "note": {"type": "string", "maxLength": 20},
        },
        "required": ["price", "qty"],
    }


def test_generate_tool_schema_annotated_parameters() -> None:
    """The parameters of a tool can be described and constrained with ``Annotated``.
    A description in ``Annotated`` takes precedence over the docstring."""

    def search(
        query: Annotated[str, Field(description="Text to search for", min_length=1)],
        items: Annotated[list[_AnnotatedItemTD], Field(min_length=1)],
        limit: Annotated[int, "Maximum number of results", Field(ge=1, le=100)] = 10,
        ratio: Annotated[Optional[float], Field(gt=0)] = None,  # noqa: UP045
        plain: int = 0,
    ) -> str:
        """Sample tool with annotated parameters."""
        return query

    schema = _generate_tool_schema(
        search,
        _ParsedDocstring(
            summary="Search the catalog.",
            params={
                "query": "Overridden by the annotation",
                "plain": "From the docstring",
            },
        ),
    )
    parameters = schema["function"]["parameters"]
    assert parameters["required"] == ["query", "items"]
    assert parameters["properties"]["query"] == {
        "type": "string",
        "description": "Text to search for",
        "minLength": 1,
    }
    assert parameters["properties"]["items"]["minItems"] == 1
    assert parameters["properties"]["items"]["items"]["required"] == ["price", "qty"]
    assert parameters["properties"]["limit"] == {
        "type": "integer",
        "description": "Maximum number of results",
        "minimum": 1,
        "maximum": 100,
    }
    assert parameters["properties"]["ratio"] == {
        "type": "number",
        "exclusiveMinimum": 0,
    }
    assert parameters["properties"]["plain"] == {
        "type": "integer",
        "description": "From the docstring",
    }


# ---------------------------------------------------------------------------
# schema_generator: type hints that cannot be resolved
# ---------------------------------------------------------------------------


def test_generate_tool_schema_unresolvable_type_hint_raises_typeerror() -> None:
    """With lazily evaluated annotations (as in this module), a type defined inside
    a function cannot be found, which is reported as such."""

    class _LocalItemTD(TypedDict):
        """TypedDict defined inside a function."""

        qty: int

    def f(items: list[_LocalItemTD]) -> str:
        """Sample tool whose type hints use a type defined inside a function."""
        return str(items)

    with pytest.raises(
        TypeError,
        match="Cannot resolve the type hints of the tool `f`: "
        "name '_LocalItemTD' is not defined.*defined at module level",
    ):
        _generate_tool_schema(f, _ParsedDocstring(summary="…"))


def test_typeddict_unresolvable_type_hint_raises_typeerror() -> None:
    """The same applies to the type hints of the fields of a TypedDict."""

    class _LocalInnerTD(TypedDict):
        """TypedDict defined inside a function."""

        value: int

    class _LocalOuterTD(TypedDict):
        """TypedDict whose field uses a type defined inside a function."""

        inner: _LocalInnerTD

    with pytest.raises(
        TypeError, match="Cannot resolve the type hints of `_LocalOuterTD`"
    ):
        _typeddict_to_json_schema(_LocalOuterTD)


# ---------------------------------------------------------------------------
# types_normalization
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("primitive", [str, int, float, bool, type(None)])
def test_normalize_primitives_pass_through(primitive: type) -> None:
    """Built-in primitives normalize to themselves."""
    assert _normalize_type_annotation(primitive) is primitive


def test_normalize_bare_typing_list_becomes_builtin_list() -> None:
    """``typing.List`` (no args) maps to built-in ``list``."""
    assert _normalize_type_annotation(List) is list  # noqa: UP006


def test_normalize_bare_typing_dict_becomes_builtin_dict() -> None:
    """``typing.Dict`` (no args) maps to built-in ``dict``."""
    assert _normalize_type_annotation(Dict) is dict  # noqa: UP006


def test_normalize_typing_list_str_becomes_builtin_list_str() -> None:
    """``typing.List[str]`` normalizes to ``list[str]``."""
    assert _normalize_type_annotation(List[str]) == list[str]  # noqa: UP006


def test_normalize_typing_dict_str_int_becomes_builtin_dict() -> None:
    """``typing.Dict[str, int]`` normalizes to ``dict[str, int]``."""
    assert _normalize_type_annotation(Dict[str, int]) == dict[str, int]  # noqa: UP006


def test_normalize_optional_int_becomes_int_or_none() -> None:
    """``Optional[int]`` normalizes to a union with ``None``."""
    normalized = _normalize_type_annotation(Optional[int])  # noqa: UP045
    # Union[int, None] and int | None compare equal in Python 3.10+.
    assert normalized == (int | None)


def test_normalize_union_pass_through() -> None:
    """``Union[int, str]`` normalizes to an equivalent union."""
    normalized = _normalize_type_annotation(Union[int, str])  # noqa: UP007
    assert normalized == (int | str)


def test_normalize_rejects_tuple_type() -> None:
    """Tuple types are explicitly rejected as non-JSON-serializable."""
    with pytest.raises(ValueError, match="not JSON-serializable"):
        _normalize_type_annotation(tuple[int, ...])


def test_normalize_rejects_set_type() -> None:
    """Set types are explicitly rejected as non-JSON-serializable."""
    with pytest.raises(ValueError, match="not JSON-serializable"):
        _normalize_type_annotation(set[int])


def test_normalize_idempotent_for_complex_nested_type() -> None:
    """Running normalization twice yields the same result as once."""
    original = Dict[str, List[Optional[int]]]  # noqa: UP006, UP045
    once = _normalize_type_annotation(original)
    twice = _normalize_type_annotation(once)
    assert once == twice


# ---------------------------------------------------------------------------
# types_to_strings: error branches and edge cases
# ---------------------------------------------------------------------------


def test_serialize_type_hint_unsupported_type_raises() -> None:
    """An unsupported root type raises ``ValueError`` with a guidance message."""
    with pytest.raises(ValueError, match="Unsupported type hint"):
        _serialize_type_hint(complex)


def test_serialize_type_hint_list_with_zero_args_raises() -> None:
    """``list[X]`` with zero type args (constructed via origin manipulation) raises.

    ``get_origin(list)`` is ``None``, so we can only trigger the ``len(args) != 1``
    path through generic forms. Construct via __class_getitem__ with no args.
    """
    # Constructing list[()] gives a tuple of zero type args, which the origin/args
    # machinery treats as "list has zero args".
    bad = list[()]  # type: ignore[misc]  # ty: ignore[invalid-type-arguments]
    with pytest.raises(ValueError, match="List must have one type argument"):
        _serialize_type_hint(bad)


def test_serialize_type_hint_dict_with_one_arg_raises() -> None:
    """``dict[K]`` with only one type arg raises ``ValueError``."""
    bad = dict[(str,)]  # type: ignore[misc]  # ty: ignore[invalid-type-arguments]
    with pytest.raises(ValueError, match="Dict must have two type arguments"):
        _serialize_type_hint(bad)


def test_serialize_optional_with_one_non_none_arg() -> None:
    """``Optional[T]`` serializes to ``optional[T]``."""
    assert _serialize_type_hint(Optional[int]) == "optional[int]"  # noqa: UP045


def test_serialize_optional_union_serializes_with_inner_union() -> None:
    """``Optional[int | str]`` serializes to ``optional[union[...]]``."""
    serialized = _serialize_type_hint(Optional[Union[int, str]])  # noqa: UP007, UP045
    assert serialized == "optional[union[int, str]]"


def test_serialized_union_keeps_the_order_of_its_types() -> None:
    """
    The types of a union are serialized in the order given, so that the prompt
    of a ``JsonObjectConcept``, which lists them in that order, is the same once
    the concept is serialized and loaded.
    """
    assert _serialize_type_hint(str | int | float) == "union[str, int, float]"
    assert _serialize_type_hint(str | int | None) == "optional[union[str, int]]"
    assert _serialize_type_hint(list[str | int]) == "list[union[str, int]]"
    concept = JsonObjectConcept(
        name="Fee",
        description="The fee",
        structure={
            "amount": str | int | float,
            "code": str | int | None,
            "tags": list[str | int],
        },
    )
    loaded = JsonObjectConcept.from_json(concept.to_json())
    assert "str or int or float" in concept._format_structure_in_prompt()
    assert loaded._format_structure_in_prompt() == concept._format_structure_in_prompt()
    assert loaded.to_dict() == concept.to_dict()


def test_union_is_built_in_its_order_whatever_was_built_before() -> None:
    """
    Before Python 3.14, ``typing`` returns the union that it built first for an
    equal one, and unions are equal whatever the order of their types, as two
    ``Literal`` types with the same values are: a union built earlier in the
    process, e.g. for another concept, does not give its order to one that is
    loaded or normalized later.
    """
    # The unions built first, in the other order
    earlier = [
        Optional[Union[int, str]],  # noqa: UP007, UP045
        Union[Union[int, str], None],  # noqa: UP007
        Union[int, str],  # noqa: UP007
        Union[Literal["b", "a"], int],  # noqa: UP007
        Union[Literal["b", "a"], None],  # noqa: UP007
        Union[list[int | str], None],  # noqa: UP007
        Union[Literal["b", "a"], list[int]],  # noqa: UP007
    ]
    assert len(earlier) == 7

    assert get_args(_deserialize_type_hint("optional[union[str, int]]")) == (
        str,
        int,
        type(None),
    )
    assert get_args(_deserialize_type_hint("union[str, int]")) == (str, int)
    loaded = _deserialize_type_hint('union[literal["a", "b"], int]')
    assert get_args(get_args(loaded)[0]) == ("a", "b")
    loaded = _deserialize_type_hint('optional[literal["a", "b"]]')
    assert get_args(get_args(loaded)[0]) == ("a", "b")
    loaded = _deserialize_type_hint("optional[list[union[str, int]]]")
    assert get_args(get_args(get_args(loaded)[0])[0]) == (str, int)

    # A union that is equal to an earlier one only once it is normalized
    normalized = _normalize_type_annotation(
        _make_union([Literal["a", "b"], List[int]])  # noqa: UP006
    )
    assert get_args(get_args(normalized)[0]) == ("a", "b")
    assert get_args(normalized)[1] == list[int]

    # A concept that is saved and loaded has the same prompt, also after another
    # concept with the same types in another order
    JsonObjectConcept(
        name="Other fee",
        description="Another fee",
        structure={"code": int | str | None, "tags": list[int | str]},
    )
    concept = JsonObjectConcept(
        name="Fee",
        description="The fee",
        structure={"code": str | int | None, "tags": list[str | int]},
    )
    loaded_concept = JsonObjectConcept.from_json(concept.to_json())
    prompt = concept._format_structure_in_prompt()
    assert "str or int or null" in prompt
    assert loaded_concept._format_structure_in_prompt() == prompt


def test_serialize_literal_with_quoted_strings() -> None:
    """String literals are double-quoted with internal quotes escaped."""
    serialized = _serialize_type_hint(Literal["a", 'has"quote'])
    assert serialized == 'literal["a", "has\\"quote"]'


def test_is_json_serializable_type_for_primitives() -> None:
    """Each JSON primitive type is recognised."""
    for primitive in (str, int, float, bool, type(None)):
        assert _is_json_serializable_type(primitive) is True


def test_is_json_serializable_type_for_unsupported() -> None:
    """``complex`` (and similar non-JSON types) are rejected."""
    assert _is_json_serializable_type(complex) is False


def test_is_json_serializable_type_for_dict_of_primitives() -> None:
    """A dict-of-primitives schema definition is JSON-serializable."""
    assert _is_json_serializable_type({"name": str, "age": int}) is True


def test_is_json_serializable_type_for_list_of_dict_structure() -> None:
    """A ``[{"k": int}]`` list-of-dict structure is JSON-serializable."""
    assert _is_json_serializable_type([{"k": int}]) is True


def test_is_json_serializable_type_for_union() -> None:
    """A union of JSON-serializable types is JSON-serializable."""
    assert _is_json_serializable_type(Union[int, str]) is True  # noqa: UP007


def test_is_json_serializable_type_literal_with_non_primitive_rejected() -> None:
    """``Literal`` containing non-JSON values is rejected."""
    # Literal of bytes (not a JSON primitive in the project's strict sense)
    assert _is_json_serializable_type(Literal[b"x"]) is False


def test_raise_json_serializable_type_error_with_field_and_context() -> None:
    """Both ``field_name`` and ``context`` produce a combined error message."""
    with pytest.raises(TypeError, match="Invalid item type for field 'tags':"):
        _raise_json_serializable_type_error(
            complex, field_name="tags", context="item type"
        )


def test_raise_json_serializable_type_error_with_only_context() -> None:
    """Only ``context`` produces a context-prefixed message."""
    with pytest.raises(TypeError, match="Invalid root type:"):
        _raise_json_serializable_type_error(complex, context="root type")


def test_raise_json_serializable_type_error_default_message() -> None:
    """No field/context produces the bare 'Invalid type:' message."""
    with pytest.raises(TypeError, match=r"Invalid type:"):
        _raise_json_serializable_type_error(complex)


def test_raise_json_serializable_type_error_list_instance_message() -> None:
    """A 'list instance' context appends the list-specific guidance."""
    with pytest.raises(TypeError, match="List instances can only contain"):
        _raise_json_serializable_type_error(
            complex, context="item type in list instance"
        )


def test_raise_json_serializable_type_error_custom_exception_type() -> None:
    """``exception_type`` overrides the raised exception class."""
    with pytest.raises(ValueError, match="Invalid type:"):
        _raise_json_serializable_type_error(complex, exception_type=ValueError)


# ---------------------------------------------------------------------------
# strings_to_types: error branches
# ---------------------------------------------------------------------------


def test_deserialize_type_hint_extra_chars_after_valid_prefix_raises() -> None:
    """Trailing garbage after a valid type hint raises ``ValueError``."""
    with pytest.raises(ValueError, match="Extra characters"):
        _deserialize_type_hint("int garbage")


def test_deserialize_type_hint_unknown_identifier_raises() -> None:
    """An unknown generic identifier (with brackets) raises ``ValueError``.

    The "Unknown type identifier" branch fires only after the parser has
    consumed an opening bracket — bare unknown names trip the
    "Expected '['" path instead.
    """
    with pytest.raises(ValueError, match="Unknown type identifier"):
        _deserialize_type_hint("unknown_name[int]")


def test_deserialize_type_hint_missing_open_bracket_for_generic_raises() -> None:
    """A generic name without ``[`` raises ``ValueError``."""
    with pytest.raises(ValueError, match="Expected '\\['"):
        _deserialize_type_hint("list")


def test_deserialize_type_hint_missing_close_bracket_for_list_raises() -> None:
    """A list type missing ``]`` raises ``ValueError``."""
    with pytest.raises(ValueError, match="Expected '\\]'"):
        _deserialize_type_hint("list[int")


def test_deserialize_type_hint_missing_comma_in_dict_raises() -> None:
    """A dict type missing the comma between key/value raises ``ValueError``."""
    with pytest.raises(ValueError, match="Expected ','"):
        _deserialize_type_hint("dict[int int]")


def test_deserialize_type_hint_empty_literal_raises() -> None:
    """``literal[]`` (no values) raises ``ValueError``."""
    with pytest.raises(ValueError, match="Expected literal value"):
        _deserialize_type_hint("literal[]")


def test_deserialize_type_hint_unterminated_string_literal_raises() -> None:
    """A string literal missing its closing quote raises ``ValueError``."""
    with pytest.raises(ValueError, match="Unterminated string literal"):
        _deserialize_type_hint('literal["unterminated]')


def test_deserialize_type_hint_handles_new_union_syntax() -> None:
    """Pipe-style ``int | str`` is accepted via preprocessing."""
    restored = _deserialize_type_hint("int | str")
    # Equivalent to typing.Union[int, str] for equality.
    assert restored == (int | str)


def test_deserialize_type_hint_handles_optional_via_pipe_with_none() -> None:
    """``int | None`` is preprocessed into ``optional[int]``."""
    restored = _deserialize_type_hint("int | None")
    assert restored == (int | None)


def test_deserialize_type_hint_handles_three_arg_union() -> None:
    """A three-arg union builds via ``|`` reduction."""
    restored = _deserialize_type_hint("union[int, str, bool]")
    assert restored == (int | str | bool)


def test_deserialize_type_hint_literal_with_booleans_and_null() -> None:
    """Literal parsing handles ``true``, ``false``, ``null``, ints and floats."""
    restored = _deserialize_type_hint("literal[true, false, null, 42]")
    assert restored == Literal[True, False, None, 42]  # noqa: PYI061 - the form is tested
    # Float literal values are accepted at runtime (parser converts via float()),
    # but typing.Literal does not statically accept floats. Compare via get_args.
    restored_with_float = _deserialize_type_hint("literal[1.5]")
    assert get_args(restored_with_float) == (1.5,)


# ---------------------------------------------------------------------------
# Literal round-trip: bool / None / backslash values (serialize <-> deserialize)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "hint",
    [
        Literal[True, False],
        Literal["a", None],  # noqa: PYI061 - the form is tested
        Literal[1, None],  # noqa: PYI061 - the form is tested
        Literal[1, 2, 3],
        Literal["x", "y"],
        Literal[1, "a"],  # mixed types round-trip too (type-preserving)
        Literal["a\\"],  # trailing backslash
        Literal['a"b'],  # embedded double quote
        Literal["c:\\path\\to\\x"],  # multiple backslashes
        Literal['x\\"y'],  # backslash followed by quote
        Literal["a,b"],  # comma inside a double-quoted value
    ],
)
def test_literal_value_serialization_round_trips(hint: Any) -> None:
    """``Literal`` values (incl. bool, None, and backslash/quote strings) survive
    a serialize -> deserialize round-trip losslessly.

    Regression for bool/None values being coerced to strings (``True`` ->
    ``"True"``) and for backslashes in string literals breaking the round-trip.
    """
    serialized = _serialize_type_hint(hint)
    restored = _deserialize_type_hint(serialized)
    assert restored == hint


def test_literal_bool_serializes_to_lowercase_json_tokens() -> None:
    """Booleans serialize to lowercase ``true``/``false`` tokens (JSON-aligned),
    not Python's capitalized ``True``/``False``."""
    assert _serialize_type_hint(Literal[True, False]) == "literal[true, false]"


def test_literal_none_serializes_to_null_token() -> None:
    """``None`` in a Literal serializes to ``null`` (and round-trips to ``None``),
    not the bare string ``None``."""
    serialized = _serialize_type_hint(Literal["a", None])  # noqa: PYI061 - the form is tested
    assert serialized == 'literal["a", null]'
    assert _deserialize_type_hint(serialized) == Literal["a", None]  # noqa: PYI061 - the form is tested


# ---------------------------------------------------------------------------
# schema_generator: mixed-type Literal enums
# ---------------------------------------------------------------------------


def test_json_schema_mixed_literal_omits_type() -> None:
    """A heterogeneous ``Literal`` produces a bare ``enum`` with no ``type`` key,
    since no single JSON Schema scalar type covers all values."""
    assert _python_type_to_json_schema(Literal[1, "a"]) == {"enum": [1, "a"]}
    assert _python_type_to_json_schema(Literal["a", 1]) == {"enum": ["a", 1]}


def test_json_schema_literal_with_none_omits_type() -> None:
    """A ``Literal`` mixing a string and ``None`` produces a bare ``enum``."""
    assert _python_type_to_json_schema(Literal["a", None]) == {"enum": ["a", None]}  # noqa: PYI061 - the form is tested


# ---------------------------------------------------------------------------
# schema_generator: cycle detection for self-/mutually-referential types
# ---------------------------------------------------------------------------


def test_json_schema_self_referential_class_breaks_cycle() -> None:
    """A self-referential class produces a bounded schema (no ``RecursionError``);
    the recursive field collapses to a generic object."""

    class _Node:
        pass

    # Assign resolved (non-forward-ref) annotations to mimic get_type_hints success.
    _Node.__annotations__ = {"value": int, "next": Optional[_Node]}  # noqa: UP045

    schema = _python_type_to_json_schema(_Node)
    assert schema["type"] == "object"
    assert schema["properties"]["value"] == {"type": "integer"}
    # The cyclic self-reference is broken with a generic object placeholder.
    assert schema["properties"]["next"] == {"type": "object"}


def test_json_schema_mutually_referential_classes_break_cycle() -> None:
    """Mutually-referential classes terminate, collapsing the back-reference."""

    class _A:
        pass

    class _B:
        pass

    _A.__annotations__ = {"b": Optional[_B]}  # noqa: UP045
    _B.__annotations__ = {"a": Optional[_A]}  # noqa: UP045

    schema = _python_type_to_json_schema(_A)
    # _A -> _B -> (_A already seen) -> generic object
    assert schema["properties"]["b"]["properties"]["a"] == {"type": "object"}


def test_json_schema_self_referential_inside_container_breaks_cycle() -> None:
    """The cycle guard propagates through containers (e.g. ``list[Node]``)."""

    class _Tree:
        pass

    _Tree.__annotations__ = {"children": list[_Tree]}

    schema = _python_type_to_json_schema(_Tree)
    # children -> array of _Tree; the nested _Tree is already on the stack.
    assert schema["properties"]["children"] == {
        "type": "array",
        "items": {"type": "object"},
    }


# ---------------------------------------------------------------------------
# Aspect nesting-level normalization when reused as a top-level aspect
# ---------------------------------------------------------------------------


def test_sub_aspect_reused_as_top_level_is_normalized_to_level_zero() -> None:
    """An aspect previously used as a sub-aspect has its nesting level reset to 0
    when attached as a top-level aspect on a document, without corrupting the
    original parent's sub-aspect."""
    parent = Aspect(name="parent", description="parent topic")
    child = Aspect(name="child", description="child topic")
    parent.aspects = [child]
    pulled = parent.aspects[0]
    assert pulled._nesting_level == 1

    doc = Document(raw_text="some document text", aspects=[pulled])
    assert doc.aspects[0]._nesting_level == 0
    # The original parent's sub-aspect must remain at level 1 (deep-copied; not mutated).
    assert parent.aspects[0]._nesting_level == 1


def test_normalized_top_level_aspect_accepts_sub_aspects_again() -> None:
    """After normalization, a reused former sub-aspect can take sub-aspects again."""
    parent = Aspect(name="parent", description="parent topic")
    child = Aspect(name="child", description="child topic")
    parent.aspects = [child]
    doc = Document(raw_text="some document text", aspects=[parent.aspects[0]])

    top = doc.aspects[0]
    top.aspects = [Aspect(name="grandchild", description="grandchild topic")]
    assert top._nesting_level == 0
    assert top.aspects[0]._nesting_level == 1


def _make_former_sub_aspect() -> Aspect:
    """Builds an aspect that currently carries sub-aspect nesting level 1."""
    parent = Aspect(name="parent", description="parent topic")
    parent.aspects = [Aspect(name="child", description="child topic")]
    pulled = parent.aspects[0]
    assert pulled._nesting_level == 1
    return pulled


def test_sub_aspect_reused_via_add_aspects_is_normalized() -> None:
    """Reusing a former sub-aspect as a top-level aspect via ``add_aspects`` (after
    construction) also normalizes its nesting level to 0."""
    doc = Document(raw_text="some document text")
    doc.add_aspects([_make_former_sub_aspect()])
    assert doc.aspects[0]._nesting_level == 0


def test_sub_aspect_reused_via_aspects_setter_is_normalized() -> None:
    """Reusing a former sub-aspect via direct ``aspects`` assignment normalizes it."""
    doc = Document(raw_text="some document text")
    doc.aspects = [_make_former_sub_aspect()]
    assert doc.aspects[0]._nesting_level == 0


# ---------------------------------------------------------------------------
# Deserialization re-validates invariants restored after construction
# ---------------------------------------------------------------------------


def test_from_dict_rejects_duplicate_extracted_item_ids() -> None:
    """Deserializing a concept whose ``_extracted_items`` contain duplicate IDs is
    rejected, because the values are restored through the validating property
    setter rather than written to the backing attribute directly."""
    concept = StringConcept(name="c", description="d")
    concept.extracted_items = [concept._item_class(value="hello")]
    payload = concept.to_dict()

    # A valid payload still round-trips.
    restored = StringConcept.from_dict(payload)
    assert [i.value for i in restored.extracted_items] == ["hello"]

    # Tamper: duplicate the single item so two entries share the same _unique_id.
    tampered = StringConcept.to_dict(concept)
    tampered["_extracted_items"] = (
        tampered["_extracted_items"] + tampered["_extracted_items"]
    )
    with pytest.raises(ValueError, match="duplicates"):
        StringConcept.from_dict(tampered)


# ---------------------------------------------------------------------------
# Test utils: redaction of the home directory in recorded responses
# ---------------------------------------------------------------------------


_WINDOWS_HOME_DIR = PureWindowsPath(r"C:\Users\jane.doe")
_POSIX_HOME_DIR = PurePosixPath("/home/jane")


@pytest.mark.parametrize(
    "home_dir,text,expected",
    [
        # Windows path as in a JSON string, i.e. with escaped backslashes
        (
            _WINDOWS_HOME_DIR,
            r'{"modelfile": "FROM C:\Users\jane.doe\.ollama\blobs\sha256-1"}',
            r'{"modelfile": "FROM C:\Users\DUMMY\.ollama\blobs\sha256-1"}',
        ),
        # ...with single backslashes, and with slashes in another letter case
        (
            _WINDOWS_HOME_DIR,
            r"C:\Users\jane.doe\file.txt",
            r"C:\Users\DUMMY\file.txt",
        ),
        (
            _WINDOWS_HOME_DIR,
            "c:/users/Jane.Doe/file.txt",
            "c:/users/DUMMY/file.txt",
        ),
        # The home directory itself, i.e. at the end of a path
        (_WINDOWS_HOME_DIR, r'"C:\Users\jane.doe"', r'"C:\Users\DUMMY"'),
        (_WINDOWS_HOME_DIR, r"C:\Users\jane.doe", r"C:\Users\DUMMY"),
        # POSIX paths
        (
            _POSIX_HOME_DIR,
            "FROM /home/jane/.ollama/models/blobs/sha256-1",
            "FROM /home/DUMMY/.ollama/models/blobs/sha256-1",
        ),
        (PurePosixPath("/Users/jane"), '"/Users/jane"', '"/Users/DUMMY"'),
        # Each occurrence is redacted
        (
            _POSIX_HOME_DIR,
            "/home/jane/a.txt /home/jane/b.txt",
            "/home/DUMMY/a.txt /home/DUMMY/b.txt",
        ),
        # Other users, other locations and other drives are left as they are
        (
            _POSIX_HOME_DIR,
            "/home/janet/file.txt /srv/jane/file.txt jane",
            "/home/janet/file.txt /srv/jane/file.txt jane",
        ),
        (
            _WINDOWS_HOME_DIR,
            r"C:\Users\jane.doe2\file.txt D:\Users\jane.doe\file.txt",
            r"C:\Users\jane.doe2\file.txt D:\Users\jane.doe\file.txt",
        ),
    ],
)
def test_redact_home_dir(
    monkeypatch: pytest.MonkeyPatch, home_dir: PurePath, text: str, expected: str
) -> None:
    """The name of the home directory of the current user is redacted in the file
    paths found in a response recorded to a cassette, whatever the path separators
    and their escaping are, while other paths are left as they are."""
    monkeypatch.setattr(Path, "home", staticmethod(lambda: home_dir))
    assert redact_home_dir(text) == expected


_FOUNDRY_DECISIONS_PATH = "providers/microsoft/v1/systemone"


@pytest.mark.parametrize(
    ("uri", "expected"),
    [
        # The host of a Microsoft Foundry resource, which has the name of
        # the resource, is replaced with the dummy one
        (
            f"https://my-resource.services.ai.azure.com/{_FOUNDRY_DECISIONS_PATH}",
            f"{VCR_DUMMY_ENDPOINT_PREFIX}{_FOUNDRY_DECISIONS_PATH}",
        ),
        # ... in any letter case, and with a port
        (
            f"https://My-Resource.Services.AI.Azure.com:443/{_FOUNDRY_DECISIONS_PATH}",
            f"{VCR_DUMMY_ENDPOINT_PREFIX}{_FOUNDRY_DECISIONS_PATH}",
        ),
        # ... whichever the scheme is, and under each of the domains that
        # a resource has a host in
        (
            f"http://my-resource.services.ai.azure.com/{_FOUNDRY_DECISIONS_PATH}",
            f"{VCR_DUMMY_ENDPOINT_PREFIX}{_FOUNDRY_DECISIONS_PATH}",
        ),
        (
            f"https://my-resource.cognitiveservices.azure.com/{_FOUNDRY_DECISIONS_PATH}",
            f"{VCR_DUMMY_ENDPOINT_PREFIX}{_FOUNDRY_DECISIONS_PATH}",
        ),
        (
            f"https://my-resource.openai.azure.com/{_FOUNDRY_DECISIONS_PATH}",
            f"{VCR_DUMMY_ENDPOINT_PREFIX}{_FOUNDRY_DECISIONS_PATH}",
        ),
        # ... together with the name of a project of the resource
        (
            (
                "https://my-resource.services.ai.azure.com/api/projects/my-project/"
                f"extra/{_FOUNDRY_DECISIONS_PATH}"
            ),
            (
                f"{VCR_DUMMY_ENDPOINT_PREFIX}api/projects/{VCR_REDACTION_MARKER}/"
                f"extra/{_FOUNDRY_DECISIONS_PATH}"
            ),
        ),
        # The dummy host, i.e. the one of a replayed request, is left as it is
        (
            f"{VCR_DUMMY_ENDPOINT_PREFIX}{_FOUNDRY_DECISIONS_PATH}",
            f"{VCR_DUMMY_ENDPOINT_PREFIX}{_FOUNDRY_DECISIONS_PATH}",
        ),
        # ... as are the hosts of the other APIs
        ("https://api.openai.com/v1/decisions", "https://api.openai.com/v1/decisions"),
        (
            "https://api.typesafe.ai/v1/systemone",
            "https://api.typesafe.ai/v1/systemone",
        ),
        ("http://localhost:11434/v1/systemone", "http://localhost:11434/v1/systemone"),
        # ... including a path that only looks like the one of a project
        (
            "https://api.example.com/api/projects/my-project/items",
            "https://api.example.com/api/projects/my-project/items",
        ),
        # ... and a URI that has the domain of the Foundry resources elsewhere
        # than at the end of its host
        (
            "https://services.ai.azure.com.example.com/v1/systemone",
            "https://services.ai.azure.com.example.com/v1/systemone",
        ),
        (
            "https://example.com/my-resource.services.ai.azure.com/v1/systemone",
            "https://example.com/my-resource.services.ai.azure.com/v1/systemone",
        ),
    ],
)
def test_vcr_request_redaction_of_foundry_resource(uri: str, expected: str) -> None:
    """The host of a Microsoft Foundry resource is replaced with the dummy one in
    the URI of a request that is recorded to a cassette, or matched with
    the recorded ones, while the other URIs are left as they are."""
    request = VCRRequest("POST", uri, b"{}", {})
    assert vcr_before_record_request(request).uri == expected


@pytest.mark.parametrize(
    ("api_base", "foundry_host"),
    [
        # The host of the Microsoft Foundry resource of the environment is approved
        (
            "https://my-resource.services.ai.azure.com",
            "my-resource.services.ai.azure.com",
        ),
        # ... whatever follows it in the endpoint, and in lower case
        (
            "https://My-Resource.Services.AI.Azure.com/models?api-version=1",
            "my-resource.services.ai.azure.com",
        ),
        # No endpoint is set, or the dummy one, as when no `.env` file is found
        (None, None),
        ("", None),
        (VCR_DUMMY_ENDPOINT_PREFIX.rstrip("/"), None),
        # An endpoint that is not an HTTPS one is not approved: the key would
        # be sent unencrypted
        ("http://my-resource.services.ai.azure.com", None),
        # A host of another kind is not approved, whatever the endpoint is
        ("https://example.com", None),
        ("https://my-resource.cognitiveservices.azure.com", None),
        ("https://my-resource.openai.azure.com", None),
        ("https://services.ai.azure.com.example.com", None),
        ("https://example.com/my-resource.services.ai.azure.com", None),
        ("https://services.ai.azure.com", None),
        # Not a URL with a host
        ("my-resource.services.ai.azure.com", None),
        ("https://[my-resource.services.ai.azure.com", None),
    ],
)
def test_recording_allowlist_has_foundry_resource_of_environment(
    monkeypatch: pytest.MonkeyPatch, api_base: str | None, foundry_host: str | None
) -> None:
    """The network destinations approved while a cassette is recorded include
    the host of the Microsoft Foundry resource whose endpoint is set in
    the environment, and no other host that the variable may hold."""
    if api_base is None:
        monkeypatch.delenv(_FOUNDRY_API_BASE_ENV_VAR_NAME, raising=False)
    else:
        monkeypatch.setenv(_FOUNDRY_API_BASE_ENV_VAR_NAME, api_base)
    listed = list(_TETHERED_RECORDING_ALLOW)
    allow = _get_tethered_recording_allow()
    assert allow == [*listed, *([foundry_host] if foundry_host else [])]
    # The list of the approved destinations is not changed itself
    assert listed == _TETHERED_RECORDING_ALLOW


# ---------------------------------------------------------------------------
# Test utils: the template of the .env file
# ---------------------------------------------------------------------------


def test_env_example_lists_the_api_variables_commented_out() -> None:
    """``.env.example`` lists the variables of the APIs that the tests set dummy
    values for, each commented out: a copy of it as ``.env`` sets no variable,
    so the tests still set the dummy values and replay from the cassettes."""
    path = get_project_root_path() / ".env.example"
    assert dotenv_values(path) == {}
    names = re.findall(
        r"^# ?([A-Z][A-Z0-9_]*)=", path.read_text(encoding="utf-8"), flags=re.MULTILINE
    )
    assert sorted(names) == sorted(DUMMY_API_ENV_VARS)


# ---------------------------------------------------------------------------
# Test utils: the checks of what is extracted
# ---------------------------------------------------------------------------


def _get_concepts(
    values: list[list[str]], justification: str | None = None
) -> list[_Concept]:
    """
    Returns concepts in the state that an extraction leaves them in.

    :param values: The values of the extracted items of each concept.
    :type values: list[list[str]]
    :param justification: The justification of each extracted item, which the
        concepts do not ask for.
    :type justification: str | None
    :return: The concepts, each of which is to have one item at most.
    :rtype: list[_Concept]
    """
    concepts: list[_Concept] = []
    for i, concept_values in enumerate(values):
        concept = StringConcept(
            name=f"Concept {i}", description=f"Text {i}", singular_occurrence=True
        )
        concept.extracted_items = [
            _StringItem(value=value, justification=justification)
            for value in concept_values
        ]
        concept._is_processed = True
        concepts.append(concept)
    return concepts


@pytest.mark.parametrize(
    ("extracted", "outcome"),
    [
        # What the check is to pass: a concept without items is one that the model
        # found nothing for
        (_get_concepts([["a"], ["b"]]), contextlib.nullcontext()),
        (_get_concepts([["a"], []]), contextlib.nullcontext()),
        # A justification that is not asked for, and two items of a concept that
        # is to have one
        (
            _get_concepts([["a"], ["b"]], justification="Why"),
            pytest.raises(AssertionError),
        ),
        (_get_concepts([["a"], ["b", "c"]]), pytest.raises(AssertionError)),
        # Nothing is extracted at all
        (
            _get_concepts([[], []]),
            pytest.raises(AssertionError, match="No extracted items for any of"),
        ),
    ],
)
def test_check_instance_container_states(
    extracted: list[_Concept], outcome: contextlib.AbstractContextManager
) -> None:
    """The check of the extracted instances, which the tests of the extraction use,
    fails for a wrong result, instead of warning of it."""
    original = [
        StringConcept(name=i.name, description=i.description, singular_occurrence=True)
        for i in extracted
    ]
    with outcome:
        TestUtils().check_instance_container_states(
            original_container=list(original),
            assigned_container=extracted,
            assigned_instance_class=_Concept,
        )


@pytest.mark.parametrize("fails_with_concurrency", [None, False, True])
def test_compare_with_concurrent_execution(
    fails_with_concurrency: bool | None,
) -> None:
    """The comparison of an extraction with and without concurrency checks what each
    of the two gives: it fails when either of them leaves the concepts as they were."""
    concepts: list[_Concept] = [StringConcept(name="Title", description="Title")]
    document = Document(raw_text="Contract", concepts=concepts)

    def extract(document: Document, use_concurrency: bool) -> None:
        """
        Stands in for the extraction, which sends no requests.
        """
        if use_concurrency is fails_with_concurrency:
            return
        for concept in document.concepts:
            concept.extracted_items = [_StringItem(value="Contract")]
            concept._is_processed = True

    with (
        contextlib.nullcontext()
        if fails_with_concurrency is None
        else pytest.raises(AssertionError)
    ):
        TestUtils().compare_with_concurrent_execution(
            llm=DocumentLLM(model="openai/gpt-6-luna", api_key="DUMMY"),
            expected_n_calls_no_concurrency=0,
            expected_n_calls_with_concurrency=0,
            func=extract,
            func_kwargs={"document": document},
            original_container=concepts,
            assigned_container=list(document.concepts),
            assigned_instance_class=_Concept,
        )


def test_check_custom_data_json_serializable(monkeypatch: pytest.MonkeyPatch) -> None:
    """The check of the custom data leaves the data of the object as it was, as
    the object may be shared by the tests, and fails if the values of the data are
    not checked."""
    concept = StringConcept(name="Title", description="Title", custom_data={"page": 1})
    TestUtils().check_custom_data_json_serializable(concept)
    assert concept.custom_data == {"page": 1}

    # Only the keys are checked
    monkeypatch.setattr(
        validators_module,
        "_is_json_value",
        lambda data: all(isinstance(key, str) for key in data),
    )
    with pytest.raises(pytest.fail.Exception, match="DID NOT RAISE"):
        TestUtils().check_custom_data_json_serializable(concept)


# ---------------------------------------------------------------------------
# warnings
# ---------------------------------------------------------------------------


def test_every_warning_of_the_package_has_its_category() -> None:
    """Every warning that the package issues has the ``ContextGemWarning``
    category, which is exported from ``contextgem``, or one of its subclasses
    exported from ``contextgem``, e.g. ``UnknownPricesWarning``: the calling code
    can filter the warnings by it, while a warning about the configuration is
    attributed to the calling code, i.e. a filter by the module of the package
    misses it. ``_warn_from_caller_code()`` issues the warning of the category that
    it is given, which its callers name."""
    assert issubclass(ContextGemWarning, UserWarning)
    assert "ContextGemWarning" in contextgem.__all__
    assert issubclass(UnknownPricesWarning, ContextGemWarning)
    assert "UnknownPricesWarning" in contextgem.__all__

    def get_category(node: ast.Call) -> ast.expr | None:
        """
        Returns the category given to a call, as its second argument or by keyword.
        """
        keyword_categories = [k.value for k in node.keywords if k.arg == "category"]
        return (
            node.args[1] if len(node.args) > 1 else next(iter(keyword_categories), None)
        )

    # The calls of `warnings.warn()`, each with the function that it is in (the
    # innermost one), and the calls of `_warn_from_caller_code()`
    warn_calls: dict[int, tuple[Path, str | None, ast.Call]] = {}
    caller_code_calls: list[tuple[Path, ast.Call]] = []
    for path in Path(contextgem.__file__).parent.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for scope in ast.walk(tree):
            if isinstance(scope, ast.FunctionDef | ast.AsyncFunctionDef):
                function_name = scope.name
            elif scope is tree:
                function_name = None
            else:
                continue
            # A call in a nested function is found again in the walk of that
            # function, which comes later, i.e. it is kept with the innermost one
            for node in ast.walk(scope):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "warn"
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "warnings"
                ):
                    warn_calls[id(node)] = (path, function_name, node)
        caller_code_calls.extend(
            (path, node)
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "_warn_from_caller_code"
        )
    assert warn_calls
    for path, function_name, node in warn_calls.values():
        category = get_category(node)
        allowed = {"ContextGemWarning"}
        if function_name == "_warn_from_caller_code":
            allowed.add("category")
        assert isinstance(category, ast.Name) and category.id in allowed, (
            f"{path.name}:{node.lineno}: a warning without the ContextGemWarning category"
        )
    assert caller_code_calls
    for path, node in caller_code_calls:
        category = get_category(node)
        if category is None:
            continue
        assert (
            isinstance(category, ast.Name)
            and category.id in contextgem.__all__
            and issubclass(getattr(contextgem, category.id), ContextGemWarning)
        ), (
            f"{path.name}:{node.lineno}: a warning of a category that is not "
            f"a subclass of ContextGemWarning exported from `contextgem`"
        )


# ---------------------------------------------------------------------------
# docstrings of the public classes
# ---------------------------------------------------------------------------


def test_public_classes_document_their_attributes() -> None:
    """Every public field and property of a class exported from ``contextgem`` has
    an ``:ivar <name>:`` entry in the docstring of the class itself. The docstring
    is what a reader of the installed package, e.g. a coding agent, finds: the
    fields and properties that a class inherits are defined in internal modules,
    which such a reader does not look for. Pydantic's own attributes, e.g.
    ``model_extra``, are left out."""
    pydantic_attributes = set(dir(BaseModel))
    missing: dict[str, list[str]] = {}
    for name in contextgem.__all__:
        cls = getattr(contextgem, name)
        if not (inspect.isclass(cls) and issubclass(cls, BaseModel)):
            continue
        attributes = set(cls.model_fields) | {
            attr
            for attr in dir(cls)
            if isinstance(
                inspect.getattr_static(cls, attr, None),
                property | functools.cached_property,
            )
        }
        documented = set(re.findall(r":ivar (\w+):", cls.__doc__ or ""))
        undocumented = sorted(
            attr
            for attr in attributes - documented
            if not attr.startswith("_") and attr not in pydantic_attributes
        )
        if undocumented:
            missing[name] = undocumented
    assert not missing, f"Public attributes without an :ivar entry: {missing}"


def test_public_docstring_examples_point_to_their_api_page() -> None:
    """Each usage example that a public docstring shows with ``literalinclude`` is
    followed by a comment with the address of the Markdown copy of the module's API
    reference page, where the example is shown: the usage examples are files of
    the repository, which the installed package does not have. The comment is left
    out of the page itself and of its Markdown copy (``docs/source/conf.py``)."""
    public = Path(contextgem.__file__).parent / "public"
    include = re.compile(
        r"^( *)\.\. literalinclude:: \.\./\.\./\.\./dev/usage_examples/\S+\n"
        r"(?:\1 +:\w+:.*\n)*"
        r"\n"
        r"\1\.\. The example above is not in the installed package\. It is shown at\n"
        r"\1   (\S+)\n",
        flags=re.MULTILINE,
    )
    n_examples = 0
    for path in sorted(public.glob("*.py")):
        text = path.read_text(encoding="utf-8")
        n_includes = text.count(".. literalinclude:: ../../../dev/usage_examples/")
        pointers = [match.group(2) for match in include.finditer(text)]
        assert len(pointers) == n_includes, (
            f"{path.name}: a usage example without the comment that points to "
            f"its API page"
        )
        page = f"https://contextgem.shcherbak.ai/api/{path.stem}/index.html.md"
        assert all(pointer == page for pointer in pointers), path.name
        n_examples += n_includes
    assert n_examples


# ---------------------------------------------------------------------------
# litellm_loader: litellm is imported when it is first needed
# ---------------------------------------------------------------------------

# The start of the scripts that run in a new Python process, in which nothing has
# imported ContextGem or litellm before
_LITELLM_LOADING_SCRIPT_START = """
import platform
import sys
import warnings

# On Windows, an import can run `ver` for the version of Windows, which the network
# guard of the tests refuses to start
platform._syscmd_ver = lambda system="", release="", version="", *args: (
    system, release, version
)
warnings.filterwarnings("error", message="Set by the application")
filters_before = list(warnings.filters)

from contextgem import Document, DocumentDecisionModel, DocumentLLM, StringConcept
from contextgem.internal.suppressions import _LITELLM_WARNING_FILTERS


def check_litellm_set_up():
    \"\"\"Checks that litellm is imported and set up, and has left no filter.\"\"\"
    assert sys.modules["litellm"].suppress_debug_info is True
    n_filters = len(_LITELLM_WARNING_FILTERS)
    assert warnings.filters[:n_filters] == list(_LITELLM_WARNING_FILTERS)
    # The libraries that litellm imports have filters for their own warnings
    other_filters = [
        warning_filter
        for warning_filter in warnings.filters[n_filters:]
        if warning_filter[2].__module__ not in (
            "requests.exceptions", "urllib3.exceptions"
        )
    ]
    assert other_filters == filters_before


def check_litellm_not_imported():
    \"\"\"Checks that neither litellm nor the SDK of OpenAI is imported.\"\"\"
    assert not {"litellm", "openai"} & set(sys.modules)
"""


@pytest.mark.parametrize(
    "script",
    [
        pytest.param(
            """
            from contextgem import Aspect, ExtractionPipeline

            document = Document(raw_text="The invoice INV-001 is due.")
            aspect = Aspect(name="Payment", description="When the invoice is due")
            aspect.add_concepts([StringConcept(name="Date", description="Due date")])
            document.add_aspects([aspect])
            document.add_concepts([StringConcept(name="Invoice", description="ID")])
            ExtractionPipeline(aspects=[aspect]).to_json()
            assert Document.from_json(document.to_json()).aspects[0].concepts
            check_litellm_not_imported()
            """,
            id="not-for-documents",
        ),
        pytest.param(
            """
            # Several threads create the first model at the same time
            from concurrent.futures import ThreadPoolExecutor

            check_litellm_not_imported()
            with ThreadPoolExecutor(max_workers=4) as pool:
                llms = list(
                    pool.map(
                        lambda _: DocumentLLM(model="openai/gpt-4o", api_key="test"),
                        range(4),
                    )
                )
            assert all(llm._supports_vision for llm in llms)
            check_litellm_set_up()
            """,
            id="with-first-llm",
        ),
        pytest.param(
            """
            check_litellm_not_imported()
            DocumentDecisionModel(model="openai/gpt-6-luna", api_key="test")
            check_litellm_set_up()
            """,
            id="with-first-decision-model",
        ),
        pytest.param(
            """
            from unittest.mock import patch

            # Nothing is detected for this LLM, i.e. it is created without litellm
            llm = DocumentLLM(
                model="openai/gpt-4o",
                api_key="test",
                supports_vision=True,
                supports_reasoning=False,
                supports_tools=True,
                supports_parallel_tool_calls=True,
            )
            check_litellm_not_imported()

            # The requests are replaced on litellm itself, as documented
            import litellm

            warnings.filters[:] = [*_LITELLM_WARNING_FILTERS, *filters_before]
            assert litellm.suppress_debug_info is False


            async def acompletion_stub(**kwargs):
                \"\"\"Simulates the LLM API with the answer for the concept.\"\"\"
                check_litellm_set_up()
                return litellm.mock_completion(
                    **kwargs,
                    mock_response='[{"concept_id": "C0", "extracted_items": ["1"]}]',
                )


            document = Document(raw_text="The invoice 1 is due.")
            document.add_concepts([StringConcept(name="Invoice", description="ID")])
            with patch.object(litellm, "acompletion", new=acompletion_stub):
                (concept,) = llm.extract_concepts_from_document(document)
            assert [item.value for item in concept.extracted_items] == ["1"]
            check_litellm_set_up()
            """,
            id="with-first-request",
        ),
    ],
)
def test_litellm_is_imported_when_needed(script: str) -> None:
    """litellm, whose import takes a few seconds, is not imported with ContextGem or
    for a document, but with the first model that needs its model data, or else with
    the first request. It is then set up as the framework needs it, and leaves
    the warning filters as they were before."""
    result = subprocess.run(  # nosec B603 - the Python of the tests, no shell
        [sys.executable, "-c", _LITELLM_LOADING_SCRIPT_START + textwrap.dedent(script)],
        env={**os.environ, "LITELLM_LOCAL_MODEL_COST_MAP": "True"},
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_lazy_litellm_module_is_the_module() -> None:
    """The ``litellm`` of the modules that use it has the attributes of the module
    itself, also when they are replaced, as in a test, and put back."""
    lazy_litellm = llms_module.litellm
    acompletion = litellm.acompletion
    for replaced, other in [(lazy_litellm, litellm), (litellm, lazy_litellm)]:
        with patch.object(replaced, "acompletion", new=None):
            assert other.acompletion is None
        assert replaced.acompletion is other.acompletion is acompletion
        assert "acompletion" in vars(litellm)
    with patch.object(lazy_litellm, "some_new_attribute", new=1, create=True):
        assert litellm.some_new_attribute == 1  # type: ignore[attr-defined]
    assert not hasattr(litellm, "some_new_attribute")
    assert dir(lazy_litellm) == dir(litellm)
    with pytest.raises(AttributeError, match="some_new_attribute"):
        _ = lazy_litellm.some_new_attribute  # type: ignore[attr-defined]


def test_warning_filters_added_during_the_import_of_litellm_are_kept() -> None:
    """Only the warning filters of litellm are removed when it is imported, not one
    that another thread of the application adds in the meantime."""
    with warnings.catch_warnings():
        # In place before, although it has the form of the filters of litellm
        warnings.filterwarnings("ignore", message="Hidden by the application")
        filters_before = list(warnings.filters)
        warnings.filterwarnings("ignore", message=".*Hidden by litellm.*")
        warnings.filterwarnings("error", category=ContextGemWarning)
        application_filter = warnings.filters[0]
        _remove_litellm_warning_filters(filters_before)
        assert warnings.filters == [application_filter, *filters_before]
