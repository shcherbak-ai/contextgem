# SPDX-FileCopyrightText: Shcherbak AI AS
# SPDX-License-Identifier: Apache-2.0

"""
Utilities for normalizing Python type annotations into consistent forms.

Provides functions to standardize type hints across different typing notations
(e.g., converting typing.List[str] to list[str]), while ensuring compatibility
with JSON serialization requirements.
"""

from __future__ import annotations

from functools import reduce
from operator import or_
from types import GenericAlias, UnionType
from typing import Any, Dict, List, Union, get_args, get_origin  # noqa: UP035


# The function behind `Union[...]` without the cache of `typing`, where it has one:
# before Python 3.14, `typing` keeps the unions that it builds and returns the one
# built first for an equal one (see `_make_union()`). From Python 3.14, `Union[...]`
# has no cache, and `Union` has no such function.
_UNCACHED_TYPING_UNION = getattr(
    getattr(type(Union), "__getitem__", None), "__wrapped__", None
)


def _make_union(members: tuple[Any, ...] | list[Any]) -> Any:
    """
    Builds the union of types, in their order: what ``reduce(or_, members)`` gives,
    but never a union that was built before.

    Before Python 3.14, a union that has a type of ``typing`` in it, e.g. a
    ``Literal``, is built by ``typing``, which keeps the unions that it builds and
    returns the one built first for an equal one. Unions are equal whatever the
    order of their types, and so are two ``Literal`` types with the same values, or
    two lists of equal unions: ``Literal["a", "b"] | None`` gave the union built
    earlier for ``Literal["b", "a"] | None``, e.g. for another concept, and
    ``Union[str | int, None]`` the one built for ``Union[int | str, None]``. The
    order is that of the types in the prompt and in the schema of the answer, and
    of a serialized structure.

    :param members: The types, at least one. A member that is a union stands for
        its own types.
    :type members: tuple[Any, ...] | list[Any]
    :return: The union, or the type itself if there is one only.
    :rtype: Any
    """
    members = tuple(members)
    if len(members) == 1:
        return members[0]
    if all(
        member is None or isinstance(member, type | GenericAlias | UnionType)
        for member in members
    ):
        # Classes, `None`, `list[...]`, `dict[...]` and unions of these: `|` builds
        # a new union each time
        return reduce(or_, members)
    if _UNCACHED_TYPING_UNION is not None:
        return _UNCACHED_TYPING_UNION(Union, members)
    return reduce(or_, members)


def _normalize_type_annotation(tp: Any) -> Any:
    """
    Normalizes type annotations to use consistent forms, converting
    between typing module versions and built-in generics.

    For example, typing.List[str] becomes list[str], typing.Dict[str, int]
    becomes dict[str, int], etc.

    Note: Only JSON-serializable types are supported (int, float, str, bool,
    None, list, dict). Tuples and sets are not supported as they are not
    JSON-serializable.

    :param tp: Type annotation to normalize
    :return: Normalized type annotation
    :raises ValueError: If a non-JSON-serializable type is encountered
    """
    # Handle basic types
    if tp in (str, int, float, bool, type(None)):
        return tp

    # Handle direct typing module types (without args)
    if tp is List:  # noqa: UP006
        return list
    if tp is Dict:  # noqa: UP006
        return dict

    # Get origin and arguments of the type
    origin = get_origin(tp)
    args = get_args(tp)

    # No origin or args means it's a plain type
    if origin is None:
        return tp

    # Direct mapping for common roots
    origin_map = {
        List: list,  # noqa: UP006
        Dict: dict,  # noqa: UP006
    }

    # Unsupported types check
    if origin in (tuple, set) or origin.__name__ in ("Tuple", "Set"):
        raise ValueError(
            f"Type {tp} is not supported as it's not JSON-serializable. "
            f"Use list instead of tuple/set in JSON structures."
        )

    # Always standardize origin to built-in equivalent if possible
    normalized_origin = origin_map.get(origin, origin)

    # Handle specific collection types
    if normalized_origin is list:
        if not args:
            return list
        if len(args) != 1:
            raise ValueError(
                f"List type annotation must have exactly one type argument, got {len(args)}: {tp}"
            )
        return list[_normalize_type_annotation(args[0])]  # ty: ignore[invalid-type-form]

    elif normalized_origin is dict:
        if not args or len(args) != 2:
            return dict
        return dict[
            _normalize_type_annotation(args[0]), _normalize_type_annotation(args[1])  # ty: ignore[invalid-type-form]
        ]

    elif origin is Union or isinstance(tp, UnionType):
        # `Optional[X]` is `Union[X, None]`, and a union has at least two arguments
        normalized_args = tuple(_normalize_type_annotation(arg) for arg in args)
        return _make_union(normalized_args)

    # For other types with origin/args, keep the general structure
    # but normalize the arguments
    if args:
        normalized_args = tuple(_normalize_type_annotation(arg) for arg in args)
        try:
            return (
                normalized_origin[normalized_args]
                if len(normalized_args) == 1
                else normalized_origin.__getitem__(normalized_args)
            )
        except (TypeError, AttributeError):
            # If we can't create a new generic with normalized args, keep the original
            return tp

    # Fallback
    return tp
