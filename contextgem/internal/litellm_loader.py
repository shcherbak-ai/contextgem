# SPDX-FileCopyrightText: Shcherbak AI AS
# SPDX-License-Identifier: Apache-2.0

"""
Module that imports ``litellm`` when it is first needed.

The import of ``litellm`` takes a few seconds and a few hundred megabytes of memory,
several times as much as the rest of the framework, while the code that only defines
aspects and concepts, or reads documents that were extracted before, does not need it.

The modules that use ``litellm`` have a ``_LazyLitellmModule`` in place of the module,
under the same name, i.e. they use it as if it was imported. ``litellm`` is imported
by the framework in ``_load_litellm()`` only.
"""

from __future__ import annotations

import contextlib
import importlib
import threading
import warnings
from types import ModuleType
from typing import Any, cast

from contextgem.internal.suppressions import _install_litellm_warning_filters


# Lets one thread at a time import litellm. A reentrant lock, so that code that runs
# during the import in the same thread, e.g. a handler of a signal, cannot block it
_LITELLM_LOAD_LOCK = threading.RLock()
# The module of litellm, once the framework has imported it
_LOADED_LITELLM: ModuleType | None = None


def _remove_litellm_warning_filters(filters_before: list[Any]) -> None:
    """
    Removes the warning filters that ``litellm`` has added when it was imported.

    Only these filters are removed, instead of putting back all the filters of before
    with ``warnings.catch_warnings()``: ``litellm`` is imported while the application
    runs, i.e. other threads can change the filters in the meantime. The filters of
    ``litellm`` are told by their form: they hide the warnings with a certain message,
    of any category and any module.

    :param filters_before: The filters before the import, as in ``warnings.filters``.
    :type filters_before: list[Any]
    :return: None
    :rtype: None
    """
    for warning_filter in list(warnings.filters):
        action, message, category, module, _ = warning_filter
        if (
            warning_filter not in filters_before
            and action == "ignore"
            and message is not None
            and category is Warning
            and module is None
        ):
            # A filter that hides warnings can be removed from the list itself: Python
            # keeps no record of the warnings that were hidden, which would have to be
            # cleared. Another thread can have removed it already.
            with contextlib.suppress(ValueError):
                cast(list[Any], warnings.filters).remove(warning_filter)


def _load_litellm() -> ModuleType:
    """
    Returns the ``litellm`` module, which the first call imports and sets up for
    the framework. The calls that are made in other threads in the meantime wait
    for it.

    ``litellm`` adds warning filters of its own when it is imported, for the warnings
    of any module and before the filters of the application: they are not kept.
    The filters of the framework are moved to the front again, as the libraries that
    ``litellm`` imports, e.g. ``requests``, add filters for their own warnings, which
    are kept.

    :return: The ``litellm`` module.
    :rtype: ModuleType
    """
    global _LOADED_LITELLM

    if _LOADED_LITELLM is not None:
        return _LOADED_LITELLM
    with _LITELLM_LOAD_LOCK:
        # Another thread can have imported it while this one waited for the lock
        if _LOADED_LITELLM is not None:
            return _LOADED_LITELLM

        filters_before = list(warnings.filters)
        try:
            import litellm
        finally:
            _remove_litellm_warning_filters(filters_before)
        _install_litellm_warning_filters()

        litellm.suppress_debug_info = True
        _LOADED_LITELLM = litellm
        return litellm


class _LazyLitellmModule:
    """
    Stands in for ``litellm``, or a module of it, which is imported when an attribute
    of the module is first used.

    The attributes are those of the module itself, also when they are set or deleted:
    a function that a test replaces on ``litellm`` is replaced for the framework, and
    a function that is replaced on this object is replaced on ``litellm``.
    """

    __slots__ = ("_module_name",)

    def __init__(self, module_name: str) -> None:
        """
        Creates the object, without importing the module.

        :param module_name: The full name of the module, e.g. "litellm".
        :type module_name: str
        :return: None
        :rtype: None
        """
        object.__setattr__(self, "_module_name", module_name)

    def _load(self) -> ModuleType:
        """
        Returns the module that the object stands for, which the first call imports.

        :return: The module.
        :rtype: ModuleType
        """
        litellm = _load_litellm()
        if self._module_name == litellm.__name__:
            return litellm
        return importlib.import_module(self._module_name)

    @property
    def __dict__(self) -> dict[str, Any]:  # type: ignore[override]
        """
        Returns the attributes of the module, by which ``unittest.mock`` tells how
        to restore one that it replaced.

        :return: The attributes, by their names.
        :rtype: dict[str, Any]
        """
        return self._load().__dict__

    def __getattr__(self, name: str) -> Any:
        """
        Returns an attribute of the module.

        :param name: The name of the attribute.
        :type name: str
        :return: The attribute.
        :rtype: Any
        """
        return getattr(self._load(), name)

    def __setattr__(self, name: str, value: Any) -> None:
        """
        Sets an attribute of the module.

        :param name: The name of the attribute.
        :type name: str
        :param value: The value of the attribute.
        :type value: Any
        :return: None
        :rtype: None
        """
        setattr(self._load(), name, value)

    def __delattr__(self, name: str) -> None:
        """
        Deletes an attribute of the module.

        :param name: The name of the attribute.
        :type name: str
        :return: None
        :rtype: None
        """
        delattr(self._load(), name)

    def __dir__(self) -> list[str]:
        """
        Returns the names of the attributes of the module.

        :return: The names.
        :rtype: list[str]
        """
        return dir(self._load())

    def __repr__(self) -> str:
        """
        Returns the representation of the object, without importing the module.

        :return: The representation.
        :rtype: str
        """
        return f"<{type(self).__name__} {self._module_name!r}>"
