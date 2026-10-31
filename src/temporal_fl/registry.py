"""Select components by name; a component's keyword-only arguments are its config settings."""

from __future__ import annotations

import inspect
from typing import Any, Callable


class ConfigError(ValueError):
    """An experiment configuration is invalid."""


class Registry:
    """Map names to components and check their settings before anything runs.

    Keyword-only arguments may not have defaults, so every setting has to be
    written in a YAML file rather than inherited from Python.
    """

    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._items: dict[str, Callable[..., Any]] = {}

    def register(self, name: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def decorator(target: Callable[..., Any]) -> Callable[..., Any]:
            if name in self._items:
                raise ValueError(f"{self.kind} {name!r} is already registered")
            defaulted = [p.name for p in _settings(target) if p.default is not p.empty]
            if defaulted:
                raise ValueError(
                    f"{self.kind} {name!r} has defaults for {defaulted}; settings belong in YAML"
                )
            self._items[name] = target
            return target

        return decorator

    def names(self) -> list[str]:
        return sorted(self._items)

    def unregister(self, name: str) -> None:
        del self._items[name]

    def check(self, name: str, params: dict[str, Any]) -> None:
        """Raise ConfigError unless the name exists and params match its settings exactly."""
        if name not in self._items:
            raise ConfigError(f"unknown {self.kind} {name!r}; available: {self.names()}")
        expected = {p.name for p in _settings(self._items[name])}
        unknown = sorted(set(params) - expected)
        missing = sorted(expected - set(params))
        if unknown or missing:
            raise ConfigError(
                f"{self.kind} {name!r}: unknown settings {unknown}, missing settings {missing}"
            )

    def build(self, name: str, params: dict[str, Any], *context: Any) -> Any:
        self.check(name, params)
        return self._items[name](*context, **params)


def _settings(target: Callable[..., Any]) -> list[inspect.Parameter]:
    parameters = inspect.signature(target).parameters.values()
    return [p for p in parameters if p.kind is p.KEYWORD_ONLY]


ATTACKS = Registry("attack")
DEFENCES = Registry("defence")
DATASETS = Registry("dataset")
PARTITIONS = Registry("partition")
MODELS = Registry("model")
