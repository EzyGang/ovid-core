"""Describe the plugin API v1. Run this module to store the description of the installed `ovid-core` release."""

from annotationlib import Format, get_annotations
from collections.abc import Iterable
from dataclasses import MISSING, fields, is_dataclass
from enum import Enum
from importlib import import_module
from importlib.metadata import version
from inspect import Parameter, signature
from pathlib import Path
from types import FunctionType
from typing import Any, Literal, TypeAliasType, get_args, get_origin, is_protocol

from pydantic import BaseModel

from tests.support.plugin_api import IMPLEMENTED_BY_PLUGINS, MEMBERS_OUTSIDE_API, PLUGIN_API_V1


RELEASED_API_PATH = Path(__file__).parents[1] / 'plugin_api_v1.json'


class ApiField(BaseModel):
    required: bool
    values: tuple[str, ...] = ()


class ApiParameter(BaseModel):
    name: str
    kind: str
    required: bool


class ApiName(BaseModel):
    implemented_by_plugins: bool = False
    runtime_checkable: bool = False
    values: tuple[str, ...] = ()
    abstract: tuple[str, ...] = ()
    fields: dict[str, ApiField] = {}
    methods: dict[str, tuple[ApiParameter, ...]] = {}


class PluginApi(BaseModel):
    release: str
    modules: dict[str, dict[str, ApiName]]


def describe_plugin_api() -> PluginApi:
    modules = {module: vars(import_module(module)) for module in PLUGIN_API_V1}

    return PluginApi(
        release=version('ovid-core'),
        modules={
            module: {
                name: describe_name(
                    modules[module][name],
                    implemented_by_plugins=name in IMPLEMENTED_BY_PLUGINS,
                    outside_api=MEMBERS_OUTSIDE_API.get(name, frozenset()),
                )
                for name in names
                if name in modules[module]
            }
            for module, names in PLUGIN_API_V1.items()
        },
    )


def describe_name(
    target: object,
    *,
    implemented_by_plugins: bool = False,
    outside_api: frozenset[str] = frozenset(),
) -> ApiName:
    if isinstance(target, TypeAliasType):
        return ApiName(values=_list_values(get_args(target.__value__)))
    if not isinstance(target, type):
        return ApiName(values=(repr(target),))
    if issubclass(target, Enum):
        return ApiName(values=tuple(target.__members__))

    package = target.__module__.partition('.')[0]
    bases = [base for base in reversed(target.__mro__) if base.__module__.partition('.')[0] == package]
    abstract = getattr(target, '__abstractmethods__', frozenset())
    described_fields = _describe_fields(target, bases)
    methods = _describe_methods(target, bases, abstract)

    return ApiName(
        implemented_by_plugins=implemented_by_plugins,
        runtime_checkable=getattr(target, '_is_runtime_protocol', False),
        abstract=tuple(sorted(abstract - outside_api)),
        fields={
            name: described_fields[name]
            for name in sorted(described_fields.keys() - outside_api)
            if not name.startswith('_')
        },
        methods={name: methods[name] for name in sorted(methods.keys() - outside_api)},
    )


def _list_values(values: Iterable[Any]) -> tuple[str, ...]:
    return tuple(value.__name__ if isinstance(value, type) else str(value) for value in values)


def _describe_fields(target: type[Any], bases: Iterable[type[Any]]) -> dict[str, ApiField]:
    unannotated = {
        name
        for base in bases
        for name in (
            *vars(base).get('__static_attributes__', ()),
            *(name for name, member in vars(base).items() if isinstance(member, property)),
        )
    }
    annotations, required = _read_annotations(target, bases)

    return {name: ApiField(required=False) for name in unannotated} | {
        name: ApiField(
            required=name in required,
            values=_list_values(get_args(annotation)) if get_origin(annotation) is Literal else (),
        )
        for name, annotation in annotations.items()
    }


def _read_annotations(target: type[Any], bases: Iterable[type[Any]]) -> tuple[dict[str, Any], set[str]]:
    if issubclass(target, BaseModel):
        model_fields = target.model_fields
        return (
            {name: field.annotation for name, field in model_fields.items()},
            {name for name, field in model_fields.items() if field.is_required()},
        )
    if is_dataclass(target):
        return (
            {field.name: field.type for field in fields(target)},
            {
                field.name
                for field in fields(target)
                if field.init and field.default is MISSING and field.default_factory is MISSING
            },
        )

    annotations = {
        name: annotation
        for base in bases
        for name, annotation in get_annotations(base, format=Format.FORWARDREF).items()
    }
    return annotations, {name for name in annotations if not hasattr(target, name)}


def _describe_methods(
    target: type[Any], bases: Iterable[type[Any]], abstract: frozenset[str]
) -> dict[str, tuple[ApiParameter, ...]]:
    members = {
        name: member
        for base in bases
        for name, member in vars(base).items()
        if isinstance(member, FunctionType | classmethod | staticmethod)
    }
    methods = {
        name: _describe_parameters(member)
        for name, member in members.items()
        if not name.startswith('_') or name in abstract
    }
    if issubclass(target, BaseModel):
        # Pydantic calls the validators, so their names are not an API.
        decorators = target.__pydantic_decorators__
        validators = decorators.field_validators.keys() | decorators.model_validators.keys()
        return {name: parameters for name, parameters in methods.items() if name not in validators}
    if is_dataclass(target) or is_protocol(target):
        return methods

    return methods | {'__init__': _describe_parameters(members['__init__']) if '__init__' in members else ()}


def _describe_parameters(
    member: FunctionType | classmethod[Any, ..., Any] | staticmethod[..., Any],
) -> tuple[ApiParameter, ...]:
    function = member if isinstance(member, FunctionType) else member.__func__
    parameters = tuple(signature(function, annotation_format=Format.FORWARDREF).parameters.values())
    variadic = (Parameter.VAR_POSITIONAL, Parameter.VAR_KEYWORD)

    return tuple(
        ApiParameter(
            name=parameter.name,
            kind=parameter.kind.name,
            required=parameter.default is Parameter.empty and parameter.kind not in variadic,
        )
        for parameter in (parameters if isinstance(member, staticmethod) else parameters[1:])
    )


if __name__ == '__main__':
    content = describe_plugin_api().model_dump_json(indent=2, exclude_defaults=True)
    RELEASED_API_PATH.write_text(f'{content}\n', encoding='utf-8', newline='\n')
