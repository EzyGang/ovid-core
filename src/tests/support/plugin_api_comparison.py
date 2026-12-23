from collections.abc import Iterator

from tests.support.plugin_api_description import ApiName, ApiParameter, PluginApi


def find_breaks(released: PluginApi, current: PluginApi) -> list[str]:
    """Return one line for each change that can break a plugin for the released API."""
    breaks: list[str] = []
    for module, names in released.modules.items():
        for name, old in names.items():
            path = f'{module}.{name}'
            new = current.modules.get(module, {}).get(name)
            breaks.extend([f'{path} is missing'] if new is None else _compare_names(path, old, new))

    return breaks


def _compare_names(path: str, old: ApiName, new: ApiName) -> Iterator[str]:
    yield from _compare_values(path, old.values, new.values)
    yield from (f'{path}.{member} is newly abstract' for member in new.abstract if member not in old.abstract)
    yield from _compare_fields(path, old, new)

    for method, parameters in old.methods.items():
        if method not in new.methods:
            yield f'{path}.{method}() is missing'
            continue
        # Ovid Core never calls the constructor of a plugin class.
        overridable = old.implemented_by_plugins and method != '__init__'
        yield from _compare_parameters(f'{path}.{method}()', parameters, new.methods[method], overridable=overridable)

    if old.runtime_checkable:
        added = (new.fields.keys() | new.methods.keys()) - old.fields.keys() - old.methods.keys() - set(new.abstract)
        yield from (f'{path}.{member} is a new member of a runtime-checkable protocol' for member in sorted(added))


def _compare_values(path: str, old: tuple[str, ...], new: tuple[str, ...]) -> Iterator[str]:
    yield from (f'{path} no longer has the value {value!r}' for value in old if value not in new)


def _compare_fields(path: str, old: ApiName, new: ApiName) -> Iterator[str]:
    for name, field in old.fields.items():
        if name not in new.fields:
            yield f'{path}.{name} is missing'
        elif field.values and new.fields[name].values:
            yield from _compare_values(f'{path}.{name}', field.values, new.fields[name].values)

    for name, field in new.fields.items():
        if field.required and (name not in old.fields or not old.fields[name].required):
            yield f'{path}.{name} is newly required'


def _compare_parameters(
    path: str, old: tuple[ApiParameter, ...], new: tuple[ApiParameter, ...], *, overridable: bool
) -> Iterator[str]:
    released = {parameter.name: parameter for parameter in old}
    current = {parameter.name: parameter for parameter in new}
    for name, parameter in released.items():
        if name not in current:
            yield f'{path} no longer has the parameter {name!r}'
        elif current[name].kind != parameter.kind:
            yield f'{path} has another kind of parameter {name!r}: {current[name].kind}'

    for name, parameter in current.items():
        if name not in released and overridable:
            yield f'{path} has the new parameter {name!r}, which the method of an old plugin does not accept'
        elif parameter.required and (name not in released or not released[name].required):
            yield f'{path} newly requires the parameter {name!r}'

    positional = [parameter.name for parameter in old if parameter.kind.startswith('POSITIONAL')]
    if released.keys() <= current.keys() and list(current)[: len(positional)] != positional:
        yield f'{path} has another order of positional parameters'
