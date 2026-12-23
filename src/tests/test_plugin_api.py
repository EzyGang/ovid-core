import re
from abc import ABC, abstractmethod
from enum import Enum
from pathlib import Path
from typing import Any, Literal, Protocol, TypeAliasType, runtime_checkable

import pytest

from ovid_core.models import BaseModel
from tests.support.plugin_api import MEMBERS_OUTSIDE_API, PLUGIN_API_V1
from tests.support.plugin_api_comparison import find_breaks
from tests.support.plugin_api_description import RELEASED_API_PATH, PluginApi, describe_name, describe_plugin_api


class Call(BaseModel):
    name: str
    limit: int | None = None
    mode: Literal['json', 'text'] = 'json'


class CallWithoutLimit(BaseModel):
    name: str
    mode: Literal['json', 'text'] = 'json'


class CallWithOptionalField(Call):
    source: str = 'model'


class CallWithRequiredField(Call):
    source: str


class CallWithRequiredLimit(Call):
    limit: int | None


class CallWithoutTextMode(Call):
    mode: Literal['json'] = 'json'


class Source:
    def __init__(self, *, name: str) -> None:
        self.name = name

    def read(self, size: int, offset: int = 0) -> None: ...


class SourceWithoutName:
    def __init__(self, *, name: str) -> None: ...

    def read(self, size: int, offset: int = 0) -> None: ...


class Reader:
    def read(self, size: int, offset: int = 0) -> None: ...


class ReaderWithoutRead: ...


class ReaderWithOptionalParameter:
    def read(self, size: int, offset: int = 0, *, strict: bool = False) -> None: ...


class ReaderWithRequiredParameter:
    def read(self, size: int, offset: int = 0, *, strict: bool) -> None: ...


class ReaderWithoutOffset:
    def read(self, size: int) -> None: ...


class ReaderWithKeywordOffset:
    def read(self, size: int, *, offset: int = 0) -> None: ...


class ReaderWithParameterFirst:
    def read(self, strict: bool = False, size: int = 0, offset: int = 0) -> None: ...


class Handler(ABC):
    @abstractmethod
    def render(self, text: str) -> str: ...


class HandlerWithAbstractMethod(Handler):
    @abstractmethod
    def close(self) -> None: ...


class HandlerWithMethod(Handler):
    def close(self) -> None: ...


class HandlerWithParameter(ABC):
    @abstractmethod
    def render(self, text: str, width: int = 80) -> str: ...


@runtime_checkable
class Plugin(Protocol):
    def register(self) -> None: ...


@runtime_checkable
class PluginWithMember(Protocol):
    def register(self) -> None: ...

    def close(self) -> None: ...


class Mode(Enum):
    JSON = 1
    TEXT = 2


class ModeWithoutText(Enum):
    JSON = 1


type Kind = Literal['read', 'write']
type KindWithoutWrite = Literal['read']


@pytest.mark.parametrize(
    ('released', 'current', 'expected'),
    [
        (Call, CallWithoutLimit, ['acme.Name.limit is missing']),
        (Call, CallWithOptionalField, []),
        (Call, CallWithRequiredField, ['acme.Name.source is newly required']),
        (Call, CallWithRequiredLimit, ['acme.Name.limit is newly required']),
        (Call, CallWithoutTextMode, ["acme.Name.mode no longer has the value 'text'"]),
        (Source, SourceWithoutName, ['acme.Name.name is missing']),
        (Reader, ReaderWithoutRead, ['acme.Name.read() is missing']),
        (Reader, ReaderWithOptionalParameter, []),
        (Reader, ReaderWithRequiredParameter, ["acme.Name.read() newly requires the parameter 'strict'"]),
        (Reader, ReaderWithoutOffset, ["acme.Name.read() no longer has the parameter 'offset'"]),
        (Reader, ReaderWithKeywordOffset, ["acme.Name.read() has another kind of parameter 'offset': KEYWORD_ONLY"]),
        (Reader, ReaderWithParameterFirst, ['acme.Name.read() has another order of positional parameters']),
        (Plugin, PluginWithMember, ['acme.Name.close is a new member of a runtime-checkable protocol']),
        (Mode, ModeWithoutText, ["acme.Name no longer has the value 'TEXT'"]),
        (Kind, KindWithoutWrite, ["acme.Name no longer has the value 'write'"]),
    ],
)
def test_comparison_names_each_break(
    released: type[Any] | TypeAliasType, current: type[Any] | TypeAliasType, expected: list[str]
) -> None:
    assert find_breaks(build_api(released), build_api(current)) == expected


@pytest.mark.parametrize(
    ('current', 'expected'),
    [
        (HandlerWithAbstractMethod, ['acme.Name.close is newly abstract']),
        (HandlerWithMethod, []),
        (
            HandlerWithParameter,
            ["acme.Name.render() has the new parameter 'width', which the method of an old plugin does not accept"],
        ),
    ],
)
def test_comparison_protects_the_classes_that_a_plugin_implements(current: type[Any], expected: list[str]) -> None:
    released = build_api(Handler, implemented_by_plugins=True)

    assert find_breaks(released, build_api(current, implemented_by_plugins=True)) == expected


def test_comparison_reports_a_missing_name_and_accepts_a_new_name() -> None:
    empty = PluginApi(release='1.0.0', modules={'acme': {}})

    assert find_breaks(build_api(Call), empty) == ['acme.Name is missing']
    assert find_breaks(empty, build_api(Call)) == []


def test_code_keeps_the_released_plugin_api() -> None:
    released = PluginApi.model_validate_json(RELEASED_API_PATH.read_text(encoding='utf-8'))

    breaks = find_breaks(released, describe_plugin_api())

    assert not breaks, '\n'.join(
        (
            f'These changes break plugins for ovid-core {released.release}:',
            *breaks,
            'Keep each member as released, or add the entry point group ovid_core.plugins.v2 for the break.',
        )
    )


def test_docs_list_the_names_of_the_plugin_api() -> None:
    page = Path(__file__).parents[2] / 'docs' / 'content' / 'api' / 'plugins.md'
    section = page.read_text(encoding='utf-8').partition('\n## Plugin API v1\n')[2].partition('\n## ')[0]
    rows = {
        first: set(re.findall(r'`(\w+)`', names))
        for first, names in re.findall(r'^\| `([\w.]+)` \| (.+) \|$', section, flags=re.MULTILINE)
    }

    assert rows == {name: set(members) for name, members in (PLUGIN_API_V1 | MEMBERS_OUTSIDE_API).items()}
    assert {module: set(names) for module, names in describe_plugin_api().modules.items()} == {
        module: set(names) for module, names in PLUGIN_API_V1.items()
    }


def build_api(target: type[Any] | TypeAliasType, *, implemented_by_plugins: bool = False) -> PluginApi:
    described = describe_name(target, implemented_by_plugins=implemented_by_plugins)

    return PluginApi(release='1.0.0', modules={'acme': {'Name': described}})
