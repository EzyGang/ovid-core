import asyncio
import os
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path
from typing import Any, Literal, Self

from pydantic import Field, model_validator

from ovid_core.capabilities.base import BaseCapability, CapabilityContributions
from ovid_core.models import BaseModel
from ovid_core.read.errors import ResourceReadError
from ovid_core.read.models import Resource, ResourceLimits, ResourceRequest, ResourceSpec
from ovid_core.tools.base import ToolExecutionContext


_SKILL_NAME = re.compile(r'[a-z0-9]+(?:-[a-z0-9]+)*')


class SkillLibraryConfig(BaseModel):
    """Configures trusted skill libraries from highest to lowest precedence.

    With `missing_directories='skip'`, a run ignores a directory that does not exist, so a usual place such as
    `.agents/skills` needs no check. The default fails the run.
    """

    directories: tuple[Path, ...] = Field(min_length=1)
    include: tuple[str, ...] | None = None
    exclude: tuple[str, ...] | None = None
    missing_directories: Literal['error', 'skip'] = 'error'

    @model_validator(mode='after')
    def select_one_filter(self) -> Self:
        if self.include is not None and self.exclude is not None:
            raise ValueError('skill include and exclude selections cannot be combined')

        return self


@dataclass(frozen=True, slots=True)
class SkillSchemeHandler:
    """Read `skill://<name>` as the `SKILL.md` text of a selected skill with a list of the other files in its folder.

    `skill://<name>/<path>` reads one file in the folder.
    """

    config: SkillLibraryConfig
    id: str = 'skill'
    scheme: str = 'skill'
    spec: ResourceSpec = ResourceSpec(backing='virtual', selectors='lines', immutable=True)

    def get_prompt_doc(self) -> str:
        return (
            'reads the `SKILL.md` file of the Agent Skill `<name>` and lists the other files in its folder. '
            '`skill://<name>/<path>` reads one of these files.'
        )

    async def resolve(
        self, url: str, request: ResourceRequest, limits: ResourceLimits, context: ToolExecutionContext[Any]
    ) -> Resource:
        del request, limits, context
        name, _, path = url.split('://', 1)[1].partition('/')

        return await asyncio.to_thread(self._read, name, path)

    def _read(self, name: str, requested: str) -> Resource:
        path = requested or 'SKILL.md'
        config = self.config
        if config.include is not None:
            selected = name in config.include
        else:
            selected = name not in (config.exclude or ())
        folders = (directory / name for directory in config.directories if selected and _SKILL_NAME.fullmatch(name))
        folder = next((folder for folder in folders if (folder / 'SKILL.md').is_file()), None)
        if folder is None:
            raise ResourceReadError('not_found', f'No selected Agent Skill has the name `{name}`')

        target = (folder / path).resolve()
        if not target.is_relative_to(folder.resolve()):
            raise ResourceReadError('denied', f'The path `{path}` is outside the folder of the Agent Skill `{name}`')
        if not target.is_file():
            raise ResourceReadError('not_found', f'The Agent Skill `{name}` has no file `{path}`')
        try:
            text = target.read_text(encoding='utf-8')
        except UnicodeDecodeError:
            raise ResourceReadError('unsupported', f'The file `{path}` is not UTF-8 text') from None

        if requested:
            return Resource(text=text, content_type='text/markdown' if target.suffix == '.md' else 'text/plain')

        listing = _list_other_files(name, folder.resolve())
        separator = '' if text.endswith('\n') or not listing else '\n'
        return Resource(text=f'{text}{separator}{listing}', content_type='text/markdown')


def _list_other_files(name: str, root: Path) -> str:
    """List at most 50 other regular files of a skill folder, and stop the walk after the 51st file."""
    cap = 50
    found = list(islice(_find_other_files(root), cap + 1))
    if not found:
        return ''

    lines = [f'\nOther files in this skill folder. Read one with `skill://{name}/<path>`:']
    lines.extend(f'- {path}' for path in sorted(found[:cap]))
    if len(found) > cap:
        lines.append(f'The folder has more than {cap} other files.')

    return '\n'.join((*lines, ''))


def _find_other_files(root: Path) -> Iterator[str]:
    for current, directories, files in os.walk(root):
        directories.sort()
        for file in sorted(files):
            path = Path(current) / file
            if path != root / 'SKILL.md' and path.is_file() and path.resolve().is_relative_to(root):
                yield path.relative_to(root).as_posix()


@dataclass(frozen=True, slots=True, kw_only=True)
class SkillsCapability[Deps](BaseCapability[Deps]):
    description: None = field(default=None, init=False)
    defer_loading: bool = field(default=True, init=False)
    config: SkillLibraryConfig
    contributions: CapabilityContributions[Deps] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        contributions = CapabilityContributions[Deps](resource_schemes=(SkillSchemeHandler(self.config),))
        object.__setattr__(self, 'contributions', contributions)
