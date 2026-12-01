import asyncio
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Self

from pydantic import Field, model_validator

from ovid_core.capabilities.base import BaseCapability, CapabilityContributions
from ovid_core.models import BaseModel
from ovid_core.read.errors import ResourceReadError
from ovid_core.read.models import Resource, ResourceRequest, ResourceSpec
from ovid_core.tools.base import ToolExecutionContext


_SKILL_NAME = re.compile(r'[a-z0-9]+(?:-[a-z0-9]+)*')


class SkillLibraryConfig(BaseModel):
    """Configures trusted skill libraries from highest to lowest precedence."""

    directories: tuple[Path, ...] = Field(min_length=1)
    include: tuple[str, ...] | None = None
    exclude: tuple[str, ...] | None = None

    @model_validator(mode='after')
    def select_one_filter(self) -> Self:
        if self.include is not None and self.exclude is not None:
            raise ValueError('skill include and exclude selections cannot be combined')

        return self


@dataclass(frozen=True, slots=True)
class SkillSchemeHandler:
    """Read `skill://<name>` as the `SKILL.md` text of a selected skill, and `skill://<name>/<path>` in its folder."""

    config: SkillLibraryConfig
    id: str = 'skill'
    scheme: str = 'skill'
    spec: ResourceSpec = ResourceSpec(backing='virtual', selectors='lines', immutable=True)

    def prompt_doc(self) -> str:
        return (
            'reads the `SKILL.md` file of the Agent Skill `<name>`. `skill://<name>/<path>` reads a file in its folder.'
        )

    async def resolve(self, url: str, request: ResourceRequest, context: ToolExecutionContext[Any]) -> Resource:
        del request, context
        name, _, path = url.split('://', 1)[1].partition('/')

        return await asyncio.to_thread(self._read, name, path or 'SKILL.md')

    def _read(self, name: str, path: str) -> Resource:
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
        try:
            text = target.read_text(encoding='utf-8')
        except FileNotFoundError, IsADirectoryError:
            raise ResourceReadError('not_found', f'The Agent Skill `{name}` has no file `{path}`') from None
        except UnicodeDecodeError:
            raise ResourceReadError('unsupported', f'The file `{path}` is not UTF-8 text') from None

        return Resource(text=text, content_type='text/markdown' if target.suffix == '.md' else 'text/plain')


@dataclass(frozen=True, slots=True, kw_only=True)
class SkillsCapability[Deps](BaseCapability[Deps]):
    description: None = field(default=None, init=False)
    defer_loading: bool = field(default=True, init=False)
    config: SkillLibraryConfig
    contributions: CapabilityContributions[Deps] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        contributions = CapabilityContributions[Deps](resource_schemes=(SkillSchemeHandler(self.config),))
        object.__setattr__(self, 'contributions', contributions)
