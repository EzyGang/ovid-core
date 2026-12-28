from abc import abstractmethod
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Annotated, Literal, Protocol

from pydantic import Field

from ovid_core.models import BaseModel


type PromptCacheSupport = Literal['anthropic', 'bedrock', 'openrouter', 'openai']
type NativeCompactionSupport = Literal['anthropic', 'openai', 'openai_stateless']


class ModelRuntime(Protocol):
    @property
    @abstractmethod
    def model_name(self) -> str: ...


class ModelCapabilities(BaseModel):
    """`prompt_cache` and `native_compaction` name the settings that the model takes. `None` means that it takes none.

    `create_prompt_cache_capability` and `create_native_compaction_config` turn these names into capabilities.
    """

    tools: bool
    json_schema_output: bool
    json_object_output: bool
    image_output: bool
    thinking: bool
    input_token_counting: bool = False
    native_web_search: bool = False
    native_web_fetch: bool = False
    image_input: bool = True
    prompt_cache: PromptCacheSupport | None = None
    native_compaction: NativeCompactionSupport | None = None


class KnownModel(BaseModel):
    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)


class ModelHandle:
    def __init__(
        self,
        *,
        model_id: str,
        model_name: str,
        capabilities: ModelCapabilities,
        runtime: ModelRuntime,
        context_window: int | None = None,
        resolve: Callable[[], Awaitable[ModelRuntime]] | None = None,
    ) -> None:
        if context_window is not None and context_window <= 0:
            raise ValueError('model context window must be positive')
        self.model_id = model_id
        self.model_name = model_name
        self.capabilities = capabilities
        self.context_window = context_window
        self._runtime = runtime
        self.resolve = resolve

    def __repr__(self) -> str:
        return f'ModelHandle(model_id={self.model_id!r}, model_name={self.model_name!r})'

    @property
    def runtime(self) -> ModelRuntime:
        return self._runtime


class ModelRef(BaseModel):
    kind: Literal['model'] = 'model'
    name: str = Field(min_length=1)


class ModelRouteRef(BaseModel):
    kind: Literal['route'] = 'route'
    name: str = Field(min_length=1)


class CandidateModelSelector(BaseModel):
    kind: Literal['candidates'] = 'candidates'
    models: tuple[ModelRef, ...] = Field(min_length=1)


type ModelSelector = Annotated[ModelRef | ModelRouteRef | CandidateModelSelector, Field(discriminator='kind')]


@dataclass(frozen=True, slots=True)
class ResolvedModel:
    handle: ModelHandle
    provider: str
    model: str
    requested: ModelSelector
    selected_model: str
    fallback_order: tuple[str, ...]
    explanation: str
