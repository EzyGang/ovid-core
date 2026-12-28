from collections.abc import Awaitable, Callable

from ovid_core.runtime.context import RunContext
from ovid_core.runtime.identifiers import RunId


class PerRunInstructions[Deps]:
    """An instruction source that calls `source` once for each run, so that all requests of a run get the same text.

    Concurrent runs can share one instance. It keeps the texts of the `max_runs` runs that asked last.
    """

    def __init__(
        self, source: Callable[[RunContext[Deps]], str | None | Awaitable[str | None]], *, max_runs: int = 32
    ) -> None:
        self._source = source
        self._max_runs = max_runs
        self._texts: dict[RunId, str | None] = {}

    async def __call__(self, context: RunContext[Deps]) -> str | None:
        if context.run_id in self._texts:
            text = self._texts.pop(context.run_id)
        else:
            result = self._source(context)
            text = await result if isinstance(result, Awaitable) else result

        self._texts[context.run_id] = text
        if len(self._texts) > self._max_runs:
            del self._texts[next(iter(self._texts))]

        return text
