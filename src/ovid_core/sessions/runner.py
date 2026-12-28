import asyncio
import logging
from collections.abc import Awaitable, Callable, Sequence

from ovid_core.errors import SessionHookError, SessionHookPhase
from ovid_core.sessions.hooks import (
    BaseSessionHook,
    CompactionDecision,
    CompactionRequest,
    ForkDecision,
    ForkRequest,
    RunEnd,
    SessionContext,
    SessionShutdownReason,
)


_logger = logging.getLogger(__name__)


class SessionHookRunner:
    """Run session hooks in registration order with a time limit for each hook call."""

    def __init__(self, hooks: Sequence[BaseSessionHook], *, timeout_seconds: float) -> None:
        self._hooks = tuple(hooks)
        self._timeout_seconds = timeout_seconds

    async def handle_session_start(self, context: SessionContext) -> None:
        for hook in self._hooks:
            await self._notify(hook, 'on_session_start', hook.handle_session_start(context))

    async def handle_session_shutdown(self, context: SessionContext, reason: SessionShutdownReason) -> None:
        for hook in reversed(self._hooks):
            await self._notify(hook, 'on_session_shutdown', hook.handle_session_shutdown(context, reason))

    async def handle_run_end(self, context: SessionContext, end: RunEnd) -> None:
        for hook in self._hooks:
            limited = hook.run_end_has_time_limit
            await self._notify(hook, 'on_run_end', hook.handle_run_end(context, end), limited=limited)

    async def fork[Result](
        self,
        context: SessionContext,
        request: ForkRequest,
        *,
        fork: Callable[[ForkRequest], Awaitable[Result]],
    ) -> Result | ForkDecision:
        for hook in self._hooks:
            decision = await self._decide(hook, 'before_fork', hook.handle_before_fork(context, request))
            if decision is not None and decision.cancel:
                return decision

        return await fork(request)

    async def compact[Result](
        self,
        context: SessionContext,
        request: CompactionRequest,
        *,
        compact: Callable[[CompactionRequest], Awaitable[Result]],
    ) -> Result | CompactionDecision:
        for hook in self._hooks:
            decision = await self._decide(hook, 'before_compact', hook.handle_before_compact(context, request))
            if decision is None:
                continue
            if decision.cancel:
                return decision
            request = CompactionRequest(
                history=request.history if decision.history is None else decision.history,
                instructions=request.instructions if decision.instructions is None else decision.instructions,
            )

        try:
            result = await compact(request)
        except Exception as error:
            for hook in self._hooks:
                await self._notify(hook, 'on_compact_failed', hook.handle_compact_failed(context, request, error))
            raise

        for hook in self._hooks:
            await self._notify(hook, 'after_compact', hook.handle_after_compact(context, request))
        return result

    async def _notify(self, hook: BaseSessionHook, phase: str, call: Awaitable[None], *, limited: bool = True) -> None:
        try:
            async with asyncio.timeout(self._timeout_seconds if limited else None):
                await call
        except Exception:
            _logger.exception('Session hook %s failed during %s', type(hook).__qualname__, phase)

    async def _decide[Decision](
        self, hook: BaseSessionHook, phase: SessionHookPhase, call: Awaitable[Decision]
    ) -> Decision:
        try:
            async with asyncio.timeout(self._timeout_seconds):
                return await call
        except Exception as error:
            raise SessionHookError(hook=type(hook).__qualname__, phase=phase) from error
