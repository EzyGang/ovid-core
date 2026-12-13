import asyncio

import pytest

from ovid_core.errors import SessionHookError
from ovid_core.messages import AgentMessage
from ovid_core.runtime import EntryId
from ovid_core.sessions import (
    BaseSessionHook,
    CompactionDecision,
    CompactionRequest,
    ForkDecision,
    ForkRequest,
    SessionContext,
    SessionHookRunner,
)
from tests.support.session_consumer import RecordingSessionHook, build_prompt, build_session_context


class SlowSessionHook(BaseSessionHook):
    async def handle_session_start(self, context: SessionContext) -> None:
        await asyncio.sleep(1)

    async def handle_before_compact(
        self, context: SessionContext, request: CompactionRequest
    ) -> CompactionDecision | None:
        await asyncio.sleep(1)
        return None


class Compactor:
    def __init__(self, *, failure: Exception | None = None) -> None:
        self.requests: list[CompactionRequest] = []
        self.failure = failure

    async def __call__(self, request: CompactionRequest) -> tuple[AgentMessage, ...]:
        self.requests.append(request)
        if self.failure is not None:
            raise self.failure
        return (build_prompt('summary'), *request.history[-1:])


async def test_default_hook_observes_every_phase_and_changes_nothing() -> None:
    runner = SessionHookRunner((BaseSessionHook(),), timeout_seconds=1)
    history = (build_prompt('one'),)
    context = build_session_context(*history)

    async def fork(request: ForkRequest) -> ForkRequest:
        return request

    await runner.handle_session_start(context)
    forked = await runner.fork(context, ForkRequest(entry_id=None, mode='branch'), fork=fork)
    compacted = await runner.compact(context, CompactionRequest(history=history), compact=Compactor())
    with pytest.raises(RuntimeError, match='summary failed'):
        await runner.compact(
            context, CompactionRequest(history=history), compact=Compactor(failure=RuntimeError('summary failed'))
        )
    await runner.handle_session_shutdown(context, 'server_close')

    assert (forked, compacted) == (
        ForkRequest(entry_id=None, mode='branch'),
        (build_prompt('summary'), build_prompt('one')),
    )


async def test_first_cancel_wins_and_leaves_history_unchanged_without_after_compact() -> None:
    events: list[str] = []
    cancel = CompactionDecision(cancel=True)
    hooks = (
        RecordingSessionHook('a', events),
        RecordingSessionHook('b', events, compaction=cancel),
        RecordingSessionHook('c', events),
    )
    history = (build_prompt('one'), build_prompt('two'))
    compactor = Compactor()

    result = await SessionHookRunner(hooks, timeout_seconds=1).compact(
        build_session_context(*history), CompactionRequest(history=history), compact=compactor
    )

    assert result is cancel
    assert compactor.requests == []
    assert events == ['a:before_compact:one,two|None', 'b:before_compact:one,two|None']


async def test_history_and_instruction_overrides_reach_later_hooks_and_the_compaction() -> None:
    events: list[str] = []
    override = (build_prompt('kept'), build_prompt('last'))
    hooks = (
        RecordingSessionHook('a', events, compaction=CompactionDecision(history=override)),
        RecordingSessionHook('b', events, compaction=CompactionDecision(instructions='Keep the plan.')),
        RecordingSessionHook('c', events),
    )
    history = (build_prompt('one'), build_prompt('two'), build_prompt('three'))
    compactor = Compactor()

    result = await SessionHookRunner(hooks, timeout_seconds=1).compact(
        build_session_context(*history), CompactionRequest(history=history, instructions='Be brief.'), compact=compactor
    )

    assert result == (build_prompt('summary'), build_prompt('last'))
    assert compactor.requests == [CompactionRequest(history=override, instructions='Keep the plan.')]
    assert events == [
        'a:before_compact:one,two,three|Be brief.',
        'b:before_compact:kept,last|Be brief.',
        'c:before_compact:kept,last|Keep the plan.',
        'a:after_compact:kept,last|Keep the plan.',
        'b:after_compact:kept,last|Keep the plan.',
        'c:after_compact:kept,last|Keep the plan.',
    ]


async def test_after_compact_failure_is_logged_and_does_not_fail_the_compaction(
    caplog: pytest.LogCaptureFixture,
) -> None:
    events: list[str] = []
    hooks = (RecordingSessionHook('a', events, failing=frozenset({'after_compact'})), RecordingSessionHook('b', events))
    history = (build_prompt('one'), build_prompt('two'))

    result = await SessionHookRunner(hooks, timeout_seconds=1).compact(
        build_session_context(*history), CompactionRequest(history=history), compact=Compactor()
    )

    assert result == (build_prompt('summary'), build_prompt('two'))
    assert events[-2:] == ['a:after_compact:one,two|None', 'b:after_compact:one,two|None']
    assert 'Session hook RecordingSessionHook failed during after_compact' in caplog.text


async def test_compaction_failure_notifies_hooks_and_raises_the_original_error() -> None:
    events: list[str] = []
    hooks = (RecordingSessionHook('a', events), RecordingSessionHook('b', events))
    history = (build_prompt('one'),)
    failure = RuntimeError('summary failed')

    with pytest.raises(RuntimeError) as error:
        await SessionHookRunner(hooks, timeout_seconds=1).compact(
            build_session_context(*history), CompactionRequest(history=history), compact=Compactor(failure=failure)
        )

    assert error.value is failure
    assert events[-2:] == ['a:compact_failed:summary failed', 'b:compact_failed:summary failed']


async def test_before_compact_failure_fails_closed_without_compaction() -> None:
    events: list[str] = []
    hooks = (
        RecordingSessionHook('a', events, failing=frozenset({'before_compact'})),
        RecordingSessionHook('b', events),
    )
    history = (build_prompt('one'),)
    compactor = Compactor()

    with pytest.raises(
        SessionHookError, match='Session hook RecordingSessionHook failed during before_compact'
    ) as error:
        await SessionHookRunner(hooks, timeout_seconds=1).compact(
            build_session_context(*history), CompactionRequest(history=history), compact=compactor
        )

    assert (error.value.hook, error.value.phase) == ('RecordingSessionHook', 'before_compact')
    assert isinstance(error.value.__cause__, RuntimeError)
    assert compactor.requests == []
    assert events == ['a:before_compact:one|None']


async def test_slow_hook_times_out_closed_for_a_gate_and_isolated_for_a_notification() -> None:
    runner = SessionHookRunner((SlowSessionHook(),), timeout_seconds=0.01)
    history = (build_prompt('one'),)

    await runner.handle_session_start(build_session_context(*history))
    with pytest.raises(SessionHookError) as error:
        await runner.compact(build_session_context(*history), CompactionRequest(history=history), compact=Compactor())

    assert error.value.phase == 'before_compact'
    assert isinstance(error.value.__cause__, TimeoutError)


async def test_fork_runs_after_the_hooks_unless_a_hook_cancels_it() -> None:
    events: list[str] = []
    forks: list[ForkRequest] = []
    cancel = ForkDecision(cancel=True, reason='Locked conversation')
    branch = ForkRequest(entry_id=EntryId.new(), mode='branch')
    fork_root = ForkRequest(entry_id=None, mode='fork')

    async def fork(request: ForkRequest) -> str:
        forks.append(request)
        return f'fork-{request.mode}'

    allowed = SessionHookRunner(
        (RecordingSessionHook('a', events, fork=ForkDecision()), RecordingSessionHook('b', events)), timeout_seconds=1
    )
    denied = SessionHookRunner(
        (RecordingSessionHook('c', events, fork=cancel), RecordingSessionHook('d', events)), timeout_seconds=1
    )

    assert await allowed.fork(build_session_context(), branch, fork=fork) == 'fork-branch'
    assert await denied.fork(build_session_context(), fork_root, fork=fork) is cancel
    assert forks == [branch]
    assert events == [
        f'a:before_fork:branch:{branch.entry_id}',
        f'b:before_fork:branch:{branch.entry_id}',
        'c:before_fork:fork:None',
    ]


async def test_before_fork_failure_fails_closed() -> None:
    hook = RecordingSessionHook('a', [], failing=frozenset({'before_fork'}))

    async def fork(request: ForkRequest) -> None:
        raise AssertionError(request)

    with pytest.raises(SessionHookError) as error:
        await SessionHookRunner((hook,), timeout_seconds=1).fork(
            build_session_context(), ForkRequest(entry_id=None, mode='fork'), fork=fork
        )

    assert error.value.phase == 'before_fork'


async def test_start_runs_in_order_and_shutdown_in_reverse_order_past_failures() -> None:
    events: list[str] = []
    hooks = (
        RecordingSessionHook('a', events),
        RecordingSessionHook('b', events, failing=frozenset({'start', 'shutdown'})),
        RecordingSessionHook('c', events),
    )
    runner = SessionHookRunner(hooks, timeout_seconds=1)
    context = build_session_context(build_prompt('one'))

    await runner.handle_session_start(context)
    await runner.handle_session_shutdown(context, 'server_close')

    assert events == [
        'a:start:1',
        'b:start:1',
        'c:start:1',
        'c:shutdown:server_close',
        'b:shutdown:server_close',
        'a:shutdown:server_close',
    ]
