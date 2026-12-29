from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Self

from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import ModelMessage
from pydantic_ai.messages import UserContent as PydanticUserContent
from pydantic_ai.run import AgentRunResult
from pydantic_ai.tools import DeferredToolRequests as PydanticDeferredToolRequests
from pydantic_ai.tools import DeferredToolResults

from ovid_core.adapters.pydantic_ai._deferred_tools import (
    StaticApprovalRecorder,
    build_interrupted_closing,
    convert_deferred_results_to_pydantic,
)
from ovid_core.adapters.pydantic_ai._interrupted_replay import InterruptedRunReplay
from ovid_core.adapters.pydantic_ai._journal import TranscriptJournalCapability
from ovid_core.adapters.pydantic_ai._steering import SteeringCapability
from ovid_core.adapters.pydantic_ai._usage_tracking import RunUsageRecorder, UsageTrackingCapability
from ovid_core.adapters.pydantic_ai._user_content import convert_user_content_to_pydantic
from ovid_core.adapters.pydantic_ai.messages import convert_messages_to_pydantic
from ovid_core.adapters.pydantic_ai.results import RunTranscript, convert_result_from_pydantic
from ovid_core.agent_runtime import StreamOptions
from ovid_core.errors import AgentRunInputError
from ovid_core.messages.content import UserContent
from ovid_core.messages.models import AgentMessage
from ovid_core.redaction import SecretRedactor
from ovid_core.runtime.identifiers import ConversationId, RunId
from ovid_core.runtime.results import DeferredRunResult, RunResult
from ovid_core.tools.deferred import DeferredToolResume, InterruptedRunResume


@dataclass(frozen=True, slots=True)
class RunInput[Deps]:
    prompt: str | Sequence[PydanticUserContent] | None
    history: tuple[ModelMessage, ...]
    results: DeferredToolResults | None
    run_id: RunId
    conversation_id: ConversationId
    recorder: RunUsageRecorder
    approvals: StaticApprovalRecorder[Deps]
    steering: SteeringCapability[Deps]
    capabilities: tuple[AbstractCapability[Deps], ...]
    transcript: RunTranscript

    @classmethod
    def create(cls, prompt: str | Sequence[UserContent] | None, options: StreamOptions[Deps]) -> Self:
        resume, messages = options['resume'], options['messages']
        if resume is None if prompt is None else isinstance(resume, InterruptedRunResume):
            raise AgentRunInputError('Agent run requires a prompt or resume input, not both for an interrupted run')

        run_id, conversation_id = _resolve_identities(messages, options['run_id'], options['conversation_id'])
        replay = InterruptedRunReplay[Deps](messages) if isinstance(resume, InterruptedRunResume) else None
        history, transcript = _build_transcript(options, replay, run_id, conversation_id)
        recorder = RunUsageRecorder(tracker=options['usage_tracker'])
        approvals = StaticApprovalRecorder[Deps]()
        steering = SteeringCapability[Deps](options['pending'])
        journal = options['journal']
        journaling = (
            ()
            if journal is None
            else (TranscriptJournalCapability[Deps](journal=journal, run_id=run_id, leading=transcript.leading),)
        )
        usage = UsageTrackingCapability[Deps](tracker=options['usage_tracker'], recorder=recorder)

        return cls(
            prompt=prompt if prompt is None or isinstance(prompt, str) else convert_user_content_to_pydantic(prompt),
            history=history,
            results=convert_deferred_results_to_pydantic(resume.requests, resume.answers)
            if isinstance(resume, DeferredToolResume)
            else None,
            run_id=run_id,
            conversation_id=conversation_id,
            recorder=recorder,
            approvals=approvals,
            steering=steering,
            capabilities=(usage, approvals, steering, *journaling, *(() if replay is None else (replay,))),
            transcript=transcript,
        )

    def convert_result[Output](
        self, value: AgentRunResult[Output | PydanticDeferredToolRequests], *, redactor: SecretRedactor
    ) -> RunResult[Output] | DeferredRunResult:
        return convert_result_from_pydantic(
            value, approvals=self.approvals.approvals, transcript=self.transcript, redactor=redactor
        )


def _build_transcript[Deps](
    options: StreamOptions[Deps],
    replay: InterruptedRunReplay[Deps] | None,
    run_id: RunId,
    conversation_id: ConversationId,
) -> tuple[tuple[ModelMessage, ...], RunTranscript]:
    """Return the model history and the transcript.

    The closing request of interrupted calls and then the app entries start the run delta.
    """
    messages, parts = options['messages'], options['entries']
    closing = build_interrupted_closing(messages, conversation_id) if options['resume'] is None else None
    base = messages if replay is None else replay.history
    history = convert_messages_to_pydantic(base if closing is None else (*base, closing))
    entries = (
        AgentMessage(
            role='request',
            parts=parts,
            run_id=run_id,
            conversation_id=conversation_id,
            timestamp=datetime.now(UTC),
        )
        if parts
        else None
    )
    leading = tuple(message for message in (closing, entries) if message is not None)

    return history, RunTranscript(history=base, upstream=history if closing is None else None, leading=leading)


def _resolve_identities(
    messages: tuple[AgentMessage, ...],
    run_id: RunId | None,
    conversation_id: ConversationId | None,
) -> tuple[RunId, ConversationId]:
    inherited_conversation_id = next(
        (message.conversation_id for message in reversed(messages) if message.conversation_id is not None),
        None,
    )

    return run_id or RunId.new(), conversation_id or inherited_conversation_id or ConversationId.new()
