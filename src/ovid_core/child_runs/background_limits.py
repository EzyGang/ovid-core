from typing import Any

from ovid_core.child_runs.models import ChildProfile
from ovid_core.errors import ToolExecutionError, UsageLimitError
from ovid_core.policy import AgentUsageLimits
from ovid_core.runtime.identifiers import ConversationId
from ovid_core.usage.tracking import UsageTracker


class BackgroundLimits:
    """Limit the running children of each conversation and, with `shared`, their usage together."""

    def __init__(self, *, max_background: int, shared: AgentUsageLimits | None) -> None:
        self._max_background = max_background
        self._shared = shared
        self._trackers: dict[ConversationId, UsageTracker] = {}

    def admit(self, parent: ConversationId, profile: ChildProfile[Any], *, active: int) -> UsageTracker:
        """Return the usage tracker of a new child, or raise when the conversation reached a limit."""
        if active >= self._max_background:
            raise ToolExecutionError(
                f'This conversation has {active} active background tasks, the limit. '
                'Collect or cancel a background task first.'
            )
        if self._shared is None:
            return UsageTracker(limits=profile.limits)
        if parent not in self._trackers:
            self._trackers[parent] = UsageTracker(limits=self._shared)
        shared = self._trackers[parent]
        try:
            shared.check_before_request()
        except UsageLimitError as error:
            raise ToolExecutionError(f'Background tasks of this conversation reached their limits: {error}') from error

        return UsageTracker(limits=profile.limits, on_update=lambda _, delta: shared.add(delta))
