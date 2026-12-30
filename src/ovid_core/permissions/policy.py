import asyncio
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Literal

from pydantic import JsonValue

from ovid_core.hooks.models import Deny, RequireApproval, ToolCall
from ovid_core.identifiers import ConversationId
from ovid_core.permissions._paths import is_workspace_path, resolve_rule_path
from ovid_core.permissions.blocklist import CommandBlocklist
from ovid_core.permissions.folders import RestrictedFolders
from ovid_core.permissions.grants import Grants, GrantStore, find_grant_offer
from ovid_core.permissions.rules import PermissionRule, PermissionRules, Verdict
from ovid_core.permissions.sessions import SessionAnswers
from ovid_core.tools.access import CallAccess
from ovid_core.tools.models import ToolApproval


# The modes go from the one that asks least to the one that asks most.
type ApprovalMode = Literal['yolo', 'write', 'ask', 'always_ask']

_logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True, kw_only=True)
class PermissionRequest:
    """A call that no hook changes any more.

    `question` is an approval that a hook or the tool itself asks for. No mode, rule or grant answers it.
    `is_approved` tells that the user approved the call with these arguments.
    """

    call: ToolCall
    access: CallAccess
    conversation_id: ConversationId
    approval: ToolApproval = ToolApproval()
    question: RequireApproval | None = None
    is_approved: bool = False


class PermissionPolicy:
    """Decide for each tool call of an agent whether it runs, asks the user, or is denied.

    The application passes each choice and stores each answer. The order for each call is the blocklist, a `deny` rule,
    a restricted folder, an `ask` rule, an `allow` rule or a grant, the mode, and then an answer for the session.
    The user answers a call in a restricted folder, also when a rule, a grant or the mode allows it. The same applies to
    a command that a `deny` rule or the blocklist cannot check.
    An approved call still meets the blocklist and the `deny` rules.

    The modes differ in what asks, after the rules and the grants:

    - `yolo`: nothing. The `ask` rules do not apply. The user still answers what no check can tell.
    - `write`: commands, changes outside the workspace, calls that their tool does not describe, and MCP tools.
    - `ask`: also changes in the workspace, and resources that want a question.
    - `always_ask`: the same as `ask`, without grants and answers for the session.

    `trusted_servers` names the MCP servers whose tools need no question. The names and hints of an MCP tool come from
    its server, so they never allow a call. `rule_names` gives a tool the name of another tool in the rules and grants.
    `refusal` is for a run without a user: each question then becomes a denial with this text.
    """

    def __init__(
        self,
        *,
        workspace: Path,
        mode: ApprovalMode = 'ask',
        rules: tuple[PermissionRule, ...] = (),
        rule_names: Mapping[str, str] = MappingProxyType({}),
        restricted_folders: tuple[str, ...] = (),
        trusted_servers: frozenset[str] = frozenset(),
        blocklist: CommandBlocklist | None = None,
        grants: GrantStore | None = None,
        answers: SessionAnswers | None = None,
        refusal: str | None = None,
    ) -> None:
        self._workspace = workspace.resolve()
        self._mode = mode
        self._rules = PermissionRules(rules, workspace=self._workspace, blocklist=blocklist)
        self._rule_names = rule_names
        self._folders = RestrictedFolders(restricted_folders, workspace=self._workspace)
        self._trusted_servers = trusted_servers
        self._blocklist = blocklist
        self._grants = grants
        self._refusal = refusal
        self._answers = answers or SessionAnswers()
        self._stores_answers = mode in ('write', 'ask')

    async def check(self, request: PermissionRequest) -> Deny | RequireApproval | None:
        """Return `None` for a call that can run."""
        uses_grants = self._stores_answers and _needs_answer(request)
        store = self._grants if uses_grants and not request.is_approved else None
        grants = frozenset() if store is None else await store.load()

        return await asyncio.to_thread(self.decide, request, grants)

    def decide(self, request: PermissionRequest, grants: Grants = frozenset()) -> Deny | RequireApproval | None:
        """Decide with the given grants. The function resolves paths, so an async caller uses `check`."""
        call, access = request.call, request.access
        for command in access.commands:
            blocked = None if self._blocklist is None else self._blocklist.find_denial(command.reading)
            if blocked is not None:
                _logger.warning(f'The command blocklist blocked the call {call.tool_call_id}')
                return Deny(message=blocked)

        # Only its server knows what an MCP tool reaches, so a rule for a command or a path cannot check its calls.
        described = CallAccess(complete=True) if call.source == 'mcp' else access
        decision = self._rules.decide(self._get_rule_name(call), described, grants)
        verdict, rule = decision or (None, None)
        if verdict == 'deny' and rule is not None:
            return Deny(message=rule.format_denial())
        if request.is_approved:
            return None

        folder = self._folders.find(access, call.arguments)
        if folder is not None:
            reason = request.approval.reason if request.approval.required else f'Restricted folder: {folder}'
            fact, metadata = f'{folder} is a restricted folder', {'restricted_folder': folder}
            return self._ask_in_each_mode(request, reason=reason, fact=fact, metadata=metadata)
        fact = self._find_risk(self._get_rule_name(call), described)
        if fact is not None:
            return self._ask_in_each_mode(request, reason=f'{fact[0].upper()}{fact[1:]}', fact=fact, metadata={})
        if request.question is None and self._is_allowed(request, verdict):
            return None
        return self._ask(request, can_reuse_answer=verdict != 'ask')

    def _find_risk(self, tool: str, access: CallAccess) -> str | None:
        """Return why a `deny` rule or the blocklist cannot check a command of the call."""
        rule = self._rules.find_unchecked_denial(tool, access)
        if rule is not None:
            return f'nobody can tell whether the command breaks the {rule.label} {rule.format_fields()}'
        if self._blocklist is None:
            return None
        return next(filter(None, (self._blocklist.find_question(item.reading) for item in access.commands)), None)

    def _is_allowed(self, request: PermissionRequest, verdict: Verdict | None) -> bool:
        if self._mode == 'yolo':
            return True
        if request.call.source == 'mcp':
            return request.call.capability_id in self._trusted_servers and verdict != 'ask'
        if verdict is not None:
            return verdict == 'allow'
        return not _needs_answer(request) or (self._mode == 'write' and self._is_workspace_change(request.access))

    def _is_workspace_change(self, access: CallAccess) -> bool:
        """Tell whether the call changes files of the workspace or reads a resource, and does nothing else."""
        written = [resolve_rule_path(item.path, self._workspace) for item in access.paths if item.kind == 'write']
        return (
            access.complete
            and not access.commands
            and all(map(is_workspace_path, written))
            and (bool(written) or any(resource.asks for resource in access.resources))
        )

    def _ask_in_each_mode(
        self, request: PermissionRequest, *, reason: str | None, fact: str, metadata: Mapping[str, JsonValue]
    ) -> Deny | RequireApproval:
        if self._refusal is not None:
            text = (
                f'Call denied: {fact}, and a non-interactive session cannot ask the user.\n'
                'Do not run it again in another form.\n'
                'If the task needs it, ask the user to do it.'
            )
            return Deny(message=text)
        return RequireApproval(reason=reason, metadata={**_build_metadata(request), **metadata})

    def _ask(self, request: PermissionRequest, *, can_reuse_answer: bool) -> Deny | RequireApproval | None:
        call, metadata = request.call, _build_metadata(request)
        if self._refusal is None and can_reuse_answer and self._stores_answers:
            if self._answers.covers(request.conversation_id, call.tool_name, metadata):
                return None
        if self._refusal is not None:
            return Deny(message=self._refusal)

        offer = None
        if request.question is None and call.source != 'mcp' and self._stores_answers:
            offer = find_grant_offer(self._get_rule_name(call), request.access, workspace=self._workspace)
        if offer is not None:
            metadata['grant'] = offer.model_dump(mode='json')
        return RequireApproval(reason=_get_reason(request), metadata=metadata)

    def _get_rule_name(self, call: ToolCall) -> str:
        return self._rule_names.get(call.tool_name, call.tool_name)


def _needs_answer(request: PermissionRequest) -> bool:
    access = request.access
    return (
        request.approval.required
        or not access.complete
        or bool(access.commands)
        or any(item.kind == 'write' for item in access.paths)
        or any(resource.asks for resource in access.resources)
    )


def _get_reason(request: PermissionRequest) -> str | None:
    if request.question is not None:
        return request.question.reason
    if request.approval.required:
        return request.approval.reason
    if request.call.source == 'mcp':
        return f'Use the MCP server {request.call.capability_id}'
    return None if request.access.complete else 'The tool does not declare what it reaches'


def _build_metadata(request: PermissionRequest) -> dict[str, JsonValue]:
    metadata: dict[str, JsonValue] = dict(request.approval.metadata) if request.approval.required else {}
    if request.call.source == 'mcp':
        metadata['mcp_server'] = request.call.capability_id
    resource = next((resource for resource in request.access.resources if resource.asks), None)
    if resource is not None:
        metadata |= {'scheme': resource.scheme, 'url': resource.url}
    return metadata if request.question is None else {**metadata, **request.question.metadata}
