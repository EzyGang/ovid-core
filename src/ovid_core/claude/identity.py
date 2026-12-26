import hashlib
import json
import platform
import re
from collections.abc import Iterator
from typing import Any
from uuid import uuid4

import xxhash


DEFAULT_CLAUDE_CODE_VERSION = '2.1.336'
CLAUDE_CODE_SYSTEM_INSTRUCTION = "You are Claude Code, Anthropic's official CLI for Claude."

_TOOL_PREFIX = '_'
_BUILTIN_TOOL_NAMES = frozenset({'web_search', 'code_execution', 'text_editor', 'computer'})
_OAUTH_BETA = 'oauth-2025-04-20'
_REQUIRED_BETAS = ('claude-code-20250219', _OAUTH_BETA)
_REMOVED_BETA = 'context-1m-2025-08-07'
_BILLING_PREFIX = 'x-anthropic-billing-header:'
_BILLING_MARKER = f'"system":[{{"type":"text","text":"{_BILLING_PREFIX}'.encode()
_CCH_PLACEHOLDER = 'cch=00000'
_CCH_SEED = 0x4D659218E32A3268
_FINGERPRINT_SALT = '59cf53e54c78'
_FINGERPRINT_INDEXES = (4, 7, 20)
_VERSION_TOO_OLD = 'claude_code_version_too_old'
_REQUIRED_VERSION = re.compile(r'version (\d+\.\d+\.\d+) or newer is required', re.IGNORECASE)
_REFUSED_BETAS = re.compile(r'Unexpected value\(s\) (.+?) for the .anthropic-beta. header')
_QUOTED_NAME = re.compile(r'`([^`]+)`')
_STAINLESS_OS = {'darwin': 'MacOS', 'windows': 'Windows', 'linux': 'Linux', 'freebsd': 'FreeBSD'}
_STAINLESS_ARCH = {'amd64': 'x64', 'x86_64': 'x64', 'arm64': 'arm64', 'aarch64': 'arm64', 'i386': 'x86', 'x86': 'x86'}


def _build_stainless_headers() -> dict[str, str]:
    system = platform.system().lower()
    machine = platform.machine().lower()

    return {
        'x-stainless-arch': _STAINLESS_ARCH.get(machine, f'other::{machine}'),
        'x-stainless-lang': 'js',
        'x-stainless-os': _STAINLESS_OS.get(system, f'Other::{system}'),
        'x-stainless-package-version': '0.128.0',
        'x-stainless-retry-count': '0',
        'x-stainless-runtime': 'node',
        'x-stainless-runtime-version': 'v26.12.1',
        'x-stainless-timeout': '600',
    }


class ClaudeCodeIdentity:
    """Pass a stored `install_id`, because a new ID changes `device_id` in `metadata.user_id`."""

    def __init__(self, *, install_id: str | None = None) -> None:
        self._install_id = install_id or str(uuid4())
        self._version = DEFAULT_CLAUDE_CODE_VERSION
        self._refused_betas: set[str] = set()
        self._stainless = _build_stainless_headers()
        self.session_id = str(uuid4())

    @property
    def version(self) -> str:
        return self._version

    def build_headers(self, *, session_id: str, betas: str | None) -> dict[str, str]:
        kept = [beta.strip() for beta in (betas or '').split(',') if beta.strip() not in {'', _REMOVED_BETA}]
        sent = [beta for beta in dict.fromkeys((*_REQUIRED_BETAS, *kept)) if beta not in self._refused_betas]

        return {
            **self._stainless,
            'user-agent': f'claude-cli/{self._version} (external, cli)',
            'x-app': 'cli',
            'anthropic-dangerous-direct-browser-access': 'true',
            'anthropic-beta': ','.join(sent),
            'x-claude-code-session-id': session_id,
        }

    def build_body(self, content: bytes, *, session_id: str, account_id: str | None) -> bytes:
        payload: dict[str, Any] = json.loads(content)
        messages: list[dict[str, Any]] = payload.get('messages', [])
        _prefix_tool_names(payload, messages)
        system = payload.get('system') or []
        if isinstance(system, str):
            system = [{'type': 'text', 'text': system}]
        billing = self._build_billing_text(_find_first_user_text(messages))
        payload['system'] = [
            {'type': 'text', 'text': billing},
            {'type': 'text', 'text': CLAUDE_CODE_SYSTEM_INSTRUCTION},
            *system,
        ]
        payload['metadata'] = {'user_id': self._build_user_id(session_id=session_id, account_id=account_id)}

        return _attest_body(json.dumps(payload, ensure_ascii=False, separators=(',', ':')).encode())

    def adopt_required_version(self, error_text: str, *, sent_version: str) -> bool:
        match = _REQUIRED_VERSION.search(error_text)
        if _VERSION_TOO_OLD not in error_text or match is None:
            return False
        required = match.group(1)
        if _parse_semver(required) <= _parse_semver(sent_version):
            return False

        self._version = max(required, self._version, key=_parse_semver)
        return True

    def drop_refused_betas(self, error_text: str) -> bool:
        match = _REFUSED_BETAS.search(error_text)
        if match is None:
            return False
        refused = set(_QUOTED_NAME.findall(match.group(1))) - {_OAUTH_BETA} - self._refused_betas

        self._refused_betas |= refused
        return bool(refused)

    def _build_billing_text(self, first_user_text: str) -> str:
        characters = ''.join(
            first_user_text[index] if index < len(first_user_text) else '0' for index in _FINGERPRINT_INDEXES
        )
        suffix = hashlib.sha256(f'{_FINGERPRINT_SALT}{characters}{self._version}'.encode()).hexdigest()[:3]

        return f'{_BILLING_PREFIX} cc_version={self._version}.{suffix}; cc_entrypoint=cli; {_CCH_PLACEHOLDER};'

    def _build_user_id(self, *, session_id: str, account_id: str | None) -> str:
        if account_id:
            seed = f'omp-claude-device-id-v2\0{self._install_id}\0{account_id}'
        else:
            seed = f'omp-claude-device-id-v1:{self._install_id}'
        user_id = {'device_id': hashlib.sha256(seed.encode()).hexdigest(), 'session_id': session_id}
        if account_id:
            user_id['account_uuid'] = account_id

        return json.dumps(user_id, separators=(',', ':'))


def _attest_body(body: bytes) -> bytes:
    start = body.index(_BILLING_MARKER) + len(_BILLING_MARKER)
    value = body.index(_CCH_PLACEHOLDER.encode(), start) + len('cch=')
    cch = f'{xxhash.xxh64_intdigest(body, seed=_CCH_SEED) & 0xFFFFF:05x}'.encode()

    return body[:value] + cch + body[value + len(cch) :]


def find_tool_names(block: dict[str, Any]) -> Iterator[tuple[dict[str, Any], str]]:
    """Yield each object of a content block that names a tool, with the key of the name.

    Claude rejects a request in which a reference names a tool that the tool list does not have.
    """
    match block:
        case {'type': 'tool_use'}:
            yield block, 'name'
        case {'type': 'tool_addition' | 'tool_removal', 'tool': dict() as tool}:
            yield tool, 'name'
        case {'type': 'tool_result', 'content': list() as items} | {
            'type': 'tool_search_tool_result',
            'content': {'tool_references': list() as items},
        }:
            yield from ((item, 'tool_name') for item in items if item['type'] == 'tool_reference')


def strip_tool_prefix(name: str) -> str:
    return name.removeprefix(_TOOL_PREFIX)


def _prefix_name(name: str) -> str:
    return name if name.lower() in _BUILTIN_TOOL_NAMES else f'{_TOOL_PREFIX}{name}'


def _prefix_tool_names(payload: dict[str, Any], messages: list[dict[str, Any]]) -> None:
    for tool in payload.get('tools', []):
        if tool.get('type', 'custom') == 'custom':
            tool['name'] = _prefix_name(tool['name'])
    choice = payload.get('tool_choice') or {}
    if choice.get('type') == 'tool':
        choice['name'] = _prefix_name(choice['name'])
    for message in messages:
        for block in _get_blocks(message):
            for holder, key in find_tool_names(block):
                holder[key] = _prefix_name(holder[key])


def _find_first_user_text(messages: list[dict[str, Any]]) -> str:
    for message in messages:
        if message.get('role') != 'user':
            continue
        blocks = _get_blocks(message)
        texts = [block['text'] for block in blocks if block.get('type') == 'text' and block['text'].strip()]
        if texts:
            return texts[0]
        if any(block.get('type') == 'image' for block in blocks):
            return ''
    return ''


def _get_blocks(message: dict[str, Any]) -> list[dict[str, Any]]:
    content = message.get('content')
    if isinstance(content, str):
        return [{'type': 'text', 'text': content}]
    return content or []


def _parse_semver(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split('.'))
