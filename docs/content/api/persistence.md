# Persistence

Import from `ovid_core.persistence`. Applications own storage durability, history selection, retention, and session policy. Core provides normalized messages, a minimal store protocol, and an in-memory implementation.

## `ConversationStore`

```python
class ConversationStore(Protocol):
    async def load(
        self,
        conversation_id: ConversationId,
    ) -> tuple[AgentMessage, ...]: ...

    async def append(
        self,
        conversation_id: ConversationId,
        messages: tuple[AgentMessage, ...],
    ) -> None: ...
```

`load` returns messages in conversation order. `append` adds the supplied messages in order. Implementations should treat an empty append as a no-op and must not persist upstream Pydantic AI message objects.

## `ConversationHistoryStore`

`ConversationHistoryStore` extends `ConversationStore` with one method:

```python
async def commit(
    self,
    conversation_id: ConversationId,
    messages: tuple[AgentMessage, ...],
    history: tuple[AgentMessage, ...],
) -> None: ...
```

`messages` contains the current run delta. `history` contains the effective model history after compaction or history processing.

Servers use `commit` when the store supports this protocol. Other stores continue to receive `append`.

Applications can keep an append-only transcript from `messages` while replacing a separate active context projection with `history`.

## Partial transcripts

A server also writes the [`PartialRunResult`](runtime.md#partialrunresult) of a run that does not complete.
It uses the same call as for a completed run:

- A `ConversationHistoryStore` receives `commit(conversation_id, partial.messages, partial.history)`.
- Any other store receives `append(conversation_id, partial.messages)`.

`partial.messages` contains the prompt request, every response and tool result of the run, the interrupted response or request, and the boundary response.
The boundary response is the last message, with `finish_reason='error'` and `state='interrupted'`.

A partial commit never saves or clears the record of pending deferred tool calls.
After a partial commit, the stored messages end with the boundary response, so they show no pending call.
Thus the server rejects a resume, and a new prompt clears the record when it completes.

On the next run, Pydantic AI can add a synthesized `interrupted` result to the interrupted request.
A `ConversationHistoryStore` then receives that result in `history`.
A [`ConversationJournalStore`](#conversationjournalstore) receives only the part of `partial.messages` that its step commits do not hold.
[Step commits](#step-commits) describes this split.

## `DeferredToolRequestStore`

`DeferredToolRequestStore` extends `ConversationStore`.
It keeps the pending tool calls of a paused run for each conversation:

```python
async def load_deferred_requests(self, conversation_id: ConversationId) -> DeferredToolRequests | None: ...

async def save_deferred_requests(self, conversation_id: ConversationId, requests: DeferredToolRequests) -> None: ...

async def clear_deferred_requests(self, conversation_id: ConversationId) -> None: ...
```

The protocol is optional and runtime-checkable.
A server resumes a paused run only when its store supports this protocol.
The stored record is the authority for the kind and the metadata of each pending call.
Client answers do not supply these values.

A server writes in this order:

1. After a paused run, it stores the messages, and then it saves the record.
2. After a completed run, it stores the messages, and then it clears the record.

A completed run can be a resume or a new prompt that closed the pending calls as `interrupted`.

A server accepts an answer only for a call that is in the record and has no result in the stored messages.
The record must contain every pending call, and a resume needs an answer for each pending call.
Thus a failure between the two writes cannot make a call run twice:

- Messages without a record: the server rejects the resume.
- A record without the messages of its run: the stored messages do not show the calls as pending, so the server rejects the resume.

A new prompt works in both conditions, and the completed run clears the record.
A durable store can keep `requests.model_dump_json()` and read it with `DeferredToolRequests.model_validate_json`.

## `ConversationJournalStore`

`ConversationJournalStore` extends `ConversationHistoryStore`.
A server that has a journal store records each step of a run and the intent of each tool call before the tool runs.
After a process stops without a commit, the next load closes the tool calls that the process left open.

```python
async def append_entries(self, conversation_id: ConversationId, entries: Sequence[JournalEntry]) -> None: ...

async def load_journal(self, conversation_id: ConversationId) -> ConversationJournal: ...
```

The protocol is optional and runtime-checkable.
A store without it keeps the behavior that the sections above describe: one commit at the end of a run, or one partial commit when the run stops.

### Durability rule

`append_entries` must store all entries or none.
It must return only when the entries are durable.
A file store must flush and sync the file before it returns.
The in-memory store returns when it holds the entries.

A `StepCommittedEntry` adds its messages to the history that `load` returns.
A later `commit` replaces that history, as for any `ConversationHistoryStore`.

### Journal entries

Import the entry models from `ovid_core.journal`.
`JournalEntry` is a union of these models, discriminated by `kind`:

| Entry | `kind` | Fields |
| --- | --- | --- |
| `RunStartedEntry` | `run_started` | `run_id`, `at`, `client_request_id` (optional) |
| `StepCommittedEntry` | `step_committed` | `run_id`, `messages` (one or more) |
| `ToolIntentEntry` | `tool_intent` | `run_id`, `tool_call_id`, `tool_name`, `arguments`, `effect`, `idempotency_key`, `parent_tool_call_id` (optional), `started_at` |
| `ToolSettledEntry` | `tool_settled` | `run_id`, `tool_call_id`, `status`, `outcome`, `ended_at` |
| `RunEndedEntry` | `run_ended` | `run_id`, `outcome` |

A durable store can keep `entry.model_dump_json()` and read it with `TypeAdapter(JournalEntry).validate_json`.

`ToolIntentEntry` records a tool call before the tool runs:

- `arguments` holds the arguments that the model sent, as a JSON object.
- `effect` is the [`ToolEffect`](extensions.md) that `resolve_effect` gives for the tool definition. This includes passthrough Pydantic AI tools and MCP tools.
- `idempotency_key` comes from `BaseTool.get_idempotency_key` for an Ovid tool. It is `None` for other tools and for arguments that are not valid.
- `parent_tool_call_id` is the ID of the `run_code` call for a call that a code mode script makes. It is `None` for a call from the model.

An inline approval runs a call again with the same `tool_call_id`, so the journal can hold two intents for one call.

**Warning:** The journal stores tool arguments without redaction, the same as transcripts. Arguments can contain secrets, also when the agent has a `redactor`.

`ToolSettledEntry` records how the call ended:

| End of the call | `status` | `outcome` |
| --- | --- | --- |
| The tool returned, or a capability skipped the call with a result | `completed` | `success` |
| `ToolFailed`, or any other tool error | `failed` | `failed` |
| `ModelRetry`, which includes arguments that are not valid | `failed` | `retried` |
| Cancellation during the call | `failed` | `interrupted` |
| `ApprovalRequired` or `CallDeferred` | `deferred` | `None` |

A deferred call has no outcome because the model receives no result for it yet.

`RunEndedEntry.outcome` is `completed`, `deferred`, a [`RunOutcome`](runtime.md#partialrunresult) of a partial transcript, or `lost`.

### Step commits

A journaled run writes its messages while it runs:

1. Before each model request, the run commits the request and each earlier message that no step holds yet. Pydantic AI has then recorded the instruction baseline or changes, model settings changes, and tool changes on the request, so the step holds the request that the model receives.
2. After each step of the run graph, the run commits the new messages, for example the model response.
3. Before each tool call, the run appends a `ToolIntentEntry` and waits until the store returns.
4. After each tool call, the run appends a `ToolSettledEntry`.

The first entry of a run is `RunStartedEntry`, in the same append as the first step.
A run that adds no message writes no entry.
The request that closes pending calls on a new prompt starts the first step.

The run finds its new messages from the end of the history.
It stops at a message object that a step committed, or at a copy with the content of the last committed message.
Thus a history processor that replaces messages with copies, or removes older messages, does not cause a second commit of a message.

In these cases, Pydantic AI changes a request after its step commit:

- An attempt at another model than the step model, for example after `RetryModelRequest`, records the instructions and settings of that model again. Ovid route fallback runs inside one attempt, so it does not cause this.
- A `prepare_model_request` hook of an inner capability edits the persistent history in place.
- A step that ends without a response replaces the trailing requests with copies without their request-scoped system prompts.

The step then holds the earlier version of the request.
The `history` of the end-of-run commit holds the version that Pydantic AI recorded, and it is the authoritative history.
The end-of-run `messages` compare by content, so they can hold the recorded version again, and an append-only transcript can hold both versions.

At the end of the run, the server writes only the messages of the result that the step commits do not hold, compared by content:

- A completed or deferred run: `commit(conversation_id, (), result.history)`. This keeps the history that compaction or history processing gave.
- A partial run: `commit(conversation_id, rest, partial.history)`. `rest` holds the interrupted response or request, when there is one, and the boundary response.

Thus an append-only transcript built from step messages and `commit` messages holds each message once.
The `RunEndedEntry` is the last write of a run, after the record of pending deferred calls.

### `ConversationJournal`

`load_journal` returns the history and the state of each run and tool call:

```python
class ConversationJournal(BaseModel):
    messages: tuple[AgentMessage, ...]
    runs: tuple[JournalRun, ...] = ()
    tool_calls: tuple[JournalToolCall, ...] = ()

    @classmethod
    def from_entries(cls, messages: tuple[AgentMessage, ...], entries: Sequence[JournalEntry]) -> Self: ...
```

- `messages` is the history that `load` returns.
- A `JournalRun` has `run_id`, `started_at`, `outcome`, and `client_request_id`. A run with `outcome=None` is open.
- A `JournalToolCall` has the fields of its intent, and `status`, `outcome`, and `ended_at` from its settle entry.

`client_request_id` is `None` when the request had no key. An entry that a version without this field wrote loads with `None`.
The server finds a [client request ID](server.md#client-request-ids) only with this protocol.

A tool call without a settle entry has `status='started'`.
After a restart, its effect is unknown, as the Pydantic AI Harness tool-effect record defines.
`from_entries` builds the journal from a history that already contains the step messages and from the entries in append order.

### Recovery

Import `close_orphaned_tool_calls` from `ovid_core.recovery`:

```python
def close_orphaned_tool_calls(
    journal: ConversationJournal,
    pending: DeferredToolRequests | None = None,
    *,
    replay_safe: bool = False,
) -> tuple[JournalEntry, ...]: ...
```

The function returns the entries that close each open run.
For each open run, it returns a `StepCommittedEntry` with one request, then `RunEndedEntry(outcome='lost')`.
The request holds a `ToolReturnPart` with `outcome='interrupted'` for each tool call that the run left without a result:

- A call with an intent for a tool whose effect is not `read`: `[Recovery: <tool> may have executed before the process stopped; its effect is UNKNOWN. Inspect current state before retrying.]`
- A call with an intent for a `read` tool, or a call without an intent: `[Recovery: <tool> did not run.]`

A `run_code` call with script calls in the journal gets more lines after this text.
The lines list the script calls in start order:

```text
Tool calls made before the process stopped:
- <tool>: finished
- <tool>: failed
- <tool>: did not finish
```

A script call that has no result, or that the process interrupted, did not finish.
Recovery does not close a script call as a separate tool call.

A call in `pending` waits for a deferred answer and stays open.
The exception is a call that an open run started to execute after an approval or an answer. Recovery closes that call.
A run without a tool call to close gets only its `RunEndedEntry`.

With `replay_safe=True`, recovery keeps a call open when all these conditions are true:

- The call is in the last response and has no result.
- Its intent has `status='started'`.
- Its intent effect has `replay='safe'`.

The run still gets `RunEndedEntry(outcome='lost')`.
A server passes `replay_safe=True` only for a [resume](server.md#resume), which then runs the open call again.

`format_unknown_effect_text(tool_name)` returns the UNKNOWN recovery text for a tool.

[Recovery on load](server.md#recovery-on-load) describes when a server applies these entries.

### Restart count

Import `count_restarts` from `ovid_core.recovery`:

```python
def count_restarts(journal: ConversationJournal) -> int: ...
```

The function counts the runs that stopped in a row after the last run that ended normally.
A run with the outcome `completed` or `deferred` ends normally.
These runs count:

- A run with the outcome `lost`, `failed`, `usage_limit`, `context_overflow`, or `timeout`.
- An open run, because the next admitted load closes it as `lost`.

A `cancelled` run does not count and does not end the series, because a user stops it deliberately.
A run on an abandoned branch has `on_path=False` and does not count.
The server compares the count with `ServerConfig.resume_restart_limit`, as [Resume](server.md#resume) describes.

## Conversation trees

A `ConversationTreeStore` keeps the entries of each conversation as a tree with one durable active leaf.
The leaf selects the root-to-leaf path that the next run continues.
A user can return to an earlier entry and continue from it, and the later entries stay in the tree.

```python
class ConversationTreeStore(ConversationHistoryStore, Protocol):
    async def load_tree(self, conversation_id: ConversationId) -> ConversationTree: ...
    async def move_leaf(self, conversation_id: ConversationId, leaf_id: EntryId | None) -> None: ...
    async def fork(
        self, conversation_id: ConversationId, entry_id: EntryId | None, *, new_conversation_id: ConversationId
    ) -> None: ...
```

### Entries and paths

`ConversationTree` contains the `conversation_id`, the `leaf_id`, the `entries` in append order, and the fork `origin`.
Each entry has an `id` (`EntryId`), a `parent_id`, and a `created_at` time.
There are two entry kinds:

- `MessageEntry` holds one `message`.
- `ContextEntry` holds the effective `history` after a compaction or another history change, for example a pruning or a resumed run.

`tree.get_path(entry_id)` returns the entries from the root to `entry_id`.
An entry with a missing parent is a root, and the walk stops at a repeated ID.
A leaf of `None` gives an empty path.
`tree.get_history(entry_id)` returns the `history` of the last `ContextEntry` on the path, then the messages of the later message entries.
`tree.find_abandoned(leaf_id)` returns the entries of the active path after its common ancestor with the path to `leaf_id`.
`tree.is_compaction(entry)` tells whether a `ContextEntry` adds a new summary. Use it before you show a compaction to the user.

### Store rules

- `load` returns `tree.get_history(tree.leaf_id)`.
- `append` stores each message as a `MessageEntry` child of the leaf and moves the leaf to that entry.
- `commit(messages, history)` appends `messages` in the same way. When `history` differs from the new path history, it then appends a `ContextEntry` as the new leaf.
- `move_leaf` returns only when the new leaf is durable. An unknown entry raises `PersistenceError`.
- `fork` copies the path to `entry_id` into a new conversation with the same entry IDs. The new leaf is `entry_id`, and `origin` is a `ForkOrigin` with the source.
- `fork` sets the `conversation_id` of each copied message to the new conversation. It copies the deferred record of `entry_id` and no journal run. The source does not change.

A store with a stored linear history builds its tree with `build_linear_tree(conversation_id, messages, history=None)`.
Message `n` gets the ID `uuid5(conversation_id.root, f'entry-{n}')`, so the IDs stay the same at each load.
When `history` differs from `messages`, the tree ends with a `ContextEntry` leaf.

### Journal and deferred calls on a path

- A tree store that is also a `ConversationJournalStore` stores the messages of a step commit as children of the leaf.
- The store records the leaf at each run start. `load_journal` returns the path history as `messages` and all runs of the conversation as `runs`.
- Each `JournalRun` has `on_path`. It is `False` for a run on an abandoned branch.
- The server checks client request IDs over all runs, so a used ID stays used on every branch.
- A tree store that is also a `DeferredToolRequestStore` keeps each deferred record on the entry that was the leaf at save time.
- `load_deferred_requests` returns the record of the current leaf, and `clear_deferred_requests` removes only that record.
- A new child of a leaf with a record gets the same record, so a partial commit keeps the pending calls.

Pending calls stay answerable after a branch away from them and back.

### Turns

`get_turns(tree)` returns the turns of the active path as `ConversationTurn` values, the oldest first.
A turn is a prompt with all runs that work on it:

- A run with a new prompt starts a turn.
- A run with the answers of deferred calls continues the turn, also when it sends queued content of the user.
- A `resume` run continues the turn.
- A `continue_pending` run starts a turn, because its prompt is the report.

`run_ids` contains the runs in the order of their start. The function reads only the messages, so it also works for old conversations.
`prompt` is the text of the prompt, or `None` for a prompt without text.
`parent_id` is the leaf before the turn. A move of the leaf to `parent_id` removes the complete turn from the active path, with its waiting calls:

```python
turns = get_turns(await store.load_tree(conversation_id))
await store.move_leaf(conversation_id, turns[-1].parent_id)
```

### Branch and fork targets

`resolve_branch_target(tree, entry_id, mode)` returns the `BranchTarget` of a branch (`mode='branch'`) or a fork (`mode='fork'`):

- For a branch, a request with a user prompt selects its parent. `draft` holds the text of its prompt parts, and leaves out images and files. A prompt without text gives `None`.
- For a fork, that request selects itself, and `pending_prompt` is `True`. A resume run with no prompt answers the request.
- A response with tool calls selects its child request with the results of those calls. The child on the active path wins, otherwise the newest child.
- Any other entry selects itself.
- For a branch to the current leaf, `moved` is `False`. A fork always has `moved=True`.
- An unknown entry raises `PersistenceError`.

### Workspace changes

`get_workspace_tool_names(entries, tool_calls)` returns the names of the tool calls in `entries` that changed the workspace.
A call changes the workspace when its journal intent has an effect `kind` other than `read` and a `replay` of `unsafe`.
A call that settled as `deferred` never ran, so it does not count.
A branch does not restore workspace files or conversation state.

## `MessageCodec`

```python
codec = MessageCodec()
payload = codec.encode(message)
message = codec.decode(payload)
```

- `encode(message)` returns UTF-8 JSON bytes for the normalized `AgentMessage`.
- `decode(payload)` returns the normalized message.
- Invalid JSON or an invalid message raises `PersistenceError` with a source-safe message.

The codec stores the normalized message directly.

### Record compatibility

A newer Ovid Core release reads records that an older release wrote.
An older release cannot read a record that contains a part kind, a field, or a content item from a newer release.
`decode` raises `PersistenceError` for such a record.

These values appear only in records from a release with typed multimodal content:

- The part kinds `native_tool_call`, `native_tool_return`, `file`, and `opaque_response`
- A `user_prompt` part whose `content` is an array of content items
- The `content_file_digests` field, which each `tool_return` part contains

A record from a release with out-of-band tool metadata contains a `metadata` field in each `tool_return` part.
A record without this field decodes with `metadata=None`.
A `tool_return` part from an earlier release can hold a JSON object with `content` and `metadata` as its `content`.
That part stays valid, and the model receives that object again in a later run.

Upgrade each reader of a shared store before a writer.

A record from a release with message state can contain a `state` field.
A record without `state` decodes as `complete`.

A record can contain inline file bytes as Base64 text, which makes the record large.
An opaque part and a tool return with files contain data in the serialized form of Pydantic AI.
A later Pydantic AI release can change that form.

## `InMemoryConversationStore`

A process-local reference implementation:

```python
store = InMemoryConversationStore()
await store.append(conversation_id, messages)
loaded = await store.load(conversation_id)
```

An unknown conversation loads as an empty tree and an empty history.
The store implements `ConversationTreeStore`, `DeferredToolRequestStore`, and `ConversationJournalStore` with the rules of [Conversation trees](#conversation-trees).

Use this store for tests and temporary applications. It has no durability or external concurrency control.

## `ConversationLog`

`ConversationLog` contains the store rules of this page, so a store only has to keep records.
It builds the state of one conversation from the stored records, in the order in which the store added them:

```python
log = ConversationLog(conversation_id, [decode_record(payload) for payload in payloads])
```

These members give the state:

| Member | Value |
| --- | --- |
| `history` | The messages that `load` returns |
| `tree` | The `ConversationTree` with the active leaf |
| `pending` | The `DeferredToolRequests` at the active leaf, or `None` |
| `build_journal()` | The `ConversationJournal` with the runs, the tool calls and `on_path` of each run |

These methods do one operation of a store.
Each method changes the state of the log and returns the new records:

| Method | Operation of the store |
| --- | --- |
| `append_messages(messages)` | `append` |
| `commit(messages, history)` | `commit` |
| `append_entries(entries)` | `append_entries` |
| `set_pending(requests)` | `save_deferred_requests`, or `clear_deferred_requests` with `None` |
| `move_leaf(leaf_id)` | `move_leaf` |
| `fork(entry_id, new_conversation_id=...)` | `fork`. The records belong to the new conversation, and this log does not change. |

Store all records of one call in one transaction.
When the write fails, drop the log and build it again from the stored records.

`ConversationRecord` is the union of the record types. `kind` tells them apart.
`encode_record(record)` returns UTF-8 JSON bytes. `decode_record(payload)` returns the record, and raises `PersistenceError` for a payload that is not valid.

## Durable implementation pattern

This example is a complete store on SQLite. Copy it, and change it for your database.
The store keeps one append-only table of records, and builds a `ConversationLog` from the records of a conversation.
Each call of the store is one transaction, so it stores all of its records or none.

### Messages and compaction

`SqliteHistoryStore` implements `ConversationHistoryStore`. It is sufficient for an agent without approvals and without recovery:

```python title="agent_store.py"
import asyncio
import sqlite3
from collections.abc import Callable
from contextlib import closing
from pathlib import Path

from ovid_core.errors import PersistenceError
from ovid_core.messages import AgentMessage
from ovid_core.persistence import ConversationLog, ConversationRecord, decode_record, encode_record
from ovid_core.runtime import ConversationId

type Change = Callable[[ConversationLog], tuple[ConversationRecord, ...]]


class SqliteHistoryStore:
    def __init__(self, path: Path) -> None:
        self._path = path

    async def load(self, conversation_id: ConversationId) -> tuple[AgentMessage, ...]:
        return (await self._read(conversation_id)).history

    async def append(self, conversation_id: ConversationId, messages: tuple[AgentMessage, ...]) -> None:
        await self._write(conversation_id, lambda log: log.append_messages(messages))

    async def commit(
        self,
        conversation_id: ConversationId,
        messages: tuple[AgentMessage, ...],
        history: tuple[AgentMessage, ...],
    ) -> None:
        await self._write(conversation_id, lambda log: log.commit(messages, history))

    async def _read(self, conversation_id: ConversationId) -> ConversationLog:
        return await self._write(conversation_id, lambda log: ())

    async def _write(self, conversation_id: ConversationId, change: Change) -> ConversationLog:
        try:
            return await asyncio.to_thread(self._write_sync, conversation_id, change)
        except sqlite3.Error as error:
            raise PersistenceError('The conversation database is not available') from error

    def _write_sync(self, conversation_id: ConversationId, change: Change) -> ConversationLog:
        key = str(conversation_id)
        with closing(sqlite3.connect(self._path, isolation_level=None)) as connection:
            connection.execute(
                'CREATE TABLE IF NOT EXISTS records (id INTEGER PRIMARY KEY, conversation_id TEXT, payload TEXT)'
            )
            # The lock keeps another writer from adding a record between the read and the write.
            connection.execute('BEGIN IMMEDIATE')
            rows = connection.execute('SELECT payload FROM records WHERE conversation_id = ? ORDER BY id', (key,))
            log = ConversationLog(conversation_id, [decode_record(payload) for (payload,) in rows])
            connection.executemany(
                'INSERT INTO records (conversation_id, payload) VALUES (?, ?)',
                [(key, encode_record(record).decode()) for record in change(log)],
            )
            connection.execute('COMMIT')

        return log
```

SQLite syncs the file before `COMMIT` returns, so the records are durable when the method returns.
When `change` raises an error, the connection closes without a commit, and the database does not change.

### Approvals

A run that waits for an approval or an answer ends with `DeferredRunResult`.
The server continues it only with a `DeferredToolRequestStore`.
Add these methods to keep the pending calls at the leaf:

```python title="agent_store.py"
from ovid_core.tools import DeferredToolRequests


class SqliteApprovalStore(SqliteHistoryStore):
    async def load_deferred_requests(self, conversation_id: ConversationId) -> DeferredToolRequests | None:
        return (await self._read(conversation_id)).pending

    async def save_deferred_requests(self, conversation_id: ConversationId, requests: DeferredToolRequests) -> None:
        await self._write(conversation_id, lambda log: log.set_pending(requests))

    async def clear_deferred_requests(self, conversation_id: ConversationId) -> None:
        await self._write(conversation_id, lambda log: log.set_pending(None))
```

### Crash recovery

With a `ConversationJournalStore`, the server stores each step before the next step starts.
After a crash, the next run finds the open run and gives each open tool call a result.
A step adds its messages to the tree, and each other journal entry becomes a record:

```python title="agent_store.py"
from collections.abc import Sequence

from ovid_core.journal import ConversationJournal, JournalEntry


class SqliteJournalStore(SqliteApprovalStore):
    async def append_entries(self, conversation_id: ConversationId, entries: Sequence[JournalEntry]) -> None:
        await self._write(conversation_id, lambda log: log.append_entries(entries))

    async def load_journal(self, conversation_id: ConversationId) -> ConversationJournal:
        return (await self._read(conversation_id)).build_journal()
```

### Branches and forks

A `ConversationTreeStore` lets a user return to an earlier entry, or copy a path into a new conversation:

```python title="agent_store.py"
from ovid_core.persistence import ConversationTree
from ovid_core.runtime import EntryId


class SqliteConversationStore(SqliteJournalStore):
    async def load_tree(self, conversation_id: ConversationId) -> ConversationTree:
        return (await self._read(conversation_id)).tree

    async def move_leaf(self, conversation_id: ConversationId, leaf_id: EntryId | None) -> None:
        await self._write(conversation_id, lambda log: log.move_leaf(leaf_id))

    async def fork(
        self,
        conversation_id: ConversationId,
        entry_id: EntryId | None,
        *,
        new_conversation_id: ConversationId,
    ) -> None:
        records = (await self._read(conversation_id)).fork(entry_id, new_conversation_id=new_conversation_id)
        await self._write(new_conversation_id, lambda log: records)
```

### Check the store

`ConversationStoreSuite` contains tests for the store rules of this page.
Subclass it in the tests of your application:

```python title="test_agent_store.py"
from pathlib import Path

import pytest

from agent_store import SqliteConversationStore
from ovid_core.persistence import ConversationStore
from ovid_core.testing import ConversationStoreSuite


class TestSqliteConversationStore(ConversationStoreSuite):
    @pytest.fixture(autouse=True)
    def set_path(self, tmp_path: Path) -> None:
        self.path = tmp_path / 'agent.db'

    async def open_store(self) -> SqliteConversationStore:
        return SqliteConversationStore(self.path)

    async def crash_store(self, store: ConversationStore) -> None:
        """The store keeps nothing open between two calls, so a crash leaves nothing to drop."""
```

The suite skips the cases of each protocol that a store does not implement. The reason of a skip names the missing feature.
[Test an agent](../guides/test-an-agent.md#check-a-store) describes the suites of the other stores.

The example reads all records of a conversation for each call.
For long conversations, keep the state in memory, and read the table only when the store opens.
The application must also prevent duplicate append operations during transport retries.

## Conversation state

Import `ConversationStateStore`, `InMemoryConversationStateStore`, and `CONVERSATION_STATE_SERVICE_KEY` from `ovid_core.conversation_state`.
A conversation state store keeps one JSON value for each conversation and namespace. The model does not see this state, and the store does not change transcript formats.

```python
async def load(conversation_id: ConversationId, namespace: str) -> tuple[JsonValue, str] | None: ...

async def save(
    conversation_id: ConversationId,
    namespace: str,
    value: JsonValue,
    *,
    expected_revision: str | None,
) -> str: ...
```

The contract is:

1. An absent value loads as `None`. A stored value loads with its opaque revision.
2. `expected_revision=None` saves only when no value exists.
3. A non-null expected revision must match the current revision.
4. Every successful save returns a new revision.
5. A revision mismatch raises `PersistenceConflictError`. Other backend failures raise `PersistenceError` with source-safe details.

Use the namespace form `<package>.<name>`, for example `acme.notes`. Core does not detect collisions. The `ovid.` prefix is reserved for Ovid packages.

`InMemoryConversationStateStore` keeps a JSON copy of each value in process memory. It makes no durability claim.

Bind a store under `CONVERSATION_STATE_SERVICE_KEY` (`ovid_core.conversation_state`, API 1) so that plugin capabilities resolve it by key:

```python
ref = AgentServiceRef(key=CONVERSATION_STATE_SERVICE_KEY)
services = AgentServices((AgentServiceBinding(ref=ref, value=store, provider='app'),))
state = services.resolve(ref)
revision = await state.save(conversation_id, 'acme.notes', ['note'], expected_revision=None)
```

State does not follow the transcript. An undo or a fork of the transcript does not change the stored state.
