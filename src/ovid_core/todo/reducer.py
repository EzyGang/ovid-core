from collections.abc import Callable
from typing import cast

from ovid_core.todo.errors import TodoDuplicateError, TodoLimitError, TodoOperationError, TodoTargetNotFoundError
from ovid_core.todo.models import TodoArgs, TodoInitPhase, TodoItem, TodoLimits, TodoOperation, TodoPhase, TodoStatus


type _Phases = tuple[TodoPhase, ...]


def reduce_todos(phases: _Phases, arguments: TodoArgs, *, limits: TodoLimits) -> _Phases:
    """Apply one operation to `phases`, which are valid, and keep at most one active task.

    `TodoArgs` guarantees the fields that an operation needs.
    """
    match arguments.op:
        case TodoOperation.VIEW:
            raise TodoOperationError('view does not mutate todo state')
        case TodoOperation.INIT:
            updated = _initialize(arguments)
        case TodoOperation.APPEND:
            updated = _append(phases, cast(str, arguments.phase), cast(tuple[str, ...], arguments.items))
        case TodoOperation.START:
            updated = _start(phases, cast(str, arguments.task))
        case TodoOperation.REMOVE:
            updated = _remove(phases, arguments)
        case _:
            updated = _change_status(phases, arguments)

    validate_todos(updated, limits)
    return _keep_one_active(updated)


def validate_todos(phases: _Phases, limits: TodoLimits) -> None:
    if len(phases) > limits.max_phases:
        raise TodoLimitError(f'todo list exceeds the phase limit of {limits.max_phases}')

    phase_names: set[str] = set()
    task_contents: set[str] = set()

    for phase in phases:
        if phase.name in phase_names:
            raise TodoDuplicateError(f'duplicate todo phase: {phase.name!r}')
        phase_names.add(phase.name)

        if len(phase.tasks) > limits.max_tasks_per_phase:
            raise TodoLimitError(f'todo phase {phase.name!r} exceeds the task limit of {limits.max_tasks_per_phase}')

        for task in phase.tasks:
            if task.content in task_contents:
                raise TodoDuplicateError(f'duplicate todo task: {task.content!r}')
            task_contents.add(task.content)

    if len(task_contents) > limits.max_tasks:
        raise TodoLimitError(f'todo list exceeds the task limit of {limits.max_tasks}')


def _initialize(arguments: TodoArgs) -> _Phases:
    definitions = arguments.list
    if definitions is None:
        phase, items = cast(str, arguments.phase), cast(tuple[str, ...], arguments.items)
        definitions = (TodoInitPhase(phase=phase, items=items),)

    return tuple(_build_phase(definition.phase, definition.items) for definition in definitions)


def _append(phases: _Phases, name: str, items: tuple[str, ...]) -> _Phases:
    added = _build_phase(name, items)
    if all(phase.name != name for phase in phases):
        return (*phases, added)

    return tuple(
        TodoPhase(name=name, tasks=(*phase.tasks, *added.tasks)) if phase.name == name else phase for phase in phases
    )


def _start(phases: _Phases, content: str) -> _Phases:
    if _find_task(phases, content).status == TodoStatus.BLOCKED:
        raise TodoOperationError(f'blocked todo task cannot be started: {content!r}')

    return _activate(phases, content)


def _remove(phases: _Phases, arguments: TodoArgs) -> _Phases:
    if arguments.task is not None:
        target = _find_task(phases, arguments.task)
        remaining: list[TodoPhase] = []
        for phase in phases:
            tasks = tuple(task for task in phase.tasks if task is not target)
            remaining.append(TodoPhase(name=phase.name, tasks=tasks))
        return tuple(remaining)
    if arguments.phase is not None:
        target_phase = _find_phase(phases, arguments.phase)
        return tuple(phase for phase in phases if phase is not target_phase)
    return ()


def _change_status(phases: _Phases, arguments: TodoArgs) -> _Phases:
    """Close, block or unblock one task, the tasks of one phase, or all tasks. The task wins over the phase."""
    if arguments.task is not None:
        selected = {_find_task(phases, arguments.task).content}
    elif arguments.phase is not None:
        selected = {task.content for task in _find_phase(phases, arguments.phase).tasks}
    else:
        selected = {task.content for phase in phases for task in phase.tasks}

    def change(task: TodoItem) -> TodoItem:
        return _change_task(task, arguments) if task.content in selected else task

    return _map_tasks(phases, change)


def _change_task(task: TodoItem, arguments: TodoArgs) -> TodoItem:
    is_closed = task.status in {TodoStatus.COMPLETED, TodoStatus.ABANDONED}
    match arguments.op:
        case TodoOperation.DONE:
            return TodoItem(content=task.content, status=TodoStatus.COMPLETED)
        case TodoOperation.DROP:
            return TodoItem(content=task.content, status=TodoStatus.ABANDONED)
        case TodoOperation.BLOCK if not is_closed:
            return TodoItem(content=task.content, status=TodoStatus.BLOCKED, blocker=arguments.reason)
        case TodoOperation.UNBLOCK if task.status == TodoStatus.BLOCKED:
            return TodoItem(content=task.content, status=TodoStatus.PENDING)
        case _:
            return task


def _keep_one_active(phases: _Phases) -> _Phases:
    """Keep the first active task, or start the first pending one."""
    tasks = [task for phase in phases for task in phase.tasks]
    for status in (TodoStatus.IN_PROGRESS, TodoStatus.PENDING):
        for task in tasks:
            if task.status == status:
                return _activate(phases, task.content)

    return phases


def _activate(phases: _Phases, content: str) -> _Phases:
    def change(task: TodoItem) -> TodoItem:
        if task.content == content:
            return TodoItem(content=content, status=TodoStatus.IN_PROGRESS)
        if task.status == TodoStatus.IN_PROGRESS:
            return TodoItem(content=task.content, status=TodoStatus.PENDING)
        return task

    return _map_tasks(phases, change)


def _map_tasks(phases: _Phases, change: Callable[[TodoItem], TodoItem]) -> _Phases:
    return tuple(TodoPhase(name=phase.name, tasks=tuple(map(change, phase.tasks))) for phase in phases)


def _build_phase(name: str, items: tuple[str, ...]) -> TodoPhase:
    return TodoPhase(name=name, tasks=tuple(TodoItem(content=item) for item in items))


def _find_task(phases: _Phases, content: str) -> TodoItem:
    for phase in phases:
        for task in phase.tasks:
            if task.content == content:
                return task

    raise TodoTargetNotFoundError(f'todo task not found: {content!r}')


def _find_phase(phases: _Phases, name: str) -> TodoPhase:
    for phase in phases:
        if phase.name == name:
            return phase

    raise TodoTargetNotFoundError(f'todo phase not found: {name!r}')
