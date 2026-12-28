import annotationlib
import ast
import importlib
import inspect
import pkgutil
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cache
from types import ModuleType
from typing import Any, get_origin

import ovid_core
from tests.documentation.doc_blocks import CodeBlock


# Packages that an application installs for the examples, and modules that a page defines.
NOT_INSTALLED = {'agent_store', 'coding_agent', 'local_server', 'logfire', 'opentelemetry'}


@dataclass(frozen=True, slots=True)
class Instance:
    of: type[Any]


type Found = type[Any] | Callable[..., Any] | ModuleType | Instance | None


@dataclass(slots=True)
class NameChecker(ast.NodeVisitor):
    """Collect the names of a page that do not exist in the installed packages, without running a block.

    `names` maps each name of the page to its imported object, or to the class of the instance that it holds.
    """

    names: dict[str, Found] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)
    block: CodeBlock | None = None

    def check(self, block: CodeBlock) -> None:
        self.block = block
        self.visit(block.parse())

    def _report(self, node: ast.AST, problem: str) -> None:
        assert self.block is not None and isinstance(node, ast.stmt | ast.expr)
        self.problems.append(f'{self.block.page}:{self.block.line + node.lineno - 1}: {problem}')

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self._import(node, alias.name)
            self.names[(alias.asname or alias.name).split('.')[0]] = None

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        assert node.module is not None
        module = self._import(node, node.module)
        for alias in node.names:
            found = getattr(module, alias.name, None)
            if module is not None and not hasattr(module, alias.name):
                self._report(node, f'{node.module} has no {alias.name}')
            self.names[alias.asname or alias.name] = found if node.module.startswith('ovid_') else None

    def _import(self, node: ast.stmt, module: str) -> ModuleType | None:
        try:
            return importlib.import_module(module)
        except ModuleNotFoundError:
            if module.split('.')[0] not in NOT_INSTALLED:
                self._report(node, f'module {module} does not exist')
            return None

    def visit_Assign(self, node: ast.Assign) -> None:
        self.generic_visit(node)
        for target in node.targets:
            if isinstance(target, ast.Name):
                self.names[target.id] = self._resolve(node.value)

    def visit_With(self, node: ast.With | ast.AsyncWith) -> None:
        self.generic_visit(node)
        for item in node.items:
            if isinstance(item.optional_vars, ast.Name):
                self.names[item.optional_vars.id] = self._resolve(item.context_expr)

    visit_AsyncWith = visit_With

    def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        outer = self.names.copy()
        for argument in ast.walk(node.args):
            if isinstance(argument, ast.arg):
                self.names[argument.arg] = _get_instance(self._resolve(argument.annotation))
        self.generic_visit(node)
        self.names = {**outer, node.name: None}

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_For(self, node: ast.For | ast.AsyncFor) -> None:
        self._hide(node.target)
        self.generic_visit(node)

    visit_AsyncFor = visit_For

    def visit_GeneratorExp(self, node: ast.GeneratorExp | ast.ListComp | ast.SetComp | ast.DictComp) -> None:
        outer = self.names.copy()
        for generator in node.generators:
            self._hide(generator.target)
        self.generic_visit(node)
        self.names = outer

    visit_ListComp = visit_SetComp = visit_DictComp = visit_GeneratorExp

    def _hide(self, target: ast.expr) -> None:
        self.names.update({name.id: None for name in ast.walk(target) if isinstance(name, ast.Name)})

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.names[node.name] = None
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self.generic_visit(node)
        owner = self._resolve(node.value)
        if owner is not None and not _has_attribute(owner, node.attr):
            self._report(node, f'{ast.unparse(node.value)} has no {node.attr}')

    def visit_Call(self, node: ast.Call) -> None:
        self.generic_visit(node)
        function = self._resolve(node.func)
        if not callable(function):
            return
        parameters = _get_signature(function).parameters.values()
        if any(parameter.kind is parameter.VAR_KEYWORD for parameter in parameters):
            return
        known = {parameter.name for parameter in parameters}
        unknown = {keyword.arg for keyword in node.keywords if keyword.arg} - known
        for name in sorted(unknown):
            self._report(node, f'{ast.unparse(node.func)} has no argument {name}')

    def _resolve(self, node: ast.expr | None) -> Found:
        """Return the object of an expression, an `Instance` of its class, or `None` when it is not known."""
        match node:
            case ast.Name(id=name):
                return self.names[name] if name in self.names else _find_public_name(name)
            case ast.Subscript(value=value) | ast.Await(value=value):
                return self._resolve(value)
            case ast.Attribute(value=value, attr=name):
                owner = self._resolve(value)
                if not isinstance(owner, Instance):
                    return getattr(owner, name, None)
                return method if inspect.isroutine(method := getattr(owner.of, name, None)) else None
            case ast.Call(func=function):
                called = self._resolve(function)
                if inspect.isclass(called):
                    return Instance(called)
                return _get_instance(_get_signature(called).return_annotation) if inspect.isroutine(called) else None
            case _:
                return None


@cache
def _collect_public_names() -> dict[str, Found]:
    """Map each class and function of `ovid_core` to its object. Documentation blocks can leave out an import."""
    modules = [
        importlib.import_module(module.name)
        for module in pkgutil.walk_packages(ovid_core.__path__, 'ovid_core.')
        if '._' not in module.name
    ]

    return {
        name: value
        for module in modules
        for name, value in vars(module).items()
        if not name.startswith('_') and getattr(value, '__module__', '').startswith('ovid_core')
    }


def _find_public_name(name: str) -> Found:
    """Find a name that the page does not define. The pages use some variables without their assignment."""
    usual = {
        'agent': 'OvidAgent',
        'factory': 'AgentFactory',
        'registrar': 'PluginRegistrar',
        'result': 'RunResult',
        'server': 'StdioAgentServer',
        'store': 'InMemoryConversationStore',
        'stream': 'AgentStream',
    }
    names = _collect_public_names()

    return _get_instance(names[usual[name]]) if name in usual else names.get(name)


def _get_signature(function: Callable[..., Any]) -> inspect.Signature:
    return inspect.signature(function, annotation_format=annotationlib.Format.FORWARDREF)


def _get_instance(annotation: Found) -> Instance | None:
    of = get_origin(annotation) or annotation

    return Instance(of) if inspect.isclass(of) and of.__module__.startswith('ovid_') else None


def _has_attribute(owner: Found, name: str) -> bool:
    if not isinstance(owner, Instance):
        return hasattr(owner, name)
    if hasattr(owner.of, name) or any(name in getattr(base, '__annotations__', {}) for base in owner.of.__mro__):
        return True

    return any(
        re.search(rf'self\.{name}\b', inspect.getsource(base)) is not None
        for base in owner.of.__mro__
        if base.__module__.startswith('ovid_')
    )
