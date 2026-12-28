import ast
import re
import sys
import textwrap
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType


REPOSITORY = Path(__file__).parents[3]


@dataclass(frozen=True, slots=True)
class CodeBlock:
    page: str
    line: int
    title: str | None
    source: str

    @property
    def is_native(self) -> bool:
        return re.search(r'^\s*(from|import) ovid_native', self.source, re.MULTILINE) is not None

    def parse(self) -> ast.Module:
        """Parse the block. A documentation block can use `await` outside a function."""
        code = compile(
            self.source, f'{self.page}:{self.line}', 'exec', ast.PyCF_ONLY_AST | ast.PyCF_ALLOW_TOP_LEVEL_AWAIT
        )
        assert isinstance(code, ast.Module)

        return code


def read_blocks() -> list[CodeBlock]:
    pages = [REPOSITORY / 'README.md', *sorted((REPOSITORY / 'docs/content').rglob('*.md'))]

    return [block for page in pages for block in _read_page(page)]


def _read_page(page: Path) -> Iterator[CodeBlock]:
    text = page.read_text(encoding='utf-8')
    fence = re.compile(
        r'^(?P<indent> *)```python(?: title="(?P<title>[^"]+)")?\n(?P<source>.*?)^(?P=indent)```$', re.M | re.S
    )
    for match in fence.finditer(text):
        yield CodeBlock(
            page=page.relative_to(REPOSITORY).as_posix(),
            line=text.count('\n', 0, match.start('source')) + 1,
            title=match['title'],
            source=textwrap.dedent(match['source']),
        )


def load_page_module(page: str, title: str) -> ModuleType:
    """Run the blocks of a page with this title as one module that the later blocks can import."""
    module = ModuleType(title.removesuffix('.py'))
    source = '\n\n'.join(block.source for block in read_blocks() if (block.page, block.title) == (page, title))
    sys.modules[module.__name__] = module
    exec(compile(source, f'{page}:{title}', 'exec'), vars(module))

    return module
