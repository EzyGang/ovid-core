from collections import defaultdict

import pytest

from tests.documentation.doc_blocks import CodeBlock, read_blocks
from tests.documentation.name_checker import NameChecker


BLOCKS = read_blocks()
CORE_PAGES: dict[str, list[CodeBlock]] = defaultdict(list)
for block in BLOCKS:
    if not block.is_native:
        CORE_PAGES[block.page].append(block)


@pytest.mark.parametrize(
    'block', BLOCKS, ids=lambda block: f'{block.page}:{block.line}{"-syntax-only" if block.is_native else ""}'
)
def test_each_python_block_has_a_valid_syntax(block: CodeBlock) -> None:
    block.parse()


@pytest.mark.parametrize('page', CORE_PAGES)
def test_each_name_of_a_page_exists(page: str) -> None:
    """The CI of core has no `ovid_native`, so a block that imports it gets only the check of its syntax."""
    checker = NameChecker()
    for block in CORE_PAGES[page]:
        checker.check(block)

    assert checker.problems == []


def test_the_check_finds_a_name_that_does_not_exist() -> None:
    source = """
from ovid_core.agents import AgentFactory, MissingFactory

factory = AgentFactory(config=config, models=models)
agent = await factory.create(definition)
result = await (await factory.build(definition)).start('Go.')
"""
    checker = NameChecker()

    checker.check(CodeBlock(page='page.md', line=10, title=None, source=source))

    assert checker.problems == [
        'page.md:11: ovid_core.agents has no MissingFactory',
        'page.md:13: AgentFactory has no argument models',
        'page.md:14: factory has no create',
        'page.md:15: await factory.build(definition) has no start',
    ]
