from dataclasses import replace
from pathlib import Path

import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel

from ovid_core.agents import AgentDefinition
from ovid_core.capabilities import BaseCapability, CapabilityContributions
from ovid_core.errors import ExtensionCollisionError
from ovid_core.messages.content import BinaryContent
from ovid_core.read import ReadArguments, ReadCapability, ReadTool, Resource, ResourceLimits, ResourceRouter
from ovid_core.routing.models import ModelRef
from ovid_core.runtime.identifiers import ConversationId
from ovid_core.skills import SkillLibraryConfig, SkillsCapability
from ovid_core.tools import ToolPresentation
from tests.support.agent_helpers import create_agent_factory
from tests.support.code_mode_consumer import call_code, run_code_mode
from tests.support.resource_consumer import (
    FakePages,
    FakeScheme,
    HandlerCapability,
    get_mounted_read,
    read_context,
    read_definition,
    read_factory,
)


SKILL = '---\nname: demo\ndescription: The demo skill.\n---\nUse demo.\n'


async def test_agent_run_reads_skills_and_hides_an_unloaded_deferred_capability(tmp_path: Path) -> None:
    (tmp_path / 'demo').mkdir()
    (tmp_path / 'demo' / 'SKILL.md').write_text(SKILL)
    paths = ('skill://demo', 'lazy://a')
    returns: list[str] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        parts = [part for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]
        returns[:] = [part.model_response_str() for part in parts]
        if len(parts) < len(paths):
            assert 'read' in [tool.name for tool in info.function_tools]
            return ModelResponse(parts=(ToolCallPart('read', {'path': paths[len(parts)]}, f'read-{len(parts)}'),))

        return ModelResponse(parts=(TextPart('done'),))

    lazy = replace(HandlerCapability(id='lazy', schemes=(FakeScheme('lazy', 'lazy'),)), defer_loading=True)
    definition = AgentDefinition[None, str](
        model=ModelRef(name='primary'),
        deps_type=type(None),
        output_type=str,
        capabilities=(
            SkillsCapability[None](id='skills', config=SkillLibraryConfig(directories=(tmp_path,))),
            lazy,
            ReadCapability[None](),
        ),
    )
    agent = await create_agent_factory({'primary': FunctionModel(respond, model_name='reader')}).build(definition)

    result = await agent.run('Read the skill.', deps=None, conversation_id=ConversationId.new())

    assert result.output == 'done'
    assert returns == [
        f'URL: skill://demo\nContent type: text/markdown\nWindow: from 1 of 5\n\n{SKILL}',
        'Cannot read `lazy://a` (unsupported): The `lazy` scheme needs the capability `lazy`. Load it first.',
    ]


async def test_a_script_read_returns_the_text_result_and_an_image_or_a_read_error_fails_the_call() -> None:
    image = Resource(
        text='a.png', files=(BinaryContent(data=b'eA==', media_type='image/png'),), content_type='image/png'
    )
    text = Resource(text='scheme text', tag='A1B2')
    handlers = HandlerCapability(
        schemes=(FakeScheme('docs', 'docs', resource=text), FakeScheme('figures', 'figure', resource=image))
    )
    code = '\n'.join(
        (
            "results = [') -> ReadScriptResult:' in api(name='read'), await read(path='docs://a')]",
            "for path in ('figure://1', 'nope://x'):",
            '    try:',
            '        await read(path=path)',
            '    except Exception as error:',
            '        results.append(str(error))',
            'results',
        )
    )

    run = await run_code_mode([[call_code(code)]], capabilities=(handlers, ReadCapability[None]()))

    assert run.get_returns(1)['rc1'].content == [
        True,
        {'path': 'docs://a', 'text': 'scheme text', 'offset': 1, 'total': 1, 'truncated': False, 'tag': 'A1B2'},
        '`figure://1` is image/png content, and a script gets only text. Call `read` directly to see it.',
        'Cannot read `nope://x` (unsupported): No handler reads the `nope` scheme',
    ]


async def test_extended_agent_routes_the_handlers_of_the_new_capabilities() -> None:
    factory = read_factory()
    prepared = await factory.prepare(read_definition())
    capability = HandlerCapability(schemes=(FakeScheme('docs', 'docs'),))

    extended = factory.extend_prepared(prepared, (capability,))
    result = (
        await get_mounted_read(extended).contributions.tools[0].execute(read_context(), ReadArguments(path='docs://a'))
    )

    assert factory.extend_prepared(prepared, ()) is prepared
    assert str(result.content).endswith('scheme text')
    assert [descriptor.id for descriptor in extended.context.capabilities] == ['read', 'handlers']


async def test_read_tool_is_added_when_a_handler_can_serve_it_and_a_fallback_only_joins_it() -> None:
    factory = read_factory(formats=(FakePages(),))
    definition = AgentDefinition[None, str](model=ModelRef(name='primary'), deps_type=type(None), output_type=str)
    fallback = FakeScheme('off', 'file', resource=Resource(text='Files are off.'))
    prepared = await factory.prepare(definition)

    assert factory.mount_read_tool(prepared, fallback_schemes=(fallback,)) is prepared

    extended = factory.extend_prepared(prepared, (HandlerCapability(schemes=(FakeScheme('docs', 'docs'),)),))
    mounted = factory.mount_read_tool(
        extended, limits=ResourceLimits(output_chars=40_000), fallback_schemes=(fallback,)
    )

    assert (extended.context.resource_schemes, extended.context.content_formats) == (('docs',), ('pages',))
    assert mounted.context.resource_schemes == ('docs', 'file')
    read = get_mounted_read(mounted)
    assert read.limits.output_chars == 40_000
    result = await read.contributions.tools[0].execute(read_context(), ReadArguments(path='notes.txt'))
    assert 'Files are off.' in str(result.content)


async def test_a_second_tool_named_read_raises_the_duplicate_tool_error() -> None:
    native = ReadTool[None](ResourceRouter(), ResourceLimits())
    native.id = 'ovid_native.files.read'
    native.presentation = ToolPresentation(wire_name='read')
    files = BaseCapability[None](id='files', contributions=CapabilityContributions[None](tools=(native,)))
    agent = await create_agent_factory({'primary': TestModel()}).build(read_definition(files))

    with pytest.raises(ExtensionCollisionError, match="Tool name 'read' comes from capability 'files'"):
        await agent.run('Read.', deps=None)
