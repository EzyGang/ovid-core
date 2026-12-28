# Questions about images

`ovid_native.images` lets a model without image input ask a second model about an image file.
`ViewImageCapability` adds the tool `view_image`, which sends the file and a question to a vision agent and returns its text answer.

## Install the extra

The tool reads the type and the size of an image with Pillow, so it needs the `images` extra:

```bash
uv add 'ovid-native[images]'
```

Without the extra, an import of `ovid_native.images.capability` raises `ModuleNotFoundError` with the name of the extra.
All other modules of Ovid Native work without it.

## Add the tool only to a model without image input

The description of the tool tells the model that it cannot read images itself.
This is wrong for a model with image input, so check the model before you add the capability.
Give a model with image input the `ImageFormatHandler` instead, and its `read` tool then returns images:

```python
from dataclasses import replace

from ovid_core.agents import AgentDefinition, AgentFactory
from ovid_core.capabilities import BaseCapability, CapabilityContributions
from ovid_core.read.images import ImageFormatHandler
from ovid_core.routing.models import ModelRef
from ovid_native.images.capability import ViewImageCapability


async def add_image_support(factory: AgentFactory, definition: AgentDefinition[None, str]) -> AgentDefinition[None, str]:
    prepared = await factory.prepare(definition)
    if prepared.context.image_input:
        images = CapabilityContributions(content_formats=(ImageFormatHandler(),))
        return replace(definition, capabilities=(*definition.capabilities, BaseCapability(id='images', contributions=images)))

    vision = await factory.build(
        AgentDefinition[None, str](
            model=ModelRef(name='vision'),
            deps_type=type(None),
            output_type=str,
            instructions=('Answer the question about the image. Describe only what the image shows.',),
        )
    )
    view_image = ViewImageCapability(agent=vision, model='vision')
    return replace(definition, capabilities=(*definition.capabilities, view_image))
```

The agent definition must bind the workspace service, as [Add native tools to an agent](index.md#add-native-tools-to-an-agent) shows.
The configuration must contain a model with the name `vision`, and this model must accept images.

## Configure the tool

| Argument | Default | Meaning |
| --- | --- | --- |
| `agent` | required | The agent that answers. It gets the question and the image, and no dependencies. |
| `model` | required | A name of the vision model for the result metadata |
| `max_bytes` | 5 MiB | The size limit of an image |
| `workspace` | `default` | The name of the workspace binding |
| `wire_names`, `descriptions` | none | Another name or description. The key of the tool is `view`. |
| `instructions` | none | Instructions for the model that calls the tool |

Set `descriptions={'view': ...}` when you want to add the tool to a model with image input, for example to get the opinion of a second model.

The tool ID is `ovid_native.images.view`.
The tool needs no approval, its effect is `read` and `safe`, and a `run_code` script cannot call it.
The image leaves your computer when the vision model runs at a provider.

## Results

The result is the text answer of the vision agent.
The metadata contains the `path`, the `width` and the `height` of the image, and the `model`.

The call fails with a message for the model in these conditions:

- The path is not valid, or the file does not exist.
- The file is larger than `max_bytes`.
- The file is not a PNG, JPEG, GIF, or WebP image.
- The vision agent has a tool that waits for an approval. Give the vision agent no such tool.
