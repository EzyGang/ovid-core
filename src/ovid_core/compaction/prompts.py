from ovid_core.compaction.transcript import serialize_conversation
from ovid_core.messages.models import AgentMessage
from ovid_core.models import BaseModel


SUMMARY_INSTRUCTIONS = """The messages above are a conversation to summarize.
Create a structured context checkpoint that another agent will use to continue the work.

Use this exact format:

## Goal
[Current objective]

## Constraints & Preferences
- [Requirements and constraints]

## Progress
### Done
- [x] [Completed work]

### In Progress
- [ ] [Current work]

### Blocked
- [Current blockers]

## Key Decisions
- **[Decision]**: [Rationale]

## Next Steps
1. [Next action]

## Critical Context
- [Exact paths, symbols, errors, and data needed to continue]

Preserve exact file paths, function names, commands, and error messages.
Do not continue the conversation. Output only the summary."""


class SummaryRequest(BaseModel):
    """The messages to summarize, and the summary of the messages before them that the new summary replaces."""

    messages: tuple[AgentMessage, ...]
    previous: str | None = None
    instructions: str | None = None


def build_summary_prompt(request: SummaryRequest) -> str:
    """Return the default prompt of `AgentSummarizer`. It updates the previous summary when there is one."""
    prompt = f'<conversation>\n{serialize_conversation(request.messages)}\n</conversation>\n\n'
    if request.previous is not None:
        prompt += f'<previous-summary>\n{request.previous}\n</previous-summary>\n\n'
        prompt += (
            'Update the previous summary with the new conversation while preserving still-relevant information.\n\n'
        )
    prompt += SUMMARY_INSTRUCTIONS
    if request.instructions:
        prompt += f'\n\nAdditional focus: {request.instructions.strip()}'
    return prompt
