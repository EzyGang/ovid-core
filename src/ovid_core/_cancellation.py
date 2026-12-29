import asyncio
from collections.abc import Awaitable


async def run_to_completion[Result](operation: Awaitable[Result]) -> Result:
    """Finish `operation` also when the caller is cancelled, and raise the cancellation only after it."""
    task = asyncio.ensure_future(operation)
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        await task
        raise
