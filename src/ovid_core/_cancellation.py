import asyncio
from collections.abc import Awaitable


async def run_to_completion[Result](operation: Awaitable[Result]) -> Result:
    """Finish `operation` also when the caller is cancelled, and raise the cancellation only after it."""
    task = asyncio.ensure_future(operation)
    cancellation = None
    while not task.done():
        try:
            await asyncio.wait({task})
        except asyncio.CancelledError as error:
            # An AnyIO scope cancels its task again and again until the task ends.
            cancellation = error

    if cancellation is None:
        return task.result()
    if not task.cancelled():
        # This marks the failure as retrieved, because the caller gets the cancellation instead.
        task.exception()
    raise cancellation
