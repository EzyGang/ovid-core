import asyncio

import pytest

from ovid_core._cancellation import run_to_completion


async def _start_cancelled(operation: asyncio.Future[str]) -> asyncio.Task[str]:
    caller = asyncio.create_task(run_to_completion(operation))
    for _ in range(3):
        await asyncio.sleep(0)
        caller.cancel()
    await asyncio.sleep(0)
    assert not caller.done()
    return caller


async def test_a_caller_that_is_not_cancelled_gets_the_result_or_the_failure() -> None:
    async def fail() -> None:
        raise ValueError('failed')

    assert await run_to_completion(asyncio.sleep(0, 'result')) == 'result'
    with pytest.raises(ValueError, match='failed'):
        await run_to_completion(fail())


@pytest.mark.parametrize('end', ['result', 'failure', 'cancellation'])
async def test_a_caller_that_is_cancelled_again_and_again_gets_the_cancellation_after_the_end(end: str) -> None:
    operation: asyncio.Future[str] = asyncio.get_running_loop().create_future()
    caller = await _start_cancelled(operation)

    if end == 'result':
        operation.set_result('saved')
    elif end == 'failure':
        operation.set_exception(ValueError('failed'))
    else:
        operation.cancel()

    with pytest.raises(asyncio.CancelledError):
        await caller
