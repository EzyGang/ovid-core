from collections.abc import AsyncIterator

import pytest

from tests.mcp.oauth_server import FakeOAuthServer, serve_fake_oauth_server


@pytest.fixture
async def fake() -> AsyncIterator[FakeOAuthServer]:
    async with serve_fake_oauth_server() as server:
        yield server
