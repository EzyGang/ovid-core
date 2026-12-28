import unittest

from tests.documentation.doc_blocks import load_page_module


PAGE = 'docs/content/guides/test-an-agent.md'
AGENT_TESTS = load_page_module(PAGE, 'test_weather_agent.py')
test_run = AGENT_TESTS.test_the_agent_answers_with_the_weather_of_the_tool
test_approval = AGENT_TESTS.test_a_denied_call_does_not_run
test_server = AGENT_TESTS.test_the_server_stores_the_run_of_an_authorized_user
test_stdio_server = AGENT_TESTS.test_the_client_gets_the_answer_the_events_and_the_errors
TestStateStore = load_page_module(PAGE, 'test_state_store.py').TestStateStore


def test_unittest_runs_the_cases_of_a_suite() -> None:
    case = load_page_module(PAGE, 'test_state_store_unittest.py').StateStoreTest
    result = unittest.TestResult()

    unittest.defaultTestLoader.loadTestsFromTestCase(case).run(result)

    assert (result.failures, result.errors) == ([], [])
    assert result.testsRun > len(result.skipped)
    assert [reason for _, reason in result.skipped] == [
        'StateStoreTest sets durable = False: the store loses its data when it closes'
    ]
