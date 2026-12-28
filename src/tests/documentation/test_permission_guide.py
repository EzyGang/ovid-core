from tests.documentation.doc_blocks import load_page_module


PAGE = 'docs/content/guides/control-permissions.md'
load_page_module(PAGE, 'notes_agent.py')
test_policy = load_page_module(
    PAGE, 'test_notes_agent.py'
).test_a_rule_allows_the_drafts_and_the_user_answers_the_other_notes
