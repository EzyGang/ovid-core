from tests.documentation.doc_blocks import load_page_module


load_page_module('docs/content/api/persistence.md', 'agent_store.py')
TestSqliteConversationStore = load_page_module(
    'docs/content/api/persistence.md', 'test_agent_store.py'
).TestSqliteConversationStore
