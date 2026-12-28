from tests.documentation.doc_blocks import load_page_module


PAGE = 'docs/content/guides/serve-a-local-application.md'
load_page_module(PAGE, 'local_server.py')
test_server = load_page_module(PAGE, 'test_local_server.py').test_the_client_signs_in_and_reads_a_background_task
