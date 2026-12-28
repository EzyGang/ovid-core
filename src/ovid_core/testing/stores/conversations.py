from ovid_core.testing.stores._deferred import DeferredCases
from ovid_core.testing.stores._history import HistoryCases
from ovid_core.testing.stores._journal import JournalCases
from ovid_core.testing.stores._tree import TreeCases


class ConversationStoreSuite(HistoryCases, DeferredCases, JournalCases, TreeCases):
    """The contract of a `ConversationStore` and of each optional protocol that the store implements.

    A case of a protocol that the store does not implement is skipped, and the reason names the missing feature.
    """
