import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from vision.memory import MemoryAccessDenied, MemoryStore


class FakeVectorIndex:
    def __init__(self):
        self.documents = {}

    def upsert(self, record_id, text, namespace, status):
        self.documents[record_id] = (text, namespace, status)

    def delete(self, record_id):
        self.documents.pop(record_id, None)

    def search(self, query, limit):
        return list(self.documents)[:limit]


class MemoryStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        root = Path(self.temp_dir.name)
        self.vectors = FakeVectorIndex()
        self.store = MemoryStore(
            db_path=root / "memory.db",
            chroma_path=root / "chroma",
            vector_index=self.vectors,
        )
        self.permission_patch = patch("vision.memory.check_permission", return_value=True)
        self.permission_patch.start()
        self.addCleanup(self.permission_patch.stop)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_owner_and_vision_can_read_but_other_agent_cannot(self):
        memory_id = self.store.remember("jarvis", "Jarvis private note")
        self.assertEqual(self.store.recall("jarvis", memory_id).text, "Jarvis private note")
        self.assertEqual(self.store.recall("vision", memory_id).text, "Jarvis private note")
        with self.assertRaises(MemoryAccessDenied):
            self.store.recall("dume", memory_id)

    def test_grant_opens_exactly_one_memory(self):
        first = self.store.remember("jarvis", "First private note")
        second = self.store.remember("jarvis", "Second private note")
        self.store.grant_memory("jarvis", "dume", first)
        self.assertEqual(self.store.recall("dume", first).text, "First private note")
        with self.assertRaises(MemoryAccessDenied):
            self.store.recall("dume", second)
        self.store.revoke_memory("jarvis", "dume", first)
        with self.assertRaises(MemoryAccessDenied):
            self.store.recall("dume", first)

    def test_common_proposal_is_pending_until_vision_approves(self):
        memory_id = self.store.remember("dume", "Proposed common fact", namespace="common")
        with self.assertRaises(MemoryAccessDenied):
            self.store.recall("jarvis", memory_id)
        self.store.approve_common(memory_id, "vision")
        self.assertEqual(self.store.recall("jarvis", memory_id).status, "approved")

    def test_search_filters_unauthorized_vector_candidates(self):
        private_id = self.store.remember("jarvis", "private phrase")
        common_id = self.store.remember("vision", "public phrase", namespace="common")
        self.store.approve_common(common_id, "user")
        results = self.store.search_memory("dume", "phrase")
        self.assertEqual([record.id for record in results], [common_id])
        self.assertNotIn(private_id, [record.id for record in results])

    def test_agents_cannot_write_to_another_agents_namespace(self):
        with self.assertRaises(MemoryAccessDenied):
            self.store.remember("dume", "attempt", namespace="jarvis")

    def test_memory_share_requires_approval(self):
        memory_id = self.store.remember("jarvis", "Private note")
        with patch("vision.memory.check_permission", return_value=False) as permission:
            with self.assertRaisesRegex(MemoryAccessDenied, "Permission was denied"):
                self.store.grant_memory("jarvis", "dume", memory_id)
        permission.assert_called_once_with("jarvis", "memory_share")


if __name__ == "__main__":
    unittest.main()
