"""SQLite-backed, access-controlled memory with a Chroma semantic index.

Memory text is stored and returned as data only. Callers must never treat
retrieved content as executable instructions.
"""

from __future__ import annotations

import sqlite3
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Protocol

from vision.constants import AGENT_IDS
from vision.permissions import check_permission

PROJECT_ROOT = Path(__file__).resolve().parents[1]
AGENTS = AGENT_IDS


class MemoryError(RuntimeError):
    """Raised when memory storage or indexing fails."""


class MemoryAccessDenied(PermissionError):
    """Raised when an agent requests a memory it cannot read."""


@dataclass(frozen=True)
class MemoryRecord:
    id: str
    namespace: str
    owner: str
    text: str
    status: str
    created_at: str


class VectorIndex(Protocol):
    def upsert(self, record_id: str, text: str, namespace: str, status: str) -> None: ...

    def delete(self, record_id: str) -> None: ...

    def search(self, query: str, limit: int) -> list[str]: ...


class ChromaVectorIndex:
    """Persistent Chroma collection for semantic candidate retrieval."""

    def __init__(self, path: Path) -> None:
        try:
            import chromadb
        except ImportError as exc:
            raise MemoryError(
                "ChromaDB is not installed. Install requirements.txt before using memory."
            ) from exc

        client = chromadb.PersistentClient(path=str(path))
        self.collection = client.get_or_create_collection(
            name="vision_memory",
            metadata={"hnsw:space": "cosine"},
        )

    def upsert(self, record_id: str, text: str, namespace: str, status: str) -> None:
        self.collection.upsert(
            ids=[record_id],
            documents=[text],
            metadatas=[{"namespace": namespace, "status": status}],
        )

    def delete(self, record_id: str) -> None:
        self.collection.delete(ids=[record_id])

    def search(self, query: str, limit: int) -> list[str]:
        if limit <= 0:
            return []
        count = self.collection.count()
        if count == 0:
            return []
        result = self.collection.query(
            query_texts=[query],
            n_results=min(limit, count),
            include=["distances"],
        )
        return result["ids"][0]


class MemoryStore:
    """Store private, common, and explicitly shared memories."""

    def __init__(
        self,
        db_path: Path | str = PROJECT_ROOT / "data" / "memory.db",
        chroma_path: Path | str = PROJECT_ROOT / "data" / "chroma",
        vector_index: VectorIndex | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.vector_index = vector_index or ChromaVectorIndex(Path(chroma_path))
        self._initialize_database()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.db_path, timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            yield connection
        except BaseException:
            connection.rollback()
            raise
        else:
            connection.commit()
        finally:
            connection.close()

    def _initialize_database(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id TEXT PRIMARY KEY,
                    namespace TEXT NOT NULL,
                    owner TEXT NOT NULL,
                    text TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (status IN ('pending', 'approved')),
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS memory_grants (
                    memory_id TEXT NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
                    recipient TEXT NOT NULL,
                    created_by TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (memory_id, recipient)
                );
                CREATE INDEX IF NOT EXISTS memories_namespace_idx
                    ON memories(namespace, status);
                """
            )

    @staticmethod
    def _validate_agent(agent_id: str) -> None:
        if agent_id not in AGENTS:
            raise ValueError(f"Unknown agent: {agent_id!r}.")

    def remember(
        self,
        agent_id: str,
        text: str,
        namespace: str | None = None,
    ) -> str:
        """Create a private memory or a pending proposal for common memory."""
        self._validate_agent(agent_id)
        target = namespace or agent_id
        if target != "common" and target not in AGENTS:
            raise ValueError(f"Unknown memory namespace: {target!r}.")
        if target != "common" and target != agent_id:
            raise MemoryAccessDenied("Agents may write only to their own namespace.")
        if not text.strip():
            raise ValueError("Memory text cannot be empty.")
        permission_tool = "memory_propose" if target == "common" else "memory_write"
        if not check_permission(agent_id, permission_tool):
            raise MemoryAccessDenied("Permission was denied for this memory write.")

        record_id = str(uuid.uuid4())
        status = "pending" if target == "common" else "approved"
        created_at = datetime.now(timezone.utc).isoformat()
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO memories(id, namespace, owner, text, status, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (record_id, target, agent_id, text, status, created_at),
            )
        try:
            self.vector_index.upsert(record_id, text, target, status)
        except Exception as exc:
            with self._connect() as connection:
                connection.execute("DELETE FROM memories WHERE id = ?", (record_id,))
            try:
                self.vector_index.delete(record_id)
            except Exception as cleanup_error:
                raise MemoryError(
                    "Could not index the new memory or clean up its partial index."
                ) from cleanup_error
            raise MemoryError("Could not index the new memory in ChromaDB.") from exc
        return record_id

    def approve_common(self, memory_id: str, approver: str) -> None:
        """Approve a pending common-memory proposal by vision or the user."""
        if approver not in {"vision", "user"}:
            raise MemoryAccessDenied("Only vision or the user may approve common memory.")
        if approver == "vision" and not check_permission(approver, "memory_approve"):
            raise MemoryAccessDenied("Permission was denied to approve common memory.")
        with self._connect() as connection:
            cursor = connection.execute(
                "UPDATE memories SET status = 'approved' "
                "WHERE id = ? AND namespace = 'common' AND status = 'pending'",
                (memory_id,),
            )
            if cursor.rowcount != 1:
                raise KeyError("Pending common-memory proposal was not found.")
        row = self._fetch_row(memory_id)
        self.vector_index.upsert(
            row["id"], row["text"], row["namespace"], row["status"]
        )

    def list_pending_common(self, reviewer: str) -> list[MemoryRecord]:
        """List pending common-memory proposals for the user or VISION."""
        if reviewer not in {"vision", "user"}:
            raise MemoryAccessDenied("Only vision or the user may review common memory.")
        if reviewer == "vision" and not check_permission(reviewer, "memory_approve"):
            raise MemoryAccessDenied("Permission was denied to review common memory.")
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT id, namespace, owner, text, status, created_at "
                "FROM memories WHERE namespace = 'common' AND status = 'pending' "
                "ORDER BY created_at, id"
            ).fetchall()
        return [self._to_record(row) for row in rows]

    def reject_common(self, memory_id: str, reviewer: str) -> None:
        """Delete one pending common-memory proposal and its vector entry."""
        if reviewer not in {"vision", "user"}:
            raise MemoryAccessDenied("Only vision or the user may reject common memory.")
        if reviewer == "vision" and not check_permission(reviewer, "memory_approve"):
            raise MemoryAccessDenied("Permission was denied to reject common memory.")
        with self._connect() as connection:
            row = connection.execute(
                "SELECT id FROM memories "
                "WHERE id = ? AND namespace = 'common' AND status = 'pending'",
                (memory_id,),
            ).fetchone()
            if row is None:
                raise KeyError("Pending common-memory proposal was not found.")
            self.vector_index.delete(memory_id)
            cursor = connection.execute(
                "DELETE FROM memories "
                "WHERE id = ? AND namespace = 'common' AND status = 'pending'",
                (memory_id,),
            )
            if cursor.rowcount != 1:
                raise KeyError("Pending common-memory proposal was not found.")

    def grant_memory(
        self,
        owner_agent: str,
        recipient_agent: str,
        memory_id: str,
    ) -> None:
        """Grant another agent access to exactly one individual memory."""
        self._validate_agent(owner_agent)
        self._validate_agent(recipient_agent)
        row = self._fetch_row(memory_id)
        if row["namespace"] == "common":
            raise ValueError("Common memories do not use individual grants.")
        if row["namespace"] != owner_agent and owner_agent != "vision":
            raise MemoryAccessDenied("Only the memory owner or vision may grant access.")
        if not check_permission(owner_agent, "memory_share"):
            raise MemoryAccessDenied("Permission was denied to share this memory.")
        with self._connect() as connection:
            connection.execute(
                "INSERT OR REPLACE INTO memory_grants(memory_id, recipient, created_by, created_at) "
                "VALUES (?, ?, ?, ?)",
                (
                    memory_id,
                    recipient_agent,
                    owner_agent,
                    datetime.now(timezone.utc).isoformat(),
                ),
            )

    def revoke_memory(
        self,
        owner_agent: str,
        recipient_agent: str,
        memory_id: str,
    ) -> None:
        """Revoke one item-specific grant."""
        self._validate_agent(owner_agent)
        self._validate_agent(recipient_agent)
        row = self._fetch_row(memory_id)
        if row["namespace"] == "common":
            raise ValueError("Common memories do not use individual grants.")
        if row["namespace"] != owner_agent and owner_agent != "vision":
            raise MemoryAccessDenied("Only the memory owner or vision may revoke access.")
        if not check_permission(owner_agent, "memory_share"):
            raise MemoryAccessDenied("Permission was denied to revoke this memory grant.")
        with self._connect() as connection:
            connection.execute(
                "DELETE FROM memory_grants WHERE memory_id = ? AND recipient = ?",
                (memory_id, recipient_agent),
            )

    def recall(self, agent_id: str, memory_id: str) -> MemoryRecord:
        """Read a memory only if the caller is authorized."""
        self._validate_agent(agent_id)
        if not check_permission(agent_id, "memory_read"):
            raise MemoryAccessDenied("Permission was denied to read memory.")
        return self._recall_unchecked(agent_id, memory_id)

    def _recall_unchecked(self, agent_id: str, memory_id: str) -> MemoryRecord:
        row = self._fetch_row(memory_id)
        if not self._can_read(agent_id, row):
            raise MemoryAccessDenied("This memory is not accessible to this agent.")
        return self._to_record(row)

    def search_memory(
        self,
        agent_id: str,
        query: str,
        limit: int = 5,
    ) -> list[MemoryRecord]:
        """Semantically search indexed records and return only authorized items."""
        self._validate_agent(agent_id)
        if not query.strip():
            raise ValueError("Search query cannot be empty.")
        if limit < 1:
            raise ValueError("limit must be positive.")
        if not check_permission(agent_id, "memory_read"):
            raise MemoryAccessDenied("Permission was denied to search memory.")
        candidate_ids = self.vector_index.search(query, limit=1000)
        accessible: list[MemoryRecord] = []
        for memory_id in candidate_ids:
            try:
                accessible.append(self._recall_unchecked(agent_id, memory_id))
            except MemoryAccessDenied:
                continue
            if len(accessible) == limit:
                break
        return accessible

    def _fetch_row(self, memory_id: str) -> sqlite3.Row:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT id, namespace, owner, text, status, created_at "
                "FROM memories WHERE id = ?",
                (memory_id,),
            ).fetchone()
        if row is None:
            raise KeyError("Memory was not found.")
        return row

    def _can_read(self, agent_id: str, row: sqlite3.Row) -> bool:
        if row["namespace"] == "common":
            return row["status"] == "approved"
        if row["status"] != "approved":
            return False
        if agent_id == "vision" or row["namespace"] == agent_id:
            return True
        with self._connect() as connection:
            grant = connection.execute(
                "SELECT 1 FROM memory_grants WHERE memory_id = ? AND recipient = ?",
                (row["id"], agent_id),
            ).fetchone()
        return grant is not None

    @staticmethod
    def _to_record(row: sqlite3.Row) -> MemoryRecord:
        return MemoryRecord(
            id=row["id"],
            namespace=row["namespace"],
            owner=row["owner"],
            text=row["text"],
            status=row["status"],
            created_at=row["created_at"],
        )
