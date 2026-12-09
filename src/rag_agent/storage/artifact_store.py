"""Shared artifact store and active-generation manifest."""

import json
from pathlib import Path
from typing import Any


class ArtifactStore:
    """Persists parsed chunks off-band so Inngest step payloads stay <64 KB."""

    def __init__(self, base_dir: Path) -> None:
        self.base_dir = base_dir
        self.chunks_dir = base_dir / "chunks"
        self.manifest_path = base_dir / "manifest.json"

    def save_chunks(
        self,
        doc_id: str,
        generation_id: str,
        chunks: list[dict[str, Any]],
    ) -> str:
        """Write chunk payloads to disk and return the relative artifact key."""
        self.chunks_dir.mkdir(parents=True, exist_ok=True)
        key = f"{doc_id}__{generation_id}.json"
        target = self.chunks_dir / key
        target.write_text(json.dumps(chunks), encoding="utf-8")
        return key

    def load_chunks(self, artifact_key: str) -> list[dict[str, Any]]:
        """Load chunk payloads for a given artifact key."""
        target = self.chunks_dir / Path(artifact_key).name
        return json.loads(target.read_text(encoding="utf-8"))

    def delete_artifact(self, artifact_key: str) -> None:
        """Remove a temporary chunk artifact if it exists."""
        target = self.chunks_dir / Path(artifact_key).name
        if target.exists():
            target.unlink()

    def _read_manifest(self) -> dict[str, dict[str, Any]]:
        if not self.manifest_path.exists():
            return {}
        return json.loads(self.manifest_path.read_text(encoding="utf-8"))

    def _write_manifest(self, data: dict[str, dict[str, Any]]) -> None:
        self.base_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = self.manifest_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        tmp_path.replace(self.manifest_path)

    def get_document(self, doc_id: str) -> dict[str, Any] | None:
        """Return manifest entry for doc_id, if present."""
        return self._read_manifest().get(doc_id)

    def list_documents(self) -> list[dict[str, Any]]:
        """Return all tracked document manifest entries."""
        manifest = self._read_manifest()
        return [{"doc_id": k, **v} for k, v in manifest.items()]

    def set_active_generation(
        self,
        doc_id: str,
        generation_id: str,
        doc_hash: str,
        chunk_count: int,
        source: str = "",
        status: str = "ready",
    ) -> None:
        """Atomically record the active generation for a document."""
        manifest = self._read_manifest()
        manifest[doc_id] = {
            "generation_id": generation_id,
            "doc_hash": doc_hash,
            "chunk_count": chunk_count,
            "source": source,
            "status": status,
        }
        self._write_manifest(manifest)

    def remove_document(self, doc_id: str) -> None:
        """Remove a document from the active manifest."""
        manifest = self._read_manifest()
        if doc_id in manifest:
            del manifest[doc_id]
            self._write_manifest(manifest)
