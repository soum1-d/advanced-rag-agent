"""Synchronous httpx client for Streamlit -> FastAPI communication."""

import json
from typing import Any

import httpx


class RagApiClient:
    """Thin HTTP client with explicit timeouts (no asyncio.run in Streamlit)."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000",
        timeout: float = 60.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def list_documents(self) -> list[dict[str, Any]]:
        """Fetch all indexed documents."""
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.get(f"{self.base_url}/api/v1/documents")
            resp.raise_for_status()
            return list(resp.json())

    def upload_document(self, filename: str, content: bytes) -> dict[str, Any]:
        """Upload a document to FastAPI for durable Inngest ingestion."""
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(
                f"{self.base_url}/api/v1/documents",
                files={"file": (filename, content)},
            )
            resp.raise_for_status()
            return dict(resp.json())

    def delete_document(self, doc_id: str) -> dict[str, Any]:
        """Delete a document by ID."""
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.delete(f"{self.base_url}/api/v1/documents/{doc_id}")
            resp.raise_for_status()
            return dict(resp.json())

    def chat(
        self,
        question: str,
        *,
        top_k: int = 5,
        doc_ids: list[str] | None = None,
        history: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        """Consume /api/v1/chat SSE stream and return final answer & citations."""
        payload = {
            "question": question,
            "top_k": top_k,
            "doc_ids": doc_ids,
            "history": history or [],
        }
        answer_parts: list[str] = []
        citations: list[dict[str, Any]] = []
        routing: dict[str, Any] = {}
        abstained = False
        current_event = ""

        with (
            httpx.Client(timeout=self.timeout) as client,
            client.stream("POST", f"{self.base_url}/api/v1/chat", json=payload) as resp,
        ):
            resp.raise_for_status()
            for line in resp.iter_lines():
                if line.startswith("event: "):
                    current_event = line[7:].strip()
                elif line.startswith("data: "):
                    data = json.loads(line[6:])
                    if current_event == "metadata":
                        routing = dict(data.get("routing", {}))
                    elif current_event == "delta":
                        answer_parts.append(str(data.get("text", "")))
                    elif current_event == "citations":
                        citations = list(data.get("citations", []))
                        abstained = bool(data.get("abstained", False))
                    elif current_event == "error":
                        raise RuntimeError(
                            str(data.get("detail", "Chat stream failed."))
                        )

        return {
            "answer": "".join(answer_parts),
            "citations": citations,
            "routing": routing,
            "abstained": abstained,
        }
