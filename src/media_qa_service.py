"""Media document question answering workflow."""
from dataclasses import dataclass
import os
import time
from typing import Any, Dict, List, TYPE_CHECKING

if TYPE_CHECKING:
    import requests
    from openai import OpenAI


requests = None
OpenAI = None


@dataclass
class DocumentChunk:
    chunk_id: str
    text: str
    creator: str
    asset_id: str


@dataclass
class Answer:
    question: str
    citations: List[Dict[str, Any]]
    response: str


class InfraiError(RuntimeError):
    pass


class MediaQA:
    def __init__(self, collection: str, dimension: int = 1536, session: Any = None):
        self.collection = collection
        self.dimension = dimension
        if session is None:
            import requests as requests_module

            session = requests_module.Session()
        self.session = session
        key = os.environ.get("INFRAI_API_KEY")
        if not key:
            raise ValueError("INFRAI_API_KEY is required")
        self.headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        openai_client = OpenAI
        if openai_client is None:
            from openai import OpenAI as openai_client

        self.openai = openai_client(api_key=key, base_url="https://api.infrai.cc/v1")

    def _post(self, path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        for attempt in range(4):
            response = self.session.request("POST", "https://api.infrai.cc" + path, json=payload, headers=self.headers, timeout=30)
            envelope = response.json()
            if response.status_code == 429:
                delay = response.headers.get("Retry-After")
                time.sleep(float(delay) if delay else 2 ** attempt)
                continue
            if not envelope.get("ok"):
                error = envelope.get("error") or {"code": "REQUEST_REJECTED"}
                raise InfraiError(f"{error.get('code')}: {error.get('message', 'request rejected')}")
            return envelope.get("data") or {}
        raise InfraiError("request retry limit reached")

    def prepare_collection(self) -> None:
        self._post("/v1/vector/collection/create", {"collection": self.collection, "dimension": self.dimension, "metric": "cosine", "metadata": {"domain": "media"}})

    def embed(self, text: str) -> List[float]:
        result = self.openai.embeddings.create(model="text-embedding-3-small", input=text)
        return list(result.data[0].embedding)

    def ingest(self, chunks: List[DocumentChunk]) -> None:
        vectors = [{"id": c.chunk_id, "values": self.embed(c.text), "metadata": {"text": c.text, "creator": c.creator, "asset_id": c.asset_id}} for c in chunks]
        self._post("/v1/vector/upsert", {"collection": self.collection, "vectors": vectors})

    def answer(self, question: str, top_k: int = 5) -> Answer:
        hits = self._post("/v1/vector/query", {"collection": self.collection, "embedding": self.embed(question), "top_k": top_k, "filter": {}, "include_metadata": True})
        matches = hits.get("matches", hits if isinstance(hits, list) else [])
        candidates = [m.get("metadata", {}).get("text", "") for m in matches]
        ranked = self._post("/v1/ai/rerank", {"query": question, "candidates": candidates, "top_k": min(3, len(candidates)), "model": "auto", "vendor": "qwen"}) if candidates else {"results": []}
        results = ranked.get("results", [])
        citations = [matches[r.get("index", 0)] for r in results if matches and r.get("index", 0) < len(matches)]
        response = "\n".join(c.get("metadata", {}).get("text", "") for c in citations) or "No matching production notes were found."
        return Answer(question, citations, response)


def demo() -> None:
    service = MediaQA("creator-delivery-notes")
    service.prepare_collection()
    service.ingest([DocumentChunk("asset-42-1", "The 4K mezzanine is delivered after caption review.", "Mina", "asset-42")])
    print(service.answer("When is the 4K mezzanine delivered?").response)


if __name__ == "__main__":
    demo()
