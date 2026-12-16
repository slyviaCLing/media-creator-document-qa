import os
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.media_qa_service import DocumentChunk, MediaQA
import pytest
from src.media_qa_service import InfraiError


class FakeSession:
    def request(self, method, url, **kwargs):
        assert method == "POST"
        path = url.split("api.infrai.cc", 1)[1]
        data = {"ok": True, "data": {}}
        if path.endswith("/vector/query"):
            data["data"] = {"matches": [{"id": "c1", "metadata": {"text": "Caption review happens before delivery.", "asset_id": "a1"}}]}
        if path.endswith("/ai/rerank"):
            data["data"] = {"results": [{"index": 0}]}
        return SimpleNamespace(status_code=200, headers={}, json=lambda: data)


class FakeEmbeddings:
    def create(self, **kwargs):
        return SimpleNamespace(data=[SimpleNamespace(embedding=[0.1, 0.2])])


class FakeOpenAI:
    def __init__(self, **kwargs):
        self.embeddings = FakeEmbeddings()


@pytest.mark.parametrize("exhausted", [False, True])
def test_retries_rejected_429_envelopes(monkeypatch, exhausted):
    calls = []
    delays = []

    def request(method, url, **kwargs):
        calls.append((method, url, kwargs))
        limited = exhausted or len(calls) == 1
        return SimpleNamespace(
            status_code=429 if limited else 200,
            headers={"Retry-After": "0.25"},
            json=lambda: {"ok": False, "error": {"code": "RATE_LIMITED"}}
            if limited else {"ok": True, "data": {"retried": True}},
        )

    monkeypatch.setenv("INFRAI_API_KEY", "test-key")
    monkeypatch.setattr("src.media_qa_service.OpenAI", FakeOpenAI)
    monkeypatch.setattr("src.media_qa_service.time.sleep", delays.append)
    service = MediaQA("test", session=SimpleNamespace(request=request))
    if exhausted:
        with pytest.raises(InfraiError, match="request retry limit reached"):
            service._post("/test", {"collection": "test"})
        assert len(calls) == 4
    else:
        assert service._post("/test", {"collection": "test"}) == {"retried": True}
        assert len(calls) == 2
        assert calls[0] == calls[1]
    assert delays == [0.25] * (4 if exhausted else 1)


def test_answer_keeps_citation_for_creator_delivery(monkeypatch):
    monkeypatch.setenv("INFRAI_API_KEY", "test-key")
    monkeypatch.setattr("src.media_qa_service.OpenAI", FakeOpenAI)
    service = MediaQA("test", dimension=2, session=FakeSession())
    service.openai = FakeOpenAI()
    service.prepare_collection()
    service.ingest([DocumentChunk("c1", "Caption review happens before delivery.", "Mina", "a1")])
    answer = service.answer("What must happen before delivery?")
    assert answer.citations[0]["metadata"]["asset_id"] == "a1"
    assert "Caption review" in answer.response
