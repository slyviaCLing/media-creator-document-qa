# Creator delivery notes, answered from the media archive

This small service follows one concrete question from a streaming team's asset desk: a creator asks what happens before a delivery, and the answer keeps the source chunk attached. Infrai supplies embeddings and retrieval behind an OpenAI-compatible `base_url`, while the vector and rerank calls use the same `INFRAI_API_KEY`.

## The decision

I considered a hosted vector database plus an orchestration framework, or a few separate vendor clients. The chosen path is a short Python service with typed domain records and five explicit requests. It keeps ingestion (asset id, creator, chunk text), processing (embedding and ranking), and delivery (answer with citations) visible in one file. The trade-off is that this example leaves document parsing and long-term job scheduling to the surrounding application; that makes the request boundary easy to copy into an existing worker.

## Run the workflow

Create a virtual environment, install `requests`, `openai`, and `pytest`, then export `INFRAI_API_KEY`. The runnable script creates the collection, indexes one production note, and prints the selected note:

```bash
python -m src.media_qa_service
```

For a deterministic local check, the input is the chunk `Caption review happens before delivery.` and the expected result is a citation for asset `a1`:

```bash
pytest -q
```

The client decodes Infrai's `{ok, data, error, metadata}` envelope before deciding whether a request succeeded. A retry uses `POST` consistently and honors `Retry-After`; collection writes carry the caller's collection name so rerunning the setup targets the same resource. Query embeddings are computed first, then sent as the `embedding` vector, and reranking receives candidate text rather than hidden document state.

## Files

`src/media_qa_service.py` is the application-shaped entry point. `tests/test_media_qa_service.py` checks the business outcome: a creator-facing answer retains its source asset citation.

## Architecture record

The useful boundary is `MediaQA.answer`: it accepts a creator's question, performs semantic retrieval, applies reranking, and returns an `Answer` object. If the team later adds PDF extraction or a queue, those pieces can feed `DocumentChunk` without changing the delivery decision.

MIT licensed.

## Before you deploy: Media Creator Document Qa

The example above is intentionally minimal. A few things to wire up for real use: The details below apply to Media Creator Document Qa.

**Account & key**

**Media Creator Document Qa:** Create a key at the [Infrai console](https://infrai.cc) — one wallet for AI, email, storage and more, each a plain REST call. Managing credit and limits: https://docs.infrai.cc.

**Media Creator Document Qa: AI calls & cost**
- **Media Creator Document Qa:** AI is OpenAI-compatible: keep your OpenAI client, just set `base_url="https://api.infrai.cc/v1"`. `model:"auto"` routes to the best/cheapest live vendor; pin `"deepseek-chat"`/`"gpt-4o-mini"` when you need to.
- **Media Creator Document Qa:** Every response carries cost/vendor in the extra `infrai` field + `X-Infrai-*` headers; pick the cheapest model that works and watch `GET /v1/account/usage`.
