"""Integration tests over ``httpx.ASGITransport`` (step 8.6).

Unlike the ``fastapi.testclient.TestClient`` suites, these tests drive the app
through an explicit ASGI transport, the same interface an async deployment or
the future frontend proxy uses. The ingestion pipeline, vector store and
generation service are faked, so no embedding model is loaded, no ChromaDB
collection is opened and no Ollama call is made. The app lifespan is not run by
``ASGITransport``; it only emits startup/shutdown logs, so nothing is lost.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI

from src.airag.api.main import create_app
from src.airag.config import Settings
from src.airag.generation.client import GenerationResult
from src.airag.generation.context import AssembledContext
from src.airag.generation.grounding import GroundingDecision, GroundingReason
from src.airag.generation.prompts import DEFAULT_REFUSAL_MESSAGE, Citation
from src.airag.generation.service import GenerationAnswer
from src.airag.ingestion.pipeline import FileResult, PipelineRunResult
from src.airag.retrieval.base import RetrievalResult


def make_settings(tmp_path: Path, **overrides: object) -> Settings:
    base = {
        "_env_file": None,
        "app_name": "AIRAG-Test",
        "debug": False,
        "host": "127.0.0.1",
        "port": 8000,
        "upload_dir": str(tmp_path / "uploads"),
        "chroma_persist_dir": str(tmp_path / "chroma"),
        "chroma_collection_name": "test_collection",
        "ollama_base_url": "http://localhost:11434",
    }
    base.update(overrides)
    return Settings(**base)  # type: ignore[arg-type]


class FakePipeline:
    """Minimal ``IngestionPipeline`` stand-in recording ingested paths."""

    def __init__(self) -> None:
        self.calls: list[Path] = []

    def ingest(self, path: str | Path) -> PipelineRunResult:
        self.calls.append(Path(path))
        return PipelineRunResult(
            files=1,
            succeeded=1,
            chunks=2,
            written=2,
            file_results=[FileResult(source="doc", success=True, chunks=2, written=2)],
        )


class FakeVectorStore:
    """Vector-store stand-in recording source deletions."""

    def __init__(self, deleted: int = 0) -> None:
        self.sources: list[str] = []
        self.deleted = deleted

    def delete_by_source(self, source: str) -> int:
        self.sources.append(source)
        return self.deleted


def make_result(
    chunk_id: str = "c1",
    score: float = 0.9,
    *,
    source: str = "guide.md",
    page: int | None = 2,
) -> RetrievalResult:
    return RetrievalResult(
        chunk_id=chunk_id,
        text="A RAG pipeline retrieves chunks before generation.",
        score=score,
        source=source,
        page=page,
        format="md",
        metadata={"source": source, "page": page},
    )


def make_answer() -> GenerationAnswer:
    results = (make_result(),)
    return GenerationAnswer(
        question="What is RAG?",
        text="RAG retrieves chunks first [guide.md, 2].",
        citations=(Citation(source="guide.md", page=2),),
        decision=GroundingDecision(
            allowed=True,
            reason=GroundingReason.GROUNDED,
            refusal=DEFAULT_REFUSAL_MESSAGE,
            best_score=0.9,
            result_count=1,
            threshold=0.7,
        ),
        context=AssembledContext(text="[guide.md, 2]\nA RAG pipeline retrieves chunks."),
        results=results,
        generation=GenerationResult(text="RAG retrieves chunks first [guide.md, 2].", model="fake-model"),
    )


def make_refusal() -> GenerationAnswer:
    return GenerationAnswer(
        question="What is RAG?",
        text=DEFAULT_REFUSAL_MESSAGE,
        citations=(),
        decision=GroundingDecision(
            allowed=False,
            reason=GroundingReason.NO_RESULTS,
            refusal=DEFAULT_REFUSAL_MESSAGE,
            best_score=None,
            result_count=0,
            threshold=0.7,
        ),
        context=AssembledContext(),
        results=(),
        generation=None,
    )


class FakeGenerationService:
    """Minimal ``GenerationService`` stand-in recording answer calls."""

    def __init__(self, answer: GenerationAnswer | None = None) -> None:
        self.answer_result = answer or make_answer()
        self.calls: list[dict[str, Any]] = []

    async def answer(
        self,
        question: str,
        *,
        top_k: int | None = None,
        score_threshold: float | None = None,
        where: dict[str, Any] | None = None,
        options: dict[str, Any] | None = None,
    ) -> GenerationAnswer:
        self.calls.append(
            {
                "question": question,
                "top_k": top_k,
                "score_threshold": score_threshold,
                "where": where,
                "options": options,
            }
        )
        return self.answer_result


def make_app(
    tmp_path: Path,
    *,
    pipeline: FakePipeline | None = None,
    vector_store: FakeVectorStore | None = None,
    generation_service: FakeGenerationService | None = None,
) -> FastAPI:
    return create_app(
        make_settings(tmp_path),
        ingestion_pipeline=pipeline or FakePipeline(),
        vector_store=vector_store or FakeVectorStore(),
        generation_service=generation_service or FakeGenerationService(),
    )


@asynccontextmanager
async def asgi(app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    """Yield an httpx client wired to ``app`` through ``ASGITransport``."""
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        yield client


class TestOpenAPIContract:
    async def test_openapi_lists_every_stage_d_endpoint(self, tmp_path: Path) -> None:
        async with asgi(make_app(tmp_path)) as client:
            response = await client.get("/openapi.json")

        assert response.status_code == 200
        schema = response.json()
        assert schema["openapi"].startswith("3.")
        assert schema["info"]["title"] == "AIRAG-Test"
        expected = {
            ("/healthz", "get"),
            ("/readyz", "get"),
            ("/documents", "post"),
            ("/documents", "get"),
            ("/documents/dlq", "get"),
            ("/documents/{job_id}", "delete"),
            ("/jobs/{job_id}", "get"),
            ("/query", "post"),
            ("/metrics", "get"),
        }
        actual = {
            (path, method)
            for path, operations in schema["paths"].items()
            for method in operations
        }
        assert expected <= actual

    async def test_openapi_query_contract(self, tmp_path: Path) -> None:
        async with asgi(make_app(tmp_path)) as client:
            schema = (await client.get("/openapi.json")).json()

        query = schema["paths"]["/query"]["post"]
        assert query["tags"] == ["query"]
        assert query["responses"]["200"]["content"]["application/json"]["schema"] == {
            "$ref": "#/components/schemas/QueryResponse"
        }

        schemas = schema["components"]["schemas"]
        assert schemas["QueryRequest"]["required"] == ["question"]
        assert set(schemas["QueryRequest"]["properties"]) == {
            "question",
            "top_k",
            "score_threshold",
            "where",
            "options",
        }
        assert set(schemas["QueryResponse"]["properties"]) == {
            "question",
            "answer",
            "citations",
            "refused",
            "reason",
            "best_score",
            "results",
            "model",
        }
        assert "CitationResponse" in schemas
        assert "RetrievalScoreResponse" in schemas

    async def test_openapi_metrics_contract(self, tmp_path: Path) -> None:
        async with asgi(make_app(tmp_path)) as client:
            schema = (await client.get("/openapi.json")).json()

        metrics = schema["paths"]["/metrics"]["get"]
        assert metrics["tags"] == ["metrics"]
        assert metrics["responses"]["200"]["content"]["application/json"]["schema"] == {
            "$ref": "#/components/schemas/MetricsResponse"
        }
        schemas = schema["components"]["schemas"]
        assert set(schemas["MetricsResponse"]["properties"]) == {
            "counters",
            "histograms",
        }
        assert set(schemas["HistogramStatsResponse"]["properties"]) == {
            "count",
            "total",
            "min",
            "max",
            "avg",
            "p50",
            "p95",
        }

    async def test_swagger_ui_is_served(self, tmp_path: Path) -> None:
        async with asgi(make_app(tmp_path)) as client:
            response = await client.get("/docs")

        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]
        assert "swagger-ui" in response.text
        assert "/openapi.json" in response.text

    async def test_unknown_route_uses_the_shared_envelope(self, tmp_path: Path) -> None:
        async with asgi(make_app(tmp_path)) as client:
            response = await client.get("/missing", headers={"X-Correlation-ID": "asgi-404"})

        assert response.status_code == 404
        assert response.headers["x-correlation-id"] == "asgi-404"
        assert response.json()["error"] == {
            "type": "HTTPException",
            "message": "Not Found",
            "status_code": 404,
            "correlation_id": "asgi-404",
        }


class TestStageDEndToEnd:
    async def test_upload_query_delete_round_trip(self, tmp_path: Path) -> None:
        pipeline = FakePipeline()
        vectors = FakeVectorStore(deleted=2)
        generation = FakeGenerationService()
        app = create_app(
            make_settings(tmp_path),
            ingestion_pipeline=pipeline,
            vector_store=vectors,
            generation_service=generation,
        )

        async with asgi(app) as client:
            upload = await client.post(
                "/documents",
                files={"file": ("notes.txt", b"hello world", "text/plain")},
                headers={"X-Correlation-ID": "e2e-1"},
            )
            assert upload.status_code == 202
            job_id = upload.json()["job_id"]
            assert upload.headers["x-correlation-id"] == "e2e-1"

            job = await client.get(f"/jobs/{job_id}")
            assert job.status_code == 200
            assert job.json()["status"] == "succeeded"

            query = await client.post(
                "/query",
                json={"question": "What is RAG?", "top_k": 3},
            )
            assert query.status_code == 200
            body = query.json()
            assert body["answer"] == "RAG retrieves chunks first [guide.md, 2]."
            assert body["citations"] == [{"source": "guide.md", "page": 2}]
            assert body["results"] == [
                {
                    "chunk_id": "c1",
                    "source": "guide.md",
                    "page": 2,
                    "score": 0.9,
                    "text": "A RAG pipeline retrieves chunks before generation.",
                }
            ]
            assert body["refused"] is False
            assert body["reason"] == "grounded"
            assert generation.calls[0]["top_k"] == 3

            deleted = await client.delete(f"/documents/{job_id}")
            assert deleted.status_code == 200
            payload = deleted.json()
            assert payload["deleted"] is True
            assert payload["vectors_deleted"] == 2
            assert payload["file_removed"] is True
            assert len(vectors.sources) == 1
            assert Path(vectors.sources[0]) == pipeline.calls[0]

            listing = await client.get("/documents")
            assert listing.status_code == 200
            assert listing.json()["total"] == 0

    async def test_query_refusal_is_a_normal_response(self, tmp_path: Path) -> None:
        app = make_app(
            tmp_path,
            generation_service=FakeGenerationService(answer=make_refusal()),
        )

        async with asgi(app) as client:
            response = await client.post("/query", json={"question": "unknown?"})

        assert response.status_code == 200
        body = response.json()
        assert body["refused"] is True
        assert body["reason"] == "no_results"
        assert body["answer"] == DEFAULT_REFUSAL_MESSAGE
        assert body["citations"] == []
        assert body["results"] == []
        assert body["model"] is None

    async def test_unsupported_upload_is_rejected_before_storage(
        self, tmp_path: Path
    ) -> None:
        pipeline = FakePipeline()
        app = make_app(tmp_path, pipeline=pipeline)

        async with asgi(app) as client:
            response = await client.post(
                "/documents",
                files={"file": ("evil.exe", b"x", "application/octet-stream")},
            )

        assert response.status_code == 422
        error = response.json()["error"]
        assert error["type"] == "UnsupportedFormatError"
        assert error["status_code"] == 422
        assert pipeline.calls == []
        assert not Path(make_settings(tmp_path).upload_dir).exists()

    async def test_blank_question_is_rejected(self, tmp_path: Path) -> None:
        generation = FakeGenerationService()
        app = make_app(tmp_path, generation_service=generation)

        async with asgi(app) as client:
            response = await client.post("/query", json={"question": "   "})

        assert response.status_code == 422
        assert response.json()["error"]["type"] == "RequestValidationError"
        assert generation.calls == []
