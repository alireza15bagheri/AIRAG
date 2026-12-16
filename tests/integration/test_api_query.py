"""Integration tests for the query endpoint (step 8.4).

The generation service is always faked: no embedding model is loaded, no
ChromaDB collection is opened and no Ollama call is made. Real
``GenerationAnswer`` objects are used so the API response mapping is exercised
end to end.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from src.airag.api.main import create_app
from src.airag.config import Settings
from src.airag.generation.client import GenerationResult
from src.airag.generation.context import AssembledContext
from src.airag.generation.grounding import GroundingDecision, GroundingReason
from src.airag.generation.prompts import DEFAULT_REFUSAL_MESSAGE, Citation
from src.airag.generation.service import GenerationAnswer
from src.airag.ingestion.exceptions import (
    LLMConnectionError,
    LLMResponseError,
    ValidationError,
)
from src.airag.ingestion.metrics import QUERY_SECONDS, MetricsRegistry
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


def make_result(
    chunk_id: str = "c1",
    text: str = "A RAG pipeline retrieves chunks before generation.",
    score: float = 0.9,
    *,
    source: str = "guide.md",
    page: int | None = 2,
) -> RetrievalResult:
    return RetrievalResult(
        chunk_id=chunk_id,
        text=text,
        score=score,
        source=source,
        page=page,
        format="md",
        metadata={"source": source, "page": page},
    )


def make_answer(
    *,
    question: str = "What is RAG?",
    text: str = "RAG retrieves chunks first [guide.md, 2].",
    results: tuple[RetrievalResult, ...] | None = None,
    generation: GenerationResult | None = None,
) -> GenerationAnswer:
    ranked = results if results is not None else (make_result(),)
    return GenerationAnswer(
        question=question,
        text=text,
        citations=(Citation(source="guide.md", page=2),),
        decision=GroundingDecision(
            allowed=True,
            reason=GroundingReason.GROUNDED,
            refusal=DEFAULT_REFUSAL_MESSAGE,
            best_score=0.9,
            result_count=len(ranked),
            threshold=0.7,
        ),
        context=AssembledContext(text="[guide.md, 2]\nA RAG pipeline retrieves chunks."),
        results=ranked,
        generation=generation
        or GenerationResult(text=text, model="fake-model", done_reason="stop"),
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

    def __init__(
        self,
        answer: GenerationAnswer | None = None,
        error: Exception | None = None,
    ) -> None:
        self.answer_result = answer or make_answer()
        self.error = error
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
        if self.error is not None:
            raise self.error
        return self.answer_result


def make_client(
    tmp_path: Path,
    *,
    service: FakeGenerationService | None = None,
    raise_server_exceptions: bool = True,
    **settings_overrides: object,
) -> tuple[TestClient, FakeGenerationService]:
    fake = service or FakeGenerationService()
    app = create_app(
        make_settings(tmp_path, **settings_overrides),
        generation_service=fake,
    )
    return TestClient(app, raise_server_exceptions=raise_server_exceptions), fake


class TestCreateAppGenerationServiceInjection:
    def test_rejects_service_without_answer(self, tmp_path: Path) -> None:
        with pytest.raises(ValidationError, match="generation_service"):
            create_app(make_settings(tmp_path), generation_service=object())

    def test_stores_injected_service(self, tmp_path: Path) -> None:
        fake = FakeGenerationService()

        app = create_app(make_settings(tmp_path), generation_service=fake)

        assert app.state.generation_service is fake


class TestQueryEndpoint:
    def test_grounded_answer_payload(self, tmp_path: Path) -> None:
        client, fake = make_client(tmp_path)

        response = client.post("/query", json={"question": "What is RAG?"})

        assert response.status_code == 200
        assert "x-correlation-id" in response.headers
        payload = response.json()
        assert payload == {
            "question": "What is RAG?",
            "answer": "RAG retrieves chunks first [guide.md, 2].",
            "citations": [{"source": "guide.md", "page": 2}],
            "refused": False,
            "reason": "grounded",
            "best_score": 0.9,
            "results": [
                {
                    "chunk_id": "c1",
                    "source": "guide.md",
                    "page": 2,
                    "score": 0.9,
                    "text": "A RAG pipeline retrieves chunks before generation.",
                }
            ],
            "model": "fake-model",
        }
        assert fake.calls == [
            {
                "question": "What is RAG?",
                "top_k": None,
                "score_threshold": None,
                "where": None,
                "options": None,
            }
        ]

    def test_forwards_retrieval_and_llm_overrides(self, tmp_path: Path) -> None:
        client, fake = make_client(tmp_path)

        response = client.post(
            "/query",
            json={
                "question": "What is RAG?",
                "top_k": 3,
                "score_threshold": 0.5,
                "where": {"source": "guide.md"},
                "options": {"temperature": 0},
            },
        )

        assert response.status_code == 200
        assert fake.calls[0] == {
            "question": "What is RAG?",
            "top_k": 3,
            "score_threshold": 0.5,
            "where": {"source": "guide.md"},
            "options": {"temperature": 0},
        }

    def test_question_is_stripped(self, tmp_path: Path) -> None:
        client, fake = make_client(tmp_path)

        response = client.post("/query", json={"question": "  What is RAG?  "})

        assert response.status_code == 200
        assert fake.calls[0]["question"] == "What is RAG?"

    def test_refusal_is_a_normal_200_response(self, tmp_path: Path) -> None:
        client, _ = make_client(
            tmp_path, service=FakeGenerationService(answer=make_refusal())
        )

        response = client.post("/query", json={"question": "What is RAG?"})

        assert response.status_code == 200
        payload = response.json()
        assert payload["refused"] is True
        assert payload["reason"] == "no_results"
        assert payload["answer"] == DEFAULT_REFUSAL_MESSAGE
        assert payload["citations"] == []
        assert payload["results"] == []
        assert payload["best_score"] is None
        assert payload["model"] is None

    @pytest.mark.parametrize(
        "body",
        [
            {},
            {"question": ""},
            {"question": "   "},
            {"question": "ok", "top_k": 0},
            {"question": "ok", "top_k": -1},
            {"question": "ok", "where": "not-a-dict"},
        ],
    )
    def test_invalid_request_is_422(self, tmp_path: Path, body: dict[str, Any]) -> None:
        client, fake = make_client(tmp_path)

        response = client.post("/query", json=body)

        assert response.status_code == 422
        assert response.json()["error"]["type"] == "RequestValidationError"
        assert fake.calls == []

    @pytest.mark.parametrize(
        ("exc", "status_code"),
        [
            (LLMConnectionError("down", endpoint="http://x"), 503),
            (LLMResponseError("bad", status_code=500), 502),
            (ValidationError("bad question"), 422),
        ],
    )
    def test_service_errors_map_to_http(
        self, tmp_path: Path, exc: Exception, status_code: int
    ) -> None:
        client, _ = make_client(
            tmp_path,
            service=FakeGenerationService(error=exc),
            raise_server_exceptions=False,
        )

        response = client.post(
            "/query", json={"question": "What is RAG?"}, headers={"X-Correlation-ID": "cid-7"}
        )

        assert response.status_code == status_code
        body = response.json()
        assert body["error"]["type"] == type(exc).__name__
        assert body["error"]["message"] == str(exc)
        assert body["error"]["status_code"] == status_code
        assert body["error"]["correlation_id"] == "cid-7"
        assert response.headers["x-correlation-id"] == "cid-7"

    def test_openapi_contains_query_endpoint(self, tmp_path: Path) -> None:
        client, _ = make_client(tmp_path)

        schema = client.get("/openapi.json").json()

        assert "post" in schema["paths"]["/query"]
        assert schema["paths"]["/query"]["post"]["tags"] == ["query"]

    def test_query_records_latency_metric(self, tmp_path: Path) -> None:
        registry = MetricsRegistry()
        app = create_app(
            make_settings(tmp_path),
            generation_service=FakeGenerationService(),
            metrics=registry,
        )
        client = TestClient(app)

        response = client.post("/query", json={"question": "What is RAG?"})

        assert response.status_code == 200
        stats = registry.histogram(QUERY_SECONDS)
        assert stats.count == 1
        assert stats.minimum >= 0.0
        assert stats.p95 >= 0.0
        metrics_payload = client.get("/metrics").json()
        assert metrics_payload["histograms"][QUERY_SECONDS]["count"] == 1

    def test_failed_query_still_records_latency_metric(self, tmp_path: Path) -> None:
        registry = MetricsRegistry()
        app = create_app(
            make_settings(tmp_path),
            generation_service=FakeGenerationService(
                error=LLMConnectionError("down", endpoint="http://x")
            ),
            metrics=registry,
        )
        client = TestClient(app, raise_server_exceptions=False)

        response = client.post("/query", json={"question": "What is RAG?"})

        assert response.status_code == 503
        assert registry.histogram(QUERY_SECONDS).count == 1
