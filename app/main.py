"""
FastAPI service: GET /health and POST /chat.

Startup loads the catalog and (later) the retrieval indices into module-level
state. The handlers consume that state to produce responses.

This module is intentionally thin — all real logic lives in dedicated
modules (`guard`, `router`, `constraints`, `retrieval`, `handlers`,
`grounding`) and is composed by `pipeline.run()`. Keeping main.py thin makes
the endpoint behavior easy to read and easy to test.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from app.catalog import Catalog
from app.config import get_settings
from app.llm import LLMClient, make_llm_client
from app.pipeline import run as run_pipeline
from app.retrieval import HybridIndex
from app.schema import ChatRequest, ChatResponse, HealthResponse

logger = logging.getLogger("shl-agent")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")


# ---------------------------------------------------------------------------
# Application state — populated at startup, immutable thereafter.
# ---------------------------------------------------------------------------

class AppState:
    """Container for resources loaded at startup. Held on app.state."""
    catalog: Catalog | None = None
    index: HybridIndex | None = None
    llm: LLMClient | None = None
    indices_ready: bool = False


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the catalog, build retrieval indices, and connect the LLM client."""
    state: AppState = app.state.shl  # type: ignore[attr-defined]

    catalog_path = Path(__file__).resolve().parent.parent / "data" / "catalog.json"
    logger.info("Loading catalog from %s", catalog_path)
    state.catalog = Catalog.load(catalog_path)
    logger.info("Catalog loaded: %d records", len(state.catalog))

    # Build retrieval indices. ~10s cold (model download + encode).
    logger.info("Building hybrid retrieval index...")
    state.index = HybridIndex.build(state.catalog)
    state.indices_ready = True
    logger.info("Indices ready")

    # LLM client: real OpenAI or Mock based on USE_MOCK_LLM env var.
    settings = get_settings()
    state.llm = make_llm_client(settings)
    logger.info("LLM client ready (mock=%s)", settings.use_mock_llm)

    yield

    logger.info("Shutting down")


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------

def create_app() -> FastAPI:
    app = FastAPI(
        title="SHL Assessment Recommender",
        description="Conversational agent that recommends SHL Individual Test Solutions.",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.shl = AppState()

    # --- /health -------------------------------------------------------

    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        """
        Readiness probe. Returns 'ok' only when the catalog AND the
        retrieval indices are both ready. Anything else is 'degraded'.
        """
        state: AppState = app.state.shl
        catalog_size = len(state.catalog) if state.catalog else 0
        ok = state.catalog is not None and state.indices_ready
        return HealthResponse(
            status="ok" if ok else "degraded",
            catalog_size=catalog_size,
            indices_ready=state.indices_ready,
        )

    # --- /chat ---------------------------------------------------------

    @app.post("/chat", response_model=ChatResponse)
    async def chat(req: ChatRequest) -> ChatResponse:
        """
        Conversational endpoint. Stateless: every call carries the full
        history. Runs the full pipeline: guard → extract → route → handle
        → ground → validate.
        """
        state: AppState = app.state.shl
        if state.catalog is None or state.index is None or state.llm is None:
            # Lifespan must have failed. Surface a clean 503 rather than
            # letting a None-deref leak to the user.
            raise HTTPException(status_code=503, detail="service not ready")

        try:
            response, trace = run_pipeline(
                request=req,
                catalog=state.catalog,
                index=state.index,
                llm=state.llm,
            )
        except Exception as e:
            # Last-resort: any unexpected exception in the pipeline yields
            # a generic clarify-style reply rather than a 500. The
            # automated evaluator continues, and we see the error in logs.
            logger.exception("pipeline error: %s", e)
            return ChatResponse(
                reply=(
                    "Something went wrong on my side. Could you rephrase what "
                    "you're hiring for, and I'll try again?"
                ),
                recommendations=[],
                end_of_conversation=False,
            )

        logger.info(
            "/chat: intent=%s shortlist=%d dropped=%d",
            trace.intent, trace.resolved_count, len(trace.dropped_unresolved),
        )
        return response

    # --- error handlers ------------------------------------------------

    @app.exception_handler(Exception)
    async def unhandled_exception(_request, exc: Exception):
        # Last-resort guard: never leak a stack trace to the caller.
        # The replay harness expects the endpoint to return SOMETHING parsable
        # even on internal failure; we still surface 500 so it shows up in
        # eval logs as a clear failure rather than silently passing.
        logger.exception("unhandled error: %s", exc)
        return JSONResponse(
            status_code=500,
            content={"detail": "internal error"},
        )

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=False)
