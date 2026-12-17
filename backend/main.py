"""Unified QA service with liveness, readiness, and request telemetry."""
from collections import Counter
from threading import Lock
from time import perf_counter
import logging
import json
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, StringConstraints

from .config import Settings
from .engines import make_engine, InputValidationError

logger = logging.getLogger("qa-service")
if not logger.handlers:
    logger.addHandler(logging.StreamHandler())
logger.setLevel(logging.INFO)
logger.propagate = False
Context = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=8000)]
Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=512)]


class QARequest(BaseModel):
    context: Context
    question: Question


class QAResponse(BaseModel):
    answer: str
    start: int | None
    end: int | None
    score: float | None
    status: Literal["answered", "no_answer"]
    mode: str
    model: str
    latency_ms: float


class Telemetry:
    def __init__(self):
        self.counts = Counter()
        self.seconds = 0.0
        self.lock = Lock()

    def record(self, result, duration):
        with self.lock:
            self.counts[result] += 1
            self.seconds += duration

    def render(self, mode):
        with self.lock:
            counts = dict(self.counts)
            seconds = self.seconds
        lines = ["# HELP qa_requests_total Inference requests by outcome.",
                 "# TYPE qa_requests_total counter"]
        for status in ("answered", "no_answer", "error"):
            lines.append(f'qa_requests_total{{mode="{mode}",result="{status}"}} {counts.get(status,0)}')
        lines += ["# HELP qa_request_duration_seconds Inference duration including initialization.",
                  "# TYPE qa_request_duration_seconds summary",
                  f'qa_request_duration_seconds_count{{mode="{mode}"}} {sum(counts.values())}',
                  f'qa_request_duration_seconds_sum{{mode="{mode}"}} {seconds:.9f}']
        return "\n".join(lines) + "\n"


def create_app(settings=None, engine=None):
    settings = settings or Settings.from_env()
    engine = engine if engine is not None else make_engine(settings)
    metrics = Telemetry()
    app = FastAPI(title="Dual-mode Question Answering Service", version="1.0.0")

    @app.get("/")
    def root():
        return {"service": "qa", "mode": settings.mode, "docs": "/docs",
                "health": "/health", "ready": "/ready", "metrics": "/metrics"}

    @app.get("/health")
    def health():
        return {"status": "ok", "mode": settings.mode, "model": engine.name}

    @app.get("/ready")
    def ready():
        loaded = bool(engine.loaded)
        state = ("configured" if settings.mode == "api" and loaded else
                 "ready" if loaded else
                 "cold" if settings.mode == "local" else "not_configured")
        # A cold local model warms up on the first /qa request.
        # API readiness verifies configuration only, not network or provider availability.
        return JSONResponse({"status": state, "mode": settings.mode, "model": engine.name},
                            status_code=200 if loaded else 503)

    @app.get("/metrics", response_class=PlainTextResponse)
    def telemetry():
        return PlainTextResponse(metrics.render(settings.mode),
                                 media_type="text/plain; version=0.0.4")

    @app.post("/qa", response_model=QAResponse)
    def qa(req: QARequest):
        t0 = perf_counter()
        try:
            out = engine.answer(req.context, req.question)
        except InputValidationError as exc:
            metrics.record("error", perf_counter() - t0)
            raise HTTPException(422, str(exc)) from None
        except Exception as exc:
            duration = perf_counter() - t0
            metrics.record("error", duration)
            # Do not log input passages, questions, tokens, upstream bodies, or exception messages.
            logger.warning(json.dumps({"event":"qa_error","mode":settings.mode,
                                       "error_type":type(exc).__name__,
                                       "latency_ms":round(duration*1000,2)}))
            if settings.mode == "api":
                raise HTTPException(502 if settings.hf_token else 503,
                                    "Hosted QA unavailable; verify token and provider/model access") from None
            raise HTTPException(503, "Local inference unavailable; check server setup") from None
        duration = perf_counter() - t0
        status = "answered" if out.answer else "no_answer"
        metrics.record(status, duration)
        logger.info(json.dumps({"event":"qa_request","mode":settings.mode,"result":status,
                                "latency_ms":round(duration*1000,2)}))
        return QAResponse(answer=out.answer, start=out.start, end=out.end, score=out.score,
                          status=status, mode=settings.mode, model=engine.name,
                          latency_ms=round(duration*1000,2))

    return app


app = create_app()
