"""The web app: Slack events, the intranet's ask box and a health check. Run with `uvicorn lumi.app:app`."""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel, Field

from lumi import deps, slack
from lumi.search import format_answer, search


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Refuse to start when the collection behind the alias doesn't have the model's vector size (SRE-961):
    # every question would fail with a Qdrant dimension error.
    deps.store().ensure(deps.embedder().dimension)
    yield


app = FastAPI(title="Lumi", lifespan=lifespan)
app.include_router(slack.router)


class Ask(BaseModel):
    question: str = Field(min_length=3, max_length=500)


@app.post("/api/ask")
def ask(body: Ask) -> dict:
    """The intranet search box. Internal network only (the ingress does not route /api from outside)."""
    hits = search(body.question, deps.settings(), deps.store(), deps.embedder())
    return {"answer": format_answer(hits),
            "sources": [{"title": h["title"], "heading": h["heading"], "url": h["url"], "score": round(h["score"], 3)}
                        for h in hits]}


@app.get("/healthz")
def healthz() -> dict:
    return {"ok": True}
