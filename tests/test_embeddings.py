import httpx
import pytest

from lumi.embeddings import TessellateEmbedder


def embedder(responses: list[httpx.Response]) -> TessellateEmbedder:
    it = iter(responses)
    http = httpx.Client(base_url="https://tessellate.test/v1", transport=httpx.MockTransport(lambda req: next(it)))
    return TessellateEmbedder("bge-base-en-v1.5", "", "", http=http)


def ok(n: int) -> httpx.Response:
    return httpx.Response(200, json={"data": [{"index": i, "embedding": [float(i)]} for i in range(n)]})


def test_dimension_comes_from_the_model_registry():
    assert TessellateEmbedder("bge-base-en-v1.5", "", "").dimension == 768
    assert TessellateEmbedder("bge-m3", "", "").dimension == 1024


def test_unknown_model_is_refused():
    with pytest.raises(ValueError, match="MODELS"):
        TessellateEmbedder("unknown-model", "", "")


def test_retries_429_then_succeeds():
    e = embedder([httpx.Response(429, headers={"Retry-After": "1"}), httpx.Response(503), ok(2)])
    waits = []
    r = e._post({"model": e.model, "input": ["a", "b"]}, sleep=waits.append)
    assert r.status_code == 200 and waits == [1.0, 2.0]


def test_gives_up_after_five_attempts():
    e = embedder([httpx.Response(429)] * 5)
    with pytest.raises(httpx.HTTPStatusError):
        e._post({}, sleep=lambda s: None)


def test_client_errors_are_not_retried():
    e = embedder([httpx.Response(401)])
    with pytest.raises(httpx.HTTPStatusError):
        e._post({}, sleep=lambda s: None)


def test_vectors_come_back_in_input_order():
    e = embedder([httpx.Response(200, json={"data": [{"index": 1, "embedding": [1.0]}, {"index": 0, "embedding": [0.0]}]})])
    assert e.embed(["a", "b"]) == [[0.0], [1.0]]
