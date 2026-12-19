"""The OpenAI-compatible server, exercised with the official `openai` client."""

import threading
import time

import pytest

from conftest import QWEN2, model_path

openai = pytest.importorskip("openai")
uvicorn = pytest.importorskip("uvicorn")

NAME = "test-model"


@pytest.fixture(scope="module")
def client(dtype, device):
    from minivllm.config import EngineConfig
    from minivllm.engine import LLMEngine
    from minivllm.entrypoints.api_server import build_app
    from minivllm.entrypoints.async_engine import AsyncLLMEngine

    eng = LLMEngine(EngineConfig(model=model_path(QWEN2), dtype=str(dtype).split(".")[-1], device=str(device),
                                 kv_cache_memory_gb=0.25, use_cuda_graph=False, max_model_len=512))
    aeng = AsyncLLMEngine(eng)
    server = uvicorn.Server(uvicorn.Config(build_app(aeng, NAME), host="127.0.0.1", port=8765, log_level="warning"))
    th = threading.Thread(target=server.run, daemon=True)
    th.start()
    t0 = time.time()
    while not server.started:
        assert time.time() - t0 < 60
        time.sleep(0.05)
    yield openai.OpenAI(base_url="http://127.0.0.1:8765/v1", api_key="unused")
    server.should_exit = True
    th.join(timeout=10)
    aeng.shutdown()


def test_models(client):
    assert [m.id for m in client.models.list().data] == [NAME]


def test_completion_and_usage(client):
    r = client.completions.create(model=NAME, prompt="The capital of France is", max_tokens=8, temperature=0)
    assert "Paris" in r.choices[0].text
    assert r.usage.completion_tokens == 8 and r.usage.prompt_tokens > 0
    assert r.choices[0].finish_reason == "length"


def test_streaming_equals_non_streaming(client):
    msgs = [{"role": "user", "content": "Name three planets."}]
    full = client.chat.completions.create(model=NAME, messages=msgs, max_tokens=30, temperature=0)
    stream = client.chat.completions.create(model=NAME, messages=msgs, max_tokens=30, temperature=0, stream=True,
                                            stream_options={"include_usage": True})
    parts, finish, usage, chunks = [], None, None, 0
    for ch in stream:
        chunks += 1
        if ch.usage:
            usage = ch.usage
        for c in ch.choices:
            if c.delta.content:
                parts.append(c.delta.content)
            finish = c.finish_reason or finish
    assert "".join(parts) == full.choices[0].message.content
    assert finish == full.choices[0].finish_reason
    assert usage.completion_tokens == full.usage.completion_tokens
    assert chunks > 3  # tokens really arrived incrementally


def test_completion_stream(client):
    s = client.completions.create(model=NAME, prompt="1, 2, 3,", max_tokens=10, temperature=0, stream=True)
    text = "".join(ch.choices[0].text for ch in s if ch.choices)
    r = client.completions.create(model=NAME, prompt="1, 2, 3,", max_tokens=10, temperature=0)
    assert text == r.choices[0].text


def test_n_and_stop_and_logprobs(client):
    r = client.completions.create(model=NAME, prompt=["a b c", "1 2 3"], max_tokens=12, temperature=0, n=2,
                                  stop=[" g", " 7"], logprobs=1)
    assert sorted(c.index for c in r.choices) == [0, 1, 2, 3]
    for c in r.choices:
        assert c.finish_reason == "stop"
        assert " g" not in c.text and " 7" not in c.text
        assert len(c.logprobs.token_logprobs) > 0


def test_concurrent_streams(client):
    import concurrent.futures as cf

    def one(i):
        s = client.completions.create(model=NAME, prompt=f"Story {i}:", max_tokens=16, temperature=0.8, seed=i,
                                      stream=True, extra_body={"ignore_eos": True})
        return sum(1 for ch in s if ch.choices and ch.choices[0].text)

    with cf.ThreadPoolExecutor(6) as ex:
        counts = list(ex.map(one, range(6)))
    assert all(c >= 1 for c in counts)


def test_errors(client):
    with pytest.raises(openai.NotFoundError):
        client.completions.create(model="does-not-exist", prompt="x", max_tokens=1)
    with pytest.raises(openai.BadRequestError):
        client.completions.create(model=NAME, prompt="word " * 600, max_tokens=1)
