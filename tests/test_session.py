import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from llmsession import Session

MSG = [{"role": "user", "content": "hi"}]
GPT = "openai/gpt-4o-mini"


def test_records_tokens_and_cost():
    s = Session()
    r = s.completion(GPT, MSG, mock_response="hello")
    assert r.choices[0].message.content == "hello"
    (rec,) = s.usage.records
    assert rec.model == GPT and rec.provider == "openai"
    assert rec.input_tokens and rec.output_tokens and rec.cost and rec.cost > 0
    assert not rec.failed
    assert s.usage.total_cost == pytest.approx(rec.cost)


def test_failure_is_recorded_and_reraised():
    s = Session(num_retries=0)
    with pytest.raises(Exception, match="boom"):
        s.completion(GPT, MSG, mock_response=Exception("boom"))
    (rec,) = s.usage.records
    assert rec.failed and rec.cost is None and rec.error == "InternalServerError"
    assert s.usage.summary()["failed_calls"] == 1


def test_unpriced_model_is_none_not_zero_then_set_price():
    s = Session()
    s.completion("openai/my-local-model", MSG, mock_response="x")
    assert s.usage.records[0].cost is None
    assert s.usage.summary()["unpriced_calls"] == 1
    assert "lower bound" in s.usage.report()
    s.set_price("openai/my-local-model", 1.0, 2.0)
    s.completion("openai/my-local-model", MSG, mock_response="x")
    assert s.usage.records[1].cost is not None and s.usage.records[1].cost > 0


def test_tags_context_and_explicit():
    s = Session()
    with s.tag("summarize"):
        s.completion(GPT, MSG, mock_response="a")
        s.completion(GPT, MSG, mock_response="b", tag="override")
    s.completion(GPT, MSG, mock_response="c")
    by_tag = s.usage.summary()["by_tag"]
    assert by_tag["summarize"]["calls"] == 1
    assert by_tag["override"]["calls"] == 1
    assert by_tag["(untagged)"]["calls"] == 1
    assert "summarize" in s.usage.report()


def test_two_sessions_do_not_share_totals():
    a, b = Session(), Session()
    a.completion(GPT, MSG, mock_response="x")
    assert len(a.usage.records) == 1 and len(b.usage.records) == 0


def test_threads_and_async():
    s = Session()
    ts = [threading.Thread(target=s.completion, args=(GPT, MSG), kwargs={"mock_response": "x"})
          for _ in range(20)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert s.usage.summary()["calls"] == 20

    async def go():
        await asyncio.gather(*[s.acompletion(GPT, MSG, mock_response="x") for _ in range(5)])

    asyncio.run(go())
    assert s.usage.summary()["calls"] == 25


def test_export(tmp_path):
    s = Session()
    s.completion(GPT, MSG, mock_response="x")
    s.completion(GPT, MSG, mock_response="y")
    assert len(s.usage.to_jsonl().splitlines()) == 2
    assert s.usage.to_jsonl().endswith("\n")
    s.save(tmp_path / "usage.json")
    data = json.loads((tmp_path / "usage.json").read_text())
    assert data["summary"]["calls"] == 2 and len(data["records"]) == 2


def test_context_manager_prints_report(capsys):
    with Session() as s:
        s.completion(GPT, MSG, mock_response="x")
    assert "TOTAL" in capsys.readouterr().out


def test_stream_and_bad_retries_rejected():
    with pytest.raises(NotImplementedError):
        Session().completion(GPT, MSG, stream=True)
    with pytest.raises(ValueError):
        Session(num_retries=-1)


def test_stream_in_defaults_is_rejected():
    with pytest.raises(NotImplementedError):
        Session(stream=True).completion(GPT, MSG, mock_response="x")


def test_tag_reaches_threads_via_bind_context():
    s = Session()
    with s.tag("stage"):
        t = threading.Thread(target=s.bind_context(s.completion), args=(GPT, MSG),
                             kwargs={"mock_response": "x"})
        t.start()
        t.join()
    assert s.usage.summary()["by_tag"]["stage"]["calls"] == 1


def test_one_bound_wrapper_is_safe_across_concurrent_calls():
    from concurrent.futures import ThreadPoolExecutor

    s = Session()
    with s.tag("t"):
        f = s.bind_context(lambda _: s.completion(GPT, MSG, mock_response="x"))
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(f, range(8)))
    assert s.usage.summary()["by_tag"]["t"]["calls"] == 8


def test_all_unpriced_total_is_not_zero_dollars():
    s = Session()
    s.completion("openai/unknown-xyz", MSG, mock_response="x")
    lines = s.usage.report().splitlines()
    assert next(line for line in lines if line.startswith("TOTAL")).endswith("n/a")


class _Flaky(BaseHTTPRequestHandler):
    hits = 0

    def do_POST(self):
        type(self).hits += 1
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        if type(self).hits <= 2:
            self.send_response(503)
            self.end_headers()
            return
        body = json.dumps({
            "id": "x", "object": "chat.completion", "created": 0, "model": "gpt-4o-mini",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": "ok"}}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


def test_litellm_retries_a_flaky_server_and_we_record_one_call():
    _Flaky.hits = 0
    srv = HTTPServer(("127.0.0.1", 0), _Flaky)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        s = Session(num_retries=4, max_retries=0)
        r = s.completion(GPT, MSG, api_base=f"http://127.0.0.1:{srv.server_port}", api_key="k")
    finally:
        srv.shutdown()
    assert r.choices[0].message.content == "ok"
    assert _Flaky.hits == 3  # two 503s were retried by LiteLLM
    (rec,) = s.usage.records
    assert not rec.failed and rec.input_tokens == 5
