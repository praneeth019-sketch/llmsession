# llmsession

A thin layer over [LiteLLM](https://github.com/BerriAI/litellm) that keeps **one running total of
usage and cost for a whole session**: across models, providers, threads and named stages of your own code.

LiteLLM does the heavy lifting (every provider, retries, fallbacks, prices). `llmsession` only
records each call and reports on it. It adds no retry logic, price table or JSON validation of
its own.

## Quick start

```python
from llmsession import Session

with Session(num_retries=3) as session:
    with session.tag("summarize"):
        r = session.completion("openai/gpt-4o-mini", [{"role": "user", "content": "Hi"}])
    print(r.choices[0].message.content)
# on exit a usage table is printed (also on error; the error still propagates)
```

`session.completion` / `await session.acompletion` take what `litellm.completion` takes and return
LiteLLM's response unchanged. `tag=` on a call, or `with session.tag("step"):`, labels calls so
the report also breaks cost down by step.

## What is tracked

Per call: model, provider, tag, input/output/cached/reasoning tokens, cost, latency, and whether it
failed (with the error type). `session.usage` gives totals, `summary()`, `report()`,
`print_report()`, `to_dict()`, `to_json()`, `to_jsonl()`; `session.save(path)` writes JSON.

- **Retries** are LiteLLM's `num_retries` (default 3 here, `timeout` 60 s). A call that succeeds
  after retries is one record; one that fails after them is one failed record.
- **Unpriced models** (local or unknown) have cost `None` and show as `n/a` or a `+` lower bound,
  never a silent `$0`. Price one with `session.set_price(model, input_per_m, output_per_m)`
  (process-wide, via `litellm.register_model`).
- Thread- and async-safe. Each `Session` has its own totals.

Not yet: streaming (raises `NotImplementedError`), a budget guard, per-call retry counts (LiteLLM
does not expose them reliably).

## Development

```bash
uv sync --extra rich
uv run pytest
uv run ruff check
```
