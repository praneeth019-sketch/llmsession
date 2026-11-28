# llmsession

A thin layer over [LiteLLM](https://github.com/BerriAI/litellm) that keeps **one running total of
usage and cost for a whole session**: across models, providers, threads and named stages of your own code.

LiteLLM does the heavy lifting (every provider, retries, fallbacks, prices). `llmsession` only
records each call and reports on it. It adds no retry logic, price table or JSON validation of
its own.

## Install

Requires Python 3.10+ and [uv](https://docs.astral.sh/uv/). The package is not on PyPI; add it
to your project straight from GitHub:

```bash
uv add "llmsession @ git+https://github.com/praneeth019-sketch/llmsession"
uv add "llmsession[rich] @ git+https://github.com/praneeth019-sketch/llmsession"  # optional: colored tables
```

Pin a release or commit with `...llmsession@v0.1.0` or `...llmsession@<sha>` after the repo URL.
To work against a local checkout instead: `uv add --editable ./path/to/llmsession`.

## Quick start

```python
from llmsession import Session

with Session() as session:
    with session.tag("summarize"):
        r = session.completion("claude-haiku-4-5", [{"role": "user", "content": "Hi"}],
                               provider="anthropic", num_retries=3)
    print(r.choices[0].message.content)
# on exit a usage table is printed (also on error; the error still propagates)
```

`session.completion` / `await session.acompletion` take what `litellm.completion` takes and return
LiteLLM's response unchanged. Set provider keys the way LiteLLM expects (e.g. `ANTHROPIC_API_KEY`).

Example report (illustrative numbers):

```
Model                        Calls    In tok   Out tok        Cost
claude-haiku-4-5                 3     4,210       890     $0.0012
google/gemma-3-27b-it:free       1       300       120         n/a
TOTAL                            4     4,510     1,010    $0.0012+
failed calls: 0, unpriced calls: 1 (total cost is a lower bound)
to price a model: session.set_price("<model>", input_per_m, output_per_m, provider="<provider>")
```

## Settings and providers

`Session()` takes no arguments: it only records. Everything else is a keyword on the call and
goes to LiteLLM unchanged (`num_retries=3, timeout=60, temperature=0, api_base=..., api_key=...,
fallbacks=[...]`). LiteLLM's own defaults apply when you omit them.

**Every call must name its `provider`** (a required keyword), and `model` is the bare name that
provider expects. Supported providers: `anthropic`, `openrouter`, `gemini`; anything else raises
`ValueError` before the call is made. `provider` is sent to LiteLLM as `custom_llm_provider` and
recorded as the call's provider. Don't also put a prefix on the model.

```python
with Session() as session:
    # key from ANTHROPIC_API_KEY, or pass api_key=
    session.completion("claude-haiku-4-5", messages, provider="anthropic")
    # key from GEMINI_API_KEY
    session.completion("gemini-2.5-flash", messages, provider="gemini")
    # key from OPENROUTER_API_KEY; the model id is "vendor/model" (`nvidia/` is not a provider)
    session.completion("nvidia/nemotron-3-ultra-550b-a55b:free", messages, provider="openrouter")
```

None of them needs `api_base`: LiteLLM knows each provider's URL (pass `api_base=` only to reach
a proxy). For a model LiteLLM can't price, such as many free OpenRouter models:
`session.set_price("nvidia/nemotron-3-ultra-550b-a55b:free", 0, 0, provider="openrouter")`.

## Reading the results

```python
session.usage.total_cost        # float, USD; unpriced calls count as 0 here
session.usage.total_tokens      # input + output
session.usage.summary()         # dict: calls, failed_calls, unpriced_calls, input_tokens,
                                #   output_tokens, cached_tokens, reasoning_tokens, cost,
                                #   latency_s, plus by_model{...} and by_tag{...}
session.usage.records           # list[CallRecord], one per call, in order
session.usage.report()          # the text table; print_report() uses Rich if installed
session.usage.to_json() / to_jsonl()   # strings; to_jsonl() lines can be appended to a log
session.save("usage.json")      # summary + every record
```

A `CallRecord` has: `model`, `provider`, `tag`, `input_tokens`, `output_tokens`,
`cached_tokens`, `reasoning_tokens`, `cost`, `latency_s`, `failed`, `error` (exception type name).
Unknown values are `None`, not 0.

## Tags

Label calls to see cost per step of your own code:

```python
with session.tag("extract"):
    session.completion(model, messages, provider=provider)          # tagged "extract"
session.completion(model, messages, provider=provider, tag="rank")  # per-call tag wins
```

Tags are context variables. asyncio tasks inherit them; **threads and executors do not**. Wrap
the work so it keeps the active tag:

```python
with session.tag("extract"):
    pool.submit(session.bind_context(work), item)
```

## Notes and gotchas

- **Retries** are LiteLLM's `num_retries`, passed per call. A call that succeeds after retries is one record; one
  that fails after them is one failed record (`cost=None`). Billing for the failed attempts is not
  visible, so cost can be under-counted on flaky providers.
- **Unpriced models** (free or not in LiteLLM's price table) have cost `None`, shown as `n/a`, or a trailing `+` on
  totals meaning "lower bound". Price one with `session.set_price(model, input_per_m, output_per_m, provider=...)`.
  This is **process-wide** (it calls `litellm.register_model`), not per session.
- **The report always prints to stdout** when a `with Session()` block exits. There is no switch
  yet; call `session.usage.report()` yourself if you manage output.
- Costs are shown to 4 decimals, so very small totals can display as `$0.0000`; read
  `summary()["cost"]` for the exact value.
- Each `Session` has its own totals and is safe to share across threads and asyncio tasks.
- With `fallbacks=`, the record uses the model you asked for, not the one that answered.

**Not supported yet:** streaming (`stream=True` raises `NotImplementedError`);
only chat completions are tracked (no embeddings, Responses API, images, audio, or
`litellm.Router`); a budget guard; per-call retry counts.

## Development

```bash
uv sync --extra rich
uv run pytest
uv run ruff check
```
