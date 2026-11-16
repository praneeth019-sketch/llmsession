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

with Session(num_retries=3) as session:
    with session.tag("summarize"):
        r = session.completion("openai/gpt-4o-mini", [{"role": "user", "content": "Hi"}])
    print(r.choices[0].message.content)
# on exit a usage table is printed (also on error; the error still propagates)
```

`session.completion` / `await session.acompletion` take what `litellm.completion` takes and return
LiteLLM's response unchanged. Set provider keys the way LiteLLM expects (e.g. `OPENAI_API_KEY`).

Example report (illustrative numbers):

```
Model                        Calls    In tok   Out tok        Cost
openai/gpt-4o-mini               3     4,210       890     $0.0012
openai/my-local-model            1       300       120         n/a
TOTAL                            4     4,510     1,010    $0.0012+
failed calls: 0, unpriced calls: 1 (total cost is a lower bound)
to price a model: session.set_price("<model>", input_per_m, output_per_m)
```

## Configuring a session

`Session(num_retries=3, timeout=60.0, **defaults)`: `num_retries`, `timeout` and any extra
keyword (`temperature=0, api_base=..., fallbacks=[...]`) are passed to every LiteLLM call. A
keyword on an individual call overrides them.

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
    session.completion(model, messages)          # tagged "extract"
session.completion(model, messages, tag="rank")  # per-call tag wins over the block
```

Tags are context variables. asyncio tasks inherit them; **threads and executors do not**. Wrap
the work so it keeps the active tag:

```python
with session.tag("extract"):
    pool.submit(session.bind_context(work), item)
```

## Notes and gotchas

- **Retries** are LiteLLM's `num_retries`. A call that succeeds after retries is one record; one
  that fails after them is one failed record (`cost=None`). Billing for the failed attempts is not
  visible, so cost can be under-counted on flaky providers.
- **Unpriced models** (local or unknown) have cost `None`, shown as `n/a`, or a trailing `+` on
  totals meaning "lower bound". Price one with `session.set_price(model, input_per_m, output_per_m)`.
  This is **process-wide** (it calls `litellm.register_model`), not per session.
- **The report always prints to stdout** when a `with Session()` block exits. There is no switch
  yet; call `session.usage.report()` yourself if you manage output.
- Costs are shown to 4 decimals, so very small totals can display as `$0.0000`; read
  `summary()["cost"]` for the exact value.
- Each `Session` has its own totals and is safe to share across threads and asyncio tasks.
- With `fallbacks=`, the record uses the model you asked for, not the one that answered.

**Not supported yet:** streaming (raises `NotImplementedError`, also when set in `defaults`);
only chat completions are tracked (no embeddings, Responses API, images, audio, or
`litellm.Router`); a budget guard; per-call retry counts.

## Development

```bash
uv sync --extra rich
uv run pytest
uv run ruff check
```
