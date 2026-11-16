"""Session: a thin wrapper over LiteLLM that records every call into one running total."""

from __future__ import annotations

import contextlib
import contextvars
import functools
import logging
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import litellm

from .usage import CallRecord, UsageTracker

log = logging.getLogger(__name__)
_current_tag: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "llmsession_tag", default=None
)


class Session:
    """Calls go through LiteLLM (retries, fallbacks, every provider); this class only records.

    `num_retries`, `timeout` and any other keyword in `defaults` are passed to every
    `litellm.completion` call unless that call overrides them.
    """

    def __init__(self, num_retries: int = 3, timeout: float | None = 60.0,
                 **defaults: Any) -> None:
        if isinstance(num_retries, bool) or not isinstance(num_retries, int) or num_retries < 0:
            raise ValueError(f"num_retries must be an int >= 0, got {num_retries!r}")
        self.usage = UsageTracker()
        self.defaults: dict[str, Any] = {"num_retries": num_retries, "timeout": timeout,
                                         **defaults}

    def __enter__(self) -> Session:  # noqa: PYI034
        return self

    def __exit__(self, *exc_info: object) -> None:
        """Print the usage report on exit (also on error); never replaces a propagating error."""
        try:
            self.usage.print_report()
        except Exception:
            log.exception("could not print the usage report")

    @contextlib.contextmanager
    def tag(self, name: str) -> Iterator[None]:
        """Label every call made inside the block (e.g. a pipeline stage) in the report."""
        token = _current_tag.set(name)
        try:
            yield
        finally:
            _current_tag.reset(token)

    def set_price(self, model: str, input_per_m: float, output_per_m: float) -> None:
        """Price a model LiteLLM doesn't know (USD per million tokens). Process-wide."""
        provider = litellm.get_llm_provider(model)[1] if "/" in model else "openai"
        litellm.register_model({model: {
            "input_cost_per_token": input_per_m / 1e6,
            "output_cost_per_token": output_per_m / 1e6,
            "litellm_provider": provider, "mode": "chat",
        }})

    def completion(self, model: str, messages: list[dict[str, Any]], *,
                   tag: str | None = None, **params: Any) -> Any:
        """`litellm.completion` plus recording. Returns LiteLLM's response; errors re-raise."""
        kwargs = self._kwargs(params)
        start = time.perf_counter()
        try:
            resp = litellm.completion(model=model, messages=messages, **kwargs)
        except Exception as exc:
            self._record_failure(model, tag, start, exc)
            raise
        self._record_success(model, tag, start, resp)
        return resp

    async def acompletion(self, model: str, messages: list[dict[str, Any]], *,
                          tag: str | None = None, **params: Any) -> Any:
        kwargs = self._kwargs(params)
        start = time.perf_counter()
        try:
            resp = await litellm.acompletion(model=model, messages=messages, **kwargs)
        except Exception as exc:
            self._record_failure(model, tag, start, exc)
            raise
        self._record_success(model, tag, start, resp)
        return resp

    def save(self, path: str | Path) -> None:
        """Write the summary and every record as JSON (e.g. to keep next to a job's output)."""
        Path(path).write_text(self.usage.to_json(indent=2), encoding="utf-8")

    def _kwargs(self, params: dict[str, Any]) -> dict[str, Any]:
        merged = {**self.defaults, **params}
        if merged.get("stream"):
            raise NotImplementedError("llmsession does not track streamed calls yet")
        return merged

    def bind_context(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        """Wrap `fn` so it runs in the current context, keeping the active `tag(...)`.

        Threads and executors don't inherit context variables; use this when handing work
        to them: `pool.submit(session.bind_context(work), ...)`.
        """
        ctx = contextvars.copy_context()

        @functools.wraps(fn)
        def wrapper(*a: Any, **kw: Any) -> Any:
            # a Context can be entered once at a time, so give each call its own copy
            return ctx.copy().run(fn, *a, **kw)

        return wrapper

    def _record_failure(self, model: str, tag: str | None, start: float, exc: Exception) -> None:
        self.usage.add(CallRecord(
            model=model, provider=_provider(model), tag=tag or _current_tag.get(),
            input_tokens=None, output_tokens=None, cached_tokens=None, reasoning_tokens=None,
            cost=None, latency_s=time.perf_counter() - start, failed=True,
            error=type(exc).__name__,
        ))

    def _record_success(self, model: str, tag: str | None, start: float, resp: Any) -> None:
        latency = time.perf_counter() - start
        try:  # a bookkeeping bug must never lose a call that already succeeded
            usage = getattr(resp, "usage", None)
            ptd = getattr(usage, "prompt_tokens_details", None)
            ctd = getattr(usage, "completion_tokens_details", None)
            self.usage.add(CallRecord(
                model=model, provider=_provider(model), tag=tag or _current_tag.get(),
                input_tokens=getattr(usage, "prompt_tokens", None),
                output_tokens=getattr(usage, "completion_tokens", None),
                cached_tokens=getattr(ptd, "cached_tokens", None),
                reasoning_tokens=getattr(ctd, "reasoning_tokens", None),
                cost=_cost_of(resp), latency_s=latency,
            ))
        except Exception:
            log.exception("could not record a %s call", model)


def _provider(model: str) -> str | None:
    try:
        return litellm.get_llm_provider(model)[1]
    except Exception:  # noqa: BLE001
        return None


def _cost_of(resp: Any) -> float | None:
    """LiteLLM's own cost for this response; None (unpriced) when it has no price."""
    cost = (getattr(resp, "_hidden_params", None) or {}).get("response_cost")
    if cost is not None:
        return float(cost)
    try:
        return float(litellm.completion_cost(completion_response=resp))
    except Exception:  # noqa: BLE001
        return None
