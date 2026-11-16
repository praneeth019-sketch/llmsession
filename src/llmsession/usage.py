"""Call records and the thread-safe, session-wide usage tracker."""

from __future__ import annotations

import json
import threading
from dataclasses import asdict, dataclass
from typing import Any

UNPRICED_HINT = 'to price a model: session.set_price("<model>", input_per_m, output_per_m)'


@dataclass
class CallRecord:
    model: str
    provider: str | None
    tag: str | None
    input_tokens: int | None
    output_tokens: int | None
    cached_tokens: int | None
    reasoning_tokens: int | None
    cost: float | None  # None = could not be priced (never silently 0)
    latency_s: float
    failed: bool = False
    error: str | None = None


def _bucket() -> dict[str, Any]:
    return {"calls": 0, "failed_calls": 0, "unpriced_calls": 0, "input_tokens": 0,
            "output_tokens": 0, "cached_tokens": 0, "reasoning_tokens": 0, "cost": 0.0,
            "latency_s": 0.0}


def _add(b: dict[str, Any], r: CallRecord) -> None:
    b["calls"] += 1
    b["latency_s"] += r.latency_s
    b["input_tokens"] += r.input_tokens or 0
    b["output_tokens"] += r.output_tokens or 0
    b["cached_tokens"] += r.cached_tokens or 0
    b["reasoning_tokens"] += r.reasoning_tokens or 0
    if r.failed:
        b["failed_calls"] += 1
    elif r.cost is None:
        b["unpriced_calls"] += 1
    if r.cost is not None:
        b["cost"] += r.cost


def _cost_cell(b: dict[str, Any]) -> str:
    """'-' if every call failed, 'n/a' if nothing could be priced, trailing '+' = lower bound."""
    if b["calls"] == b["failed_calls"]:
        return "-"
    if b["unpriced_calls"] and b["cost"] == 0:
        return "n/a"
    return f"${b['cost']:.4f}" + ("+" if b["unpriced_calls"] else "")


class UsageTracker:
    """Thread-safe, in-memory store of CallRecords with totals, a summary and a report."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._records: list[CallRecord] = []

    def add(self, record: CallRecord) -> None:
        with self._lock:
            self._records.append(record)

    @property
    def records(self) -> list[CallRecord]:
        with self._lock:
            return list(self._records)

    @property
    def total_cost(self) -> float:
        return sum((r.cost for r in self.records if r.cost is not None), 0.0)

    @property
    def total_tokens(self) -> int:
        return sum((r.input_tokens or 0) + (r.output_tokens or 0) for r in self.records)

    def summary(self) -> dict[str, Any]:
        by_model: dict[str, dict] = {}
        by_tag: dict[str, dict] = {}
        total = _bucket()
        for r in self.records:
            _add(by_model.setdefault(r.model, _bucket()), r)
            _add(by_tag.setdefault(r.tag or "(untagged)", _bucket()), r)
            _add(total, r)
        return {**total, "total_cost": total["cost"], "by_model": by_model, "by_tag": by_tag}

    def report(self) -> str:
        s = self.summary()
        lines = _text_table("Model", s["by_model"], s)
        if len(s["by_tag"]) > 1 or "(untagged)" not in s["by_tag"]:
            lines += [""] + _text_table("Tag", s["by_tag"], s)
        lines.append(_note(s))
        if s["unpriced_calls"]:
            lines.append(UNPRICED_HINT)
        return "\n".join(lines)

    def print_report(self, console=None) -> None:
        """Print the report with Rich if installed, else as plain text."""
        try:
            from rich.console import Console
            from rich.markup import escape
            from rich.table import Table
        except ImportError:
            print(self.report())
            return
        s = self.summary()
        console = console or Console()
        groups = [("Model", s["by_model"])]
        if len(s["by_tag"]) > 1 or "(untagged)" not in s["by_tag"]:
            groups.append(("Tag", s["by_tag"]))
        for label, buckets in groups:
            table = Table(title=f"LLM usage by {label.lower()}", show_footer=True)
            table.add_column(label, footer="TOTAL")
            table.add_column("Calls", justify="right", footer=str(s["calls"]))
            table.add_column("In tok", justify="right", footer=f"{s['input_tokens']:,}")
            table.add_column("Out tok", justify="right", footer=f"{s['output_tokens']:,}")
            table.add_column("Cost", justify="right", footer=f"${s['total_cost']:.4f}")
            for name, b in buckets.items():
                table.add_row(escape(name), str(b["calls"]), f"{b['input_tokens']:,}",
                              f"{b['output_tokens']:,}", _cost_cell(b))
            console.print(table)
        if s["failed_calls"]:
            console.print(f"[red]failed calls: {s['failed_calls']}[/red]")
        if s["unpriced_calls"]:
            console.print(f"[yellow]unpriced calls: {s['unpriced_calls']} "
                          "(total cost is a lower bound)[/yellow]")
            console.print(escape(UNPRICED_HINT), style="dim")

    def to_dict(self) -> dict[str, Any]:
        return {"summary": self.summary(), "records": [asdict(r) for r in self.records]}

    def to_json(self, **kwargs: Any) -> str:
        return json.dumps(self.to_dict(), **kwargs)

    def to_jsonl(self) -> str:
        """One JSON object per call, in call order (append to a log file)."""
        return "\n".join(json.dumps(asdict(r)) for r in self.records)


def _text_table(label: str, buckets: dict[str, dict], s: dict) -> list[str]:
    w = max([28] + [len(n) + 2 for n in buckets])
    lines = [f"{label:<{w}}{'Calls':>6}{'In tok':>10}{'Out tok':>10}{'Cost':>12}"]
    for name, b in buckets.items():
        lines.append(f"{name:<{w}}{b['calls']:>6}{b['input_tokens']:>10,}"
                     f"{b['output_tokens']:>10,}{_cost_cell(b):>12}")
    lines.append(f"{'TOTAL':<{w}}{s['calls']:>6}{s['input_tokens']:>10,}"
                 f"{s['output_tokens']:>10,}{'$' + format(s['total_cost'], '.4f'):>12}")
    return lines


def _note(s: dict) -> str:
    note = f"failed calls: {s['failed_calls']}, unpriced calls: {s['unpriced_calls']}"
    if s["unpriced_calls"]:
        note += " (total cost is a lower bound)"
    return note
