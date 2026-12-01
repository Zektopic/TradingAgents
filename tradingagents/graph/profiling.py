"""Where a run's time goes: wall time per graph step, and the model and tool calls in each.

A run is mostly waiting: on the model and on the data vendors. Knowing which
stage waits longest is what tells a speed-up from a guess, so every run records
it. ``TradingAgentsGraph.propagate`` attaches a :class:`RunProfiler` to each run,
keeps it as ``graph.last_profile``, and writes it to the run's state log under
``run_profile``; the CLI prints it with ``--profile``.

Stages are the graph's top-level steps ("Market Analyst", "Bull Researcher",
...). Work inside an analyst's own graph (its turns and tool calls) counts
toward that analyst. Analysts run side by side, so the stages' wall times add
up to more than the run's.
"""

from __future__ import annotations

import threading
import time
from dataclasses import asdict, dataclass
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler


@dataclass
class StageStats:
    """What one stage of a run did and how long it took."""

    runs: int = 0
    wall_seconds: float = 0.0
    llm_calls: int = 0
    llm_seconds: float = 0.0
    tool_calls: int = 0
    tool_seconds: float = 0.0
    tool_errors: int = 0
    tokens_in: int = 0
    tokens_out: int = 0


def _stage_of(metadata: dict | None) -> str | None:
    """The top-level graph step an event belongs to, from LangGraph's metadata.

    The checkpoint namespace reads ``"Market Analyst:<task>|agent:<task>"`` for
    a step inside an analyst's graph; its first segment names the stage.
    """
    metadata = metadata or {}
    namespace = metadata.get("langgraph_checkpoint_ns") or ""
    if namespace:
        return namespace.split("|", 1)[0].rsplit(":", 1)[0]
    return metadata.get("langgraph_node")


def _is_top_level_step(name: str | None, metadata: dict | None) -> bool:
    """Whether a chain event is a top-level graph step itself, not work inside one."""
    metadata = metadata or {}
    node = metadata.get("langgraph_node")
    return bool(node) and name == node and "|" not in (metadata.get("langgraph_checkpoint_ns") or "")


def _usage(response) -> tuple[int, int]:
    """(input, output) tokens a model call reported, or zeros."""
    tokens_in = tokens_out = 0
    for generations in getattr(response, "generations", None) or []:
        for generation in generations:
            usage = getattr(getattr(generation, "message", None), "usage_metadata", None) or {}
            tokens_in += int(usage.get("input_tokens") or 0)
            tokens_out += int(usage.get("output_tokens") or 0)
    return tokens_in, tokens_out


class RunProfiler(BaseCallbackHandler):
    """A callback handler that times a run's stages and the calls inside them.

    Pass it in the graph's ``config["callbacks"]``. Events arrive from several
    threads at once (the analysts run in parallel), so every update is locked.
    """

    def __init__(self) -> None:
        super().__init__()
        self._lock = threading.Lock()
        self._open: dict[UUID, tuple[str, str, float]] = {}   # run id -> (kind, stage, start)
        self._stages: dict[str, StageStats] = {}
        self.started_at: float | None = None
        self.finished_at: float | None = None

    # -- recording -----------------------------------------------------------

    def _begin(self, run_id: UUID, kind: str, stage: str | None) -> None:
        if stage is None:
            return
        now = time.perf_counter()
        with self._lock:
            if self.started_at is None:
                self.started_at = now
            self._open[run_id] = (kind, stage, now)
            self._stages.setdefault(stage, StageStats())

    def _end(self, run_id: UUID, kind: str, response=None, error: bool = False) -> None:
        now = time.perf_counter()
        with self._lock:
            opened = self._open.get(run_id)
            if opened is None or opened[0] != kind:
                return
            del self._open[run_id]
            _, stage, start = opened
            stats = self._stages[stage]
            elapsed = now - start
            if kind == "step":
                stats.runs += 1
                stats.wall_seconds += elapsed
            elif kind == "llm":
                stats.llm_calls += 1
                stats.llm_seconds += elapsed
                tokens_in, tokens_out = _usage(response)
                stats.tokens_in += tokens_in
                stats.tokens_out += tokens_out
            elif kind == "tool":
                stats.tool_calls += 1
                stats.tool_seconds += elapsed
                stats.tool_errors += int(error)
            self.finished_at = now

    def on_chain_start(self, serialized, inputs, *, run_id, parent_run_id=None,
                       tags=None, metadata=None, **kwargs: Any) -> None:
        if _is_top_level_step(kwargs.get("name"), metadata):
            self._begin(run_id, "step", _stage_of(metadata))

    def on_chain_end(self, outputs, *, run_id, **kwargs: Any) -> None:
        self._end(run_id, "step")

    def on_chain_error(self, error, *, run_id, **kwargs: Any) -> None:
        self._end(run_id, "step")

    def on_chat_model_start(self, serialized, messages, *, run_id, parent_run_id=None,
                            tags=None, metadata=None, **kwargs: Any) -> None:
        self._begin(run_id, "llm", _stage_of(metadata))

    def on_llm_start(self, serialized, prompts, *, run_id, parent_run_id=None,
                     tags=None, metadata=None, **kwargs: Any) -> None:
        self._begin(run_id, "llm", _stage_of(metadata))

    def on_llm_end(self, response, *, run_id, **kwargs: Any) -> None:
        self._end(run_id, "llm", response=response)

    def on_llm_error(self, error, *, run_id, **kwargs: Any) -> None:
        self._end(run_id, "llm")

    def on_tool_start(self, serialized, input_str, *, run_id, parent_run_id=None,
                      tags=None, metadata=None, **kwargs: Any) -> None:
        self._begin(run_id, "tool", _stage_of(metadata))

    def on_tool_end(self, output, *, run_id, **kwargs: Any) -> None:
        self._end(run_id, "tool")

    def on_tool_error(self, error, *, run_id, **kwargs: Any) -> None:
        self._end(run_id, "tool", error=True)

    # -- reading -------------------------------------------------------------

    @property
    def wall_seconds(self) -> float:
        """From the first event to the last, so parallel stages count once."""
        with self._lock:
            if self.started_at is None or self.finished_at is None:
                return 0.0
            return self.finished_at - self.started_at

    def stages(self) -> dict[str, StageStats]:
        """Each stage's figures, in the order the stages started."""
        with self._lock:
            return {name: StageStats(**asdict(stats)) for name, stats in self._stages.items()}

    def as_dict(self) -> dict:
        """The profile as plain data, for the state log."""
        stages = self.stages()
        return {
            "wall_seconds": round(self.wall_seconds, 3),
            "llm_calls": sum(s.llm_calls for s in stages.values()),
            "tool_calls": sum(s.tool_calls for s in stages.values()),
            "tokens_in": sum(s.tokens_in for s in stages.values()),
            "tokens_out": sum(s.tokens_out for s in stages.values()),
            "stages": {
                name: {key: round(value, 3) if isinstance(value, float) else value
                       for key, value in asdict(stats).items()}
                for name, stats in stages.items()
            },
        }

    def render(self) -> str:
        """The profile as a plain-text table, slowest stage first."""
        stages = sorted(self.stages().items(), key=lambda item: item[1].wall_seconds, reverse=True)
        if not stages:
            return "Run profile: nothing recorded"
        header = ("Stage", "Runs", "Wall s", "LLM calls", "LLM s", "Tools", "Tool s", "Tokens in/out")
        rows = [header] + [
            (name, str(s.runs), f"{s.wall_seconds:.1f}", str(s.llm_calls), f"{s.llm_seconds:.1f}",
             str(s.tool_calls) + (f" ({s.tool_errors} failed)" if s.tool_errors else ""),
             f"{s.tool_seconds:.1f}", f"{s.tokens_in}/{s.tokens_out}")
            for name, s in stages
        ]
        widths = [max(len(row[i]) for row in rows) for i in range(len(header))]
        lines = [f"Run profile: {self.wall_seconds:.1f}s wall "
                 "(analysts run side by side, so stage times overlap)"]
        for index, row in enumerate(rows):
            lines.append("  ".join(cell.ljust(width) if i == 0 else cell.rjust(width)
                                   for i, (cell, width) in enumerate(zip(row, widths, strict=True))))
            if index == 0:
                lines.append("  ".join("-" * width for width in widths))
        return "\n".join(lines)
