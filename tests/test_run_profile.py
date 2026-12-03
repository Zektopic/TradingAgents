"""The run profile: stages are a graph's top-level steps, and the calls inside
them, however deeply nested, count toward the stage."""

from __future__ import annotations

import contextlib
from typing import TypedDict

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph

from tradingagents.graph.profiling import RunProfiler


class _State(TypedDict):
    text: str


@tool
def lookup(query: str) -> str:
    """Look something up."""
    return f"found {query}"


@tool
def broken(query: str) -> str:
    """Always fails."""
    raise ValueError("vendor down")


def _graph():
    model = FakeListChatModel(responses=["one", "two", "three", "four"])

    def agent(state):
        lookup.invoke({"query": "x"})
        with contextlib.suppress(ValueError):
            broken.invoke({"query": "x"})
        return {"text": model.invoke("analyze").content}

    inner = StateGraph(_State)
    inner.add_node("agent", agent)
    inner.add_edge(START, "agent")
    inner.add_edge("agent", END)

    def trader(state):
        return {"text": model.invoke("decide").content}

    outer = StateGraph(_State)
    outer.add_node("Market Analyst", inner.compile())
    outer.add_node("Trader", trader)
    outer.add_edge(START, "Market Analyst")
    outer.add_edge("Market Analyst", "Trader")
    outer.add_edge("Trader", END)
    return outer.compile()


@pytest.mark.unit
def test_nested_calls_count_toward_their_top_level_stage():
    profiler = RunProfiler()
    _graph().invoke({"text": ""}, config={"callbacks": [profiler]})

    stages = profiler.stages()
    assert list(stages) == ["Market Analyst", "Trader"]
    market, trader = stages["Market Analyst"], stages["Trader"]
    assert (market.runs, market.llm_calls, market.tool_calls, market.tool_errors) == (1, 1, 2, 1)
    assert (trader.runs, trader.llm_calls, trader.tool_calls) == (1, 1, 0)
    assert profiler.wall_seconds >= market.wall_seconds


@pytest.mark.unit
def test_profile_reads_as_data_and_as_a_table():
    profiler = RunProfiler()
    _graph().invoke({"text": ""}, config={"callbacks": [profiler]})

    data = profiler.as_dict()
    assert data["llm_calls"] == 2 and data["tool_calls"] == 2
    assert data["stages"]["Market Analyst"]["tool_errors"] == 1
    table = profiler.render()
    assert "Market Analyst" in table and "Trader" in table and "1 failed" in table


@pytest.mark.unit
def test_an_empty_profile_says_so():
    profiler = RunProfiler()
    assert profiler.render() == "Run profile: nothing recorded"
    assert profiler.as_dict()["wall_seconds"] == 0.0
