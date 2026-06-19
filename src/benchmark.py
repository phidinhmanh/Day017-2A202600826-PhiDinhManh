from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def load_conversations(path: Path) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


def recall_points(answer: str, expected: list[str]) -> float:
    if not expected:
        return 1.0
    low = (answer or "").lower()
    hits = sum(1 for kw in expected if kw.lower() in low)
    return round(hits / len(expected) * 2) / 2  # 0, 0.5, 1


def heuristic_quality(answer: str, expected: list[str]) -> float:
    if not answer or not answer.strip():
        return 0.0
    if any(kw.lower() in answer.lower() for kw in expected):
        return 1.0
    return 0.5


def run_agent_benchmark(
    agent_name: str,
    agent,
    conversations: list[dict[str, Any]],
) -> BenchmarkRow:
    total_agent_tokens = 0
    total_prompt_tokens = 0
    total_recall = 0.0
    total_quality = 0.0
    total_growth = 0
    total_compactions = 0
    recall_count = 0

    for conv in conversations:
        user_id = conv.get("user_id", "user")
        thread_id = f"{conv.get('id', 'conv')}-feed"
        size_before = agent.memory_file_size(user_id) if hasattr(agent, "memory_file_size") else 0
        for turn in conv.get("turns", []):
            agent.reply(user_id, thread_id, turn)
        size_after = agent.memory_file_size(user_id) if hasattr(agent, "memory_file_size") else 0
        total_growth += max(0, size_after - size_before)
        total_agent_tokens += agent.token_usage(thread_id)
        total_prompt_tokens += agent.prompt_token_usage(thread_id)
        total_compactions += agent.compaction_count(thread_id)

        recall_thread = f"{conv.get('id', 'conv')}-recall"
        for q in conv.get("recall_questions", []):
            expected = q.get("expected_contains", [])
            result = agent.reply(user_id, recall_thread, q["question"])
            ans = result["reply"]
            total_recall += recall_points(ans, expected)
            total_quality += heuristic_quality(ans, expected)
            recall_count += 1

    n = max(1, recall_count)
    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=total_agent_tokens,
        prompt_tokens_processed=total_prompt_tokens,
        recall_score=total_recall / n,
        response_quality=total_quality / n,
        memory_growth_bytes=total_growth,
        compactions=total_compactions,
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    headers = [
        "Agent", "Agent tokens", "Prompt tokens", "Recall",
        "Quality", "Mem growth (B)", "Compactions",
    ]
    body = [
        [
            r.agent_name,
            r.agent_tokens_only,
            r.prompt_tokens_processed,
            f"{r.recall_score:.2f}",
            f"{r.response_quality:.2f}",
            r.memory_growth_bytes,
            r.compactions,
        ]
        for r in rows
    ]
    widths = [max(len(str(row[i])) for row in [headers] + body) for i in range(len(headers))]
    sep = " | "
    lines = []
    lines.append(sep.join(h.ljust(w) for h, w in zip(headers, widths)))
    lines.append("-+-".join("-" * w for w in widths))
    for row in body:
        lines.append(sep.join(str(c).ljust(w) for c, w in zip(row, widths)))
    return "\n".join(lines)


def _is_live_mode() -> bool:
    """Env switch: set LAB_LIVE=1 to run benchmark with real LLM."""
    return os.environ.get("LAB_LIVE", "").strip().lower() in {"1", "true", "yes"}


def _fresh_baseline(config, live: bool) -> BaselineAgent:
    agent = BaselineAgent(config=config, force_offline=not live)
    if live:
        agent._maybe_build_langchain_agent()
    return agent


def _fresh_advanced(config, live: bool) -> AdvancedAgent:
    agent = AdvancedAgent(config=config, force_offline=not live)
    if live:
        agent._maybe_build_langchain_agent()
    return agent


def main() -> None:
    config = load_config(Path(__file__).resolve().parent.parent)
    standard = load_conversations(config.data_dir / "conversations.json")
    stress = load_conversations(config.data_dir / "advanced_long_context.json")
    live = _is_live_mode()
    mode_label = "LIVE (LLM thật)" if live else "OFFLINE (deterministic)"
    print(f"# Mode: {mode_label}")
    print(f"# Provider: {config.model.provider} / {config.model.model_name}")
    print()

    print("=" * 60)
    print("Standard Benchmark (conversations.json)")
    print("=" * 60)
    print(format_rows([
        run_agent_benchmark("Baseline", _fresh_baseline(config, live), standard),
        run_agent_benchmark("Advanced", _fresh_advanced(config, live), standard),
    ]))
    print()

    print("=" * 60)
    print("Long-Context Stress Benchmark (advanced_long_context.json)")
    print("=" * 60)
    print(format_rows([
        run_agent_benchmark("Baseline", _fresh_baseline(config, live), stress),
        run_agent_benchmark("Advanced", _fresh_advanced(config, live), stress),
    ]))


if __name__ == "__main__":
    main()