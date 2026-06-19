"""Compact memory manager: bounded summary + recent keep window."""
from __future__ import annotations

from dataclasses import dataclass, field

from memory_extract import summarize_messages
from memory_store import estimate_tokens


@dataclass
class CompactMemoryManager:
    threshold_tokens: int
    keep_messages: int
    max_summary_chars: int = 2000
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _ensure(self, thread_id: str) -> dict[str, object]:
        st = self.state.get(thread_id)
        if st is None:
            st = {"messages": [], "summary": "", "compactions": 0}
            self.state[thread_id] = st
        return st

    def _total_tokens(self, st: dict[str, object]) -> int:
        msgs = st["messages"]  # type: ignore[index]
        summary = st["summary"]  # type: ignore[assignment]
        return estimate_tokens(summary) + sum(
            estimate_tokens(m.get("content", "")) for m in msgs  # type: ignore[union-attr]
        )

    def _trim_summary(self, summary: str) -> str:
        if len(summary) <= self.max_summary_chars:
            return summary
        # Keep last N bullets (lines starting with "- ")
        lines = summary.splitlines()
        kept: list[str] = []
        for line in reversed(lines):
            if line.startswith("- "):
                kept.append(line)
            if sum(len(x) for x in kept) + len(kept) > self.max_summary_chars:
                break
        kept.reverse()
        return "\n".join(kept)

    def append(self, thread_id: str, role: str, content: str) -> None:
        st = self._ensure(thread_id)
        messages = st["messages"]  # type: ignore[index]
        messages.append({"role": role, "content": content})
        if self._total_tokens(st) > self.threshold_tokens:
            keep = self.keep_messages
            if len(messages) > keep:
                popped = messages[:-keep]
                messages[:] = messages[-keep:]
                new_part = summarize_messages(popped, max_items=keep)
                if new_part:
                    sep = "\n" if st["summary"] else ""  # type: ignore[has-type]
                    st["summary"] = st["summary"] + sep + new_part  # type: ignore[has-type]
                    st["summary"] = self._trim_summary(st["summary"])  # type: ignore[assignment]
            st["compactions"] = int(st["compactions"]) + 1  # type: ignore[has-type]

    def context(self, thread_id: str) -> dict[str, object]:
        st = self._ensure(thread_id)
        return {
            "messages": list(st["messages"]),  # type: ignore[index]
            "summary": st["summary"],  # type: ignore[index]
            "compactions": int(st["compactions"]),  # type: ignore[index]
        }

    def compaction_count(self, thread_id: str) -> int:
        st = self._ensure(thread_id)
        return int(st["compactions"])  # type: ignore[arg-type]