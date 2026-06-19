from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_compact import CompactMemoryManager
from memory_extract import extract_profile_updates
from memory_store import UserProfileStore, estimate_tokens


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


def _build_live_agent(advanced: "AdvancedAgent"):
    """Build a direct chat model for live replies.

    Profile facts are extracted deterministically by `extract_profile_updates`
    and persisted via `UserProfileStore.upsert_fact` BEFORE invoking the LLM,
    so the LLM does not need tool calling — it just gets the assembled
    User.md + compact summary injected as system context.
    """
    from model_provider import build_chat_model
    return build_chat_model(advanced.config.model)


@dataclass
class AdvancedAgent:
    """Agent B: short-term + persistent User.md + compact summary."""

    config: LabConfig | None = None
    force_offline: bool = False
    profile_store: UserProfileStore | None = None
    compact_memory: CompactMemoryManager | None = None
    thread_tokens: dict[str, int] = field(default_factory=dict)
    thread_prompt_tokens: dict[str, int] = field(default_factory=dict)
    langchain_agent: object | None = None
    live_threads: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.config is None:
            self.config = load_config()
        if self.profile_store is None:
            self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        if self.compact_memory is None:
            self.compact_memory = CompactMemoryManager(
                threshold_tokens=self.config.compact_threshold_tokens,
                keep_messages=self.config.compact_keep_messages,
            )

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        if self.langchain_agent is not None and not self.force_offline:
            return self._reply_live(user_id, thread_id, message)
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id) if self.profile_store else 0

    def compaction_count(self, thread_id: str) -> int:
        return self.compact_memory.compaction_count(thread_id) if self.compact_memory else 0

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        facts = extract_profile_updates(message)
        for key, value in facts.items():
            self.profile_store.upsert_fact(user_id, key, value)
        self.compact_memory.append(thread_id, "user", message)
        reply = self._offline_response(user_id, thread_id, message)
        self.compact_memory.append(thread_id, "assistant", reply)
        new_msg_tokens = estimate_tokens(message) + estimate_tokens(reply)
        self.thread_tokens[thread_id] = self.thread_tokens.get(thread_id, 0) + new_msg_tokens
        self.thread_prompt_tokens[thread_id] = self._estimate_prompt_context_tokens(user_id, thread_id)
        return {
            "reply": reply,
            "agent_tokens": new_msg_tokens,
            "prompt_tokens_processed": self.thread_prompt_tokens[thread_id],
            "compactions": self.compact_memory.compaction_count(thread_id),
        }

    def _reply_live(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        # Always extract + persist facts deterministically (cheap, robust).
        facts = extract_profile_updates(message)
        for key, value in facts.items():
            self.profile_store.upsert_fact(user_id, key, value)
        self.compact_memory.append(thread_id, "user", message)

        # Build prompt: system = instructions + injected profile + summary,
        # then recent kept messages for short-term context.
        profile_text = self.profile_store.read_text(user_id)
        ctx = self.compact_memory.context(thread_id)
        system = (
            "Bạn là AI agent có 3 lớp memory: short-term (thread), "
            "persistent (User.md), và compact summary.\n"
            "Hồ sơ user hiện tại (User.md):\n"
            f"{profile_text}\n\n"
            "Tóm tắt các turn cũ (compact):\n"
            f"{ctx['summary'] or '(chưa có)'}\n\n"
            "Trả lời ngắn gọn, dựa trên hồ sơ đã lưu. Nếu user cung cấp fact "
            "mới ổn định, nó đã được lưu tự động — bạn chỉ cần phản hồi."
        )
        recent = [
            {"role": m["role"], "content": m["content"]}
            for m in ctx["messages"][-self.config.compact_keep_messages:]
        ]
        messages = [{"role": "system", "content": system}, *recent,
                    {"role": "user", "content": message}]

        try:
            reply = self.langchain_agent.invoke(messages).content
        except Exception as exc:  # pragma: no cover
            reply = f"[live error: {exc}] " + self._offline_response(user_id, thread_id, message)

        self.compact_memory.append(thread_id, "assistant", reply)
        new_msg_tokens = estimate_tokens(message) + estimate_tokens(reply)
        self.thread_tokens[thread_id] = self.thread_tokens.get(thread_id, 0) + new_msg_tokens
        self.thread_prompt_tokens[thread_id] = self._estimate_prompt_context_tokens(user_id, thread_id)
        return {
            "reply": reply,
            "agent_tokens": new_msg_tokens,
            "prompt_tokens_processed": self.thread_prompt_tokens[thread_id],
            "compactions": self.compact_memory.compaction_count(thread_id),
        }

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        profile_text = self.profile_store.read_text(user_id)
        ctx = self.compact_memory.context(thread_id)
        kept = sum(estimate_tokens(m["content"]) for m in ctx["messages"])
        return estimate_tokens(profile_text) + estimate_tokens(ctx["summary"]) + kept

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        facts = self.profile_store.facts(user_id)
        ctx = self.compact_memory.context(thread_id)
        parts = []
        if name := facts.get("Name"):
            if name != "(unknown)":
                parts.append(f"Chào {name}")
        if loc := facts.get("Location"):
            if loc != "(unknown)":
                parts.append(f"hiện ở {loc}")
        if prof := facts.get("Profession"):
            if prof != "(unknown)":
                parts.append(f"làm {prof}")
        if drink := facts.get("Favorite Drink"):
            if drink != "(unknown)":
                parts.append(f"đồ uống yêu thích {drink}")
        if food := facts.get("Favorite Food"):
            if food != "(unknown)":
                parts.append(f"món ăn yêu thích {food}")
        if pet := facts.get("Pet"):
            if pet != "(unknown)":
                parts.append(f"nuôi {pet}")
        if style := facts.get("Response Style"):
            if style != "(unknown)":
                parts.append(f"style trả lời {style}")
        if not parts:
            parts.append(f"chưa có profile cho {user_id}")
        summary = ". ".join(parts) + "."
        if ctx["summary"]:
            summary += f" Ghi nhớ gần đây: {ctx['summary'][:300]}"
        return summary

    def _maybe_build_langchain_agent(self) -> None:
        """Lazy-build the live LangChain agent with profile tools."""
        if self.langchain_agent is not None:
            return
        try:
            self.langchain_agent = _build_live_agent(self)
        except Exception as exc:  # pragma: no cover
            self.langchain_agent = None
            print(f"[warn] LangChain agent not built: {exc}")