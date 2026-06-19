from __future__ import annotations

from pathlib import Path

import pytest

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import LabConfig, load_config
from memory_compact import CompactMemoryManager
from memory_store import UserProfileStore


def make_config(tmp_path: Path) -> LabConfig:
    base = tmp_path
    state_dir = base / "state"
    state_dir.mkdir(exist_ok=True)
    cfg = load_config(base)
    cfg.state_dir = state_dir
    cfg.compact_threshold_tokens = 200
    cfg.compact_keep_messages = 3
    return cfg


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    cfg = make_config(tmp_path)
    store = UserProfileStore(cfg.state_dir / "profiles")
    store.upsert_fact("dungct", "Name", "DungCT")
    store.upsert_fact("dungct", "Location", "Đà Nẵng")
    assert "DungCT" in store.read_text("dungct")
    # upsert overrides in place, no duplicate
    store.upsert_fact("dungct", "Location", "Huế")
    text = store.read_text("dungct")
    assert "Huế" in text
    assert text.count("- **Location**:") == 1
    # edit_text
    changed = store.edit_text("dungct", "- **Name**: DungCT", "- **Name**: DungCT-Updated")
    assert changed is True
    assert "DungCT-Updated" in store.read_text("dungct")


def test_compact_trigger(tmp_path: Path) -> None:
    cm = CompactMemoryManager(threshold_tokens=120, keep_messages=2)
    for i in range(20):
        cm.append(
            "t1",
            "user",
            f"Turn {i} NASA Artemis III và X-59 và WMO với 80 phần trăm xác suất",
        )
    assert cm.compaction_count("t1") > 0
    ctx = cm.context("t1")
    assert len(ctx["messages"]) <= 4  # 2 user + 2 assistant slot
    assert ctx["summary"]  # not empty


def test_cross_session_recall(tmp_path: Path) -> None:
    cfg = make_config(tmp_path)
    advanced = AdvancedAgent(config=cfg, force_offline=True)
    baseline = BaselineAgent(config=cfg, force_offline=True)

    # Feed facts in thread A.
    for msg in [
        "Mình tên là DũngCT.",
        "Mình ở Đà Nẵng.",
        "Đồ uống yêu thích là cà phê sữa đá.",
    ]:
        advanced.reply("dungct", "thread-A", msg)
        baseline.reply("dungct", "thread-A", msg)

    # Ask recall in fresh thread B.
    advanced_reply = advanced.reply("dungct", "thread-B", "Mình tên gì và đồ uống yêu thích là gì?")["reply"]
    baseline_reply = baseline.reply("dungct", "thread-B", "Mình tên gì và đồ uống yêu thích là gì?")["reply"]

    assert "DũngCT" in advanced_reply
    assert "cà phê sữa đá" in advanced_reply
    assert "DũngCT" not in baseline_reply
    assert "cà phê sữa đá" not in baseline_reply


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    cfg = make_config(tmp_path)
    cfg.compact_threshold_tokens = 250
    cfg.compact_keep_messages = 3

    advanced = AdvancedAgent(config=cfg, force_offline=True)
    baseline = BaselineAgent(config=cfg, force_offline=True)

    long_turns = [
        f"Turn {i}: NASA Artemis III và X-59 và WMO và BC energy plan với nhiều số liệu {i*10} phần trăm"
        for i in range(40)
    ]
    for t in long_turns:
        advanced.reply("u", "long", t)
        baseline.reply("u", "long", t)

    a_prompt = advanced.prompt_token_usage("long")
    b_prompt = baseline.prompt_token_usage("long")
    assert advanced.compaction_count("long") > 0
    assert a_prompt < b_prompt