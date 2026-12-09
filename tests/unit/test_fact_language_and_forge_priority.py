# -*- coding: utf-8 -*-
# Copyright 2025-2026 Project N.E.K.O. Team
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Guards for fact-extraction source-language instructions, name-stripped locale
detection, and UI-language prioritization in desktop card forge."""
from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from config.prompts import prompts_memory as pm
from main_logic import card_forge_facts as F
from memory.facts._shared import _detect_fact_extraction_prompt_language
from memory.long_term_sync import retirement_source_prompt
from utils.llm_client import AIMessage, HumanMessage

pytestmark = pytest.mark.unit

LOCALES = ("zh", "zh-TW", "en", "ja", "ko", "ru", "es", "pt")

SOURCE_LANGUAGE_MARKERS = {
    "zh": "事实文本沿用对话原语种",
    "zh-TW": "事實文字沿用對話原語種",
    "en": "Keep the conversation's language",
    "ja": "事実テキストは会話の言語に合わせる",
    "ko": "사실 텍스트는 대화 원언어를 유지",
    "ru": "Сохраняйте язык разговора",
    "es": "Mantén el idioma de la conversación",
    "pt": "Mantenha o idioma da conversa",
}


@pytest.mark.parametrize(
    "table_name",
    ("FACT_EXTRACTION_PROMPT", "FACT_EXTRACTION_BATCH_PROMPT", "FACT_EXTRACTION_AI_AWARE_PROMPT"),
)
@pytest.mark.parametrize("lang", LOCALES)
def test_extraction_prompts_include_source_language_rule(table_name: str, lang: str):
    text = getattr(pm, table_name)[lang]
    assert SOURCE_LANGUAGE_MARKERS[lang] in text
    assert "======以下为对话======" in text
    assert "======以上为对话======" in text


@pytest.mark.parametrize("lang", LOCALES)
def test_source_instruction_is_localized_and_keeps_protocol_tokens(lang: str):
    assert lang in pm.FACT_EXTRACTION_SOURCE_INSTRUCTION
    instr = pm.get_fact_extraction_source_instruction(lang)
    assert "source_indices" in instr
    assert "SOURCE" in instr
    assert instr.startswith("\n")
    if lang != "en":
        assert "For each extracted fact include" not in instr


def test_source_instruction_zh_tw_is_traditional_and_none_defaults_to_en():
    zh_tw = pm.get_fact_extraction_source_instruction("zh-TW")
    assert "擷取" in zh_tw
    assert "陣列" in zh_tw
    assert zh_tw != pm.get_fact_extraction_source_instruction("zh")
    assert pm.get_fact_extraction_source_instruction(None) == pm.FACT_EXTRACTION_SOURCE_INSTRUCTION["en"]


def test_retirement_source_prompt_localizes_source_instruction_by_lang():
    msgs = [
        HumanMessage(content="早安", additional_kwargs={"sync_message_id": "a" * 32}),
        AIMessage(content="早安呀", additional_kwargs={"sync_message_id": "b" * 32}),
    ]
    _, zh_instr = retirement_source_prompt(None, msgs, "", {"human": "小优", "ai": "Yui"}, lang="zh")
    assert "source_indices" in zh_instr
    assert "SOURCE" in zh_instr
    assert "For each extracted fact include" not in zh_instr

    _, en_instr = retirement_source_prompt(None, msgs, "", {"human": "User", "ai": "Yui"}, lang="en")
    assert "For each extracted fact include source_indices" in en_instr


def test_detect_fact_extraction_prompt_language_strips_participant_names():
    assert _detect_fact_extraction_prompt_language(
        "Yui 早安",
        ui_language="zh-CN",
        ignore_names=("Yui", "Master"),
    ) == "zh"
    assert _detect_fact_extraction_prompt_language(
        "Yui 早安",
        ui_language="zh-TW",
        ignore_names=("Yui", "Master"),
    ) == "zh-TW"
    # Stripping short ASCII names must not break ordinary English words.
    assert _detect_fact_extraction_prompt_language(
        "I said I prefer oolong tea",
        ui_language="zh-CN",
        ignore_names=("ai", "Yui"),
    ) == "en"
    # Name-only utterances fall back to UI language.
    assert _detect_fact_extraction_prompt_language(
        "Yui!",
        ui_language="zh-CN",
        ignore_names=("Yui",),
    ) == "zh"
    # Chinese sentences embedding long English titles or tech terms keep Chinese prompt locale.
    assert _detect_fact_extraction_prompt_language(
        "我最近一直在重温 The Lord of the Rings and The Hobbit，平时就最爱奇幻类长篇。",
        ui_language="zh-CN",
    ) == "zh"
    assert _detect_fact_extraction_prompt_language(
        "我平时写移动端主要用 React Native 和 TypeScript，不太喜欢手写原生 XML 布局。",
        ui_language="zh-TW",
    ) == "zh-TW"
    # Synthetic English app-event lines synced from mobile do not flip Chinese chats to English.
    assert _detect_fact_extraction_prompt_language(
        "[App rock-paper-scissors event; not a user quote] User chose paper; you chose rock.\n对呀，我大学时还是桌游社社长。",
        ui_language="zh-CN",
    ) == "zh"
    # English sentences embedding a short Chinese nickname still keep English prompt locale.
    assert _detect_fact_extraction_prompt_language(
        'Master refers to Yui as "Yui" and previously called her "You Yi" (优姨).',
        ui_language="zh-CN",
        ignore_names=("Yui", "Master"),
    ) == "en"


def _forge_row(key: str, text: str, **overrides):
    return {
        "id": key,
        "hash": f"hash-{key}",
        "text": text,
        "importance": 8,
        "created_at": "2026-01-01T00:00:00Z",
        **overrides,
    }


@pytest.mark.parametrize(
    ("text", "lang", "expected"),
    [
        ("喜欢和 Yui 一起读 The Lord of the Rings", "zh", True),
        ('Master refers to Yui as "Yui" and previously called her "You Yi" (优姨).', "zh", False),
        ("Master greeted Yui with 'Good morning'.", "zh", False),
        ("喜欢喝乌龙茶", "zh", True),
        ("喜歡喝烏龍茶", "zh-TW", True),
        ("ユイとラーメンを食べた", "ja", True),
        ("유이와 같이 커피를 마셨다", "ko", True),
        ("Любит пить зелёный чай", "ru", True),
        ("Master prefers oolong tea.", "en", True),
        ("【群聊记忆：说的是一位群友】Master greeted Yui with 'Good morning'.", "zh", False),
    ],
)
def test_forge_matches_ui_language_boundaries(text: str, lang: str, expected: bool):
    assert F._matches_ui_language(text, lang) is expected


@pytest.fixture
def zh_forge_pool(tmp_path, monkeypatch):
    monkeypatch.delenv("NEKO_FORGE_FACTS_URL", raising=False)
    monkeypatch.setattr(F, "get_global_language_full", lambda: "zh-CN")
    monkeypatch.delenv("NEKO_CARD_FORGE_ALLOW_CHARACTER_OVERRIDE", raising=False)

    async def context(*_args, **_kwargs):
        return F.ActiveNekoContext(
            master_name="小优",
            lanlan_name="Yui",
            memory_dir=tmp_path,
            facts_path=tmp_path / "facts.json",
            source="test",
        )

    monkeypatch.setattr(F, "resolve_active_neko_context", context)

    async def query(active, archive, **kwargs):
        (tmp_path / "facts.json").write_text(json.dumps(active, ensure_ascii=False), encoding="utf-8")
        (tmp_path / "facts_archive.json").write_text(json.dumps(archive, ensure_ascii=False), encoding="utf-8")
        return await F.build_forge_facts_payload(
            runtime_character_hint="Yui", min_importance=5, limit=5, **kwargs,
        )

    return query


@pytest.mark.asyncio
async def test_desktop_forge_prefers_ui_language_and_blocks_mismatched_archive_override(zh_forge_pool):
    now = datetime.now(timezone.utc).isoformat()
    active = [
        _forge_row(f"zh-{i}", f"喜欢在雨天喝热乌龙茶并听音乐 {i}", created_at=now if i < 2 else "2026-02-01T00:00:00Z")
        for i in range(6)
    ] + [
        _forge_row(f"en-{i}", f"Master greeted Yui with good morning {i}", created_at=now)
        for i in range(6)
    ]
    archive = [
        _forge_row(f"arch-en-{i}", f"Master refers to Yui as Yui and called her You Yi (优姨) {i}", created_at="2025-01-01T00:00:00Z")
        for i in range(5)
    ]
    payload = await zh_forge_pool(active, archive)
    assert payload["returnedCount"] == 5
    assert all(f["id"].startswith("zh-") for f in payload["facts"])
    assert payload["totalMemoryCount"] == 17


@pytest.mark.asyncio
async def test_desktop_forge_uses_ui_language_archive_before_mismatched_active(zh_forge_pool):
    active = [
        _forge_row("zh-a1", "喜欢吃热腾腾的拉面"),
        _forge_row("zh-a2", "周末习惯去海边散步"),
        *[_forge_row(f"en-a{i}", f"Master expressed desire to rub Yui's cat ears {i}") for i in range(5)],
    ]
    archive = [
        _forge_row("zh-arch-old", "冬天喜欢喝热可可", created_at="2025-01-01T00:00:00Z"),
        _forge_row("zh-arch-1", "养了一只橘色的小猫", created_at="2025-05-01T00:00:00Z"),
        _forge_row("zh-arch-2", "最喜欢听雨声入睡", created_at="2025-06-01T00:00:00Z"),
        _forge_row("en-arch-old", "Master greeted Yui with good morning", created_at="2024-01-01T00:00:00Z"),
    ]
    payload = await zh_forge_pool(active, archive)
    ids = {f["id"] for f in payload["facts"]}
    assert payload["returnedCount"] == 5
    assert ids == {"zh-a1", "zh-a2", "zh-arch-old", "zh-arch-1", "zh-arch-2"}
    assert payload["facts"][-1]["id"] == "zh-arch-old"
    assert payload["facts"][-1]["distantGuaranteed"] is True


@pytest.mark.asyncio
async def test_desktop_forge_falls_back_gracefully_when_ui_language_memories_are_scarce(zh_forge_pool):
    active = [
        _forge_row("zh-only-1", "喜欢看悬疑电影"),
        _forge_row("zh-only-2", "早上习惯喝一杯黑咖啡"),
    ]
    archive = [
        _forge_row(f"en-arch-{i}", f"Master prefers quiet rainy afternoons {i}", created_at=f"2025-0{i + 1}-01T00:00:00Z")
        for i in range(4)
    ]
    payload = await zh_forge_pool(active, archive)
    ids = [f["id"] for f in payload["facts"]]
    assert payload["returnedCount"] == 5
    assert "zh-only-1" in ids and "zh-only-2" in ids
    assert payload["facts"][-1]["sourceCollection"] == "facts_archive"


@pytest.mark.asyncio
async def test_allm_extract_facts_uses_chinese_prompt_and_source_instruction_when_greeting_english_name(
    monkeypatch,
):
    from memory import facts as facts_mod
    from memory.facts import FactStore

    class _StubConfigManager:
        memory_dir = None

        async def aget_character_data(self):
            return ("小优", "Yui", {}, {}, {"human": "小优", "ai": "Yui"}, {}, {}, {}, {})

    captured_prompts: list[str] = []
    store = FactStore.__new__(FactStore)
    store._config_manager = _StubConfigManager()

    async def _fake_llm(prompt, *args, **kwargs):
        captured_prompts.append(prompt)
        return []

    store._allm_call_with_retries = _fake_llm
    monkeypatch.setattr(facts_mod, "get_global_language_full", lambda: "zh-CN")

    msgs = [
        HumanMessage(content="Yui 早安", additional_kwargs={"sync_message_id": "a" * 32}),
        AIMessage(content="Yui 早安呀", additional_kwargs={"sync_message_id": "b" * 32}),
    ]
    await store._allm_extract_facts("Yui", msgs)
    await store._allm_extract_facts_with_known_pool("Yui", msgs, [])

    assert len(captured_prompts) == 2
    for prompt in captured_prompts:
        assert "事实文本沿用对话原语种" in prompt
        assert "每条提取出的事实都必须包含 source_indices" in prompt
        assert "For each extracted fact include" not in prompt

