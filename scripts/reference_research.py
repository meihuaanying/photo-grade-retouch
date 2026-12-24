#!/usr/bin/env python3
"""Mandatory online reference-research contract for proposals.

Canonical path: <job_dir>/analysis/reference-research.json

Truthfulness rules:
- Real tasks must have searched within the freshness window (default 7 days), with query attempts covering
  BOTH Xiaohongshu (小红书) and Douyin (抖音), plus real http(s) case URLs.
- If a platform blocks anonymous access (login wall / anti-bot), record that honestly (status=blocked_login
  or evidence.page_not_publicly_accessible=true with an explanatory note). NEVER fabricate likes, dates or URLs.
- Fixture references are accepted ONLY when BOTH job['self_test'] is True (set at scan time via --self-test)
  AND the caller explicitly passes fixture_references=True.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from io_utils import sha256_file

RESEARCH_REL_PATH = Path("analysis") / "reference-research.json"

KNOWN_PLATFORMS: dict[str, tuple[str, ...]] = {
    "xiaohongshu": ("xiaohongshu.com", "xhslink.com"),
    "douyin": ("douyin.com", "iesdouyin.com"),
    "bilibili": ("bilibili.com", "b23.tv"),
    "instagram": ("instagram.com",),
    "pinterest": ("pinterest.",),
    "weibo": ("weibo.com", "weibo.cn"),
    "unsplash": ("unsplash.com",),
    "500px": ("500px.com",),
}

BAD_HOSTS = {"localhost", "127.0.0.1", "0.0.0.0", "test.invalid"}
BAD_EXAMPLE_HOSTS = {"example.com", "www.example.com", "example.org", "example.net"}
PLACEHOLDER_TOKENS = {
    "默认", "无", "暂无", "待定", "略", "测试", "假数据", "占位", "placeholder", "lorem ipsum",
    "test", "fake", "example", "n/a", "na", "none", "tbd", "todo",
}


def reference_path(job_dir: Path) -> Path:
    return Path(job_dir).resolve() / RESEARCH_REL_PATH


def _non_placeholder(value: Any, min_len: int = 4, label: str = "field") -> str:
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a string")
    text = value.strip()
    normalized = "".join(ch for ch in text.lower() if ch not in " .。,，-_/：:")
    if len(text) < min_len or normalized in {t.replace("/", "") for t in PLACEHOLDER_TOKENS}:
        raise ValueError(f"{label} is empty or placeholder-like: {text!r}")
    if len(text) >= 4 and len(set(normalized)) <= 1:
        raise ValueError(f"{label} looks like repeated filler characters: {text!r}")
    return text


def _platform_from_host(hostname: str) -> str | None:
    host = hostname.lower().split(":")[0]
    for platform, domains in KNOWN_PLATFORMS.items():
        for domain in domains:
            clean = domain.lstrip(".")
            if host == clean or host.endswith("." + clean):
                return platform
    return None


def _query_text_and_platform(entry: Any) -> tuple[str, str, str, str]:
    if isinstance(entry, str):
        return entry.strip(), "", "searched", ""
    if isinstance(entry, dict):
        query = str(entry.get("query", "")).strip()
        platform = str(entry.get("platform", "")).strip().lower()
        status = str(entry.get("status", "searched")).strip().lower()
        notes = str(entry.get("notes", "") or entry.get("access_note", "") or "").strip()
        return query, platform, status, notes
    raise ValueError("Each reference query must be a string or object")


PLATFORM_ALIASES = {
    "小红书": "xiaohongshu", "xhs": "xiaohongshu", "抖音": "douyin", "b站": "bilibili",
}


def _normalize_declared_platform(declared: str) -> str:
    d = declared.strip()
    dl = d.lower()
    return PLATFORM_ALIASES.get(d, PLATFORM_ALIASES.get(dl, dl))


def _detect_query_platform(query: str, declared: str) -> str | None:
    q = query.lower()
    candidates = {
        "xiaohongshu": ("小红书", "xiaohongshu", "xhs"),
        "douyin": ("抖音", "douyin"),
        "bilibili": ("b站", "bilibili"),
    }
    keyword_platform = None
    for platform, needles in candidates.items():
        if any(n in q for n in needles):
            keyword_platform = platform
            break
    d = _normalize_declared_platform(declared) if declared else ""
    if d and d not in KNOWN_PLATFORMS:
        raise ValueError(f"Unknown query platform label {declared!r}; use one of {sorted(KNOWN_PLATFORMS)}")
    if keyword_platform and d and keyword_platform != d:
        raise ValueError(
            f"Query {query!r} mentions {keyword_platform} but declares platform {declared!r}; record query platforms honestly"
        )
    return d or keyword_platform


def validate_reference_research(
    job_dir: Path,
    job: dict[str, Any],
    *,
    fixture_references: bool = False,
    max_age_days: float = 7.0,
) -> dict[str, Any]:
    job_dir = Path(job_dir).resolve()
    is_fixture = bool(fixture_references)
    if is_fixture and job.get("self_test") is not True:
        raise RuntimeError("fixture_references requires a job created with self_test=True (scan --self-test); never use on real photo jobs")
    path = reference_path(job_dir)
    if not path.is_file():
        raise RuntimeError(
            f"Online reference research is missing at {RESEARCH_REL_PATH.as_posix()}. "
            "Search recent popular cases for this subject and clothing on Xiaohongshu, Douyin and other public sources first, "
            "then record them truthfully in analysis/reference-research.json before propose."
        )
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("reference-research.json must contain a JSON object")

    # Timestamp & freshness
    researched_raw = data.get("researched_at")
    if not isinstance(researched_raw, str) or not researched_raw.strip():
        raise ValueError("reference-research.json requires ISO 8601 researched_at")
    try:
        researched_at = datetime.fromisoformat(researched_raw.strip().replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"Invalid researched_at ISO timestamp: {researched_raw}") from exc
    now = datetime.now(timezone.utc) if researched_at.tzinfo else datetime.now()
    age_days = (now - researched_at).total_seconds() / 86400.0
    if not is_fixture and (age_days > max_age_days or age_days < -1.0):
        raise ValueError(
            f"reference-research.json is not fresh (age_days={age_days:.2f}, max_age_days={max_age_days}); "
            "re-run trend search and update researched_at truthfully (do not backdate or forge timestamps)"
        )

    # Queries: >= 3, covering both xiaohongshu and douyin attempts
    queries = data.get("queries")
    if not isinstance(queries, list) or len(queries) < (1 if is_fixture else 3):
        raise ValueError(f"reference-research.json queries must contain at least {1 if is_fixture else 3} real search queries")
    platforms_tried: set[str] = set()
    for index, entry in enumerate(queries):
        query, declared_platform, status, notes = _query_text_and_platform(entry)
        if not is_fixture:
            _non_placeholder(query, min_len=3, label=f"queries[{index}]")
        elif len(query) < 2:
            raise ValueError("Fixture query text too short")
        platform = _detect_query_platform(query, declared_platform)
        if platform:
            platforms_tried.add(platform)
        if status in {"blocked_login", "access_restricted", "login_required"} and len(notes) < 6 and not is_fixture:
            raise ValueError(f"queries[{index}] reports {status} but lacks an honest explanatory notes field")
        if status in {"ok", "success", "searched"} and not is_fixture and len(query) < 3:
            raise ValueError(f"queries[{index}] invalid query text")

    if not is_fixture:
        missing_platforms = {"xiaohongshu", "douyin"} - platforms_tried
        if missing_platforms:
            raise ValueError(
                f"Reference search must attempt BOTH Xiaohongshu (小红书) and Douyin (抖音) queries; missing attempts for: {sorted(missing_platforms)}. "
                "If login walls block reading pages, record the attempt with status='blocked_login' and honest notes, then add accessible public references."
            )

    # References: >= 3 real URLs (>= 1 in fixture mode)
    refs = data.get("references")
    min_refs = 1 if is_fixture else 3
    if not isinstance(refs, list) or len(refs) < min_refs:
        raise ValueError(f"reference-research.json references must contain at least {min_refs} real case entries")
    reference_ids: list[str] = []
    covered_groups: set[str] = set()
    for index, ref in enumerate(refs):
        if not isinstance(ref, dict):
            raise ValueError(f"references[{index}] must be an object")
        rid = _non_placeholder(ref.get("id"), min_len=2, label=f"references[{index}].id")
        if rid in reference_ids:
            raise ValueError(f"Duplicate reference id: {rid}")
        url = ref.get("url")
        if not isinstance(url, str) or not url.startswith(("http://", "https://")):
            raise ValueError(f"references[{index}].url must be a real http(s) URL")
        parsed = urlparse(url)
        host = (parsed.hostname or "").lower()
        if not host or host in BAD_HOSTS or host.endswith(".invalid") or host.endswith(".test"):
            raise ValueError(f"references[{index}].url has invalid/placeholder host: {url}")
        if not is_fixture and (host in BAD_EXAMPLE_HOSTS or host.endswith(".example.com")):
            raise ValueError(f"references[{index}].url uses reserved example domain: {url}")
        host_platform = _platform_from_host(host)
        declared_platform = str(ref.get("platform", "")).strip().lower()
        if host_platform:
            if declared_platform and declared_platform != host_platform:
                raise ValueError(f"references[{index}] platform {declared_platform!r} does not match URL hostname {host!r} ({host_platform})")
        elif not declared_platform and not is_fixture:
            raise ValueError(f"references[{index}] requires a platform label for non-platform-domain URL {host}")

        _non_placeholder(ref.get("title"), min_len=4 if not is_fixture else 2, label=f"references[{index}].title")
        analysis_text = ref.get("analysis") or ref.get("color_analysis")
        _non_placeholder(analysis_text, min_len=10 if is_fixture else 15, label=f"references[{index}].analysis")
        # Encourage concrete tone/colour analysis, not generic praise
        if not is_fixture:
            tone_words = ("明", "暗", "光", "影", "色", "调", "饱和", "对比", "肤色", "白平衡", "高光", "阴影", "tone", "color", "light")
            if not any(w in analysis_text.lower() for w in tone_words):
                raise ValueError(f"references[{index}].analysis must analyze light/tone/color (tone words missing)")

        groups = ref.get("matched_scene_groups")
        if not is_fixture:
            if not isinstance(groups, list) or not groups or not all(isinstance(g, str) and g for g in groups):
                raise ValueError(f"references[{index}].matched_scene_groups must be a non-empty list of scene group ids")
            covered_groups.update(groups)
        elif isinstance(groups, list):
            covered_groups.update(str(g) for g in groups)

        # Evidence: real published date OR numeric engagement, OR honest page_not_publicly_accessible note
        published = ref.get("published_at") or ref.get("publish_date")
        numeric_engagement = [
            ref.get(key) for key in ("likes", "likes_count", "engagement_count", "likes_and_saves")
            if isinstance(ref.get(key), (int, float)) and not isinstance(ref.get(key), bool) and ref.get(key) > 0
        ]
        interaction_text = ref.get("interaction_summary") or (ref.get("evidence") if isinstance(ref.get("evidence"), str) else None)
        page_blocked = bool(ref.get("page_not_publicly_accessible")) or (
            isinstance(ref.get("evidence"), dict) and bool(ref["evidence"].get("page_not_publicly_accessible"))
        )
        evidence_note = ref.get("access_note") or (ref.get("evidence", {}).get("note") if isinstance(ref.get("evidence"), dict) else "") or ref.get("evidence_note") or ""

        published_ok = isinstance(published, str) and bool(re.search(r"(?:19|20)\d{2}", published))
        has_real_evidence = published_ok or bool(numeric_engagement)
        if isinstance(interaction_text, str) and len(interaction_text.strip()) >= 6 and not is_fixture:
            norm = interaction_text.strip().lower()
            # Verifiable interaction text must contain an actual number (likes/date/count), never vague praise.
            if norm not in PLACEHOLDER_TOKENS and "example" not in norm and re.search(r"\d", norm):
                has_real_evidence = True

        if not is_fixture:
            if not has_real_evidence and not page_blocked:
                raise ValueError(
                    f"references[{index}] needs verifiable evidence: published_at date, numeric likes/engagement, "
                    "OR explicit page_not_publicly_accessible=true with an honest access_note when the page is login/anti-bot blocked"
                )
            if page_blocked and not has_real_evidence and len(str(evidence_note).strip()) < 8:
                raise ValueError(f"references[{index}] sets page_not_publicly_accessible but must explain it in access_note/evidence.note")
        reference_ids.append(rid)

    result = {
        "digest": sha256_file(path),
        "path": str(path),
        "reference_ids": reference_ids,
        "covered_scene_groups": covered_groups,
        "fixture_references": is_fixture,
        "data": data,
        "age_days": round(age_days, 3),
        "platforms_tried": sorted(platforms_tried),
    }
    return result


def validate_reference_scene_coverage(ref_info: dict[str, Any], expected_scene_groups: set[str]) -> None:
    if ref_info.get("fixture_references"):
        return
    missing = set(expected_scene_groups) - set(ref_info.get("covered_scene_groups") or set())
    if missing:
        raise ValueError(
            f"Reference cases do not cover all scene groups; missing matched_scene_groups: {sorted(missing)}. "
            "Add reference cases whose matched_scene_groups include every scene group in this batch."
        )


def fixture_reference_data(scene_groups: list[str]) -> dict[str, Any]:
    """Deterministic fixture research payload for self-tests (explicit test flag only)."""
    return {
        "researched_at": datetime.now().isoformat(timespec="seconds"),
        "queries": [
            {"query": "fixture 人像 小红书 调色", "platform": "xiaohongshu", "status": "ok"},
            {"query": "fixture 人像 抖音 调色", "platform": "douyin", "status": "ok"},
            {"query": "fixture 静物 色彩 参考", "platform": "unsplash", "status": "ok"},
        ],
        "fixture": True,
        "references": [
            {
                "id": "fixture-ref-1",
                "platform": "xiaohongshu",
                "url": "https://example.org/fixture-ref-1",
                "title": "Fixture natural light case",
                "analysis": "Fixture tonal curve and warm-cool colour separation for self-test only",
                "matched_scene_groups": list(scene_groups),
                "published_at": "2026-12-01",
            },
            {
                "id": "fixture-ref-2",
                "platform": "douyin",
                "url": "https://example.org/fixture-ref-2",
                "title": "Fixture film look case",
                "analysis": "Fixture film contrast and split tone reference for self-test only",
                "matched_scene_groups": list(scene_groups),
                "likes": 1234,
            },
        ],
    }
