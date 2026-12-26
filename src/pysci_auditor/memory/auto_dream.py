"""Idle-time Auto Dream memory compactor: deduplicates M+ confirmed patterns and M- false-positive fingerprints (<25KB)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pysci_auditor.memory.store import VerifiedExperienceStore


def run_auto_dream(
    *,
    store: VerifiedExperienceStore,
    memory_md_path: Path,
    max_bytes: int = 25_000,
) -> dict[str, Any]:
    """Compact and deduplicate dual-channel verified triage memory into a concise MEMORY.md hot index."""
    all_items = store.list_all()
    dedup_m_plus: dict[tuple[str, str, str], dict[str, Any]] = {}
    dedup_m_minus: dict[tuple[str, str, str], dict[str, Any]] = {}

    for item in all_items:
        key = (item["category"], item["title"], item.get("fingerprint", ""))
        if item["channel"] == "M+":
            dedup_m_plus.setdefault(key, item)
        else:
            dedup_m_minus.setdefault(key, item)

    lines = [
        "# PySci-Auditor Verified Triage Memory (Auto Dream)",
        f"- Updated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        f"- Confirmed Real Issue Patterns (M+): {len(dedup_m_plus)}",
        f"- Confirmed False-Positive Fingerprints (M-): {len(dedup_m_minus)}",
        "",
        "## M+ Confirmed Issue Patterns",
    ]
    for item in list(dedup_m_plus.values())[:40]:
        lines.append(
            f"- [{item['category']}] **{item['title']}** fp=`{item['fingerprint']}`: {item['pattern_summary'][:140]}"
        )

    lines.append("")
    lines.append("## M- Confirmed False-Positive Fingerprints")
    for item in list(dedup_m_minus.values())[:40]:
        lines.append(
            f"- [{item['category']}] **{item['title']}** fp=`{item['fingerprint']}`: {item['pattern_summary'][:140]}"
        )

    content = "\n".join(lines).strip() + "\n"
    encoded = content.encode("utf-8")
    if len(encoded) > max_bytes:
        content = encoded[:max_bytes].decode("utf-8", errors="ignore")
    memory_md_path.parent.mkdir(parents=True, exist_ok=True)
    memory_md_path.write_text(content, encoding="utf-8")

    return {
        "m_plus_count": len(dedup_m_plus),
        "m_minus_count": len(dedup_m_minus),
        "bytes_written": len(content.encode("utf-8")),
        "memory_md_path": str(memory_md_path),
    }
