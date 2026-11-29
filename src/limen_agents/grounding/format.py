"""Render a :class:`GroundingResult` into a Markdown citation block.

Deterministic. No LLM. The block is appended verbatim to the briefing
narrative, so the briefing's source attribution is fully auditable —
nothing here is invented.
"""

from __future__ import annotations

from limen_agents.grounding.schema import GroundingResult

_HEADER_IT = "**Fonti**"


def format_citations(result: GroundingResult, *, max_items: int = 3) -> str:
    """Markdown citation block in Italian. Empty result → empty string.

    The output is intentionally short — the BriefingAgent enforces a
    word ceiling, and citations sit *outside* that count by being
    appended after the narrative.
    """
    if not result.passages:
        return ""
    lines = [_HEADER_IT]
    for p in result.passages[:max_items]:
        title = p.title or p.source
        citation = p.citation or p.source
        if citation and citation != title:
            lines.append(f"- {title} — {citation}")
        else:
            lines.append(f"- {title}")
    return "\n".join(lines)


def without_citations(text: str) -> str:
    """The story without the citation block that :func:`format_citations` appends.

    Citations carry years and pages that do not come from the assessment: a
    number check that read them would call them invented.
    """
    return text.split(f"\n\n{_HEADER_IT}", 1)[0]


__all__ = ["format_citations", "without_citations"]
