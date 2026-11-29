"""KG grounding for the briefing: the sidecar payloads, a client, a cached service.

Public surface:

* :mod:`limen_agents.grounding.schema` — the payloads exchanged with the KG
  sidecar (:class:`GroundingQuery`, :class:`GroundingResult`,
  :class:`Passage`, :class:`IngestDocument`, :class:`IngestRequest`);
* :class:`KgClient` — thin async client around the sidecar's
  ``POST /query`` endpoint. Short timeout, graceful degradation;
* :class:`GroundingService` — adds a cache by (region, mechanism) so
  identical queries within the TTL don't hit the sidecar twice; the cache
  is the application's (:class:`Cache`);
* :func:`format_citations` — renders a :class:`GroundingResult` into a
  Markdown citation block to splice into the briefing.

The whole module is **advisory only**: every entry point returns an
empty result on any failure and the BriefingAgent treats an empty
result as "no citations" without altering numeric breakdown.

Needs the ``chat`` extra (``pip install "limen-agents[chat]"``).
"""

from limen_agents.grounding.format import format_citations, without_citations
from limen_agents.grounding.kg_client import KgClient
from limen_agents.grounding.schema import (
    GroundingQuery,
    GroundingResult,
    IngestDocument,
    IngestRequest,
    Passage,
)
from limen_agents.grounding.service import Cache, GroundingClient, GroundingService, cache_key

__all__ = [
    "Cache",
    "GroundingClient",
    "GroundingQuery",
    "GroundingResult",
    "GroundingService",
    "IngestDocument",
    "IngestRequest",
    "KgClient",
    "Passage",
    "cache_key",
    "format_citations",
    "without_citations",
]
