"""The chat agents of Limen: they put the deterministic engine's output into words.

* :class:`BriefingAgent` — the Italian narrative of an assessment, with KG
  citations (:mod:`limen_agents.grounding`) and its numbers checked;
* :class:`RiskAnalystAgent` — a strictly-typed :class:`RiskAnalysis` JSON
  object that summarises the engine's numeric breakdown;
* :class:`StoryTranslator` — the English translation, accepted only with the
  same numbers;
* :class:`FaithfulnessReviewer` — a second model judging a story against its
  data (Anthropic Message Batches);
* :class:`EventExtractor` — the events the press headlines tell (Anthropic
  Message Batches), and :class:`ChatEventExtractor`, the same on any chat
  client with every event's words checked (:mod:`limen_agents.ground_truth`);
* :func:`rephrase_data_quality` — the data-quality summary in words.

All of them are **non-authoritative**: they only reformulate. They never
alter a score or a breakdown, a number they add is caught, and every one has
a deterministic fallback. The prompts are package data in
:data:`PROMPT_PACKAGE` (:mod:`limen_agents.chat.registry`).

Needs the ``chat`` extra (``pip install "limen-agents[chat]"``); the reviewer
and the extractor also need ``providers``.
"""

from limen_agents.chat.briefing import BriefingAgent
from limen_agents.chat.data_quality import rephrase_data_quality
from limen_agents.chat.event_extractor import (
    ChatEventExtractor,
    EventExtractor,
    ExtractedEvent,
    Headline,
)
from limen_agents.chat.faithfulness import FaithfulnessReviewer, Review, Verdict
from limen_agents.chat.registry import PROMPT_PACKAGE, has_narrative, prompt_file
from limen_agents.chat.risk_analyst import AnalystRun, RiskAnalysis, RiskAnalystAgent
from limen_agents.chat.translator import StoryTranslator, Translation

__all__ = [
    "PROMPT_PACKAGE",
    "AnalystRun",
    "BriefingAgent",
    "ChatEventExtractor",
    "EventExtractor",
    "ExtractedEvent",
    "FaithfulnessReviewer",
    "Headline",
    "Review",
    "RiskAnalysis",
    "RiskAnalystAgent",
    "StoryTranslator",
    "Translation",
    "Verdict",
    "has_narrative",
    "prompt_file",
    "rephrase_data_quality",
]
