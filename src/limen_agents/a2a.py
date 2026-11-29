"""Limen as an A2A agent: other agents send it a message, it answers.

The Agent2Agent protocol lets an agent find another (its *agent card*, at
``/.well-known/agent-card.json``) and send it messages over JSON-RPC. This
module gives Limen one: :class:`LimenExecutor` turns a message into a reply
with any ``answer`` function, and :func:`create_app` serves it.

The default answer, :func:`evidence_answer`, needs no model: it takes a JSON
request with a hazard and some places, and answers with what the open-data
libraries say about them (:mod:`limen_core.evidence`), as data. An application
plugs in its own answer, an agent with a model behind it, through the same
function shape.

Needs the ``a2a`` extra. ``limen-agents-a2a`` serves on ``127.0.0.1``.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Awaitable, Callable, Sequence
from datetime import UTC, datetime
from typing import Any

from a2a.helpers import new_text_message
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import create_agent_card_routes, create_jsonrpc_routes
from a2a.server.tasks import InMemoryTaskStore
from a2a.types import AgentCapabilities, AgentCard, AgentInterface, AgentSkill
from limen_core.evidence import Cell, Clients, gather, plan, render
from starlette.applications import Starlette

#: ``text in -> text out``: what the agent does with a message.
Answer = Callable[[str], Awaitable[str]]

HTTP_PORT = 8791
RPC_PATH = "/a2a"

USAGE = (
    "Send a JSON object: "
    '{"hazard": "landslide" | "flood" | "wildfire", '
    '"cells": [{"id": "...", "lon": 16.05, "lat": 38.91}], '
    '"bbox": [west, south, east, north] (optional)}. '
    "The answer is what the open-data libraries say about those places, as data. "
    "Nothing here is an alert: the official one is the Civil Protection bulletin."
)

EVIDENCE_SKILL = AgentSkill(
    id="evidence",
    name="Evidence from the open data",
    description=(
        "What the radar rain (DPC), the landslide inventory (ISPRA), the earthquakes "
        "(INGV), the fire danger (EFFIS) and the fires seen from space (NASA FIRMS) "
        "say about some places in Italy, for a hazard."
    ),
    tags=["open-data", "landslides", "floods", "wildfires", "italy"],
    examples=['{"hazard": "landslide", "cells": [{"id": "a", "lon": 16.05, "lat": 38.91}]}'],
    input_modes=["text/plain", "application/json"],
    output_modes=["text/plain"],
)


def evidence_answer(clients: Callable[[], Clients] = Clients) -> Answer:
    """The default answer: a JSON request in, the evidence block out."""

    async def answer(text: str) -> str:
        try:
            request = json.loads(text)
            hazard = str(request["hazard"])
            cells = [Cell(str(c["id"]), float(c["lon"]), float(c["lat"])) for c in request["cells"]]
            raw = request.get("bbox")
            bbox = (raw[0], raw[1], raw[2], raw[3]) if raw else None
        except (json.JSONDecodeError, KeyError, TypeError, ValueError, IndexError):
            return USAGE
        async with clients() as opened:
            found = await gather(
                plan(hazard, cells, at=datetime.now(UTC), bbox=bbox), clients=opened
            )
        return render(found) or f"No source answered for {hazard} on those places."

    return answer


class LimenExecutor(AgentExecutor):
    """An A2A executor around an ``answer`` function: one message, one reply."""

    def __init__(self, answer: Answer) -> None:
        self._answer = answer

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        reply = await self._answer(context.get_user_input())
        await event_queue.enqueue_event(
            new_text_message(reply, context_id=context.context_id, task_id=context.task_id)
        )

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        # One message, one reply: there is no long task to stop.
        raise NotImplementedError("Limen's answers are immediate: nothing to cancel")


def agent_card(
    url: str,
    *,
    name: str = "Limen",
    description: str = (
        "Limen reads the open data on hazards in Italy (rain, landslides, earthquakes, "
        "fires) and says what it measured, with its sources. It is not an alert service."
    ),
    skills: Sequence[AgentSkill] = (EVIDENCE_SKILL,),
) -> AgentCard:
    """The card other agents read to know what Limen does and where to write."""
    from limen_agents import __version__

    return AgentCard(
        name=name,
        description=description,
        version=__version__,
        supported_interfaces=[
            AgentInterface(url=url, protocol_binding="JSONRPC", protocol_version="1.0")
        ],
        capabilities=AgentCapabilities(streaming=False, push_notifications=False),
        default_input_modes=["text/plain", "application/json"],
        default_output_modes=["text/plain"],
        skills=list(skills),
        documentation_url="https://agentengineering.it/limen-agents/",
    )


def create_app(
    answer: Answer | None = None,
    *,
    base_url: str = f"http://127.0.0.1:{HTTP_PORT}",
    card: AgentCard | None = None,
) -> Starlette:
    """The ASGI app: the agent card and the JSON-RPC endpoint at :data:`RPC_PATH`."""
    found = card or agent_card(base_url.rstrip("/") + RPC_PATH)
    handler = DefaultRequestHandler(
        agent_executor=LimenExecutor(answer or evidence_answer()),
        task_store=InMemoryTaskStore(),
        agent_card=found,
    )
    routes: list[Any] = [
        *create_agent_card_routes(found),
        *create_jsonrpc_routes(handler, rpc_url=RPC_PATH),
    ]
    return Starlette(routes=routes)


def main(argv: Sequence[str] | None = None) -> None:  # pragma: no cover - a running server
    """``limen-agents-a2a``: the agent on 127.0.0.1."""
    import uvicorn

    parser = argparse.ArgumentParser(prog="limen-agents-a2a", description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=HTTP_PORT)
    args = parser.parse_args(argv)
    uvicorn.run(
        create_app(base_url=f"http://{args.host}:{args.port}"), host=args.host, port=args.port
    )


__all__ = [
    "EVIDENCE_SKILL",
    "HTTP_PORT",
    "RPC_PATH",
    "USAGE",
    "Answer",
    "LimenExecutor",
    "agent_card",
    "create_app",
    "evidence_answer",
    "main",
]
