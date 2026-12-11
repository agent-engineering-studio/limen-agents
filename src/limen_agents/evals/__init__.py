"""The development suites of the language agents, and their live check.

Four suites, each with annotated cases, an offline run (rules and fake
clients, no network, $0) and a live arm on a real model:
:mod:`~limen_agents.evals.ground_truth` (#16), :mod:`~limen_agents.evals.reviewer`
(#18), :mod:`~limen_agents.evals.failure` (#17) and
:mod:`~limen_agents.evals.knowledge` (#19). :mod:`~limen_agents.evals.live` runs
the four live arms on one :class:`~limen_agents.llm.base.ChatClient` and turns
them into the gates of #24 with a verdict, so an application can schedule it.
"""
