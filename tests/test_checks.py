"""The deterministic briefing checks (pure), ported from Limen's briefing eval tests."""

from __future__ import annotations

from limen_agents.checks import allowed_numbers_from_payload, evaluate_briefing

_PAYLOAD = {"score": 0.62, "cells_high_or_above": 3, "analysis": {"confidence": 0.8}}
_OK_TEXT = ("La valutazione indica rischio alto con punteggio 0.62 e 3 celle critiche. " * 19)[:-1]


def test_faithful_briefing_passes() -> None:
    allowed = allowed_numbers_from_payload(_PAYLOAD)
    r = evaluate_briefing(_OK_TEXT, allowed_numbers=allowed)
    assert r.passed, r.violations
    assert 150 <= r.word_count <= 250


def test_invented_number_is_flagged() -> None:
    allowed = allowed_numbers_from_payload(_PAYLOAD)
    r = evaluate_briefing(_OK_TEXT.replace("0.62", "0.91", 1), allowed_numbers=allowed)
    assert not r.passed
    assert "0.91" in r.unknown_numbers


def test_length_alarm_terms_and_bullets_are_flagged() -> None:
    allowed = allowed_numbers_from_payload(_PAYLOAD)
    short = evaluate_briefing("Troppo corto.", allowed_numbers=allowed)
    assert any("lunghezza" in v for v in short.violations)
    bad = evaluate_briefing(
        _OK_TEXT + " Situazione di emergenza.\n- punto elenco", allowed_numbers=allowed
    )
    assert any("emergenza" in v for v in bad.violations)
    assert any("elenchi" in v for v in bad.violations)


def test_comma_decimals_and_structural_numbers_allowed() -> None:
    allowed = allowed_numbers_from_payload(_PAYLOAD)
    text = ("Il punteggio 0,62 richiede monitoraggio nelle prossime 48 ore su 3 celle. " * 16)[:-1]
    r = evaluate_briefing(text, allowed_numbers=allowed)
    assert r.passed, r.violations


def test_spelled_out_compound_numbers_are_flagged() -> None:
    text = (
        "L'orizzonte si estende per settantadue ore su un totale di "
        "ventiquattromilaquattrocentosessantaquattro celle analizzate. " + "parola " * 150
    )
    res = evaluate_briefing(text, allowed_numbers=set())
    assert any("scritti in lettere" in v for v in res.violations)
    joined = " ".join(res.violations)
    assert "settantadue" in joined
    assert "ventiquattromilaquattrocentosessantaquattro" in joined


def test_simple_prose_numbers_are_fine() -> None:
    text = "Si segnalano tre elementi critici su nove componenti. " + "parola " * 150
    res = evaluate_briefing(text, allowed_numbers=set())
    assert not any("scritti in lettere" in v for v in res.violations)


def test_garbled_llm_number_words_are_flagged() -> None:
    # A garbled agglutination really produced by a model.
    text = "un totale di ventiquillemilaquattrocentosessantaquattro celle " + "parola " * 150
    res = evaluate_briefing(text, allowed_numbers=set())
    assert "ventiquillemilaquattrocentosessantaquattro" in " ".join(res.violations)
