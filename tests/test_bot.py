import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
import requests

import bot

FAQS = bot.load_faqs()


@pytest.mark.parametrize("question, expected", [
    ("What are your business hours?", "Monday to Saturday"),
    ("how do I track my order", "Track"),
    ("How long will shipping take?", "3 to 5 working days"),
    ("delivery charges?", "Rs. 499"),
    ("I forgot my password, how to reset it?", "Forgot Password"),
    ("What is the return policy?", "7 days"),
    ("I want my money back, when?", "Refunds are processed"),
    ("hi", "Hello"),
])
def test_known_questions(question, expected):
    assert expected in bot.offline_answer(question, FAQS)


@pytest.mark.parametrize("question", [
    "Do you sell gift cards?",
    "Who is the prime minister?",
    "Can I get a job at your company?",
    "???",
])
def test_unknown_questions_escalate(question):
    assert bot.offline_answer(question, FAQS) == bot.ESCALATE


def test_escalation_is_saved(tmp_path):
    path = tmp_path / "esc.csv"
    first = bot.get_response("Do you sell gift cards?", FAQS, escalation_path=path)
    bot.get_response("=1+1 franchise", FAQS, escalation_path=path)
    rows = bot.read_escalations(path)
    assert first["escalated"] and first["ticket"] == "TKT-0001"
    assert [r["ticket_id"] for r in rows] == ["TKT-0001", "TKT-0002"]
    assert rows[1]["question"].startswith("'=")


def test_answered_question_not_saved(tmp_path):
    path = tmp_path / "esc.csv"
    assert not bot.get_response("Can I cancel my order?", FAQS, escalation_path=path)["escalated"]
    assert not path.exists()


def test_prompt_contains_faq_and_rule():
    prompt = bot.build_system_prompt(FAQS)
    assert all(f["answer"] in prompt for f in FAQS)
    assert "ESCALATE" in prompt


class FakeResponse:
    status_code = 200
    text = ""

    def __init__(self, reply):
        self.reply = reply

    def json(self):
        return {"candidates": [{"content": {"parts": [{"text": self.reply}]}}]}


@pytest.mark.parametrize("reply, escalated", [
    ("ESCALATE", True), ("**ESCALATE**", True), ("You can pay by UPI.", False),
])
def test_llm_replies(monkeypatch, tmp_path, reply, escalated):
    monkeypatch.setattr(bot.requests, "post", lambda *a, **k: FakeResponse(reply))
    result = bot.get_response("payment?", FAQS, api_key="x", escalation_path=tmp_path / "e.csv")
    assert result["mode"] == "llm" and result["escalated"] is escalated


def test_api_failure_falls_back(monkeypatch, tmp_path):
    def fail(*a, **k):
        raise requests.ConnectionError("no internet")
    monkeypatch.setattr(bot.requests, "post", fail)
    result = bot.get_response("Can I cancel my order?", FAQS, api_key="x",
                              escalation_path=tmp_path / "e.csv")
    assert result["mode"] == "offline" and result["warning"] and not result["escalated"]


def test_bad_csv(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("a,b\n1,2\n")
    with pytest.raises(ValueError):
        bot.load_faqs(path)
