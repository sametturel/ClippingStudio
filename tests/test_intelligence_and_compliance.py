"""Tests for AI moment selection and campaign brief compliance validation."""

from __future__ import annotations

from clipper.config import Settings
from clipper.intelligence import MomentSelector, validate_compliance
from clipper.models import Campaign, ClipCandidate, Platform, Transcript, WordTimestamp


def _sample_transcript() -> Transcript:
    words: list[WordTimestamp] = []
    sample = "This founder built a million dollar business without raising venture capital today."
    tokens = sample.split()
    t = 0.0
    for i in range(60):
        tok = tokens[i % len(tokens)]
        words.append(WordTimestamp(word=tok, start=round(t, 2), end=round(t + 0.8, 2)))
        t += 0.9
    return Transcript(
        language="en",
        duration_sec=t,
        text=" ".join(w.word for w in words),
        words=words,
    )


def test_compliance_enforces_duration_hashtags_and_forbidden_terms() -> None:
    campaign = Campaign(
        external_id="comp-1",
        title="Compliance Test",
        min_duration_sec=20,
        max_duration_sec=58,
        platforms=[Platform.YOUTUBE],
        required_hashtags=["#FounderTips"],
        forbidden_terms=["guaranteed money"],
    )
    transcript = _sample_transcript()

    good = ClipCandidate(
        start_sec=0.0,
        end_sec=30.0,
        title="How He Built It Bootstrapped",
        hashtags=["startup"],
        virality_score=88,
    )
    checked_good = validate_compliance(good, campaign, transcript)
    assert checked_good.compliance_passed is True
    lower_tags = {t.lower() for t in checked_good.hashtags}
    assert "#foundertips" in lower_tags
    assert "#shorts" in lower_tags

    bad = ClipCandidate(
        start_sec=0.0,
        end_sec=10.0,  # Too short
        title="Guaranteed money hack",  # Forbidden term
        virality_score=90,
    )
    checked_bad = validate_compliance(bad, campaign, transcript)
    assert checked_bad.compliance_passed is False
    assert "Too short" in checked_bad.compliance_notes
    assert "forbidden term" in checked_bad.compliance_notes.lower()


def test_heuristic_selector_works_offline() -> None:
    settings = Settings(CLIPPER_LLM_PROVIDER="heuristic")
    selector = MomentSelector(settings)
    campaign = Campaign(
        external_id="offline-1",
        title="Offline Test",
        brand="TestBrand",
        min_duration_sec=15,
        max_duration_sec=45,
        required_hashtags=["#Shorts", "#TestBrand"],
    )
    transcript = _sample_transcript()
    candidates = selector.select(campaign, transcript, max_clips=2)
    assert len(candidates) >= 1
    assert all(c.compliance_passed for c in candidates)
    assert all(15.0 <= c.duration_sec <= 45.0 for c in candidates)


def test_ollama_selector_parses_structured_json(monkeypatch) -> None:
    import json

    import httpx

    fake_clips = {
        "clips": [
            {
                "start_sec": 0.0,
                "end_sec": 28.5,
                "title": "Bootstrapped to $1M Without VC",
                "description": "How this founder scaled profitably from day one.",
                "hashtags": ["#Shorts", "#FounderStories"],
                "hook_reason": "Strong contrarian opening claim about skipping VC.",
                "narrative_score": 22,
            }
        ]
    }

    class _FakeResponse:
        status_code = 200

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {"message": {"content": json.dumps(fake_clips)}}

    class _FakeClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args) -> None:
            return None

        def post(self, url: str, json: dict):
            assert url.endswith("/api/chat")
            assert json["format"] == "json"
            assert json["model"] == "qwen2.5vl:7b"
            return _FakeResponse()

    monkeypatch.setattr(httpx, "Client", _FakeClient)

    settings = Settings(
        CLIPPER_LLM_PROVIDER="ollama",
        OLLAMA_BASE_URL="http://127.0.0.1:11434",
        OLLAMA_MODEL="qwen2.5vl:7b",
    )
    selector = MomentSelector(settings)
    campaign = Campaign(
        external_id="ollama-1",
        title="Ollama Local Test",
        brand="FounderLab",
        min_duration_sec=20,
        max_duration_sec=58,
        required_hashtags=["#Shorts", "#FounderLab"],
    )
    candidates = selector.select(campaign, _sample_transcript(), max_clips=1)
    assert len(candidates) == 1
    assert 1 <= candidates[0].virality_score <= 100
    assert candidates[0].compliance_passed is True
    assert "#FounderLab" in candidates[0].hashtags

