"""Deterministic campaign brief compliance validator."""

from __future__ import annotations

from clipper.models import Campaign, ClipCandidate, Platform, Transcript


def _slice_transcript_text(transcript: Transcript, start_sec: float, end_sec: float) -> str:
    if not transcript.words:
        return transcript.text
    return " ".join(
        w.word for w in transcript.words if w.end >= start_sec and w.start <= end_sec
    )


def validate_compliance(
    candidate: ClipCandidate,
    campaign: Campaign,
    transcript: Transcript,
) -> ClipCandidate:
    """Enforce campaign duration, hashtag, and forbidden-term rules."""
    issues: list[str] = []

    duration = candidate.duration_sec
    max_allowed = campaign.max_duration_sec
    if Platform.YOUTUBE in campaign.platforms:
        max_allowed = min(max_allowed, 60)

    if duration < campaign.min_duration_sec:
        issues.append(f"Too short ({duration:.1f}s < {campaign.min_duration_sec}s min)")
    if duration > max_allowed:
        issues.append(f"Too long ({duration:.1f}s > {max_allowed}s max)")

    # Ensure required hashtags are present (normalized with '#')
    existing_lower = {
        (t if t.startswith("#") else f"#{t}").lower(): (t if t.startswith("#") else f"#{t}")
        for t in candidate.hashtags
        if t.strip()
    }
    for req in campaign.required_hashtags:
        norm = req if req.startswith("#") else f"#{req}"
        existing_lower.setdefault(norm.lower(), norm)
    if Platform.YOUTUBE in campaign.platforms:
        existing_lower.setdefault("#shorts", "#Shorts")
    candidate.hashtags = list(existing_lower.values())

    # Forbidden terms check across spoken content and metadata
    spoken = _slice_transcript_text(transcript, candidate.start_sec, candidate.end_sec)
    haystack = f"{candidate.title} {candidate.description} {spoken}".lower()
    for term in campaign.forbidden_terms:
        cleaned = term.strip().lower()
        if cleaned and cleaned in haystack:
            issues.append(f"Contains forbidden term: '{term}'")

    candidate.compliance_passed = len(issues) == 0
    candidate.compliance_notes = "; ".join(issues) if issues else "All campaign brief checks passed"
    return candidate
