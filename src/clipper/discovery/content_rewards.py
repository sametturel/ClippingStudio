"""Public Content Rewards / Whop clipping campaign discovery provider."""

from __future__ import annotations

import json
import logging
import re
from typing import Any

import httpx

from clipper.models import Campaign, Platform

logger = logging.getLogger(__name__)

_NEXT_DATA_RE = re.compile(
    r'<script[^>]+id="__NEXT_DATA__"[^>]*>(.*?)</script>', re.DOTALL | re.IGNORECASE
)
_NEXT_RSC_CHUNK_RE = re.compile(
    r'self\.__next_f\.push\(\[1,"((?:[^"\\]|\\.)*)"\]\)', re.DOTALL
)
_PLATFORM_MAP = {
    "youtube": Platform.YOUTUBE,
    "youtube_shorts": Platform.YOUTUBE,
    "yt": Platform.YOUTUBE,
    "tiktok": Platform.TIKTOK,
    "instagram": Platform.INSTAGRAM,
    "ig": Platform.INSTAGRAM,
    "reels": Platform.INSTAGRAM,
}


def _parse_platforms(raw_platforms: Any) -> list[Platform]:
    if not raw_platforms:
        return [Platform.YOUTUBE]
    found: list[Platform] = []
    items = raw_platforms if isinstance(raw_platforms, list) else [raw_platforms]
    for item in items:
        key = str(item).strip().lower().replace(" ", "_")
        mapped = _PLATFORM_MAP.get(key)
        if mapped and mapped not in found:
            found.append(mapped)
    return found or [Platform.YOUTUBE]


def _extract_campaign_dicts(payload: Any) -> list[dict[str, Any]]:
    """Recursively locate campaign-like objects inside Next.js / JSON payloads."""
    found: list[dict[str, Any]] = []
    if isinstance(payload, dict):
        keys = set(payload.keys())
        if {"id", "title"} <= keys and (
            "cpm" in keys
            or "payout_rate" in keys
            or "reward_rate" in keys
            or "payoutSortRaw" in keys
            or "budget" in keys
            or "total_budget" in keys
            or "budgetTotalRaw" in keys
            or "availableBudgetRaw" in keys
        ):
            found.append(payload)
        else:
            for value in payload.values():
                found.extend(_extract_campaign_dicts(value))
    elif isinstance(payload, list):
        for item in payload:
            found.extend(_extract_campaign_dicts(item))
    return found


def _extract_rsc_campaigns(html: str) -> list[dict[str, Any]]:
    """Decode Next.js App Router self.__next_f.push(...) RSC payloads."""
    chunks = _NEXT_RSC_CHUNK_RE.findall(html)
    if not chunks:
        return []
    decoded_parts: list[str] = []
    for chunk in chunks:
        try:
            decoded_parts.append(json.loads(f'"{chunk}"'))
        except json.JSONDecodeError:
            continue
    combined = "".join(decoded_parts)
    marker = '"campaigns":[{'
    idx = combined.find(marker)
    if idx == -1:
        return []
    try:
        arr, _ = json.JSONDecoder().raw_decode(combined[idx + len('"campaigns":') :])
        if isinstance(arr, list):
            return [item for item in arr if isinstance(item, dict)]
    except json.JSONDecodeError:
        return []
    return []


class ContentRewardsProvider:
    """Discovers live public clipping campaigns from Content Rewards (contentrewards.com)."""

    name = "content_rewards"

    def __init__(
        self,
        discover_url: str = "https://contentrewards.com/discover",
        timeout_sec: float = 15.0,
    ) -> None:
        self.discover_url = discover_url
        self.timeout_sec = timeout_sec

    def fetch_campaigns(self) -> list[Campaign]:
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
            ),
            "Accept": "text/html,application/json;q=0.9,*/*;q=0.8",
        }
        with httpx.Client(timeout=self.timeout_sec, follow_redirects=True) as client:
            response = client.get(self.discover_url, headers=headers)
            response.raise_for_status()
            return self.parse_response(response.text, response.headers.get("content-type", ""))

    def parse_response(self, body: str, content_type: str = "") -> list[Campaign]:
        """Parse JSON API payload, __NEXT_DATA__ HTML, or Next.js App Router RSC payload."""
        raw_campaigns: list[dict[str, Any]] = []

        if "application/json" in content_type.lower() or body.lstrip().startswith(("{", "[")):
            try:
                raw_campaigns = _extract_campaign_dicts(json.loads(body))
            except json.JSONDecodeError:
                raw_campaigns = []

        if not raw_campaigns:
            match = _NEXT_DATA_RE.search(body)
            if match:
                try:
                    raw_campaigns = _extract_campaign_dicts(json.loads(match.group(1)))
                except json.JSONDecodeError:
                    raw_campaigns = []

        if not raw_campaigns:
            raw_campaigns = _extract_rsc_campaigns(body)

        if not raw_campaigns:
            logger.info("No structured campaign payload found at %s", self.discover_url)
            return []

        campaigns: list[Campaign] = []
        seen_ids: set[str] = set()
        for item in raw_campaigns:
            ext_id = str(item.get("id") or item.get("slug") or "")
            if not ext_id or ext_id in seen_ids:
                continue
            seen_ids.add(ext_id)

            cpm = float(
                item.get("cpm_usd")
                or item.get("payoutSortRaw")
                or item.get("cpm")
                or item.get("payout_rate")
                or item.get("reward_rate")
                or 0.0
            )
            total_budget = float(
                item.get("total_budget_usd")
                or item.get("budgetTotalRaw")
                or item.get("total_budget")
                or item.get("budget")
                or 0.0
            )
            spent = float(
                item.get("budgetSpentRaw") or item.get("spent_budget") or item.get("spent") or 0.0
            )
            remaining = float(
                item.get("remaining_budget_usd")
                or item.get("availableBudgetRaw")
                or item.get("remaining_budget")
                or max(total_budget - spent, 0.0)
            )
            detail_url = str(
                item.get("url")
                or (
                    f"https://contentrewards.com/discover/{ext_id}"
                    if "contentrewards.com" in self.discover_url
                    else self.discover_url
                )
            )
            campaigns.append(
                Campaign(
                    external_id=ext_id,
                    provider=self.name,
                    title=str(item.get("title") or "Untitled Campaign").strip(),
                    brand=str(
                        item.get("brand")
                        or item.get("company_name")
                        or item.get("creator")
                        or "Unknown"
                    ).strip(),
                    cpm_usd=max(cpm, 0.0),
                    total_budget_usd=max(total_budget, 0.0),
                    remaining_budget_usd=max(remaining, 0.0),
                    platforms=_parse_platforms(item.get("platforms") or item.get("platform")),
                    brief=str(item.get("description") or item.get("brief") or "").strip(),
                    campaign_url=detail_url,
                    active=bool(item.get("active", True)),
                )
            )
        return campaigns
