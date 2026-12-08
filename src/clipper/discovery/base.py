"""Base protocol, opportunity scorer, and discovery aggregator."""

from __future__ import annotations

import logging
from typing import Protocol

from clipper.models import Campaign, Platform

logger = logging.getLogger(__name__)


class CampaignProvider(Protocol):
    """Protocol implemented by every campaign discovery source."""

    name: str

    def fetch_campaigns(self) -> list[Campaign]: ...


def score_campaign(
    campaign: Campaign,
    target_platform: Platform = Platform.YOUTUBE,
) -> float:
    """Compute a 0-100 opportunity score for a clipping campaign.

    Weights:
    - Platform compatibility (gate: 0 if target platform unsupported)
    - CPM rate (up to 45 pts, saturates at $4.00 / 1k views)
    - Remaining budget depth (up to 35 pts, saturates at $20,000)
    - Budget freshness / remaining ratio (up to 20 pts)
    """
    if not campaign.active or target_platform not in campaign.platforms:
        return 0.0

    cpm_pts = min(campaign.cpm_usd / 4.0, 1.0) * 45.0
    budget_pts = min(campaign.remaining_budget_usd / 20_000.0, 1.0) * 35.0

    if campaign.total_budget_usd > 0:
        ratio = min(max(campaign.remaining_budget_usd / campaign.total_budget_usd, 0.0), 1.0)
        freshness_pts = ratio * 20.0
    else:
        freshness_pts = 10.0 if campaign.remaining_budget_usd > 0 else 0.0

    return round(min(cpm_pts + budget_pts + freshness_pts, 100.0), 2)


class DiscoveryService:
    """Runs all registered providers, scores campaigns, and applies filters."""

    def __init__(
        self,
        providers: list[CampaignProvider],
        min_cpm_usd: float = 0.0,
        min_remaining_budget_usd: float = 0.0,
        target_platform: Platform = Platform.YOUTUBE,
    ) -> None:
        self.providers = providers
        self.min_cpm_usd = min_cpm_usd
        self.min_remaining_budget_usd = min_remaining_budget_usd
        self.target_platform = target_platform

    def discover(self) -> list[Campaign]:
        results: list[Campaign] = []
        for provider in self.providers:
            try:
                campaigns = provider.fetch_campaigns()
            except Exception as exc:
                logger.warning("Discovery provider '%s' failed: %s", provider.name, exc)
                continue

            for campaign in campaigns:
                campaign.opportunity_score = score_campaign(campaign, self.target_platform)
                if campaign.opportunity_score <= 0:
                    continue
                if campaign.cpm_usd < self.min_cpm_usd:
                    continue
                if campaign.remaining_budget_usd < self.min_remaining_budget_usd:
                    continue
                results.append(campaign)

        results.sort(key=lambda c: c.opportunity_score, reverse=True)
        return results
