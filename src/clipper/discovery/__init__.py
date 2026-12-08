"""Campaign discovery providers, opportunity scoring, and source video finder."""

from clipper.discovery.base import CampaignProvider, DiscoveryService, score_campaign
from clipper.discovery.content_rewards import ContentRewardsProvider
from clipper.discovery.manual import YamlCampaignProvider
from clipper.discovery.source_finder import (
    DiscoveredSource,
    SourceFinder,
    build_source_search_query,
)

__all__ = [
    "CampaignProvider",
    "ContentRewardsProvider",
    "DiscoveredSource",
    "DiscoveryService",
    "SourceFinder",
    "YamlCampaignProvider",
    "build_source_search_query",
    "score_campaign",
]
