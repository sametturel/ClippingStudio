"""YAML-backed local/manual licensed campaign provider."""

from __future__ import annotations

from pathlib import Path

import yaml

from clipper.models import Campaign


class YamlCampaignProvider:
    """Loads licensed clipping campaigns defined in a local YAML file."""

    name = "manual_yaml"

    def __init__(self, yaml_path: Path) -> None:
        self.yaml_path = Path(yaml_path)

    def fetch_campaigns(self) -> list[Campaign]:
        if not self.yaml_path.exists():
            return []
        raw = yaml.safe_load(self.yaml_path.read_text(encoding="utf-8")) or {}
        items = raw.get("campaigns", []) if isinstance(raw, dict) else []
        campaigns: list[Campaign] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            item.setdefault("provider", self.name)
            campaigns.append(Campaign.model_validate(item))
        return campaigns
