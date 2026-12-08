"""AI highlight selection, 4-signal virality engine, and campaign compliance validation."""

from clipper.intelligence.compliance import validate_compliance
from clipper.intelligence.selector import MomentSelector
from clipper.intelligence.virality import PeakWindow, extract_peak_windows

__all__ = ["MomentSelector", "PeakWindow", "extract_peak_windows", "validate_compliance"]
