"""Configuration loader for settings, league weights, fielding tiers, and pitch archetypes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


DEFAULT_CONFIG_DIR = Path(__file__).resolve().parents[2] / "config"


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


@dataclass(frozen=True)
class ModelConfig:
    """Loaded YAML configuration bundle."""

    root_dir: Path
    settings: dict[str, Any]
    league_weights: dict[str, Any]
    fielding_tiers: dict[str, Any]
    pitch_archetypes: dict[str, Any]

    def resolve_path(self, key: str) -> Path:
        """Resolve a configured relative path against the repository root."""
        return self.root_dir / self.settings["paths"][key]

    def get_fielding_penalty(self, team_name: str, match_format: str) -> float:
        """Return fielding run penalty added to batting expected total."""
        default_tier = self.fielding_tiers.get("default_tier", "tier_2")
        tier_key = self.fielding_tiers.get("team_tiers", {}).get(team_name, default_tier)
        tier_cfg = self.fielding_tiers["tiers"][tier_key]
        field = "t20_runs_penalty" if match_format.lower() == "t20i" else "odi_runs_penalty"
        return float(tier_cfg[field])

    def clamp_pitch_multiplier(self, multiplier: float) -> float:
        """Clamp manual pitch archetype multiplier within configured bounds."""
        low = float(self.pitch_archetypes.get("clamp_min", 0.92))
        high = float(self.pitch_archetypes.get("clamp_max", 1.08))
        return max(low, min(high, float(multiplier)))


def load_config(config_dir: Path | str | None = None) -> ModelConfig:
    """Load all YAML config files from `config_dir` (defaults to repo `config/`)."""
    cfg_dir = Path(config_dir) if config_dir else DEFAULT_CONFIG_DIR
    root_dir = cfg_dir.parent
    return ModelConfig(
        root_dir=root_dir,
        settings=_load_yaml(cfg_dir / "settings.yaml"),
        league_weights=_load_yaml(cfg_dir / "league_weights.yaml"),
        fielding_tiers=_load_yaml(cfg_dir / "fielding_tiers.yaml"),
        pitch_archetypes=_load_yaml(cfg_dir / "pitch_archetypes.yaml"),
    )
