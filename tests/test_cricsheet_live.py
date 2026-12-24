"""Tests for Module 3 live Cricsheet ingestion & people.csv join."""

import csv
import json
import zipfile
from pathlib import Path

from wcm.config import load_config
from wcm.ingestion.cricsheet_live import (
    join_people_to_players_meta,
    run_live_ingestion,
)


def test_join_people_preserves_manual_tags_and_reports_unmatched(tmp_path: Path) -> None:
    people_csv = tmp_path / "people.csv"
    people_csv.write_text(
        "identifier,name,unique_name\n"
        "real_healy_id,Alyssa Healy,A Healy\n"
        "real_perry_id,Ellyse Perry,E Perry\n",
        encoding="utf-8",
    )

    meta_csv = tmp_path / "players_meta.csv"
    meta_csv.write_text(
        "player_id,player_name,country,batting_hand,bowling_style,primary_role\n"
        "# keep this comment\n"
        "example_001,Alyssa Healy,Australia,RHB,none,WK_BAT\n",
        encoding="utf-8",
    )

    summary = join_people_to_players_meta(
        people_csv_path=people_csv,
        players_meta_path=meta_csv,
        active_players={"Alyssa Healy", "New Debutante"},
        write_back=True,
    )
    assert summary.matched_count == 1
    assert summary.updated_ids_count == 1
    assert summary.unmatched_active_players == ["New Debutante"]

    # Confirm manual batting_hand/bowling_style/primary_role were NOT overwritten
    data_lines = [ln for ln in meta_csv.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    rows = list(csv.DictReader(data_lines))
    assert rows[0]["player_id"] == "real_healy_id"
    assert rows[0]["batting_hand"] == "RHB"
    assert rows[0]["bowling_style"] == "none"
    assert rows[0]["primary_role"] == "WK_BAT"


def test_dry_run_rebuilds_separate_t20_and_odi_parquet(tmp_path: Path) -> None:
    # Build minimal local repo-like config using default config object but redirected raw/processed
    base_cfg = load_config()
    settings = json.loads(json.dumps(base_cfg.settings))
    settings["paths"]["raw_dir"] = str(tmp_path / "raw")
    settings["paths"]["cache_dir"] = str(tmp_path / "cache")
    settings["paths"]["processed_dir"] = str(tmp_path / "processed")
    settings["paths"]["sqlite_db"] = str(tmp_path / "processed" / "wcm_cache.sqlite")
    settings["paths"]["players_meta_csv"] = str(tmp_path / "players_meta.csv")

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(parents=True)
    (tmp_path / "players_meta.csv").write_text(
        "player_id,player_name,country,batting_hand,bowling_style,primary_role\n"
        "example_001,A Healy,Australia,RHB,none,WK_BAT\n",
        encoding="utf-8",
    )

    sample_match = {
        "info": {"dates": ["2026-09-01"], "teams": ["Australia", "England"], "venue": "North Sydney Oval"},
        "innings": [{"team": "Australia", "overs": [{"over": 0, "deliveries": [{"batter": "A Healy", "bowler": "S Ecclestone", "runs": {"batter": 4, "extras": 0, "total": 4}}]}]}],
    }
    for zip_name in ("w_t20i.zip", "w_odi.zip"):
        with zipfile.ZipFile(raw_dir / zip_name, "w") as zf:
            zf.writestr("1001.json", json.dumps(sample_match))

    from wcm.config import ModelConfig
    cfg = ModelConfig(
        root_dir=tmp_path,
        settings=settings,
        league_weights=base_cfg.league_weights,
        fielding_tiers=base_cfg.fielding_tiers,
        pitch_archetypes=base_cfg.pitch_archetypes,
    )
    summary = run_live_ingestion(cfg=cfg, formats=("t20", "odi"), dry_run=True, rebuild_parquet=True, join_people=True)
    assert summary.dry_run is True
    assert summary.t20_innings_parsed == 1
    assert summary.odi_innings_parsed == 1
    assert "t20" in summary.parquet_files_written
    assert "odi" in summary.parquet_files_written
    assert (tmp_path / "processed" / "t20" / "venue_profiles.parquet").exists()
    assert (tmp_path / "processed" / "odi" / "venue_profiles.parquet").exists()
