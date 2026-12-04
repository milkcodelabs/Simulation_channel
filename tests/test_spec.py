from __future__ import annotations

import copy
from pathlib import Path

import pytest
import yaml

from simchan.spec import SpecError, load_spec, validate_spec

EXAMPLE = Path(__file__).parent.parent / "specs" / "examples" / "speed-vs-energy.yaml"


@pytest.fixture
def raw() -> dict:
    return yaml.safe_load(EXAMPLE.read_text())


def test_example_spec_is_valid():
    spec, params = load_spec(EXAMPLE)
    assert spec.sim.name == "natural_selection.speed"
    assert params.days == 150


def test_unknown_key_rejected(raw):
    raw["beats"][0]["narraton"] = "typo"
    with pytest.raises(SpecError, match="narraton"):
        validate_spec(raw)


def test_unknown_sim_param_rejected(raw):
    raw["sim"]["params"]["speedcost"] = 1
    with pytest.raises(SpecError, match=r"sim\.params\.speedcost"):
        validate_spec(raw)


def test_invalid_sim_param_value_rejected(raw):
    raw["sim"]["params"]["arena_size"] = -5
    with pytest.raises(SpecError, match="arena_size"):
        validate_spec(raw)


def test_unknown_sim_rejected(raw):
    raw["sim"]["name"] = "nope"
    with pytest.raises(SpecError, match="unknown sim"):
        validate_spec(raw)


def test_scene_beyond_sim_days_rejected(raw):
    raw["beats"][-1]["scenes"][0]["days"] = [100, 150]
    with pytest.raises(SpecError, match="beyond the sim"):
        validate_spec(raw)


def test_unknown_chart_series_rejected(raw):
    raw["beats"][2]["scenes"][0]["overlays"].append({"type": "chart", "series": "day_avg_speed"})
    with pytest.raises(SpecError, match="unknown series"):
        validate_spec(raw)


def test_duplicate_scene_ids_rejected(raw):
    dup = copy.deepcopy(raw["beats"][0]["scenes"][0])
    raw["beats"][1]["scenes"].append(dup)
    with pytest.raises(SpecError, match="duplicate scene"):
        validate_spec(raw)


def test_follow_camera_needs_id(raw):
    raw["beats"][0]["scenes"][0]["camera"] = {"preset": "follow"}
    with pytest.raises(SpecError, match="follow_id"):
        validate_spec(raw)


def test_bad_overlay_type_rejected(raw):
    raw["beats"][0]["scenes"][0]["overlays"] = [{"type": "sparkles"}]
    with pytest.raises(SpecError):
        validate_spec(raw)
