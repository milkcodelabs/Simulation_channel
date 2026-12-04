from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from simchan import sims
from simchan.cli import main
from simchan.framedata import FrameData, FrameRecorder
from simchan.publish import NotApproved, approve, check_approved
from simchan.spec import load_spec
from simchan.timeline import build_plan

EXAMPLE = Path(__file__).parent.parent / "specs" / "examples" / "speed-vs-energy.yaml"


def test_framedata_roundtrip(tmp_path):
    rec = FrameRecorder()
    rec.add_frame(0, 0.1, {"a": {"id": np.array([1, 2]), "x": np.array([0.5, 1.5])}})
    rec.add_frame(0, 0.2, {"a": {"id": np.array([2]), "x": np.array([2.5])}})
    data = rec.finish(meta={"sim": "t"}, series={"s": np.arange(3)})
    data.save(tmp_path / "d.npz")
    back = FrameData.load(tmp_path / "d.npz")
    assert back.meta["sim"] == "t" and back.meta["format_version"] == 1
    assert back.n_frames == 2
    assert back.frame("a", 1)["id"].tolist() == [2]
    assert back.frame("a", 0)["x"].tolist() == [0.5, 1.5]
    assert back.series["s"].tolist() == [0, 1, 2]


def test_recorder_rejects_ragged_columns():
    rec = FrameRecorder()
    with pytest.raises(ValueError):
        rec.add_frame(0, 0.0, {"a": {"id": np.array([1, 2]), "x": np.array([0.5])}})


def test_plan_covers_scenes_in_order(tmp_path):
    spec, params = load_spec(EXAMPLE)
    params = params.model_copy(update={"days": 200, "record_every": 40})  # coarse frames keep the test fast
    data = sims.get(spec.sim.name).run(params, spec.sim.seed)
    plan = build_plan(spec, data, tmp_path / "sim.npz", beat_seconds={b.id: 2.0 for b in spec.beats})
    assert [s.id for s in plan.scenes] == [s.id for _, s in spec.scenes()]
    starts = [s.first_video_frame for s in plan.scenes]
    assert starts == sorted(starts) and starts[0] == 0
    for (beat, scene), sp in zip(spec.scenes(), plan.scenes):
        days = data.frame_day[np.round(sp.sim_frames).astype(int)]
        assert days.min() == scene.days[0] and days.max() == scene.days[1]
    # Scenes in one beat split the beat's time by weight (rules-close has weight 2).
    rules = {s.id: s.duration for s in plan.scenes if s.beat_id == "rules"}
    assert rules["rules-close"] == pytest.approx(2 * rules["rules-day"], abs=0.05)


def test_review_gate(tmp_path):
    video = tmp_path / "video.mp4"
    video.write_bytes(b"fake video")
    with pytest.raises(NotApproved):
        check_approved(video)
    approve(video, "tester")
    assert check_approved(video)["reviewer"] == "tester"
    video.write_bytes(b"re-rendered")
    with pytest.raises(NotApproved, match="changed"):
        check_approved(video)


def test_cli_validate(capsys):
    assert main(["validate", str(EXAMPLE)]) == 0
    assert "OK speed-vs-energy" in capsys.readouterr().out


def test_cli_schema_lists_sims(capsys):
    assert main(["schema"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert "natural_selection.speed" in out["sims"]
    assert "beats" in out["video_spec"]["properties"]


def test_render_script_has_no_simchan_import():
    """The Blender script runs in Blender's Python, which does not have simchan installed."""
    from simchan.render import script_path

    src = script_path("natural_selection_scene.py").read_text()
    assert "import simchan" not in src and "from simchan" not in src
