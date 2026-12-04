#!/usr/bin/env python3
"""Checks for the ID browser's choosing and bookkeeping (id_browser.py). Seconds.

Only the parts that do not need a screen or a video: which embers are offered,
in what order, what the verdict file holds. The drawing is checked by eye.

    python tests/test_id_browser.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import id_browser as IB  # noqa: E402

FALL = [(100, 100), (110, 120), (120, 140), (130, 160)]
RISE = [(138, 152), (146, 140), (154, 130)]


def ember(eid, n_det=3, hops=0, crowding=0.0, risk=0.0, landed=None):
    frames = np.arange(n_det)
    rows = np.tile(np.array([10.0, 20.0, 5.0, 2.0, 0.0]), (n_det, 1))
    rows[:, 0] += frames * 3
    return IB.Ember(id=eid, frames=frames, rows=rows, track_ids=[eid],
                    contacts=[(1, 10.0, 20.0)] * hops, crowding=crowding,
                    risk_worst=risk, landed=landed)


def frame_table(pts, f0, tid):
    return pd.DataFrame([dict(frame=f0 + k, x=float(x), y=float(y), L=10.0, W=2.0,
                              theta=0.0, peak=100.0, area=20, flux=500.0, track_id=tid)
                         for k, (x, y) in enumerate(pts)])


def test_parse_contacts():
    assert IB.parse_contacts("79:3064.0,131.0") == [(79, 3064.0, 131.0)]
    assert IB.parse_contacts("3:1.0,2.0;9:4.5,6.5") == [(3, 1.0, 2.0), (9, 4.5, 6.5)]
    for junk in ("", None, "nonsense", "x:y,z", float("nan")):
        assert IB.parse_contacts(junk) == []


def test_ember_geometry():
    e = ember(7, n_det=4)
    assert e.n_det == 4 and e.n_hops == 0
    x0, y0, x1, y1 = e.bbox(5)
    assert x0 == 5.0 and x1 == 24.0 and y0 == 15.0 and y1 == 25.0
    assert e.at(0) is not None and e.at(99) is None


def test_select_defaults_to_the_embers_a_bounce_could_be_wrong_in():
    es = [ember(1, hops=0), ember(2, hops=1), ember(3, hops=2)]
    assert [e.id for e in IB.select(es, "hops")] == [2, 3]
    assert [e.id for e in IB.select(es, "all")] == [1, 2, 3]
    assert [e.id for e in IB.select(es, "all", min_det=4)] == []


def test_select_landed_and_pending():
    es = [ember(1, hops=1), ember(2, hops=1, landed=(1.0, 2.0)), ember(3, hops=0)]
    assert [e.id for e in IB.select(es, "landed")] == [2]
    assert [e.id for e in IB.select(es, "pending", judged={1})] == [2]
    assert [e.id for e in IB.select(es, "pending", judged={1, 2})] == []


def test_order():
    es = [ember(1, crowding=5.0, risk=0.9, hops=1, n_det=9),
          ember(2, crowding=0.0, risk=0.1, hops=3, n_det=3),
          ember(3, crowding=2.0, risk=0.5, hops=2, n_det=5)]
    assert [e.id for e in IB.order(es, "crowding")] == [2, 3, 1]
    assert [e.id for e in IB.order(es, "suspect")] == [1, 3, 2]
    assert [e.id for e in IB.order(es, "hops")] == [2, 3, 1]
    assert [e.id for e in IB.order(es, "length")] == [1, 3, 2]
    assert [e.id for e in IB.order(es, "id")] == [1, 2, 3]
    try:
        IB.order(es, "sideways")
    except SystemExit:
        return
    raise AssertionError("an unknown --sort should stop the tool, not sort by nothing")


def test_verdicts_round_trip():
    es = [ember(4, hops=1, crowding=1.5, risk=0.6)]
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "idcheck" / "clip5_trajectory.csv"
        assert IB.read_verdicts(p) == {}                  # nothing yet is not an error
        IB.write_verdicts(p, "trajectory", {e.id: e for e in es}, {4: "split"})
        assert IB.read_verdicts(p) == {4: "split"}
        df = pd.read_csv(p)
        assert list(df.columns) == IB.COLUMNS
        assert df.loc[0, "n_hops"] == 1 and df.loc[0, "risk_worst"] == 0.6
        IB.write_verdicts(p, "trajectory", {e.id: e for e in es}, {4: "good"})
        assert IB.read_verdicts(p) == {4: "good"}         # rewritten, not appended
        assert not p.with_suffix(".tmp").exists()         # no half-written file left


def test_build_embers_joins_a_bounce_and_track_mode_does_not():
    df = pd.concat([frame_table(FALL, 0, 0), frame_table(RISE, 4, 1)], ignore_index=True)
    tracks = IB.tracks_from(df)

    by_traj, label = IB.build_embers(df, tracks, [], 1920.0, "trajectory")
    assert label == "trajectory" and len(by_traj) == 1
    e = by_traj[0]
    assert e.track_ids == [0, 1] and e.n_hops == 1 and e.n_det == 7
    assert e.joins and 0.0 <= e.risk_worst <= 1.0

    by_track, label = IB.build_embers(df, tracks, [], 1920.0, "track")
    assert label == "track" and len(by_track) == 2
    assert all(t.n_hops == 0 and t.risk_worst == 0.0 for t in by_track)


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v()
            print("ok ", k)
