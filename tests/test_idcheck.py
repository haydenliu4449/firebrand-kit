#!/usr/bin/env python3
"""Checks for the join diagnostics (firebrand/idcheck.py). Seconds.

    python tests/test_idcheck.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from firebrand import idcheck as IC, track as T, trajectory as TJ  # noqa: E402
from firebrand.detect import Detection  # noqa: E402


def det(f, x, y, flux=500.0):
    return Detection(f, float(x), float(y), 10.0, 2.0, 0.0, 100.0, 20, float(flux))


def track(i, pts, f0, flux=500.0):
    return T.Track(i, [det(f0 + k, x, y, flux) for k, (x, y) in enumerate(pts)])


FALL = [(100, 100), (110, 120), (120, 140), (130, 160)]       # down and right
RISE = [(138, 152), (146, 140), (154, 130)]                    # up and right, slower


def test_hop_pairs_unchanged_when_candidates_are_asked_for():
    """The job path must not move: the accepted joins are the same either way."""
    ts = [track(0, FALL, 0), track(1, RISE, 4)]
    cfg = TJ.TrajConfig()
    plain = TJ.hop_pairs(ts, cfg)
    pairs, cand = TJ.hop_pairs(ts, cfg, return_candidates=True)
    assert pairs == plain, (pairs, plain)
    assert cand and all(len(c) == 4 for c in cand)


def test_one_clean_bounce_scores_low():
    rows = IC.join_rows([track(0, FALL, 0), track(1, RISE, 4)])
    assert len(rows) == 1
    r = rows[0]
    assert r["from_track"] == 0 and r["to_track"] == 1
    assert r["n_candidates"] == 1 and r["ambiguity"] == 0.0
    assert 0.2 <= r["restitution"] <= 0.9 and r["rest_odd"] == 0.0
    assert r["flux_jump"] == 0.0                      # same flux either side
    assert r["risk"] < 0.35, r


def test_a_second_candidate_raises_ambiguity():
    """Two rises a bounce could have gone to: the join is a guess, and says so."""
    one = IC.join_rows([track(0, FALL, 0), track(1, RISE, 4)])[0]
    two = IC.join_rows([track(0, FALL, 0), track(1, RISE, 4),
                        track(2, [(134, 154), (142, 142), (150, 132)], 4)])[0]
    assert two["n_candidates"] == 2 > one["n_candidates"]
    assert two["ambiguity"] == 0.5 and two["risk"] > one["risk"]


def test_a_rise_that_barely_moves_is_flagged():
    """The real case this found in clip5: a fast streak joined to a speck that
    wobbles half a pixel. It passes the rules, so the score has to carry it."""
    stuck = [(131, 161), (132, 160.5), (133, 160.4), (134, 160.3)]
    rows = IC.join_rows([track(0, FALL, 0), track(1, stuck, 4)])
    assert len(rows) == 1, "the joiner still accepts it -- that is the point"
    r = rows[0]
    assert r["restitution"] < 0.2 and r["rest_odd"] > 0.7
    assert r["risk"] > 0.7 and r["worst"] == "rest_odd", r


def test_a_brightness_step_is_flagged():
    dim = IC.join_rows([track(0, FALL, 0, flux=4000.0), track(1, RISE, 4, flux=250.0)])[0]
    same = IC.join_rows([track(0, FALL, 0, flux=4000.0), track(1, RISE, 4, flux=4000.0)])[0]
    assert dim["flux_ratio"] < 0.1 and dim["flux_jump"] == 1.0
    assert same["flux_jump"] == 0.0 and dim["risk"] > same["risk"]
    assert dim["risk"] <= 0.5, "brightness alone must not damn a join"


def test_outside_band():
    assert IC._outside(0.5, 0.2, 0.9, 0.5) == 0.0
    assert IC._outside(0.2, 0.2, 0.9, 0.5) == 0.0
    assert IC._outside(0.0, 0.2, 0.9, 0.5) == 0.4
    assert IC._outside(5.0, 0.2, 0.9, 0.5) == 1.0
    assert IC._outside(float("nan"), 0.2, 0.9, 0.5) == 0.0
    # asymmetric: a dead stop must be able to reach 1 through the narrow low side
    assert IC._outside(0.0, 0.2, 0.9, 0.2, 0.5) == 1.0
    assert IC._outside(1.4, 0.2, 0.9, 0.2, 0.5) > 0.999    # 1.4-0.9 is not 0.5 in binary


def test_risk_is_the_worst_flag_not_the_average():
    """One damning flag must survive three innocent ones."""
    assert all(0.0 < t <= 1.0 for t in IC.TRUST.values())
    stuck = [(131, 161), (132, 160.5), (133, 160.4), (134, 160.3)]
    r = IC.join_rows([track(0, FALL, 0), track(1, stuck, 4)])[0]
    assert r["ambiguity"] == 0.0 and r["tightness"] < 0.1 and r["flux_jump"] == 0.0
    assert abs(r["risk"] - IC.TRUST["rest_odd"] * r["rest_odd"]) < 1e-9
    for q in IC.join_rows([track(0, FALL, 0), track(1, RISE, 4)]):
        assert 0.0 <= q["risk"] <= 1.0


def test_by_trajectory_takes_the_worst_join():
    ts = [track(0, FALL, 0), track(1, RISE, 4)]
    rows, _ = TJ.build(ts)
    joins = IC.join_rows(ts)
    IC.annotate(rows, joins)
    assert rows[0]["n_joins_scored"] == 1
    assert rows[0]["risk_worst"] == joins[0]["risk"]
    # a trajectory with no join at all scores zero rather than nothing
    alone, _ = TJ.build([track(0, FALL, 0)])
    IC.annotate(alone, [])
    assert alone[0]["risk_worst"] == 0.0 and alone[0]["n_joins_scored"] == 0


def test_no_tracks_no_rows():
    assert IC.join_rows([]) == []


# --- against synthetic ground truth ----------------------------------------

def gt_from(paths):
    """paths: {ember id: [(x, y), ...] from frame 0} -> make_clip-shaped gt."""
    n = max(len(p) for p in paths.values())
    out = []
    for f in range(n):
        row = []
        for tid, pts in paths.items():
            if f < len(pts):
                row.append(dict(track_id=tid, x=float(pts[f][0]), y=float(pts[f][1]),
                                L=8.0, theta=0.0, peak_lin=0.5))
        out.append(row)
    return out


STEEP = FALL + RISE                      # down hard, then up: one clean bounce
SHALLOW = ([(0 + 30 * k, 100 + 3 * k) for k in range(4)]          # grazing descent
           + [(120 + 30 * k, 107 - 3 * k) for k in range(3)])     # grazing rise


def test_bounce_frames_finds_the_turn():
    assert IC.bounce_frames(gt_from({0: STEEP})) == {0: [3]}
    falling = [(100 + 10 * k, 100 + 20 * k) for k in range(5)]
    assert IC.bounce_frames(gt_from({0: falling})) == {}


def test_pieces_are_cut_at_the_bounce():
    tracks, owner, joins = IC.pieces_from_truth(gt_from({0: STEEP}))
    assert len(tracks) == 2 and set(owner.values()) == {0}
    assert [len(t.dets) for t in tracks] == [4, 3]       # contact ends the descent
    assert joins == {(0, 1)}


def test_a_one_frame_piece_requires_no_join():
    """A bounce whose pieces were never there cannot be held against the rules."""
    stub = [(0, 100), (10, 130)] + [(20, 125)]           # rise is a single point
    tracks, _owner, joins = IC.pieces_from_truth(gt_from({0: stub}))
    assert len(tracks) == 1 and joins == set()


def test_score_rules_rejoins_a_steep_bounce():
    s = IC.score_rules(gt_from({0: STEEP}))
    assert s["true_joins"] == 1 and s["correct"] == 1
    assert s["join_recall"] == 1.0 and s["join_precision"] == 1.0
    assert s["embers_whole"] == 1 and s["mixed"] == 0


def test_a_shallow_bounce_is_missed_and_the_rule_is_named():
    """Saltation is shallow by definition, and min_vertical is a ratio to the
    ember's own speed, so a fast grazing hop fails it. This is finding 17."""
    s = IC.score_rules(gt_from({0: SHALLOW}))
    assert s["true_joins"] == 1 and s["correct"] == 0 and s["join_recall"] == 0.0
    assert s["misses"]["fall_not_down"] == 1
    assert sum(s["misses"].values()) == 1
    assert set(s["misses"]) == set(IC.MISS_REASONS)


def test_score_rules_on_nothing():
    s = IC.score_rules([])
    assert s["pieces"] == 0 and s["true_joins"] == 0


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v()
            print("ok ", k)
