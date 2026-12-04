#!/usr/bin/env python3
"""End-to-end benchmark on synthetic firebrands composited onto a real frame.

This is the pipeline's regression test AND its ablation study. Run it after any
change to detect.py or track.py -- the numbers below are what the shipped
defaults produce, and a change that moves them should be deliberate.

    python tests/benchmark.py              # defaults
    python tests/benchmark.py --ablate     # also run the ablation table
    python tests/benchmark.py --saltation  # identity through bounces: one ember, one id?

Why synthetic: real firebrand footage has no ground truth, so there is no
honest way to measure recall on it. Compositing onto a real background frame
keeps the hard part real (pavement texture, compression, glow gradient) while
making the answer exactly known.

What it does NOT prove: performance on real embers, whose brightness and shape
distributions differ from the generator's priors. Treat these numbers as a
lower bound on the mechanics working, not as expected field accuracy.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from firebrand import Config, frames as F, detect as D, track as T, synth as S, evaluate as E  # noqa: E402
from firebrand import idcheck as IC, trajectory as TJ  # noqa: E402

HERE = Path(__file__).resolve().parent


def make_bench(width=960, n_frames=50, seed=1):
    bg = cv2.imread(str(HERE / "sample_frame.png"))
    if bg is None:
        raise SystemExit("tests/sample_frame.png missing")
    h = int(bg.shape[0] * width / bg.shape[1])
    bg = cv2.resize(bg, (width, h))

    cfg = Config()
    cfg.track.fps = 15.0
    cfg.detect.tophat_ksize = max(5, int(round(15 * width / 1920)) | 1)
    cfg.synth.n_particles_per_frame = (3, 10)
    cfg.synth.speed_px = (8.0, 40.0)
    cfg.synth.exposure_duty = 0.35
    cfg.synth.reencode_h264 = False          # keep the benchmark fast

    frames, gt = S.make_clip(bg, n_frames, cfg.synth, seed=seed,
                             flicker_pct=6.0, shake_px=0.8)
    return cfg, frames, gt


def mirror(frames, gt):
    """The same clip flipped left-right: every ember now flies the other way.

    The generator launches embers rightward, so without this row the benchmark
    cannot see a tracker that only follows one direction -- which is exactly
    the bug it missed until 2026-10-08. The two rows should match closely.
    """
    W = frames[0].shape[1]
    fl = [np.ascontiguousarray(f[:, ::-1]) for f in frames]
    g2 = [[{**g, "x": W - 1 - g["x"], "theta": np.pi - g["theta"]} for g in fr] for fr in gt]
    return fl, g2


def run(cfg, frames, gt, label, stabilize=True, edge_suppress=None, verbose=True):
    c = Config()
    c.detect.__dict__.update(cfg.detect.__dict__)
    c.track.__dict__.update(cfg.track.__dict__)
    c.detect.stabilize = stabilize
    if edge_suppress is not None:
        c.detect.edge_suppress = edge_suppress

    t0 = time.time()
    dets = D.detect_source(F.ArraySource(frames), c.detect)
    gtf = E.filter_gt(gt, min_L=c.detect.min_length, min_peak_srgb=25.0)

    raw = E.detection_metrics(dets, gtf, 6.0, gt_for_precision=gt)
    ratio = T.estimate_step_ratio(dets, c.track)
    acc = T.accept(T.link(dets, c.track, step_ratio=ratio), c.track)

    acc_by_frame = {}
    for tr in acc:
        for d in tr.dets:
            acc_by_frame.setdefault(d.frame, []).append(d)
    fin = E.detection_metrics(acc_by_frame, gtf, 6.0, gt_for_precision=gt)
    tm = E.track_metrics(acc, gtf, 6.0)
    secs = time.time() - t0

    if verbose:
        print(f"{label:30s} raw P={raw['precision']:.2f} R={raw['recall']:.2f}"
              f" ({raw['tp']+raw['fp']:5d} det) | after tracking P={fin['precision']:.2f}"
              f" R={fin['recall']:.2f} | tracks={len(acc):3d} recall={tm['track_recall']:.2f}"
              f" frag={tm['fragmentation']:.2f} idsw={tm['id_switches']}  [{secs:.0f}s]")
    return dict(label=label, raw=raw, final=fin, track=tm, ratio=ratio, secs=secs)


def channel_sweep(width=960, n_frames=45):
    """Where does the blue channel actually earn its keep?

    Answer: not on bright embers -- background subtraction already handles
    those, and grayscale matches it. Only at the faint end, which is where the
    ground-contact phase of saltation lives.
    """
    bg = cv2.imread(str(HERE / "sample_frame.png"))
    h = int(bg.shape[0] * width / bg.shape[1])
    bg = cv2.resize(bg, (width, h))

    print("\nchannel comparison by ember brightness:\n")
    print(f"  {'peak sRGB':<14}{'blue R':>9}{'gray R':>9}"
          f"{'blue trkR':>12}{'gray trkR':>12}")
    for peak, name in [((70, 255), "bright"), ((35, 90), "medium"), ((20, 55), "faint")]:
        cfg = Config()
        cfg.track.fps = 15.0
        cfg.detect.tophat_ksize = max(5, int(round(15 * width / 1920)) | 1)
        cfg.synth.n_particles_per_frame = (3, 10)
        cfg.synth.speed_px = (8.0, 40.0)
        cfg.synth.exposure_duty = 0.35
        cfg.synth.peak_srgb = peak
        cfg.synth.reencode_h264 = False
        frames, gt = S.make_clip(bg, n_frames, cfg.synth, seed=2,
                                 flicker_pct=6.0, shake_px=0.8)
        gtf = E.filter_gt(gt, min_L=cfg.detect.min_length,
                          min_peak_srgb=peak[0] * 0.9)
        row = {}
        for ch in ("blue", "gray"):
            c = Config()
            c.detect.__dict__.update(cfg.detect.__dict__)
            c.detect.channel = ch
            dets = D.detect_source(F.ArraySource(frames), c.detect)
            m = E.detection_metrics(dets, gtf, 6.0, gt_for_precision=gt)
            acc = T.accept(T.link(dets, c.track,
                                  step_ratio=T.estimate_step_ratio(dets, c.track)),
                           c.track)
            row[ch] = (m["recall"], E.track_metrics(acc, gtf, 6.0)["track_recall"])
        print(f"  {name+' '+str(peak):<14}{row['blue'][0]:>9.2f}{row['gray'][0]:>9.2f}"
              f"{row['blue'][1]:>12.2f}{row['gray'][1]:>12.2f}")
    print("\n  Blue and grayscale are equivalent on bright embers -- background")
    print("  subtraction already removes the orange ambient. The blue channel is")
    print("  the difference between working and not working on faint ones, which")
    print("  is the population that matters: an ember is dimmest while it is on")
    print("  the ground, and ground contact is the saltation event itself.")


def saltation(seeds=(1, 2, 3), n_frames=50, width=960, end_to_end=True):
    """Does a bouncing ember come back as ONE id? The question the tags cannot
    answer, asked where the answer is known.

    The simulator keeps a particle's id through every ground contact, so for a
    synthetic clip we know which pieces belong together. Two levels:

      RULES ONLY -- cut each true ember at its own contacts, as a perfect
        tracker would, and run the joiner on that. Nothing but the join rules
        can be blamed for what it misses, and `misses` says which rule.
      END TO END -- detect, track, then join, scored the way finding 11 did it:
        the same metric over tracks and then over trajectories, so the gain
        from joining is visible.

    What it cannot see: these embers bounce until they fade or leave frame and
    never come to rest, so a join onto something stationary (finding 16) cannot
    happen here.
    """
    print(f"\nsaltation identity -- rules only, on perfectly tracked pieces "
          f"({len(seeds)} seed(s))\n")
    tot = {k: 0 for k in ("true_joins", "made", "correct", "embers_bouncing",
                          "embers_whole", "trajectories", "mixed")}
    misses = {r: 0 for r in IC.MISS_REASONS}
    for seed in seeds:
        cfg, frames, gt = make_bench(width, n_frames, seed=seed)
        s = IC.score_rules(gt, scale=frames[0].shape[1] / 1920.0)
        for k in tot:
            tot[k] += s[k]
        for r, v in s["misses"].items():
            misses[r] += v
        print(f"  seed {seed}: {s['correct']:3d}/{s['true_joins']:3d} bounces rejoined "
              f"(recall {s['join_recall']:.2f}, precision {s['join_precision']:.2f}), "
              f"embers whole {s['embers_whole']}/{s['embers_bouncing']}, "
              f"mixed {s['mixed']}/{s['trajectories']}")
    rec = tot["correct"] / tot["true_joins"] if tot["true_joins"] else float("nan")
    pre = tot["correct"] / tot["made"] if tot["made"] else float("nan")
    whole = tot["embers_whole"] / tot["embers_bouncing"] if tot["embers_bouncing"] else float("nan")
    print(f"  TOTAL    {tot['correct']:3d}/{tot['true_joins']:3d} "
          f"(recall {rec:.2f}, precision {pre:.2f}), "
          f"embers whole {tot['embers_whole']}/{tot['embers_bouncing']} ({whole:.2f}), "
          f"mixed {tot['mixed']}/{tot['trajectories']}")
    print("  why the misses: "
          + ", ".join(f"{r} {v}" for r, v in misses.items() if v) or "  none")

    if not end_to_end:
        return dict(rules=dict(tot, join_recall=rec, join_precision=pre, misses=misses))

    print(f"\nsaltation identity -- end to end, detect then track then join "
          f"({len(seeds)} seed(s))\n")
    rows = []
    for seed in seeds:
        cfg, frames, gt = make_bench(width, n_frames, seed=seed)
        c = Config()
        c.detect.__dict__.update(cfg.detect.__dict__)
        c.track.__dict__.update(cfg.track.__dict__)
        dets = D.detect_source(F.ArraySource(frames), c.detect)
        gtf = E.filter_gt(gt, min_L=c.detect.min_length, min_peak_srgb=25.0)
        acc = T.accept(T.link(dets, c.track, step_ratio=T.estimate_step_ratio(dets, c.track)),
                       c.track)
        scale = frames[0].shape[1] / 1920.0
        trows, traj_of = TJ.build(acc, None, TJ.TrajConfig(), scale=scale)
        by_id = {t.id: t for t in acc}
        joined = [T.Track(r["trajectory_id"],
                          sorted((d for i in str(r["track_ids"]).split()
                                  for d in by_id[int(i)].dets), key=lambda d: d.frame))
                  for r in trows]
        a, b = E.track_metrics(acc, gtf, 6.0), E.track_metrics(joined, gtf, 6.0)
        rows.append((a, b))
        print(f"  seed {seed}: as tracks       recall {a['track_recall']:.2f} "
              f"frag {a['fragmentation']:.2f} idsw {a['id_switches']} ({a['pred_tracks']} of them)")
        print(f"          as trajectories  recall {b['track_recall']:.2f} "
              f"frag {b['fragmentation']:.2f} idsw {b['id_switches']} ({b['pred_tracks']} of them)")
    mean = lambda k, i: float(np.mean([r[i][k] for r in rows]))  # noqa: E731
    print(f"  TOTAL   as tracks       recall {mean('track_recall', 0):.2f} "
          f"frag {mean('fragmentation', 0):.2f}")
    print(f"          as trajectories  recall {mean('track_recall', 1):.2f} "
          f"frag {mean('fragmentation', 1):.2f}")
    print("\nWhat to read from this:")
    print("  * join PRECISION near 1.0 means the joins it makes are right; the")
    print("    number to worry about is recall -- bounces it never joined, which")
    print("    leave one ember split across several ids.")
    print("  * 'why the misses' is the actionable line. A rule dominating it is")
    print("    the rule to change, and these embers bounce shallow on purpose.")
    print("  * fragmentation should FALL from tracks to trajectories: that is the")
    print("    joining doing its job. Recall should rise and idsw should not.")
    return dict(rules=dict(tot, join_recall=rec, join_precision=pre, misses=misses),
                end_to_end=rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ablate", action="store_true")
    ap.add_argument("--channels", action="store_true")
    ap.add_argument("--saltation", action="store_true",
                    help="identity through bounces: does one ember stay one id?")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--frames", type=int, default=50)
    ap.add_argument("--width", type=int, default=960)
    args = ap.parse_args()

    if args.saltation:
        return saltation(tuple(range(1, args.seeds + 1)), args.frames, args.width)

    cfg, frames, gt = make_bench(args.width, args.frames)
    n_gt = sum(len(g) for g in gt)
    n_det = sum(len(g) for g in E.filter_gt(gt, min_L=cfg.detect.min_length,
                                            min_peak_srgb=25.0))
    print(f"benchmark clip: {len(frames)} frames at {frames[0].shape[1]}x{frames[0].shape[0]}, "
          f"{n_gt} ground-truth streaks ({n_det} above the detectability floor)\n")

    res = [run(cfg, frames, gt, "shipped defaults"),
           run(cfg, *mirror(frames, gt), "mirrored: embers fly left")]

    if args.ablate:
        print("\nablation -- each row removes one thing:\n")
        run(cfg, frames, gt, "  no stabilisation", stabilize=False)
        run(cfg, frames, gt, "  no edge suppression", edge_suppress=0.0)
        run(cfg, frames, gt, "  neither", stabilize=False, edge_suppress=0.0)

        c2 = Config()
        c2.detect.__dict__.update(cfg.detect.__dict__)
        c2.track.__dict__.update(cfg.track.__dict__)
        c2.detect.channel = "gray"
        run(c2, frames, gt, "  grayscale not blue")

    if args.channels:
        channel_sweep(args.width)

    print("\nWhat to read from this:")
    print("  * precision after tracking should be ~1.0 -- the acceptance rule is")
    print("    what makes auto-labels trustworthy, and it is doing its job.")
    print("  * raw recall > final recall by design: requiring 3 coherent frames")
    print("    costs detections and buys precision. The learned model recovers")
    print("    that recall, which is the reason to train one at all.")
    print("  * id_switches should be 0. Anything above ~2 means the step_ratio")
    print("    estimate is off; check its sharpness or measure the exposure.")
    print("  * the mirrored row should match the first: a tracker that prefers one")
    print("    direction of travel loses every ember going the other way.")
    return res


if __name__ == "__main__":
    main()
