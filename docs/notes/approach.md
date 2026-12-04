# Firebrand detection — approach notes

> Moved here on 2026-11-05 from the claude.ai project "Firebrands", where it was
> kept during the first two months of work. This copy is the one to keep
> current: add a numbered finding for each change that alters the plan, with
> what was measured and how it was verified.

Full write-up with figures and code sketches:
https://claude.ai/code/artifact/272369a6-4198-4048-9a56-6901ef3af3db

Working code: `firebrand-kit` (GitHub repo; runs on Cloud Batch — see
`docs/notes/batch-workflow.md`). Run `python tests/benchmark.py --ablate --channels`
to reproduce the benchmark numbers below.

Context: preliminary CV model to tag firebrands in 10–60 s training clips.
Prior attempt (OpenCV auto-label → YOLO) underperformed. **Single camera view
confirmed — no overlapping siblings, so no triangulation.** Clips are 3840×2160
at 24 fps (clip5 checked).

## Core reframing

A firebrand is defined by its **motion**, not its appearance. In a single frame
a 7 px glowing ember and a 7 px paver joint are the same object. Detection must
be temporal (track-before-detect), and the tracker itself becomes the label
source: a candidate is accepted only if it joins a ≥3-frame track with smooth
heading and consistent brightness.

## Benchmark results (implemented and measured)

50 frames of synthetic firebrands composited additively in linear light onto a
real frame from the camera, with 6% flicker and 0.8 px camera shake. Since
2026-10-08 the benchmark also runs the same clip mirrored left-right (every
ember flies the other way); the two rows must match.

| Configuration | Result |
|---|---|
| **Shipped defaults (2026-10-08)** | **P = 1.00**, raw recall 0.74. After tracking: P = 1.00, recall 0.72; track recall 0.69, fragmentation 1.22, 2 ID switches. **Mirrored: identical.** |
| Defaults 2026-09-28 → 10-07 | After tracking P = 1.00, recall 0.70; track recall 0.62. **Mirrored: 0 tracks** (finding 5) |
| Defaults before 2026-09-28 | P = 1.00, raw 0.74 → 0.45 after tracking; track recall 0.54, frag 1.14, 0 ID switches |
| No stabilisation | P = 0.08 raw (2876 det); after tracking P 0.17 (0.19 with the old one-ended linker) |
| No edge suppression | P = 0.17 raw (1413 det) |
| Neither | P = 0.06 (4114 det) — this is the v1 failure mode reproduced |

Precision 1.00 is the number that matters: it makes auto-labels safe to train on.
The synthetic generator only launches embers rightward (heading −40°…85°) and
at 3–10 embers per frame, so the benchmark neither tested direction (until the
mirrored row) nor dense showers (still untested — see finding 5).

## Findings that changed the plan

**1. Stabilisation is essential and was missing from the first draft.**
The camera is house-mounted in a wind event. A *sub-pixel* tremor breaks
rolling-median subtraction — a moving high-contrast edge reappears in the
residual as a bright elongated streak-shaped object, present in every frame.
Fix: `cv2.phaseCorrelate` sub-pixel translation alignment (translation only —
rotation estimation is unstable on smoke-filled frames), plus a per-pixel
threshold surcharge proportional to |∇background| (`edge_suppress`), since
misalignment residual scales with scene gradient and firebrands don't care where
scene edges are. (clip5 measured shift is only ~0.07 px, so detections drawn on
raw frames are not offset.)

**2. The blue-channel advantage is narrower than first stated — and more
important than it looked.** Single-frame separability (red 3.6σ, gray 9.0σ,
blue 19.7σ) is largely redundant once background subtraction works:

| ember brightness | blue recall | gray recall | blue trkR | gray trkR |
|---|---|---|---|---|
| bright (70–255) | 0.73 | 0.72 | 0.42 | 0.42 |
| medium (35–90) | 0.80 | 0.51 | 0.60 | 0.40 |
| faint (20–55) | 0.71 | **0.19** | 0.64 | **0.00** |

Blue buys nothing on bright embers, and is the difference between working and
not working on faint ones. That is the population that matters: **an ember is
dimmest while it is on the ground losing heat, and ground contact is the
saltation event.** Keep blue.

**3. (2026-09-28) On real footage the tracker, not the detector, was losing the
bright firebrands.** Symptom: first model's tags had no false positives but
missed many firebrands. Measured on 40 frames of clip5 (4K): 181 tracks
accepted vs 311 coherent tracks (3–16 frames) rejected — 193 by the brightness
ratio (in the dense ember storm the linker hops from a bright firebrand onto an
adjacent faint streak, and one bad link discarded the whole firebrand), 118 by
heading (106 of them one bend of 27–31°). Rejected tracks held the bright, wide
embers (peak p90 112 vs 51; width p90 15 vs 8 px). Consequence: the generator,
fitted to accepted tracks, capped synthetic brightness at ~80, so the model never
learned bright firebrands. Pixel limits (max length/area/step) were also tuned at
1080p (minor: 0.4% of candidates). Fixes: cut tracks at the bad link and judge
pieces (`track.split_bad_links`), heading 35°, whole-track brightness ratio 10,
frame-to-frame jump 5 as the cut rule, pixel limits scaled by width/1920,
generator brightness upper bound from every coherent track in the footage,
psf width scaled. clip5 classical accepted tracks 181 → 421; added tracks looked
like embers on contact sheets. Also fixed: `work/config.json` from an old tiles
run had been silently overriding new detect/track defaults. Diagnostic added:
tag overlay draws model detections the tracker dropped in yellow
(`candidates.csv`) — yellow on a miss = tracker, nothing = model/threshold.
(User committed these 2026-10-01 and retrained.)

**4. (2026-10-02) After retraining, the model tagged texture whenever a clip
went quiet.** Cause: the model had never seen a scene with nothing in it.
Every synthetic frame had 2–14 embers, and the backgrounds were the first 12
frames of only the first ~4 clips alphabetically (40-frame cap) — mid-storm
frames full of real embers labelled "not a firebrand" — concatenated so the
scene jumped between clips every 12 frames (whole-scene residual junk for
~half a median window after each jump). Fixes: `work/negatives.txt` lists
user-confirmed firebrand-free frame ranges; the tiles stage adds real all-zero
tiles from them (25% of the set, `--neg-frac`) and uses them as clean synthetic
backgrounds (half the chunks); backgrounds now come from every clip, one clip
per chunk, played ping-pong so they never jump; the eval stage counts false
tracks per 100 firebrand-free frames at every threshold and picks the best-F1
threshold under `--max-empty-fp` (1.0); tag has `--min-track-conf`
(hysteresis: keep a track only if one detection reaches that probability) as a
no-retrain stopgap. `suggest_negatives.py` proposes ≥2 s stretches with no
classical track (with video times; flags model tracks inside them) for the user
to confirm by watching. Rule: never list a frame containing even a faint real
ember — that teaches faint embers are background.

**5. (2026-10-08) The linker could not follow an ember flying left — and in
dense showers tracks hop between embers.** With one detection, `Track.predict`
extrapolates along the streak (step = L × step_ratio), but a streak's angle is
defined mod π and the code tried only the +θ end. minAreaRect θ lies in
[−90°, 90°), so +θ always pointed right: a left-flying ember never got its first
link and every detection became a rejected 1-frame track. This also applied to the model's
tags (same linker). Benchmark mirrored: track recall 0.00 → 0.69 after the fix
(right-moving 0.62 → 0.69 too). clip5, 50 frames, same detections: 589 → 657
accepted tracks, left-moving 9 → 419 (64% of the scene's embers fly left),
ballistic residual median 2.16 → 1.44 px, 1-frame leftovers 1090 → 569. Fix:
both ends are candidates; the linker takes the nearer. No retrain needed
(training flips/rotates tiles, so the model sees all directions); re-tag.
Cost: in clutter (benchmark without stabilisation) ~12–15% more noise tracks;
shipped settings keep P = 1.00; the eval empty-frame threshold absorbs it at
the next train.
**Still open:** drawing a track's boxes on the max of its frames showed many of
the old linker's rightward clip5 tracks chaining from ember to ember across the
shower (steps ≈ 5.8 × L vs the calibrated 4.9; worse axis alignment). They passed
every acceptance rule because shower neighbours fly parallel at similar speeds.
In a random sample of the *new* tracks, about half still hop. **Contact sheets
cannot reveal this** — each crop is a real ember. Proposed next fix: gate every
link on streak geometry (displacement along both streaks' axes, |step| ≈
step_ratio × L), plus a path view (max-projection with boxes) in the review
sheets, plus a dense synthetic benchmark to measure it. Also seen: on a busy
frame the 6σ threshold (≈7 on residual where bright streaks peak at 100–200)
makes bright embers' blobs fat (W 14–32 px) and merges neighbours, which feeds
both the hopping and loose boxes on the classical side.

**6. (2026-10-08) Boxes follow the streak.** Overlay and YOLO labels used to be
upright squares of side max(L, 6) + pad, ignoring θ and W (median 3.2× the area
of the streak's own box on real clip5 detections, 4.4× on synthetic). Now
`detect.box_points` gives the minAreaRect box (L + 1 + 2·pad along θ, W + 1 +
2·pad across; +1 because minAreaRect measures between pixel centres). Overlay
draws it 4 px clear so the box never hides the ember; tag writes `labels/`
(tightest upright YOLO box, 2 px pad) and `labels_obb/` (YOLO OBB corners). For
analysis use x, y, L, W, θ from detections.csv directly. Model detections fit
tightest (trained target is a 2 px line); classical boxes on bright embers are
looser (finding 5, fat blobs).

**7. (2026-10-22) A long firebrand-free video needs sampling, a held-out
split and a check — the first negatives code used it badly.** User has a
30-min video with many firebrand-free stretches. The 10-02 code would have
taken the first 600 listed frames (~25 s of a 30-min file), decoded from frame 0
for every range (quadratic on a long file), and measured "false tracks per 100
empty frames" on the first 200 of those same training frames (optimistic →
threshold too low). Rewritten in `firebrand/negatives.py`:
- negatives.txt accepts **times** (`m:ss`, `h:mm:ss`; 0.25 s trimmed off each
  end of a time range) as well as frames; long videos go in **`negclips/`**,
  which detect/tag never read (`--neg-clips`; 03 uploads it; Batch passes
  /mnt/disks/share/negclips).
- Listed footage → 32-frame blocks on the clip's own frame grid; **every 4th
  block held out** for eval (role fixed by position, so tiles and eval always
  agree and editing negatives.txt never reshuffles). Train takes the middle 16
  frames of blocks in **van der Corput order** (any prefix spread over the
  whole footage): defaults 640 train frames (40 moments), 320 eval frames.
- **Seek** with `CAP_PROP_POS_FRAMES` (exact on this camera's HEVC, keyframe
  every ~2 s: clip5 and a 3-min test file, 45/45 random seeks, ~0.04 s each;
  falls back to grab-forward if the reported position disagrees).
- **Classical check per block**: detect + link + accept on the block; any track
  → block dropped and logged with video time. Test video (4 min, synthetic
  embers only in 2:00–2:20): all 11 train blocks inside dropped, the 6 around
  kept, no false drops on the quiet part; dense real clip5 block dropped.
- **Hard negatives**: with a previous best.pt and a GPU, the model runs on every
  4th kept frame and tiles are cut where it fires (≥ `--mine-thresh` 0.3), up
  to half of the real negatives; log reports "fired on N of M frames".
- Clean synthetic backgrounds now come from checked blocks spread over the
  footage, loaded lazily (were the first ranges, held in RAM).
- Train blocks read in worker processes (spawn; falls back to serial if
  workers fail); eval reads serially. Cost ~2–4 s CPU per 4K frame (median
  ~1.0 s + edge map ~0.6 s on 2 vCPU) → defaults add ~20–40 min to a train job
  on g2-standard-4.
- Seeked stacks equal whole-clip stacks except for the stabiliser's reference
  frame (identical with stabilisation off) — same as the old code.
- Verified with a torch stand-in (no torch in the dev container): tiles stage
  end to end with 2 workers, hard-negative path, eval stage. `tests/test_negatives.py`
  covers parsing, split disjointness/stability, spread.

**8. (2026-10-23) The model had never trained on a real firebrand — and was
taught real ones as background.** User asked how to use the tagged clips to tag
more firebrands. Found: verified tracks only tuned the generator; all positives
were synthetic; and half the synthetic scenes were painted on clip frames full
of unlabelled real embers labelled 0 (directly against recall). Added
`--real-positives` (`firebrand/reallabels.py`):
- Labels = verified classical tracks (minus clips reject.txt) + model tag
  tracks with max prob ≥ `--real-min-conf` 0.8, minus `work/tags/<clip>/reject.txt`
  (from evaluate_tags model-only review). Same ember in both (≤ 5·px_scale px) →
  model's thinner fit; W > 6·px_scale → not a label. Target = 2 px line along
  the core, length L − W (measured streak = core + blur), like synth.gt_masks.
- **Unlabelled embers removed from the labelled (centre) frame, per pixel:**
  keep each label's box + 4 px; zero every core ≥ 2 px above median + 4.5σ
  outside those boxes, with its glow (> 3σ within 4 px). Per-blob judging failed
  on clip5: at 3σ (and even 4.5σ) a bright ember's glow merges with neighbouring
  labelled streaks (a 746 px region) and was kept whole. Per-pixel: bright
  pixels outside labels 1398 → 14 in a busy clip5 tile, labelled streaks
  untouched, 95% of faint grain unchanged (removing all specks would teach
  "any speck left is an ember"). clip5 is dense: ~1400 blobs > 3σ per 4K frame
  vs 33–50 labels.
- Held-out: every 4th 32-frame block (`negatives.is_heldout`, shared with the
  negatives split) never trained on; `evaluate_tags.py --heldout` scores only
  those → fair before/after (writes summary_heldout.csv).
- Mix: `--real-frac` 0.3 of the set, `--real-frames` 640 (~20–30 min extra).
- Tag stage now moves an old tags reject.txt aside (IDs renumber); a review
  older than tags/done.json is ignored; 03 uploads tags reject.txt.
- Also (default): with ≥ 4 checked firebrand-free runs, synthetic embers are
  painted only on those (up to 8), not on clip frames.
- Verified torch-free: tiles stage on clip5 + fake tags (264 real tiles, 2475
  labelled embers), held-out scoring on shifted frames, tests/test_reallabels.py.
  Not verified: effect on the real model (needs a Batch train run).
- Risk: confirmation bias — unreviewed model false positives become positives.
  Guard: review model-only sheets; or `--real-min-conf 0.9`. Helps "no box"
  misses only; yellow-box misses are the tracker.

**9. (2026-11-06) Raising recall: merged blobs, 2-frame embers, resting embers.**
User: false positives are rare but most firebrands (>80%) go untagged. Measured
locally with a numpy copy of the U-Net (model from 2026-10-23), on a 40-frame
window of the top band (y 0-768), clip5 frames 80-119 and clip9 140-179:
- The threshold is not the limit. Without splitting, 0.8 / 0.5 / 0.2 gave 854 /
  824 / 828 tracks on clip5. The losses are later: merged blobs, and pieces too
  short to accept.
- **Core splitting** (`detect.split_frac` 0.5, `detect.split_cores`): each blob is
  re-thresholded at half its own peak. The model's map saturates, so `infer` uses
  the centre residual for this. clip5 tracks 854 -> 1016, detections per frame
  185 -> 245, and the step ratio goes 0.87 -> 1.01.
- **Pair acceptance** (`track.pair_ok`, tag and eval only): a 2-detection track
  passes if both streaks are elongated, lie along the step, and the step fits
  step_ratio x length. clip5 +184 tracks, clip9 +53. Off for the classical
  detector, whose tracks are training labels.
- **Resting embers** (`firebrand/resting.py`, `resting.csv`): landed embers fade
  into the rolling median, so the model cannot see them. Compared against a scene
  reference (second smallest of the clips' medians). 1,626 candidates over the 10
  clips. Not tracks and not used for training.
- **Chance control.** Giving every frame its own random shift (250-600 px) kills
  all real motion; what is still accepted is chance. clip5: 16-19 pairs (of 184)
  and 107-161 tracks of 3+ (of 1015); detections in tracks 68% -> 4-6%. clip9
  (66 detections per frame against clip5's 247): 3-4 pairs (of 53) and 9-15 tracks
  of 3+ (of 254); 58% -> 1-2%. These are upper bounds, since real tracks use up
  detections chance would otherwise get. So up to ~10-15% of clip5's tracks may be
  chance alignments, ~5% on quieter clip9: a dense-shower cost of the existing
  acceptance rule, not of pairs. Shifting only odd frames is
  NOT a valid control: the linker's frame gap links even to even, and 3+ tracks
  stayed ~1000.
- Eye review. Pairs: ~20 of 24 on clip5 sit on real streaks, 3-4 doubtful.
  Resting: ~25 of 30 unique spots and ~17 of 30 spots repeated in other clips look
  real; the false ones are wall edges, foliage, cracks and puddle rims. Repeat
  counting would throw out real embers (they land in the same places), so the
  filter is scene strength instead: `max_scene` 20 within 8 px kept 38 of 40 real
  and 8 of 15 false, on those tiles. A small sample; 20 is a sensible value, not
  a tuned one.
- Eval now picks the lowest threshold within `--max-empty-fp` on firebrand-free
  footage, not best F1: the sweep paints on frames with real unlabelled embers,
  so F1 counted real finds as errors and always chose 0.8.
- **Mask v2** (`masks/left_front_v2.json`; the original stays as `left_front.json`).
  Classical tracks with no mask, top-left 2100x1200, 60 frames each of 5 ember
  clips and 4 stretches of the firebrand-free video. False tracks sat on the trees,
  car and house; lawn, walk and hedge were nearly silent. Reopened those, plus the
  top strip past the house, and closed the roof above it. Open frame 77.5% -> 80.8%.
  In that area: ember-clip tracks 3142 -> 3559 (443 reopened, 26 closed); tracks on
  empty video 137 -> 20 (7 of them in the reopened part, 240 frames). Classical
  tracks, not the model's; the eval stage's empty-footage count is the check on it.
- **Measured on Batch, 2026-11-06** (job fb-tag-20261106-075357, 10-23 model, mask
  v2, threshold 0.8, 2.34 h). 91,049 tracks and 1,837 resting embers, against 1,339
  tracks from the old tags and 44,515 classical. `evaluate_tags.py --heldout` recall
  vs verified tracks: **0.005 -> 0.443** at 5 px, 0.008 -> 0.634 at 15 px. Core
  splitting moves centres, so 5 px understates it.
- **Part of the verified set is leaves.** 72% of clip11's and 45% of clip8's verified
  detections lie in y<80, x 250-1100: sunlit canopy above the mask's top edge
  (seen on a crop), 5,857 tracks over the 10 clips. Leaving out tracks mostly in that
  strip: recall 0.509 at 5 px, 0.727 at 15 px; clip11 0.17 -> 0.62. Those tracks
  are also --real-positives labels, so they should go before the next train.
- Verified held-out detections, within max(15 px, L/2 + 5): 61% tagged, 14% seen and
  dropped by the tracker, 25% never seen (faint: median peak ~15 vs ~50, L ~5 vs ~12).
- **Mask v3 and labels** (`masks/left_front_v3.json` = v2 + the canopy strip). Real
  labels and the generator's fit now drop anything outside the mask
  (`reallabels.in_roi`), so a retrain does not need reject.txt edited or detect
  re-run. Outside v3: 18,803 of 177,260 verified detections (clip11 70%, clip8 44%),
  3,857 of 544,587 model ones. evaluate_tags still scores against all verified
  tracks, leaves included: compare like with like (work/mask_review/nocanopy.py).
- **The firebrand-free check was too strict.** First real use of D01 (train job
  fb-train-20261106-190123): 13 of 15 runs dropped, 55 frames left, because one
  accepted track dropped a run. Looked at one (frames 32-63): lit foliage swaying
  top right (x 3300-3900, y < 200), hedge leaves, a lawn speck with step 0. No
  embers. `moving_tracks` now needs >= 6 detections and >= 30 px (at 1920 wide) of
  travel. Same blocks locally: 13 of 13 empty pass with 0 tracks; clip5, clip9 and
  clip10 blocks still flagged, 206 / 33 / 575 tracks. In the same log the 10-23 model
  fired on 13 of 14 empty frames at the mining threshold 0.3: its false-alarm
  rate is unmeasured, not known to be low.
- **Tiles ran out of memory once negatives worked.** fb-train-20261106-203308: 428
  negative frames, 0 of 15 runs dropped, then exit -9 just after `synth 300/300`,
  in the join. Masks were float32 until saved, and every join doubled them. Array
  flow replayed at quarter scale for ~19k tiles: peak 16.3 GB on a 15.6 GB VM. Masks
  now stay uint8 from each chunk to the file and `dataset.concat_free` frees as it
  joins: 8.5 GB, before torch and workers (not measured). Saved tiles byte-identical
  (tests/test_tiles.py). Real masks are float 0..1, so `.astype(Y.dtype)` would have
  zeroed them against uint8 Y: use `to_mask8`.
- **First train with negatives** (fb-train-20261106-235436, 66 min, model backed up at
  runs/streak_20261107). 17,908 tiles: 11,301 synthetic, 3,705 real, 2,902 negative
  (334 hard). Pixel val F1 0.52 -> 0.66. Held-out empty footage, 154 frames, none
  dropped: 16.9 false tracks per 100 frames at 0.8, 21-40 below it, so nothing meets
  `--max-empty-fp` 1.0 and eval falls back to 0.8. Counts are small (26 tracks at
  0.8) and not monotonic in threshold. Where they fall is not measured. Against
  the 10-23 model's ~1,700 tracks per 100 frames in the clips (704 on the quietest)
  that is ~1-2.4%, if the empty video's rate carries over. Synthetic P fell to
  0.12 (classical 0.59), but that sweep paints on clip frames with real unlabelled
  embers, so it cannot separate false alarms from finds.
- **Retrained model vs 10-23** (tag job fb-tag-20261107-065540, mask v3, 2.27 h).
  82,964 tracks (10-23: 91,049); 8,571 lost, 3,786 gained, matched at 15 px.
  Held-out recall vs verified, 10-23 -> new: 0.443 -> 0.434 at 5 px, 0.634 -> 0.619
  at 15 px; without canopy tracks 0.509 -> 0.499 and 0.727 -> 0.713. So retraining
  did NOT raise recall. By eye on 32 lost tracks: clip5 ~12-13 of 16 real, clip8
  about half false (crack, shadow edge, sunlit leaves).
  False tracks on held-out empty footage at 0.8, both models, same 29 frames (numpy
  copy of the net, tag's rules incl. pairs): 10-23 **69** per 100 frames (20 tracks,
  13.6 detections per frame), new **13.8** (4 tracks, 2.9). At 0.5: 110 vs 13.8. New
  model's 13.8 fits the eval's 16.9 on all 154 frames, which supports the method.
  Small counts, 29 of 40 planned frames (work/compare/). So ~5x fewer false alarms
  for ~1 point of recall: keep the new model. Its false tracks cluster near the hedge
  (x 640-1280, y 540-1080) and top right (x 3200+, y < 540).
- Model-only tracks: 22,066 held out. Sheets from clip5 (2 of 36 looked at) show
  real embers, no texture, but some long tracks change streak angle between crops,
  i.e. hop (finding 5). Precision on quiet footage still unmeasured: the eval stage's
  empty-footage count needs the next train.
- Tag cost: `np.where(lab == i)` scanned the whole frame per blob. 1579 s -> 471 s
  on clip10 with `blob_pixels`, output identical.
- evaluate_tags --heldout had two bugs, both fixed: it crashed on a clip with no
  tags (df[[]] selects columns), and it read only the first `count` frames, which
  left sheets blank.

**10. (2026-11-07) Recall from the tracker; a dead end; a better yardstick.**
User: keep raising recall. All measured locally on stored model detections
(tags + candidates of the 11-07 model), held-out frames, verified tracks minus the
canopy strip; harness work/tracker/ (retrack.py, cover.py, chance.py).
- **The yardstick.** evaluate_tags matches centres within 5 or 15 px. A box that
  covers a whole streak, where the classical detector boxed one dash of it, counts
  as a miss. So also scored: a verified detection is found if it lies inside a tag's
  oriented box (pad 4 px); a track if half its detections are.
- **The verified set is not clean.** Besides the canopy strip (finding 9), clip4's
  "never seen" verified tracks are largely a person walking through the frame. Of
  what the model never sees, the real part is very faint, long, thin streaks.
- **Matched line filter: dead end.** Residual summed along 16 orientations minus the
  sides, with or without a temporal median of the response: at every threshold it
  adds as many or more tracks on empty footage as on ember clips (k=14: 295 vs 170
  per 100 frames on clip9; k=20: 25 vs 12). It finds scene lines and noise.
- **Tracker options** (baseline -> chosen): verified tracks covered 59.3% -> 64.7%,
  detections covered 55.2% -> 59.6%, false tracks on empty footage 6.9 -> 3.4 per 100
  frames (29 frames), tracks -31% (one streak's pieces no longer count twice).
  `merge_collinear` (pieces of one streak -> one detection), `max_gap` 4, `stitch`.
  Gap 6 adds ~1 point; kept at 4 because the synthetic benchmark is too sparse to
  show hopping (0 ID switches at every gap 2-6, mirrored equal).
- **Chance control, done right.** Shift frame k by a cumulative 1000-1500 px x k in
  one direction: nothing real can link. Independent per-frame shifts leak (two
  neighbours get similar shifts), and so do 300-600 px steps (the inflated step
  ratio reaches ~370 px). Chance tracks as % of real, clip5 / clip4, 4 seeds: baseline
  5.3 / 7.0; merge 4.1 / 6.0; gap 4 5.5 / 6.9; stitch 6.5 / 7.7; looser pairs (step
  tol 2, 30 deg, L/W 1.5) **10.1 / 13.0**; chosen set 5.2 / 6.5. Looser pairs dropped
  (+0.5 point coverage, double chance).
- Speed: `link` builds its cost matrix as one array (was a double loop) and `stitch`
  looks only at tracks starting 1..4 frames after an end (was all of them). Both
  proven identical to the old code (tests/test_track.py). Whole clip4 (212k
  detections): 60 s with the tag settings, 42 s classic; classic reproduces the tag
  job's 24,346 tracks exactly.
- Tag and eval share `track.track_detections` with `run_all.tag_tracker`;
  `--classic-tracker` restores the old settings. Classical detect is unchanged.
- Not measured yet: the change on a fresh tag job (overlays, all frames). Expect
  fewer, longer tracks, and boxes that span whole streaks.

**11. (2026-11-07) Trajectories: one ember across its hops and to where it lands.**
User: the end goal is each firebrand's trajectory. Tracks already carry IDs, but the
tracker cuts a track at every sharp turn, so a bounce = two tracks, and a landed
ember drops out of the tracks into resting.csv. `firebrand/trajectory.py` joins
them; `trajectories.py` runs it on existing tags; the tag stage writes it too
(trajectories.csv, trajectory_id on every detection).
- Rule: track A ends going down, track B starts going up 1-2 frames later, within
  what the speeds allow + 6 px (at 1920 wide), same horizontal direction (flip <= 10%
  of speed), B no faster than 1.1x A; each a real vertical move (>= 20% of speed).
  A trajectory ending within 8 px of a resting ember that first shows up to 36
  frames later landed there.
- Synthetic saltation (benchmark generator, exact ids through bounces, 3 seeds each):
  bouncing embers kept in one piece (>= 80% of their detections) sparse 29/66 as tracks
  -> 52/66 as trajectories, dense (15-30 per frame) 72/203 -> 115/203. Wrong groups
  (< 80% one ember) sparse 1/122 -> 1/93, dense 4.0% -> 6.4%: joining adds ~2.4 points
  of mixing in dense showers. Looser rules (3-frame gap, 10 px, speed 1.3) kept no more
  and mixed 9.2%.
- The vertical rule matters on real footage: without it, near-level embers that wobble
  a pixel were "bouncing" (clip5 144 hop trajectories -> 58). Path views (max over the
  frames, boxes, contacts) in work/tags/<clip>/paths/ with --views N.
- Real tags (11-07 model, previous tracker): clip5 58 trajectories with hops (59
  contacts), 76 ending at a resting ember; clip2 315 (329), 168; clip9 35 (37), 2.
- **Tag job with the new tracker** (fb-tag-20261107-222905, 1.96 h): 50,854 tracks (was
  82,964). Box coverage of verified held-out tracks (no canopy) 61.7% -> 66.3%,
  detections 56.6% -> 60.5%, confirming finding 10 (+5.4 on held-out blocks). Centre
  recall falls (0.434 -> 0.382 at 5 px) because merged boxes centre on the whole streak.
- On those tags: 49,474 trajectories, 1,352 with a hop (1,380 contacts), 1,173 ending
  at a resting ember.
- **Crowding** (`trajectory.crowding`, a column of trajectories.csv): mean number of
  other trajectories' detections within 50 px (at 1920 wide) per frame. Path views of
  clip7 hop trajectories: the 3 least crowded (0.0) are each one smooth ember path;
  the 3 most crowded (18-21) jump between streaks of a shower. Synthetic scenes are too
  sparse to calibrate it (none above 2; mixing 5% even at 0), so it is a descriptive
  filter, not a validated one. Hop trajectories with crowding <= 2: 256; <= 5: 617.
  Use those for saltation statistics until identity in showers is solved.
- Not done: contacts in metres (paver homography), hop length and apex per hop, joining
  a hop across a gap of more than 2 frames, a calibrated crowding cut.

**12. (2026-11-08) Pixels to metres: lens and ground plane from the pavers.**
User: continue with metres; slab size unknown, "use a typical size" (60 x 120 cm,
provisional). `firebrand/calibration.py` + `calib/left_front.json`; derivation in
`calib/derivation/` (README there lists every hand decision).
- Lens: one-parameter division model, centre fixed at the image centre, k = -0.446
  (barrel). Plumb lines = 18 traced row joints: 0.81 px rms straight (6.78 px raw).
  Not fitted on, but straight after: kerbs, street edge, door frame, trench drain.
  A line-detector score over k failed first (flat in smoke); drain-edge traces hop.
- Ground plane: homography from 7 row joints (y = 0.6 j) and 11 cross joints (both ends
  same x): row joints within 1-4 mm; cross joints on a half-offset 1.2 m lattice to
  0.6 cm rms (max 1.3 cm; coherence 0.999 -- the running bond is confirmed by the data).
- NOT determined by the image: absolute size and the slab's aspect. Row spacing and
  right angles are; any stretch along the rows fits equally. Both from the assumption.
- Check against the street (outside the fit): kerb to kerb 5.2 m perpendicular
  (6.0 m down a column). Kerbs come out straight and parallel on a top-down render,
  so the plane holds in shape, but 5.2 m is narrow: slabs bigger than assumed, or the
  street tilts away from the driveway plane, or both. Most contacts are on the street.
- First fit was a mirror image (det of the image->ground Jacobian +1; a map needs -1
  because image y points down). Fixed; test added. Distances were never affected.
- Trajectories get contacts_m, hops_m (consecutive ground points: contacts, then the
  resting ember), landed_x_m/y_m, ground_supported (all points over the driveway);
  resting.csv gets x_m, y_m. 1,380 contacts, 169 over the driveway. 96 trajectories
  with a measurable hop (two ground points); median hop ~0.7 m (provisional scale).
- Next: one measured length (slab, or street width from an aerial view) fixes the
  scale; a second camera or a known height would be needed for apex heights.

**13. (2026-11-15) Whole paths on the overlay video.**
User: once a firebrand is tagged and has an ID, its earlier positions should stay on
screen and be joined into one continuous line, over the whole clip. (Tracking itself
is to be finished later; this draws whatever IDs the tags carry.)
`firebrand/pathoverlay.py`; `path_overlay.py` renders it from tags already made (no
GPU); `--overlay-paths` on a detect or tag job draws it into that job's overlay.mp4.
- One ember = one trajectory_id where the tags have them (the line runs on through
  each bounce), else one track_id. Line through the detection centres in frame order,
  a dot per frame, 12 repeating colours, the ID beside the box.
- A position joins the line one frame later: on the frame an ember is detected in,
  its line stops at the edge of its box, so the overlay still never covers the
  firebrand in view (finding 6's rule).
- Paths stay to the end of the clip by default; `--linger N` removes a path N frames
  after its ember was last seen. Default paths are kept on one layer that is only
  added to, so the cost per frame does not grow with the number of finished paths.
- Checked: tests/test_pathoverlay.py (12 checks, no footage: the frame-1 position is
  there on frame 2 and joined, a bounce is one path, linger, part of a clip, the tool
  end to end, and run_all's tag overlay writer with a stand-in for the model's
  tracks). On real footage, classical detect on clip5 frames 0-59 (1,374 tracks,
  6,634 positions, 4K): the tool's video is identical to the detect stage's with
  `--overlay-paths`; 60 frames in 10 s on a laptop; 12 MB for those 2.5 s.
  The whole unit suite and `tests/benchmark.py` (mirrored row = shipped defaults) pass
  with this change on Windows (Python 3.14) and in Cloud Shell (Python 3.12, in a
  scratch copy under `/tmp`).
  On the model's tags (clip5 from the bucket, the 11-07 tag job; trajectories made
  locally: 2,263 tracks -> 2,224 trajectories, 38 with hops): the whole clip at half
  size in 30 s. Kept to the end of the clip, the paths bury the dense shower by
  mid-clip: use `--linger` or `--frames` there. Some long arcs change colour part-way:
  that ember's track is in pieces, which is the tracking still to be finished.
  The Windows PC's OpenCV decodes 210 of clip5's 212 frames. The tags still line up
  (blue at the tag centres is 102 on the tag's own frame, 37-48 one to three frames
  either side), so it is the last two frames that are missing there.
- CHECKED 2026-11-20 (job fb-tag-20261120-153409, image 469a1e19): `--overlay-paths` runs
  on Batch and every clip's overlay now carries the whole paths. The flag writes INTO
  `overlay.mp4` (it implies `--overlay`); a job writes no separate `overlay_paths.mp4`,
  unlike local `path_overlay.py`.
- Seen on that clip: many paths in the shower zigzag between neighbouring streaks.
  That is finding 5 (tracks hopping), now visible directly, which contact sheets
  could not show. So this is also the path view finding 5 asked for, as a video.

**14. (2026-11-20) Training on real verified firebrands: far fewer false tracks, recall
unchanged.** Closes the open item from 10-23 (`--real-positives` was submitted then and
never scored). Job fb-train-20261120-140012, 65.7 min, image rebuilt first (digest
469a1e19); `train -- --force --real-positives`, mask v3, 30 epochs, best val pixel-F1
0.604.
- Same held-out eval as the 11-07 model, the same 154 firebrand-free frames, and an
  identical classical baseline (det P 0.588 / R 0.899), so the two runs compare directly.
- At each model's own operating threshold: learned detection precision 0.123 -> 0.208 with
  recall unchanged (0.875 -> 0.878); predicted tracks on the eval clip 321 -> 148 against
  14 real ones; track recall identical at 0.786 both times, equal to classical.
- On the threshold sweep: P 0.198 -> 0.525, F1 0.322 -> 0.656 (at 0.8 and 0.6).
- **False tracks per 100 real firebrand-free frames: 16.88 -> 4.55.** Measured on real
  footage, so the most trustworthy number here. The threshold rule ("lowest within 1.0
  false tracks per 100 empty frames") picked 0.6, down from 0.8: the model can be run more
  openly for the same emptiness.
- The model still does not beat the classical detector on detection precision (0.208 vs
  0.588). The gap narrowed; it did not close.
- The effect on real tagged firebrands was measured the same day and is a REGRESSION:
  finding 15. Read it before using this model.

**15. (2026-11-20) The 11-20 model's tags are worse at a tight match, a wash at a loose
one, and 13% more numerous: rolled back.**
Answers finding 14's open question. Tag job fb-tag-20261120-153409 (2.12 h, ~$1.50, 10
clips, `--force --overlay-paths`, model `runs/streak/best.pt`, threshold 0.6). Both tag
sets were scored today by the same `evaluate_tags.py`, on the same machine, against the
same verified classical tracks and the same hand `reject.txt` files; only the tags differ
(old = bucket `work/tags_20261120`, the 11-07 model at threshold 0.8).
- Held-out frames (1,323 frames, 11,188 verified tracks), recall of verified tracks:
  at 5 px **0.382 -> 0.355** (recovered 4,270 -> 3,970), at 15 px **0.582 -> 0.592**
  (6,517 -> 6,627). The baseline reproduces the 38.2% / 58.2% already recorded in the
  lab's results table, so the two runs line up with the project's history.
- So the model is NOT seeing fewer embers: at a loose match it finds 110 more. Its boxes
  sit further from the verified centres, the same effect finding 10 saw when merged boxes
  centre on the whole streak. What is clearly worse is the tight-match score and the
  amount of unmatched output.
- At 5 px, **0 of 10 clips improved**, on held-out or all frames; per-clip held-out deltas
  run -0.004 (clip11) to -0.056 (clip10), so that part is not noise.
- All frames (5,329 frames, 40,628 verified tracks), 5 px: 0.411 -> 0.379; model tracks
  50,854 -> 57,375, confirmed 1,484 -> 1,364. Same direction on frames the new model
  trained on, so the 5 px drop is not an artefact of the held-out split.
- Model tracks +12.7% while confirmed fell 3.4%, so precision almost certainly fell too
  (the model-only tracks are unreviewed, so precision stays a range, 0.060 -> 0.052 low).
  That is the opposite of what finding 14's empty-frame number predicted (16.88 -> 4.55).
- NOT measured: box coverage, the metric finding 13 used (66.3% for the 11-07 tags). It
  came from a one-off analysis in `work/recall_review/`, not from a tool in the repo, so
  there is no box-coverage figure for the 11-20 tags. That is the measurement that would
  settle this properly; `evaluate_tags.py` has no such mode.
- Confounded by threshold, deliberately: each job ran at its own model's operating point
  (0.8 old, 0.6 new), so this is the model+threshold that would actually ship, and it does
  not separate the two. Separating them needs another tag job (~2 h, ~$1.50), because the
  per-detection score is written to NEITHER `detections.csv` nor `candidates.csv`, so a
  threshold cannot be re-applied offline. Adding that column would make every future
  threshold study free.
- Metric note: the 66.3% in finding 13 is *box coverage* of verified held-out tracks, a
  different quantity from `evaluate_tags.py`'s `recall_vs_verified` (0.382 for those same
  tags). The before/after above is like-for-like; neither side is comparable to 66.3%.
- Standing lesson, now in both directions: the synthetic and empty-frame evals do not
  predict field recall, and the threshold rule derived from them ("lowest within 1.0 false
  tracks per 100 empty frames") picked a worse operating point. Score a model with
  `evaluate_tags.py` against verified tracks before shipping its tags.
- Acted on the same day: bucket `work/tags` was restored to the 11-07 set from
  `work/tags_20261120`, and the retrain's tags archived at `work/tags_retrain_20261120`
  (10,313 objects, kept as the evidence for this finding). Noticed while restoring: a tag
  set's `done.json` records the model as the path `runs/streak/best.pt`, which every
  `--force` retrain overwrites, so the restored 11-07 tags claim the same path as the
  11-20 ones. Only `threshold` (0.8 vs 0.6) distinguishes them. Write the run name or
  image digest into `done.json` instead.

**16. (2026-12-03) Checking IDs one at a time, and what the first look found: 8.5% of
hop joins attach a falling ember to something that is not moving.**
`id_browser.py` shows one ID at a time with its whole path, cropped and magnified,
the contacts marked, and the neighbouring traffic in grey; `x` jumps to a contact,
`1`-`4` record a verdict to `work/idcheck/<clip>_<by>.csv`. The overlay of finding 13
draws every ember at once, which cannot answer "is this ONE ember" — the question
every saltation number depends on. `firebrand/idcheck.py` scores each join so the
doubtful ones come first; the score is the worst of its flags, not their average,
because averaging buries the damning ones (the example below averages to 0.17 and
maxes to 0.83).
- Scored all 1,380 accepted joins in the current tags (the 11-07 set, all 10 clips).
  That count matches the 1,380 contacts already recorded for this tag set, so the
  in-memory rebuild reproduces what the tag job wrote.
- **8.5% of joins give a "rise" slower than 1.5 px/frame at 1920** — the ember is
  not rising, it has stopped. Worst clips: clip5 23.1%, clip8 19.0%, clip11 12.5%,
  clip7 10.3%; clip9 0%.
- Restitution (speed out / speed in) median 0.494, but **21.6% below 0.2** and the
  90th percentile 0.999, i.e. about a tenth of "bounces" leave as fast as they
  arrived or faster (max 1.669). Energy from nowhere. Caveat: an end velocity comes
  from two points, so a short track's speed is noisy; the near-zero tail is not,
  because a stationary speck stays stationary over four frames.
- **16.7% of joins were chosen from more than one candidate rise**, and 14.4% used
  over 80% of the distance gate. The first figure is an independent measure of what
  finding 9 estimated at 10-15% of clip5's tracks by another route, and agrees.
- The case that found it: clip5 trajectory 1111, tracks 2185 + 5476. The fall is
  32 px/frame, L=34, flux 16,672; the "rise" is 1.12 px/frame, L=3, flux 1,759,
  drifting 1 px right and half a pixel up over four frames. Restitution 0.035.
- **Why the rules let it through:** `min_vertical` asks that a rise move up by a
  fraction (0.2) of ITS OWN speed. A speck whose whole speed is 1.1 px/frame clears
  that with half a pixel. The rule screens out embers travelling fast and level —
  which is what finding 11 built it for — and does nothing about embers barely
  moving at all. There is no absolute floor.
- Not fixed here, deliberately: an absolute floor on the rise (say 1 px/frame at
  1920), or a restitution floor, or refusing to join to a track that `resting.py`
  would call a resting ember, would each change every trajectory number in the
  project. Decide the rule first, then re-run everything that depends on it.
- NOT verified: whether a join flagged as doubtful is in fact wrong. The score is a
  triage order with no ground truth behind it. The verdict file is what would give
  it some; nothing has been judged yet.

**17. (2026-12-03) Identity through bounces, measured where the answer is known: the
joiner is right when it acts and acts far too rarely — it rejoins 28% of bounces.**
`tests/benchmark.py --saltation`. `synth.SaltationSim` keeps a particle's id through
every ground contact, so a synthetic clip knows what the tags cannot. Two levels, 3
seeds, 50 frames at 960 px.
- **Rules only** (each true ember cut at its own contacts, as a perfect tracker would,
  then the joiner run on the pieces — so nothing but the join rules can be blamed):
  **27 of 95 bounces rejoined, recall 0.28, precision 1.00.** Only 4 of 28 bouncing
  embers come out as one trajectory. **0 of 114 trajectories mix two embers.**
- Why the 68 misses: `fall_not_down` 52, `rise_not_up` 14, `rise_too_fast` 2. So it is
  the vertical rule, almost alone.
- The reason is geometric: the simulator's bounces are SHALLOW. Median fall 7 degrees
  below the horizon, and `min_vertical = 0.2` demands more than 11.5 degrees. 58% of
  falls and 71% of rises fail it. Saltation is shallow hopping by definition, so the
  rule is rejecting the thing the project is trying to measure.
- **End to end** (detect -> track -> join, same seeds): joining helps and costs nothing
  in identity — track recall 0.71 -> 0.81, fragmentation 1.30 -> 1.14, about 22 tracks
  becoming 18 trajectories, id switches 0 or 1 throughout.
- **Finding 16 and this one are the same parameter failing in opposite directions.**
  `min_vertical` is a ratio to the ember's OWN speed, so it is strict on fast embers
  (rejecting 72% of genuine shallow bounces here) and permissive on slow ones (letting
  a stationary speck pass as a rise, 8.5% of real joins). That is backwards. The shape
  that fixes both is an absolute floor on vertical speed, with little or no ratio term.
  Still not changed: it moves every trajectory number in the project.
- Checked, because it would have faked the result: that cutting the pieces with the
  contact frame ENDING the descent does not itself create the misses. All 33 contact
  frames of seed 1 sit below the previous frame, i.e. still descending, so the descent
  pieces really do descend.
- Caveats. The simulator is uncalibrated image space with its own priors (gravity
  0.9 px/frame^2, restitution 0.25-0.6), so "7 degrees" is ITS saltation, not the
  camera's; what carries over is the mechanism, not the angle. Its embers bounce until
  they fade or leave frame and never come to rest, so finding 16's failure cannot
  occur here. A good score here would be necessary, not sufficient.

**18. (2026-12-03) An absolute floor on the vertical rule beats the ratio on both axes
at once — but it changes nothing end to end, because two thirds of bounces are never
detected at all.** `TrajConfig.min_vertical_px` added (px/frame at 1920, **default 0.0 =
off**, so nothing in the project moves until someone decides to turn it on); both tests
are applied when both are set. Swept against synthetic ground truth and against the
1,380 real joins.
- Synthetic, rules only (join recall / precision, 3 seeds): share 0.2 today **0.28** /
  1.00; floor 0.25 px **0.48**; 0.5 px **0.47**; 1.0 px **0.40**; 1.5 px **0.35**;
  2.0 px **0.34**; no vertical rule at all **0.64**. Precision stays 1.00 and mixed
  trajectories stay 0 at every setting.
- Real footage, joins that attach a fall to a rise moving under 1.5 px/frame at 1920
  (finding 16's pathology): today **117 of 1,380 (8.5%)**; floor 0.5 px 60 (3.4%);
  **floor 1.0 px 13 (1.0%)** with the join count almost unchanged at 1,335; floor 1.5 px
  **0**, at 1,069 joins. The finding-16 case itself (clip5 tracks 2185 -> 5476) is
  refused from floor 0.5 px upward.
- So every pure floor from 0.25 to 2.0 px **dominates the present rule on both axes**:
  more true bounces rejoined where truth is known, fewer impossible joins on real
  footage. That is unusual and it is the argument for the change.
- **And yet, end to end on synthetic clips it makes no difference at all**: 14 joins
  made, recall 0.81, fragmentation 1.14, identical under every setting including no
  vertical rule. The reason, measured over 104 true bounces: the tracker already keeps
  the ember through **22.1%** of them in one track; **13.5%** split into two tracks and
  need a join — and the joiner already makes all 14 of those; **64.4% are not detected
  on either side of the bounce.**
- **The ceiling on saltation identity is detection at ground level, not the join rules.**
  Tuning the joiner cleans up false joins (worth doing, see above) but cannot recover
  bounces nothing saw. This agrees with what the notes already say is the main miss —
  faint long streaks — and says where effort should go.
- Caveats. The 64% is the simulator's detectability at 960 px with its own brightness
  priors, not the camera's; the direction is what carries. The real-side metric counts a
  physically impossible join, which is a proxy for wrongness, not ground truth. And
  `restitution < 0.2` sits at 19-21% under every setting, so the floor does not touch
  that; it is probably two-point velocity noise and wants its own look.
- **Decided the same day: left OFF** (`min_vertical_px = 0.0`), so every trajectory
  number in the project still stands. The floor is a real cleanup of false joins, but it
  recovers no bounces end to end, and adopting it would mean restating findings 11-13 for
  a gain that ground-level detection work dwarfs. Turning it on later costs only a local
  `trajectories.py` rerun — no job, since tracks are untouched — so the experiment stays
  cheap to revisit once detection at the ground improves.

## Pipeline (as implemented in firebrand-kit)

0. Decode with `ffmpeg -vsync 0`; audit for DVR-padded duplicate frames (a 0.5
   duplicate fraction means every velocity is wrong by 2×) and IR night mode.
1. ROI mask: timestamp, "Left Front" label, **car windscreen/hood** (reflections
   create mirrored duplicate firebrands → double-counted flux).
2. **Stabilise** (phase correlation) + normalise global gain.
3. Blue channel → morphological top-hat.
4. Rolling-median background subtraction (~11 frames) + gradient-proportional
   edge suppression.
5. Connected components → `minAreaRect` → (x, y, L, W, θ, peak, flux).
   **speed = L / t_exposure** gives instantaneous velocity from a single frame.
6. Link on predicted position (IoU trackers give zero overlap at these speeds;
   `linear_sum_assignment` per frame pair; a 1-detection track predicts at
   **both** ends of its streak). Cut at bad links, then accept on ≥3 frames +
   smooth heading + consistent brightness + bounded speed CV.

**Step-ratio self-calibration:** exposure time is not a blocker. For each
streak, look at next-frame detections along its own direction (mod π) and
histogram distance ÷ streak length — genuine successors agree, accidental ones
scatter. Recovers a sharp estimate with no camera metadata (clip5: 4.9). Still
want real exposure for *absolute* speeds (the recovered ratio uses measured
lengths, which include PSF broadening, so it's self-consistent for prediction
but biased physically).

## Labelling under a few-hours budget

- **Contact sheets**: one decision per track, not per box (~25× faster). Real
  firebrands sit still in the centre of every crop while the background slides
  past. 24 tracks/sheet, ~30 s/sheet. Review guidance given to user: keep faint
  embers and tracks with neighbouring embers in the crop; reject static texture
  and tracks whose centre hops between different embers. **Limit:** hopping
  between parallel shower embers is invisible on a sheet (finding 5).
- **Synthetic generation**: firebrand = moving point emitter integrated over the
  exposure. Composite *additively, in linear light*, onto *real* backgrounds,
  then *re-encode through the same H.264 settings*. Sample from measured
  distributions (`synth.fit_config_to_tracks`), never uniforms — but measure
  them on the footage, not only on what a conservative tracker kept (finding 3).
- **Real negatives**: confirmed firebrand-free frames (finding 4) are the only
  labels that are certain without drawing anything.
- **Rejected tracks are free hard negatives** — keep `negatives.csv` (not yet
  used in training: tiles around them in a dense storm would also contain
  unlabelled real embers).
- Re-running detect renumbers tracks: old reject.txt is moved aside
  automatically; reviews must be redone on new sheets.

## Model

- Input: 3-frame **residual stack** (t−1, t, t+1), not RGB. Dataloader change,
  biggest single lever.
- Output: per-pixel streak **mask**, not boxes. TinyUNet, ~0.48M params at
  base_ch=16. Box regression on 7 px objects is unstable; the mask also yields
  L and θ directly for the physics.
- `pos_weight` auto-set from actual imbalance (~40; streak pixels are ~1 in
  1500). Left at 1, the model predicts nothing while showing a great loss curve.
  Side effect: early epochs over-mark (pixel P ~0.1–0.3, R ~0.8); pixel P
  understates track precision (masks wider than the 2 px target).
- Augmentation: rot90 × flips (all directions of travel), gain jitter, noise.
- ~9.5k training tiles, batch 16, ~30 s/epoch on the Batch L4.
- If YOLO is required: P2 head (stride 4), 512×512 native-res tiles, SAHI
  tiling, `mosaic=0.0`, and still feed the residual stack. `labels_obb/` is
  the YOLO-OBB export.

## Evaluation

- Match on **centre distance ≤ 5 px**, not IoU — at 7 px, mAP@0.5 punishes a
  correct detector (even more so with thin oriented boxes).
- Score tracks (HOTA/IDF1, fragmentation), not frames.
- **Ballistic residual** as a label-free check: fit gravity+drag per track; ID
  switches can't be fit by one parabola. Sort `tracks.csv` by this column.
- Real footage: `evaluate_tags.py` — model tracks vs verified classical tracks
  (confirmed / known false / model-only), recall vs verified, precision range
  until model-only sheets are reviewed.
- Empty footage: false tracks per 100 firebrand-free frames (eval stage, needs
  negatives.txt).
- Path view (max of a track's frames with its boxes drawn) is the quickest way
  to see a hopping track; not yet in the review sheets.

## Pixels → metres (single view)

- **The driveway pavers are the calibration target** — known-size ground-plane
  grid → `cv2.findHomography`, no checkerboard. Undistort fisheye first; the
  straight paver joints permit line-straightness self-calibration.
- Saltation contacts lie on the ground plane → impact/rebound points convert
  exactly. Hops between need a vertical-plane assumption aligned to the
  WindNinja wind direction, anchored on the two contact points.
- **Report hop lengths (exact) separately from apex heights (assumption-
  dependent).** Conflating them is the obvious reviewer objection to a
  single-view study.
- Per-hop: hop length, apex height, impact/rebound angle, restitution
  e = v_out/v_in, residence time, integrated brightness as size proxy.

## Known limits

- Recall after tracking 0.72 vs 0.74 raw on the benchmark (0.70 before
  2026-10-08, 0.45 before 2026-09-28); the network recovers the rest.
- Track identity in dense showers is unreliable (finding 5): trajectories from
  dense stretches should not be used for saltation statistics until links are
  gated on streak geometry. Sparse scenes are expected to suffer less (a hop
  needs a neighbour in the gate) — not measured.
- A split at a sharp turn keeps the joint detection with the earlier piece, so a
  bounce yields descent (ending at the contact) + ascent as two tracks — joining
  them per hop is still to do for saltation statistics.
- Embers that sit still for more than ~5 frames fade into the 11-frame rolling
  median. The tag stage now finds those separately (finding 9, `resting.csv`).
- `track.stitch()` exists but is **off by default**. Enable if fragmentation
  exceeds ~1.3 (now 1.22 on the benchmark).
- The negatives changes (finding 4) are verified for plumbing only (tiles,
  eval count, tag filter on clip5 with a stand-in model); their effect on the
  real model is measured by the next train → eval report.
- The benchmark is synthetic and sparse: it proves the mechanics and makes the
  ablations honest, but does not predict field accuracy or dense-shower
  identity.

## Open items

- Camera exposure time (for absolute speeds).
- True capture rate vs container fps (container says 24).
- Whether any clip switches to IR night mode mid-way.
- Done by user 2026-10-22/23: negatives video D01_20250107230423 in negclips/
  (3 stretches, ~26 s); first run failed on the old image (times unreadable);
  told to pull + rebuild; a retrain then ran (results not reported yet).
- Next (user, 2026-10-23): pull + rebuild; baseline `evaluate_tags.py --heldout`;
  review model-only sheets → tags reject.txt → 03; `train -- --force
  --real-positives`; re-tag; compare `--heldout` recall/model counts.
- Next (offered): streak-geometry link gating + path view in review sheets +
  dense synthetic benchmark (finding 5).
