# firebrand-kit

Detecting and tracking firebrands in single-view security footage, for
saltation trajectory measurement.

Built for the UC Berkeley Fire Research Lab firebrand project (Ranch Top Rd,
Pasadena, 2025-01-07 Eaton Fire footage). Single camera, no overlapping views.

---

## The one idea

**A firebrand is defined by its motion, not its appearance.**

In a single frame, a 7-pixel glowing ember and a 7-pixel sunlit crack in the
concrete are the same object: a small, bright, elongated thing. No appearance
feature separates them, so no per-frame threshold can, and a detector trained
on per-frame thresholds inherits every mistake the threshold made.

So this pipeline runs a deliberately **over-sensitive** per-frame detector and
lets **temporal coherence** decide what was real. A candidate becomes a
firebrand only if it joins a track of three or more frames with a smooth
heading and consistent brightness. Static texture never does; embers always do.

That inversion — the tracker is the detector — is what makes the auto-labels
trustworthy enough to train on, and it is the difference from the first
attempt, where OpenCV thresholds generated labels that YOLO then learned to
imitate, mistakes included.

---

## Measured results

Benchmark: 50 frames of synthetic firebrands composited additively (in linear
light) onto a real frame from your camera, with 6% brightness flicker and 0.8 px
of camera shake. Ground truth exact by construction.

```
                              raw detector          after tracking       tracks
shipped defaults          P=1.00  R=0.74         P=1.00  R=0.72      recall 0.69, frag 1.22, 2 ID switches
  same, mirrored          P=1.00  R=0.74         P=1.00  R=0.72      recall 0.69, frag 1.22, 2 ID switches
before 2026-10-08         P=1.00  R=0.74         P=1.00  R=0.70      recall 0.62, frag 1.25, 2 ID switches
  same, mirrored          P=1.00  R=0.74         P=0.00  R=0.00      recall 0.00 -- no ember flying left was ever tracked
before 2026-09-28         P=1.00  R=0.74         P=1.00  R=0.45      recall 0.54, frag 1.14, 0 ID switches
```

"Mirrored" is the same clip flipped left-right, so every ember flies the other
way. Until 2026-10-08 the tracker could only follow embers moving rightward
(see "If the tags miss firebrands" below); the generator only launches embers
rightward, so the benchmark could not see it. It now runs both rows, and they
should always match.

The 2026-09-28 change cuts a track at one bad link instead of discarding all of
it, and loosens the heading and brightness rules. Precision is unchanged; the
cost is a little fragmentation and two ID switches on this benchmark.

Reproduce with `python tests/benchmark.py --ablate --channels`.

### What each piece is worth

```
  no stabilisation          P=0.08     (2877 detections, 12x too many)
  no edge suppression       P=0.17     (1392 detections)
  neither                   P=0.06     (4128 detections)
  shipped defaults          P=1.00     ( 237 detections)
```

**Stabilisation is the single most important step after the channel choice, and
the easiest to leave out.** These cameras are mounted on houses during a wind
event. A *sub-pixel* tremor is enough to break rolling-median background
subtraction: when a high-contrast edge moves half a pixel, the median stops
cancelling it and it reappears in the residual as a bright, elongated,
streak-shaped object — indistinguishable from a firebrand by shape, and present
in every frame. Phase-correlation alignment plus a gradient-proportional
threshold surcharge (`edge_suppress`) removes them.

### Where the blue channel actually matters

The background is fire-glow orange (mean RGB 154, 87, 23); firebrands are
near-blackbody white (250, 241, 227). Single-frame separability, measured on
your frame, in background sigmas:

```
  red 3.6  |  grayscale 9.0  |  green 9.1  |  blue 19.7  |  blue-0.15*red 22.1
```

But most of that advantage is redundant once background subtraction is working.
Measured, rather than assumed:

```
  ember brightness      blue recall   gray recall      blue trkR   gray trkR
  bright (70-255)          0.73          0.72             0.42        0.42
  medium (35-90)           0.80          0.51             0.60        0.40
  faint  (20-55)           0.71          0.19             0.64        0.00
```

Blue and grayscale are equivalent on bright embers. Blue is the difference
between working and not working on faint ones — which is exactly the population
that matters here, because an ember is dimmest while it is on the ground losing
heat, and **ground contact is the saltation event you are trying to measure.**

---

## Running on Google Cloud: Batch jobs, not a notebook VM

The compute runs as **Cloud Batch jobs**, using the lab's workflow from
[berkeley-firelab/gcp-example](https://github.com/berkeley-firelab/gcp-example).
Each job starts a VM, runs one command in a container, writes its results
into the bucket, and deletes the VM. You pay for the minutes the job runs.
There is nothing left switched on afterwards, so nothing to forget.

That is the whole cost difference from the Workbench notebook this kit used
before: a notebook VM bills every hour it is on, whether or not a cell is
running, and its disk bills even when it is stopped.

### How the workflow fits together

```
 on your side (Cloud Shell, or a laptop with gcloud)        Google Cloud
 ─────────────────────────────────────────────              ─────────────────────────────────────
 01-build_and_push  Dockerfile + code  ──► Cloud Build ──►  Artifact Registry: the image
 03-upload_inputs   clips/, masks/, reject.txt  ───────────►  bucket  gs://BUCKET_PATH/
 04-submit_job STEP jobs/<name>.json ──► Batch ──► VM (+GPU): pulls the image, mounts the
                                                    bucket at /mnt/disks/share, runs
                                                    run_all.py, writes work/ into the
                                                    bucket, VM deleted when it ends
 05-gcs_sync        work/ (sheets, CSVs, model, tags) ◄────  bucket
 06-jobs            status / logs / cancel
```

Those are the lab template's five numbered scripts, in the same order,
adapted to this pipeline, plus `00-setup.sh` (one-time) and `06-jobs.sh`
(watching jobs). All settings are in `.env`.

| file | what it is |
|---|---|
| `.env` (copy of `.env.example`) | project, bucket, region, image name, machine types |
| `Dockerfile` | the image every job runs: CUDA base, torch, OpenCV, ffmpeg, this kit |
| `batch_entry.py` | what every job runs: maps the bucket paths, runs `run_all.py`, saves the log |
| `templates/job.gpu.template.json`, `job.cpu.template.json` | Batch job templates (GPU for smoke/train/tag, CPU for detect/tiles) |
| `scripts/render_job.py` | fills a template for one step; the list of steps lives here |
| `jobs/` | every job file that was submitted, kept as a record of what ran |

### The steps

Each step is one job. Run them in this order:

| step | machine | what it does | then |
|---|---|---|---|
| `smoke` | GPU | builds toy tiles, trains 2 epochs, **interrupts and resumes a run**, runs inference on the GPU. ~5 min | check that it passed |
| `detect` | CPU | the classical detector on every clip, one task per clip, several machines in parallel | **review the contact sheets** |
| `train` | GPU | tiles (skipped if built) → train → eval against the classical detector | read `report.json` |
| `tag` | GPU | the trained model tags every clip → `work/tags/<clip>/` | the output you use |

(`tiles` also exists as a CPU step if you want to build the tiles without paying for a GPU.)

Every job pays a fixed overhead of a few minutes to boot the VM and pull the
~6 GB image. Rough prices, on-demand in us-central1: GPU machine
(`g2-standard-4` + L4) about $0.71/hour, CPU machine (`n2-standard-4`) about
$0.19/hour. The kit's own estimate for 30 epochs on ~8k tiles is 15–25 minutes
on a T4, and an L4 should be no slower, so a full train step is on the order of
a dollar. Set `PROVISIONING=SPOT` in `.env` to pay much less, with the risk
that a machine is taken back mid-job (see Resuming below).

### First time

Run the scripts in **Cloud Shell** (the `>_` icon in the Cloud Console): `gcloud`
and Docker are preinstalled and already logged in, and bash scripts just work.
From Windows, Git Bash with the Google Cloud SDK installed also works.

```bash
git clone https://github.com/haydenliu4449/Firebrands firebrand-kit && cd firebrand-kit
cp .env.example .env && nano .env      # check PROJECT_ID, BUCKET_PATH, LOCATION

bash scripts/00-setup.sh               # APIs, bucket, registry, permissions, GPU quota check
bash scripts/01-build_and_push.sh      # ~10 min; again after any code change
bash scripts/03-upload_inputs.sh       # clips/ and masks/ -> the bucket
bash scripts/04-submit_job.sh smoke    # prove the GPU path before anything real
bash scripts/06-jobs.sh status fb-smoke-...   # the name 04 printed
```

`00-setup.sh` checks your GPU quota. A new project often has a GPU quota of
**zero**, and then a GPU job does not fail. It sits in `SCHEDULED` waiting for
quota. Request an increase (IAM & Admin → Quotas, `NVIDIA_L4_GPUS` in your
region) before the day you need it.

### The normal loop

```bash
bash scripts/04-submit_job.sh detect -- --max-frames 300 --overlay   # start small
bash scripts/05-gcs_sync.sh review     # contact sheets -> work/clips/<clip>/review/
#   write the IDs that are NOT firebrands in work/clips/<clip>/reject.txt
bash scripts/03-upload_inputs.sh       # pushes the reject.txt files
bash scripts/04-submit_job.sh train    # tiles -> train -> eval
bash scripts/05-gcs_sync.sh results    # prints the classical vs learned comparison
bash scripts/04-submit_job.sh tag      # the model tags every clip
bash scripts/05-gcs_sync.sh tags       # work/tags/<clip>/tracks.csv, detections.csv, labels/
```

Anything after `--` is passed to `run_all.py` unchanged: `--epochs 40`,
`--synth-frames 600`, `--threshold 0.4`, `--overlay`, `--force` to redo a stage
that already finished. None of these need an image rebuild. Only code changes
do.

You can also look at the results without downloading anything: open the bucket
in the Cloud Console and click a contact-sheet PNG.

### Viewing and evaluating the tags

After `tag`, each clip has `work/tags/<clip>/` in the bucket: `tracks.csv` (one
row per firebrand track, with a ballistic-fit residual), `detections.csv` (one
row per detection: position, streak length and angle, brightness), `labels/`
and `labels_obb/` (YOLO boxes, see below), `candidates.csv` (model detections
that did not make it into a track) and, if the job ran with `-- --overlay`,
`overlay.mp4`: green boxes are tagged firebrands, thin yellow boxes are
detections the tracker dropped. To see each firebrand's whole path rather than
one box per frame, see "Whole paths on the video" below.

**The boxes follow the streak.** Each detection is a rotated rectangle fitted to
the streak's pixels (`cv2.minAreaRect`): centre `x, y`, length `L` along the
direction of motion, width `W` across it, angle `theta` in radians. Those five
columns of `detections.csv` define the box exactly, so for analysis use them
directly; the corners are
`cv2.boxPoints(((x, y), (L + 1 + 2*pad, W + 1 + 2*pad), degrees(theta)))`.
The overlay draws that box 4 px clear of the streak so it never covers the
firebrand. The two label folders hold the same firebrands with 2 px of margin:

| folder | format | fits |
|---|---|---|
| `labels_obb/` | YOLO OBB: `0 x1 y1 x2 y2 x3 y3 x4 y4` (corners, 0-1) | the rotated box: tight on any streak |
| `labels/` | YOLO: `0 xc yc w h` (0-1) | the smallest upright box around it; a diagonal streak leaves empty corners |

Before 2026-10-08 every box was an upright square sized by the streak length,
about 4x the area of the streak's own box. Re-run `tag -- --force --overlay` to
redraw old tags.

There are three levels of checking, cheapest first:

1. **Synthetic score** (from the `train` step): `bash scripts/05-gcs_sync.sh results`
   prints track recall and precision for the model and the classical detector
   on held-out synthetic embers, where the ground truth is exact.
2. **Physics check, no labels needed:** `ballistic_rms_px` in each `tracks.csv`.
   A track that is really two embers joined together can't be fitted by one
   parabola. Sort by that column and look at the worst ones.
3. **Real footage, against your own review:** `evaluate_tags.py`.

```bash
bash scripts/05-gcs_sync.sh review     # classical tracks (your reject.txt stays as it is)
bash scripts/05-gcs_sync.sh tags       # the model's tags
pip install opencv-python-headless scipy pandas     # once, if this machine lacks them
python evaluate_tags.py --clips gs://BUCKET/clips --overlay   # or --clips clips/ on your laptop
```

It compares the model's tracks with the ones you verified: the classical
detector's tracks minus the IDs in your `reject.txt`. Two tracks count as the
same ember when at least half of one's detections match the other's within
5 px. Every model track is then:

| bin | meaning |
|---|---|
| confirmed | matches a track you verified: a true positive |
| known false | matches a track you *rejected*: a false positive |
| model-only | matches nothing the classical detector kept: either an ember it missed (why the model exists) or a new false positive |

`work/eval/summary.csv` gets, per clip: **recall** (how many verified tracks
the model recovered), **precision**, fragmentation, and the ballistic residual.
Precision is a range until you look at the model-only bin. Review
`work/eval/<clip>/model_only/sheet_*.png` like the detect review, put the IDs
that are NOT firebrands in `work/tags/<clip>/reject.txt`, and run it again. The
range becomes one number, and the rest of the bin is counted as new finds.
`work/eval/<clip>/missed/` shows the verified embers the model lost.
`overlay.mp4` colours every detection: green found by both, orange model only,
red missed by the model.

In Cloud Shell, open PNGs in the editor (the pencil icon) and fetch a video
with `cloudshell download work/eval/clip5/overlay.mp4`.

Only frames both runs covered are compared. If detect ran with
`--max-frames 300` and tag ran on the whole clip, that's the first 300 frames.

### If the tags miss firebrands

**Fixed 2026-10-08: embers flying left were never tracked.** With only one
detection, the linker predicts the next position from the streak: its length
gives the distance and its angle the direction. But a streak's angle cannot say
which end is the head, and the code tried only one end. The angle comes back
between -90 and +90 degrees, so that end always pointed right. An ember flying
left never got its first link, and each of its detections was thrown away as a
1-frame track. This applied to the model's tags too, since they go through
the same tracker. On 50 frames of clip5, the same detections now give 657
tracks instead of 589. 419 of them fly left, against 9 before, and the ballistic
fit is tighter (median residual 1.44 px against 2.16). **Re-run `tag -- --force`**
to get them; the model itself does not need retraining for this (training flips
and rotates every tile, so it has always seen embers going every direction).
The cost: in clutter (the benchmark with stabilisation off) trying both ends
links about 12-15% more noise into tracks; with the shipped settings precision
stays 1.00, and the eval step's empty-frame threshold accounts for it the next
time `train` runs.

**Still open: in a dense shower, a track can hop between embers.** Drawing a
track's boxes on one image (the max of its frames) shows it at once. Many of
the old linker's rightward tracks on clip5 jumped from ember to ember across
the shower. They still passed every rule, because neighbouring embers in a
shower fly parallel at similar speeds. The fix above removes the worst of it,
but in a random sample of the new tracks about half still hop. **The contact
sheets cannot show this:** each crop is a real firebrand, so a hopping track
looks fine there. Until the linker checks each link against the streaks
themselves (the step should lie along both streaks and be about `step_ratio`
times their length), treat trajectories from dense showers with suspicion.
Sparse scenes should suffer far less, since a hop needs a neighbour inside the
gate, but that has not been measured.

Measured on 40 frames of clip5 (4K), before the 2026-09-28 change:

- **The tracker threw away more than it kept.** 181 tracks accepted, 311
  coherent tracks of 3 to 16 frames rejected. 193 of those failed the
  brightness rule. In a dense ember storm the linker hops from a bright
  firebrand onto a faint streak next to it, and one bad link discarded the
  whole firebrand. 118 failed the heading rule, 106 of them for a single bend of
  27 to 31 degrees. The rejected tracks held the bright, wide embers
  (brightness p90 112 against 51 for accepted tracks, width p90 15 px against
  8 px), which are the ones you notice missing.
- **So the model never learned bright firebrands.** The training generator is
  fitted to the accepted tracks, and its brightness range stopped at about 80.
- **Pixel limits were tuned at 1080p.** At 4K the length, area and step caps
  were half (or a quarter) of what they should be. This mattered less (0.4% of
  candidates).

Fixed in the code: tracks are cut at a bad link and the pieces judged
separately (`track.split_bad_links`), the heading limit is 35° and the whole-track
brightness ratio 10, pixel limits scale with the frame width, and the
generator's brightness range extends to what the footage contains (every
coherent track, not only accepted ones). On clip5 the classical detector now
keeps 421 tracks instead of 181, and the added ones looked like embers on the
contact sheets. These are code changes, so rebuild the image first:

```bash
bash scripts/01-build_and_push.sh
# 1. quick look, no retraining: the existing model with the new tracker
bash scripts/04-submit_job.sh tag -- --force --overlay
# 2. the real fix: more (and brighter) verified tracks -> a model that has seen them
bash scripts/04-submit_job.sh detect -- --force --max-frames 300
rm work/clips/*/reject.txt             # old IDs -- they do not match the new tracks
bash scripts/05-gcs_sync.sh review     # new contact sheets; write new reject.txt files
bash scripts/03-upload_inputs.sh
bash scripts/04-submit_job.sh train -- --force
bash scripts/04-submit_job.sh tag -- --force --overlay
```

Re-running detect renumbers the tracks, so a reject list from before would
reject the wrong ones. The detect step renames any reject.txt it finds in the
bucket to `reject.before-<date>.txt`; delete your local copies (the `rm` above)
so `03-upload_inputs.sh` does not push them back.

Reading the new overlay tells you where any remaining misses are lost:

| a missed firebrand has... | it was lost in... | try |
|---|---|---|
| a thin yellow box | the tracker | `--set track.max_heading_change_deg=45`; a longer gap than the tag step's 4 needs a code change (`run_all.tag_tracker`) |
| no box at all | the model | `--threshold 0.3` on the tag step; more training data (`--synth-frames 600` on train) |
| no box, and it is sitting still on the ground | background subtraction (an ember that stays put for more than ~5 frames fades into the rolling median) | the tag step finds these separately: they are in `work/tags/<clip>/resting.csv` and circled in cyan on the overlay |

The tag step also accepts 2-frame tracks when the streak geometry confirms them,
and splits embers merged into one blob. Since 2026-11-07 it also joins the pieces of
one long streak into a single box, lets a track skip up to 4 frames, and rejoins two
halves of one ember: fewer, longer tracks, one box per streak, and half the false
tracks on firebrand-free footage (`docs/notes/approach.md`, finding 10).
`--classic-tracker`, `--no-pairs` and `--no-resting` turn these off: the tracker
changes, the pairs and the resting pass. `resting.csv` lists candidates, not confirmed
embers: about 4 in 5 looked real when checked by eye, and the misses are mostly
wall edges, foliage and cracks. It is not used for training.

### Trajectories: one ember from start to landing

Every tagged firebrand has a `track_id`. A track ends at any sharp turn, so one
saltating ember is several tracks: its fall, then its rise after each bounce. The
tag step joins them into trajectories and writes, per clip:

- `trajectories.csv`: one row per ember, with its `track_ids` in order, `n_hops`,
  the ground `contacts` (`frame:x,y` per bounce) and `landed_resting_id` (the
  `resting.csv` ember it came to rest as, or -1);
- a `trajectory_id` column on every row of `detections.csv`, so a trajectory's
  path is `detections.csv` filtered on it, in frame order.

For tags made before 2026-11-07, or after changing the rules, run it on the tags you
have (no GPU needed), with path views of the trajectories with most hops:

```bash
python3 trajectories.py --views 12 --clips clips/
# work/tags/<clip>/paths/traj_<id>.jpg: the frames stacked, each track a colour, contacts circled
```

Look at the path views before trusting a trajectory from a dense shower: in synthetic
showers about 6% of trajectories mix two embers (4% of tracks already do). The
`crowding` column (other embers within 50 px, at 1920 wide, per frame) says which
to trust: by eye, trajectories at 0 are single smooth paths and those near 20 jump
between streaks of a shower. For saltation statistics start from `n_hops > 0` and
`crowding <= 2` (256 trajectories in the 10 clips on 2026-11-08). Positions are in pixels.

### Whole paths on the video

The overlay boxes a firebrand only on the frames it is seen in, so its path has to
be followed by eye from one box to the next. `path_overlay.py` writes a video in
which every position stays: once a firebrand has an ID, each place it was tagged
at remains on screen, joined in frame order into one line in its own colour, with
a dot per frame (wide spacing = fast) and its ID beside the box. On frame 2 the
frame-1 position is still there, joined to the new one; by the end of the clip
every path is drawn whole.

```bash
bash scripts/05-gcs_sync.sh tags                    # the tags: CSVs, small
python3 path_overlay.py --clip clip5 --scale 0.5    # -> work/tags/clip5/overlay_paths.mp4 + .jpg
python3 path_overlay.py                             # every tagged clip
```

It runs on tags already made: no GPU and no job. `overlay_paths.jpg` is the last
frame with every path whole, the quickest thing to look at (in Cloud Shell, open it
in the editor). A clip that already has its video is skipped; `--force` redoes it.

| option | what it does |
|---|---|
| `--by track` / `--by trajectory` | what counts as one firebrand. Default: its trajectory where the tags have them (one ember across its bounces, so the line runs on through each contact), else its track |
| `--linger N` | a path leaves N frames after its ember was last seen. Default: paths stay to the end of the clip, which fills the frame in a dense shower |
| `--frames 96-240` | only that part of the clip (paths from before it are already drawn) |
| `--scale 0.5` | a 1080p video from a 4K clip. A 4K one is large, and Cloud Shell's disk is 5 GB |
| `--no-ids` | no ID numbers |
| `--csv FILE --video FILE` | any table in the kit's columns: hand tags (`clips/clip5_manual.csv`) or the classical tracks (`work/clips/clip5/detections.csv`); writes `<name>_paths.mp4` beside the CSV |

On a job, `--overlay-paths` after the `--` of a detect or tag step draws the same
paths into that job's `overlay.mp4`, beside the boxes. It is a code change, so
the image must be rebuilt before a job knows the flag.

Two things about reading it. The line never covers the firebrand in view: on the
frame an ember is detected in, its line stops at the edge of its box, and reaches
that position one frame later. And a path is the tracker's claim, drawn: where a
track hops between two embers of a shower (see "If the tags miss firebrands"), the
line zigzags from one streak to the other. Contact sheets cannot show that; this can.

### Checking the IDs, one ember at a time

The overlay above draws every ember at once, which answers "how busy was this
clip" and not "is THIS ember one ember". That second question decides whether any
saltation number is worth having: if a hopping ember comes out as three IDs, every
hop length is measured from the wrong pieces, and if two embers in a shower come
out as one ID, so is every number taken from it. `id_browser.py` puts one ID on
screen at a time, its whole path, cropped and magnified so a 7 px ember is
actually visible on a 4K frame:

```bash
python3 id_browser.py --clip clip5                 # the hops, emptiest sky first
python3 id_browser.py --clip clip5 --sort suspect  # the doubtful joins first
python3 id_browser.py --clip clip5 --by track      # one unbroken track at a time
python3 id_browser.py --clip clip5 --whole-frame   # the camera's own view, not zoomed in
python3 id_browser.py --clip clip5 --export 40     # no window: 40 stills, for Cloud Shell
```

It runs on tags already made — no model, no GPU, no job — and rebuilds the
trajectories in memory with the tag stage's own rules, so it works on any tag set,
including the ones in the bucket whose `detections.csv` never got a
`trajectory_id` column.

| key | what it does |
|---|---|
| `n` `p` | next / previous ember, `N` `P` for the next one with no verdict |
| `x` | jump to the next **contact** and zoom in: the join being judged |
| `0` | zoom to the ember, or the whole frame as the camera saw it |
| `space` | play this ember through its own frames |
| `o` | other embers' detections nearby, in grey — what a path that hops between neighbours shows up against |
| `w` | the whole path, or only as far as the current frame |
| `1` `2` `3` `4` | good / split / merged / unsure, written at once |

The ember's ID is written beside it in its own colour, and when its whole path is
only a few pixels on screen — which the unzoomed view nearly always is — a thin ring
goes round it, so you can still find a 7 px ember in a 4K frame.

The verdicts go to `work/idcheck/<clip>_<by>.csv`. That file is the point of the
tool: it is the first ground truth the project has about **identity** rather than
detection, and it is what would turn "the IDs look about right" into a number.

Sorting by `suspect` uses `firebrand/idcheck.py`, which scores every join on how
doubtful it is — how many rival rises it was chosen from, how much of the distance
gate it used, the restitution (speed out / speed in: a bounce loses energy) and
the step in brightness. The score is the **worst** of those flags, not their
average, so one damning flag survives three innocent ones. It is a triage order
and not a probability: nothing in it has been checked against ground truth, which
is what the verdict file is for.

### Does a bouncing ember stay one ID?

Real footage cannot answer that — there is no ground truth for identity on it.
Synthetic footage can: `synth.SaltationSim` keeps a particle's ID through every
ground contact, so a generated clip knows which pieces belong together.

```bash
python3 tests/benchmark.py --saltation          # 3 seeds, both levels
```

Two levels. **Rules only** cuts each true ember at its own contacts, as a perfect
tracker would, and runs the joiner on the pieces, so nothing but the join rules can
be blamed for a miss — and the output names the rule that rejected each one.
**End to end** detects, tracks and then joins, scoring the same metric over tracks
and over trajectories so the gain from joining is visible.

What it says today (finding 17): the joiner rejoins **28% of bounces at precision
1.00**, and 0 of 114 trajectories mix two embers. Joining is safe and far too timid.
Almost every miss is the vertical rule, because saltation is shallow hopping and
`min_vertical` asks a bounce to be steeper than 11.5 degrees.

What it cannot see: its embers bounce until they fade and never come to rest, so a
join onto something stationary — the failure finding 16 found on real footage —
cannot happen here. A good score is necessary, not sufficient.

### Tagging firebrands by hand

`tag_tool.py` is a small window for drawing tight rotated rectangles round
firebrands, one track per ember. It runs on your own computer (Cloud Shell has no
screen) and needs only `pip install opencv-python numpy`:

```bash
gsutil cp gs://berkeley-fire-lab-firebrands/clips/clip5.mp4 .      # or download in the Cloud Console
python3 tag_tool.py clip5.mp4               # -> clip5_manual.csv, saved after every change
python3 tag_tool.py clip5.mp4 --heldout     # only frames no model trains on (a fair test set)
```

Drag a rough box round one ember: the tool fits the tightest rotated rectangle to
it (the ember's half-brightness outline, blue channel). On a real ember in clip9
the fitted box agreed with the model's detection to 0.5 px. Too faint to fit: the
box is kept as drawn (dashed). `n` starts a new ember; clicking a box continues
its ember on later frames; the previous frame's boxes show in grey. `m` switches
to a motion view (the frame minus its neighbours), where faint moving embers
stand out. `?` lists every key. A second box for the same ember on the same frame
replaces the first, and running it again on the same video carries on.

The CSV uses the kit's columns (`x, y, L, W, theta` in radians, `track_id`), so
hand tags can be scored like model tags. Tag `--heldout` frames if they will ever
be used to measure recall.

### Positions in metres

`calib/left_front.json` turns pixels into metres on the ground (lens correction +
ground plane, fitted on the driveway pavers; `firebrand/calibration.py`).
`trajectories.py` uses it by default: `trajectories.csv` gains `contacts_m`, `hops_m`
(distances between an ember's consecutive ground points: its contacts, then where it
came to rest), `landed_x_m`/`landed_y_m` and `ground_supported` (1 = all over the
driveway, 0 = some on the street, where the plane is extrapolated); `resting.csv`
gains `x_m`, `y_m`.

Only points on the ground have a position: a contact, a resting ember. An ember in
flight has none from one camera.

**The scale is provisional.** The slabs are assumed to be 60 x 120 cm; every distance
scales with that. With it, the street measures 5.2 m kerb to kerb, which is narrow, so
the real slabs may be bigger. Measure one slab (or the street width, e.g. in Google
Earth), then set `slab_m` and rescale `H_undistorted_px_to_ground_m` in the calibration
file (`calib/derivation/README.md`), and rerun `python3 trajectories.py`.

`--set SECTION.KEY=VALUE` changes any setting in `firebrand/config.py` for one
job, without rebuilding: `bash scripts/04-submit_job.sh tag -- --force --overlay
--set track.max_gap=3`. It is logged at the top of the job's output.

### Train on your own tags: more firebrands each round

Until 2026-10-23 every firebrand the model trained on was synthetic. Your
verified tracks were used only to tune the generator. Real embers differ from
painted ones (shape, glow, compression, blur), and the way to teach that
difference is to train on real ones. You already have them: your verified
classical tracks, and the model's own tags. `--real-positives` turns both into
training tiles:

```bash
# 0. a baseline, on frames the next model will not train on
bash scripts/05-gcs_sync.sh review && bash scripts/05-gcs_sync.sh tags
python3 evaluate_tags.py --heldout --no-sheets        # note the recall and model columns

# 1. recommended: review the model's own tracks
python3 evaluate_tags.py                              # contact sheets of model-only tracks
#    open work/eval/<clip>/model_only/sheet_*.png and write the IDs that are
#    NOT firebrands into work/tags/<clip>/reject.txt
bash scripts/03-upload_inputs.sh                      # uploads those reject.txt files

# 2. train on real firebrands as well as synthetic ones
bash scripts/04-submit_job.sh train -- --force --real-positives

# 3. tag again and compare on the same held-out frames
bash scripts/04-submit_job.sh tag -- --force --overlay
rm -rf work/tags && bash scripts/05-gcs_sync.sh review && bash scripts/05-gcs_sync.sh tags
python3 evaluate_tags.py --heldout --no-sheets
```

Repeat steps 1 to 3: each round's tags include embers the previous model found
and the classical detector never did, and they become the next round's labels.
If Cloud Shell says `No module named cv2`, run
`pip3 install --user opencv-python-headless scipy pandas` once.

What the train step does with `--real-positives`:

- **Labels:** the verified classical tracks (minus `work/clips/<clip>/reject.txt`),
  plus the model's tagged tracks, minus `work/tags/<clip>/reject.txt` and minus
  any track whose best detection is below 0.8 probability (`--real-min-conf`).
  Where both found the same ember, the model's thinner outline is used.
  Detections too wide to be one streak (neighbours merged) are left out.
- **Unlabelled embers are removed, not taught as background.** A real frame
  always holds embers nobody labelled. In the frame being labelled, every
  ember-bright spot that is not within 4 px of a label is set to zero, with its
  glow. Faint specks of camera noise stay. Without this, training on real
  frames would push recall down.
- **Held-out frames are never used:** every 4th 32-frame block of each clip,
  the same rule as for firebrand-free footage. `evaluate_tags.py --heldout`
  scores exactly those frames, so before and after are compared on frames
  neither model trained on.
- **Mix:** 30% of the training set from real firebrands (`--real-frac`), 640
  frames read (`--real-frames`, about 20 to 30 extra minutes), 25% firebrand-free,
  the rest synthetic.

**Review the model's tracks if you can.** Every model track you do not reject
is trained on as a firebrand, its mistakes included, and training on its own
mistakes makes them stronger. Reviewing the model-only sheets is the guard;
`--real-min-conf 0.9` is a cruder one. Re-tagging renumbers tracks, so the tag
step moves an old `work/tags/<clip>/reject.txt` aside, and a review older than
the tags is ignored.

**It helps the misses with no box at all.** A real firebrand with a thin yellow
box was seen by the model and dropped by the tracker; more training will not
fix that (see the table above).

Also changed on 2026-10-23, with or without `--real-positives`: when
`negatives.txt` gives at least 4 checked firebrand-free runs, the synthetic
embers are painted only onto those. Clip frames are full of real embers nobody
labelled, and painting onto them taught each one as "not a firebrand".

### If the model tags things when there are no firebrands

Spontaneous tags on quiet footage mean the model has never been shown a scene
with nothing in it. Its training scenes are synthetic embers painted onto your
footage, and before 2026-10-02 every one of them had embers. The backgrounds
were also the first 12 frames of only the first few clips, full of real embers
labelled "not a firebrand", stitched together so the scene jumped every 12
frames. So the model expects firebrands everywhere and settles for texture when
there are none.

**Quick, no retraining:** keep a track only if the model was confident on at
least one of its detections. The faint parts of real tracks survive; texture
the model half-believes does not.

```bash
bash scripts/04-submit_job.sh tag -- --force --overlay --min-track-conf 0.8
```

Try 0.7 to 0.9 and compare the overlays. It can also drop a few genuinely
faint tracks, so this is a stopgap.

**The fix: show it real empty footage.** List stretches where nothing is in
view in `work/negatives.txt`, as frame numbers or as times in the video:

```
# clip         frames, or times as VLC shows them (m:ss or h:mm:ss)
clip3          0-150
clip5          400-520, 900-1010
quiet_30min    0:00-6:40, 9:15-22:30
clip8                                   # the whole clip
```

**A long firebrand-free video is the best material there is**, as long as it
comes from the same camera and view as the clips you tag (the mask is applied
to it too). To use one:

1. Put it in a `negclips/` folder next to `clips/`, not in `clips/`. Detect
   and tag process everything in `clips/`, and at 4K they would spend many hours
   on it for nothing. For a file of several GB, upload it in the Cloud Console
   (Storage, your bucket, create folder `negclips`, Upload) rather than through
   Cloud Shell, whose disk is 5 GB. `03-upload_inputs.sh` also uploads a local
   `negclips/` folder.
2. Watch it (2x speed is fine) and write the stretches with no firebrands into
   `work/negatives.txt` as times, using the file name without `.mp4`. The edges
   need not be exact: 0.25 s is trimmed off each end of a time range. Leave out
   anything you are unsure of; every block that is used is checked anyway.
3. Upload and retrain:

```bash
bash scripts/03-upload_inputs.sh        # uploads negatives.txt
bash scripts/04-submit_job.sh train -- --force
bash scripts/06-jobs.sh log fb-train-...  # the name 04 printed: the negatives lines, see below
bash scripts/04-submit_job.sh tag -- --force --overlay
```

With that file, the train step:

- **samples across all of it.** The listed footage is cut into 32-frame blocks.
  Training takes the middle 16 frames of up to 40 blocks (`--max-neg-frames
  640`) spread evenly over everything listed, so 30 minutes gives 40 different
  moments (light, smoke, wind) rather than its first half-minute. Each block
  costs a seek, not a decode from the start of the file.
- **holds a quarter out.** Every 4th block is never trained on. The eval step
  counts the tracks the model invents on up to 320 of those frames
  (`--max-eval-neg-frames`) at every threshold, and picks the best threshold
  that invents at most 1 per 100 frames (`--max-empty-fp`). Before 2026-10-22
  that count was made on frames the model had trained on, which flatters it.
- **checks every block first.** The classical detector runs on each block. If
  a track lasts 6+ frames and really travels (30 px at 1920 wide), the block is
  not used and the log says where:
  `!! quiet_30min 12:31.2-12:32.5 (frames ...): something moves like an ember --
  12:31.4 at x=1204 y=880 (7 frames)`. Look at those times. If it is a
  firebrand, take that stretch out of `negatives.txt`. If more than half the
  blocks are dropped, something else in the scene moves (leaves, a flag, a
  light).
- **trains on what the model gets wrong.** If there is a model from an earlier
  run, the train step (on the GPU) runs it on the firebrand-free frames and
  takes tiles where it fires: up to half the real negatives (`--hard-negatives`,
  `--mine-thresh 0.3`). The log line `the current model fired on N of M
  firebrand-free frames` is the problem being fixed, measured; it should fall
  from one training run to the next.
- adds the real "nothing here" tiles (25% of the training set, `--neg-frac`),
  and renders half the synthetic embers onto firebrand-free frames from the
  blocks that passed the check, so those backgrounds carry your camera's real
  noise without unlabelled real embers.

Cost: each 4K frame takes a few seconds of CPU (the rolling median and edge
map), so the defaults add roughly 20 to 40 minutes to a train job, well under a
dollar. Worker processes share the training blocks; the held-out check reads
one block at a time. `--max-neg-frames 1280` doubles the variety at double that
cost.

For short clips, `suggest_negatives.py` proposes stretches where the classical
detector found nothing for 2 s or more, with the times to look at, and flags
the ones where the model invented tracks:

```bash
bash scripts/05-gcs_sync.sh review && bash scripts/05-gcs_sync.sh tags
python3 suggest_negatives.py            # -> work/negatives.suggested.txt
#   watch each stretch; copy the ones you agree with into work/negatives.txt
```

**Only list stretches you are sure are empty.** A frame with one faint real
ember in it teaches the model that faint embers are background, which is the
population your saltation contacts are in. The check catches what the
classical detector can see, not every faint ember. When unsure, leave it out.

### Where things live in the bucket

```
gs://BUCKET_PATH/
  clips/                        your footage                    (03 uploads)
  negclips/                     firebrand-free videos only      (Console or 03)
  masks/left_front.json         the mask named by MASK in .env  (03 uploads)
  work/clips/<clip>/            detect: tracks.csv, review/, audit.json, reject.txt
  work/data/tiles.npz           training tiles
  work/runs/streak/             best.pt, last.pt, history.json, report.json
  work/tags/<clip>/             tag: tracks.csv, detections.csv, labels/, labels_obb/, overlay.mp4
  work/logs/<job>/task<N>.log   the full output of every task
```

### Resuming, retries and Spot

Every stage writes straight into the bucket and marks itself done only at the
end, so re-submitting a step skips whatever already finished. Training goes
further: it saves `last.pt` every epoch and a new run continues from the last
finished epoch. The job templates retry a task automatically, up to 3 times,
when the failure was a Spot preemption (Batch exit code 50001), and not for
real errors. So `PROVISIONING=SPOT` is safe: an interrupted job costs you the
epoch it was in, not the run.

### Cost guards

- **Nothing runs between jobs.** `bash scripts/06-jobs.sh running` lists
  anything queued or running, and says so plainly when nothing is billing.
- **Every step has a time limit** (`maxRunDuration`: 45 min for smoke, 4–6 h for
  the others; override with `--hours`). A hung job is killed rather than billing
  all weekend.
- **Stop a job** with `bash scripts/06-jobs.sh cancel JOB`. Finished stages stay.
- **Retire the old Workbench VM** if you created one: a stopped Workbench
  instance still bills about $15/month for its disk. Delete it with
  `bash cloud/workbench.sh delete` once anything you need from it is in the bucket.
- Budget alerts email you but stop nothing. `cloud/setup.sh` can create one.

### Running a job's exact command on your own machine

`batch_entry.py` reads the bucket through a folder, so any folder laid out like
the bucket works. This is a good way to debug a step without paying for a VM:

```bash
mkdir -p bucket/clips bucket/masks && cp clips/clip5.mp4 bucket/clips/ && cp masks/*.json bucket/masks/
FB_SHARE=./bucket python batch_entry.py run --stage detect --max-frames 60
```

### Two things worth knowing about the lab template

- **Spell out the whole command in the job, not just arguments.** This kit's
  first version relied on the image's `ENTRYPOINT` and put only arguments in
  the job's `commands` (`["smoke"]`). Batch ran `smoke` as the program and the
  task failed in under a second with exit code 127. The lab template repeats
  `python hardware_info.py` in `commands`, and that is the right instinct. The
  kit now sets `entrypoint` to `/opt/venv/bin/python` and `commands` to
  `["/app/batch_entry.py", ...]` in every job.
- **`IMAGE_NAME` and `IMAGE_TAG` in `.env` never reach the job.** The template
  hard-codes `gcp-example:latest` and the renderer only substitutes the
  location, project and repository. `render_job.py` fills the whole image URI.

### The old notebook route

`cloud/` (Workbench VM) and `notebooks/` still work, and the notebook is still
the right place to *look* at results. For anything that computes, use the
steps above.

---

## Scripts, not notebooks, for anything slow

A Jupyter kernel holds everything in memory. When it reconnects (and on a long
run it will) you lose every variable, and the only way back is to start over.
Notebooks are the wrong tool for stages that take tens of minutes.

`run_all.py` is the whole pipeline as a resumable script. It is what every
Batch job runs, and it runs the same way on your own machine:

```bash
python run_all.py --clips clips/ --work work --mask masks/left_front.json --stage detect
python run_all.py --clips clips/ --work work --stage tiles,train,eval
python run_all.py --clips clips/ --work work --stage tag
```

Stages: `detect` → `tiles` → `train` → `eval` → `tag`. `--stage` takes one,
a comma list, or `all`. Redo one with `--force`. Between `detect` and `tiles`,
review the contact sheets and list the non-firebrand track IDs in
`work/clips/<clip>/reject.txt`.

**Use the notebook for looking, the script for producing.** Every stage leaves
files the notebook loads in seconds, so plots and diagnostics stay interactive
without holding an hour of compute in a kernel that might drop.

---

## Stage 0 — check the install, before touching your data

```bash
python tests/benchmark.py --ablate --channels
```

Self-contained (uses the bundled sample frame), takes about a minute, and
reproduces every number above. If `shipped defaults` comes back at P = 1.00 with
0 ID switches, the install is good.

---

## Where your clips go

For local runs there is no upload step: everything runs on files already on
your disk. (For Batch, `scripts/03-upload_inputs.sh` copies `clips/` to the
bucket.) Paths in these examples like `clips/eaton_01.mp4` are placeholders for
*your* filenames.

Either make a folder inside the kit and copy clips into it:

```bash
mkdir clips          # then copy your .mp4 files in
ls clips             # confirm what they are actually called
```

or leave them where they are and pass the full path. On Windows in Git Bash,
the C: drive is `/c/`, and **paths containing spaces need quotes**:

```bash
python make_mask.py "/c/Users/Hayden Liu/Downloads/eaton footage/cam1.mp4" \
    --out masks/left_front.json
```

If a path is wrong, the error tells you the working directory, what the folder
actually contains, and lists video files it can find nearby.

Supported: whatever OpenCV can decode — `.mp4`, `.avi`, `.mov`, `.mkv`. Some
DVRs export `.dav` or H.265, which OpenCV often cannot read; convert first and
keep the quality high, since compression is what destroys these objects:

```bash
ffmpeg -i input.dav -c:v libx264 -crf 18 -an clips/cam1.mp4
```

---

## Stage 1 — draw the mask, once per camera angle

```bash
python make_mask.py clips/YOUR_CLIP.mp4 --out masks/left_front.json
```

Click to add points, ENTER to close a polygon, `s` to save. Press `p` for a
max-projection view, which shows where embers actually fly so you can see
whether a polygon is about to throw away the interesting region.

**Exclude glass and painted metal that reflects the sky.** A reflection is a
mirrored duplicate of a real firebrand: it double-counts flux and generates
trajectories that are physically impossible, which quietly poisons every
saltation statistic downstream. This is the one manual step nobody can do for
you — an earlier version of this kit shipped guessed polygons for the Left Front
camera, and rendered over the real frame they covered driveway instead of glass.
The two burned-in overlay boxes (timestamp, camera label) *are* measured and are
pre-loaded.

### What to draw polygons around

For the Ranch Top Rd 'Left Front' camera, in order of how much damage skipping
each one does. A starter mask is in `masks/left_front_starter.json` — treat it
as a first draft, not an answer.

**A. Vegetation — the hedge and lawn strip across the middle.** The important
one, and the least obvious. Wind-blown leaves are *real motion*, so neither
background subtraction nor stabilisation removes them: the median can't cancel
something that genuinely moves, and stabilisation only corrects the camera. A
swaying leaf edge catching the glow reads as a short bright streak, frame after
frame, from a slightly different place each time — which can even survive the
3-frame coherence rule, because the motion is smooth. This is the one confuser
in the scene that defeats every other defence in the pipeline.

**B. The left wall, light fixture, and the metal handrail.** The rail is
specular, permanently bright, and already streak-shaped. It's static, so the
median handles it in principle — but it sits at maximum contrast, which is
exactly where sub-pixel shake leaves the largest residual.

**C. The street beyond the hedge.** Optional. Embers there are far away and
below your resolution limit, and passing headlights are large moving bright
objects. Cutting it also speeds up every run.

**Do not exclude the driveway.** Pavement texture does generate false positives,
but that is what stabilisation, edge suppression and the 3-frame rule are for —
and the ground plane is where saltation contacts happen, so masking it removes
the measurement you are here to make.

### How much should you mask?

There is no target percentage, and aiming for one will mislead you — the
fraction of *pixels* removed says nothing about what you lost, because the
regions worth cutting are rarely the regions where the measurement happens.

Measured on the sample frame, the driveway is **57% of the frame**, and every
mask variant below keeps ~98% of it:

```
mask                        % frame cut   % of driveway kept   % of single-frame candidates cut
overlays only                      2.4%                98.7%                              6.6%
B + overlays                      18.9%                97.8%                             22.4%
B + A + overlays                  28.6%                97.7%                             36.3%
everything (starter mask)         44.2%                97.7%                             78.9%
```

So "44% of the frame" sounds alarming and costs 2% of the ground plane. The
number that moved was candidates, and almost all of that is region C — the
street holds 47% of the single-frame candidates on its own, because that is
where the airborne ember cast is. Those are real embers; they are just not
*saltating*, and they are past the distance where you can resolve a trajectory.

Two numbers to watch instead of a percentage:

- **accepted tracks lost** — the actual cost. Keep it low.
- **ground plane kept** — above ~95%. A mask that clips a corner of the driveway
  biases *which* hops you observe, and a biased sample of hop lengths is worse
  than a smaller unbiased one.

Both are reported by:

```bash
python run_pipeline.py clips/YOUR_CLIP.mp4 --out work/check \
    --mask masks/left_front_starter.json --check-mask
```

Rough guidance for this camera: **~19% (B + overlays) is a sane starting point.**
Add the vegetation (~29%) if the heatmap shows the hedge is hot. Only go to 44%
if you are strictly measuring ground contacts and are content to discard the
airborne population — and note that the shipped starter mask, run through
`--check-mask`, flags itself as removing about a quarter of accepted tracks.

### Better: let the data draw it

Every run writes `fp_heatmap.png` — rejected candidates as a red density map,
accepted tracks as green dots, both on your frame. Run once with `--no-mask`,
open it, and mask where the red is hot and the green is absent. Where a region
has both, leave it in and let the tracker do the work.

That ordering matters. Vegetation is a genuine judgement call: masking the hedge
throws away any ember that flies in front of it, and on a windy night that may
be a lot of them. The heatmap tells you which cost is larger *on your footage*
instead of making you guess from a still frame — which is how I put the
reflection polygons in the wrong place in the first version of this kit.

Mask specs are stored in normalized coordinates, so one mask works across
resolutions (the sample frame is 1917×1079, not 1920×1080 — an exact-size check
would have silently skipped the mask entirely).

---

## Stage 2 — auto-labels, no training

```bash
python run_pipeline.py clips/eaton_01.mp4 --out work/eaton_01 \
    --mask masks/left_front.json --overlay --max-frames 300
```

Start with `--max-frames 300`. Get one clip right before running forty.

Writes to `work/eaton_01/`:

| file | what it is |
|---|---|
| `audit.json` | **read this first** — IR mode, duplicate frames, channel separability |
| `tracks.csv` | one row per accepted track, with a ballistic-fit residual column |
| `detections.csv` | one row per detection: x, y, streak length, orientation, flux |
| `review/sheet_*.png` | contact sheets for verification |
| `labels/*.txt` | YOLO-format boxes (smallest upright box around the streak), one file per frame |
| `overlay.mp4` | detections drawn on the clip |

**Look at `overlay.mp4` before anything else.** Most bugs in this pipeline are
obvious in one frame and invisible in every metric.

### Pre-flight checks that actually matter

`audit.json` reports three things that will silently corrupt your results:

- **IR night mode.** If the camera flips to monochrome, the blue channel stops
  helping and the pipeline falls back to grayscale (with the recall cost above).
- **Duplicate frames.** Many DVRs advertise 30 fps by repeating frames from a
  15 fps sensor. If the duplicate fraction is near 0.5, your true capture rate
  is half what the container says and **every velocity you measure is wrong by
  2x**.
- **Channel separability** on your actual clips, not on the one frame these
  defaults were tuned on.

### Exposure time

If you know the camera's exposure time, pass `--exposure 0.002`. Then streak
length converts directly to speed: **speed = L / t_exposure**, an instantaneous
velocity per detection from a single frame, before any tracking.

If you don't, `track.estimate_step_ratio` recovers the equivalent ratio from the
data by asking, for each streak, how far along its own direction the next frame's
detections lie. Note the ratio it returns is defined against *measured* streak
length, which includes PSF broadening, so it is self-consistent for prediction
but biased low as an estimate of `(1/fps)/exposure`. Getting the real exposure
from the camera is worth the effort — it is the only thing standing between you
and absolute speeds.

---

## Stage 3 — verification (a few hours of your time, total)

Drawing a box takes ~4 seconds. Saying yes/no to one already drawn takes ~1. And
a track of six detections is **one** decision instead of six — roughly a 25x
multiplier before you write any model code.

1. Open `review/sheet_*.png`. Each row is one track, shown as a strip of crops
   in time order. A real firebrand sits still in the middle of every cell while
   the background slides past; a false positive is static texture in all of them.
2. Note the IDs that are not firebrands.
3. Re-run with `--reject 12,47,51,88`.

Keep `negatives.csv`. Every rejected track is a **labelled hard negative** mined
from your own footage — a paver joint, a compression block, a reflection — and
those are worth far more to the model than random background crops, because they
are exactly the mistakes it would otherwise make.

At 24 tracks per sheet and ~30 s per sheet, 800 tracks is about half an hour.

---

## Stage 4 — synthetic training data

800 verified tracks are not a large training set. They are an excellent
*parameter estimate* for a generator that can produce an unlimited one.

A firebrand is a moving point emitter integrated over the exposure. That is not
an approximation — it is the same forward model, with parameters you sample,
which is why synthetic data works far better here than it usually does.

```python
from firebrand import Config, synth as S, dataset as DS
import pandas as pd

cfg  = Config()
rows = pd.read_csv("work/eaton_01/tracks.csv").to_dict("records")
cfg.synth = S.fit_config_to_tracks(rows, cfg.synth)     # match YOUR distributions

X, Y, frames, gt = DS.build_from_synthetic(background_frame, 400, cfg)
DS.save_tiles("data/tiles.npz", X, Y)
```

Three details decide whether the model transfers:

1. **Real backgrounds.** Composite onto frames from your own camera. Synthetic
   backgrounds lack your pavement texture, which is the exact confuser the model
   must learn to reject.
2. **Additive, in linear light.** A glowing object adds photons; it does not
   alpha-blend. Compositing in gamma space gives the wrong brightness profile
   and the model learns the wrong edge statistics.
3. **Re-encode through the same codec** (`reencode_h264=True`). Otherwise the
   model learns "real embers have compression ringing, synthetic ones don't" and
   collapses on real footage.

And: sample from your *measured* distributions, not from uniforms. That is the
most common way synthetic-data pipelines quietly fail.

---

## Stage 5 — the model

### Smoke-test first

```bash
bash scripts/04-submit_job.sh smoke  # on Batch: the first job after building the image
python tests/smoke_train.py          # locally: ~15 s on a GPU, ~60 s on CPU
```

Runs the entire torch path at toy scale: 60 tiny tiles, model construction, a
loss-decreases check, 2 epochs, checkpoint save and reload, **an interrupted
run resumed from `last.pt`**, sliding-window inference on the GPU, and tracks
out the far end. Nine stages, each reporting PASS/FAIL independently so a
failure names the broken piece instead of handing you a traceback.

Run it on every new machine or image **before** starting a long run. A GPU
machine bills from the moment it starts, so finding a broken import 20 minutes
into training costs money and momentum.

It also matters for a specific reason: PyTorch could not be installed in the
environments where this kit was written or rebuilt for Batch, so `model.py`,
`train.py` and `infer.py` (and the resume logic) have never actually executed.
Their tensor shapes and parameter count are verified arithmetically and
everything around them is tested end to end, but the first real execution is
the smoke job.


```python
from firebrand import train as TR
model, hist = TR.train(X, Y, cfg.train, out_dir="runs/streak")
```

Two decisions do most of the work, and neither is the architecture.

**The input is time, not colour.** Channels are residual frames at t−1, t, t+1
rather than R, G, B. A network given one frame is being asked "is this bright
thing static?" from an image that cannot answer it — the question isn't hard, it
is underdetermined. This is a dataloader change and it is the single biggest
lever in the pipeline.

**The output is a mask, not a box.** Regressing four box coordinates to
sub-pixel precision from a 7-pixel object is numerically unstable, and IoU ≥ 0.5
is meaningless at that size — a one-pixel error already fails it. A dense mask
is well-conditioned, needs less data, and gives you streak length and
orientation directly, which you need for the physics anyway.

The network is a 3-level U-Net, ~0.48M parameters at `base_ch=16`. That is
plenty: this is a low-level texture task, not a semantic one. Bigger backbones
overfit a small real set and train slower for no gain.

**Colab:** ~8k tiles of 256 px at batch 16 fits a free-tier T4 and runs 30
epochs in 15–25 minutes. On CPU, drop to `tile=192, epochs=12`.

Watch `val_f1`, not loss — loss on a 1-in-1500 class is dominated by background
and will keep improving while detection quality doesn't. `pos_weight` is set
automatically from the actual imbalance in your tiles (~40 here); leaving it at
1 makes the model predict nothing while showing an excellent loss curve.

### If you have to use YOLO

The lab's README commits to YOLO. It can work, but not out of the box:

- **P2 head** (stride 4, e.g. `yolo11-p2.yaml`). Default `imgsz=640` letterboxes
  1920×1080 by 3×, turning a 7 px streak into 2.3 px — a quarter of one stride-8
  grid cell, below what the architecture can represent.
- **512×512 tiles at native resolution**, SAHI-style tiling at inference. Never
  resize the frame.
- `mosaic=0.0` — mosaic augmentation downsamples and erases objects this small.
- Feed the **3-frame residual stack** in place of RGB. Change the dataloader,
  not the architecture.

---

## Stage 6 — evaluation

```python
from firebrand import evaluate as E
E.print_report(E.report(dets, tracks, gt))
```

**Do not use mAP.** At 7 px, a one-pixel centroid error drops IoU below 0.5, so
`mAP@0.5` reports a genuinely good detector as a failure and you end up tuning
against quantisation noise.

Instead:

- Match on **centre distance ≤ 5 px**.
- Score **tracks**, not frames. A tracker that splits one ember into four scores
  fine on any per-frame metric while ruining your saltation statistics —
  `fragmentation` is the column to watch.
- **Ballistic residual** (`tracks.csv`) is a validation signal that needs no
  labels at all: fit gravity + drag to each track and report RMS residual. ID
  switches between two different embers can't be fit by one parabola and show up
  as large residuals. Most tracking projects don't have a free ground-truth
  proxy like this. Sort by it and inspect the worst.

---

## Stage 7 — pixels to metres

Not implemented here, but the pipeline outputs what it needs.

**The driveway pavers are your calibration target.** They are a regular grid of
known-size rectangles lying in the ground plane — measure a few on site and
`cv2.findHomography` gives you a ground-plane calibration with no checkerboard.
Undistort the fisheye first; the straight paver joints also let you
self-calibrate the distortion from line-straightness alone.

This matters because **saltation contacts happen on the ground plane**, so every
impact and rebound point converts to real metres exactly, with no depth
ambiguity. With one camera the hops in between need an assumption: constrain
each hop to a vertical plane containing the local wind direction (your WindNinja
run gives you that), anchored at the two ground-contact points you can locate
exactly.

Per-hop quantities to log: hop length, apex height, impact and rebound angles,
restitution *e* = v_out/v_in, surface residence time, and integrated brightness
as a size/temperature proxy.

---

## Layout

```
firebrand/
  config.py     every tunable, with the reasoning for each default
  frames.py     decode, frame sources, ROI masks, pre-flight audit
  detect.py     stabilise -> blue channel -> top-hat -> rolling median -> streaks
  track.py      linking, step-ratio self-calibration, acceptance, ballistic check
  review.py     contact sheets and rejection handling
  synth.py      physically-grounded streak rendering and clip generation
  dataset.py    residual stacks, tiling, augmentation (torch-free builder)
  model.py      TinyUNet + weighted BCE/Dice loss
  train.py      training loop
  infer.py      sliding-window inference -> detections -> tracks
  evaluate.py   distance matching, track metrics, detectability filtering
  negatives.py  firebrand-free footage: negatives.txt, sampling, held-out split, check
  reallabels.py real firebrands as labels: verified tracks + reviewed tags
  pathoverlay.py every firebrand's whole path, drawn on the video
  idcheck.py    how doubtful each hop join is, so the worst can be looked at first
make_mask.py     click-to-draw exclusion mask editor
path_overlay.py  overlay video with whole paths, from tags already made
id_browser.py    one ID at a time, its whole path: are the IDs one ember each?
run_pipeline.py  CLI for stages 1-3, one clip
run_all.py       every stage, resumable, shardable -- what Batch jobs run
batch_entry.py   container entrypoint: bucket paths, logs, hardware record
evaluate_tags.py tagged real clips vs your verified tracks: recall, precision
suggest_negatives.py proposes firebrand-free stretches for work/negatives.txt
tests/benchmark.py   end-to-end benchmark, ablation, and --saltation (identity through bounces)
tests/smoke_train.py torch path check, including resume (the `smoke` step)
tests/test_negatives.py  sampling of firebrand-free footage (seconds, no video)
tests/test_reallabels.py training on real firebrands (seconds, no video)
tests/test_pathoverlay.py whole-path overlay (seconds, no footage)
tests/test_idcheck.py    join diagnostics (seconds, no footage)
tests/test_id_browser.py which IDs are offered, and the verdict file (seconds)

Cloud Batch (the lab's gcp-example workflow)
.env.example             project, bucket, region, machines (copy to .env)
Dockerfile               the one image every job runs
requirements-batch.txt   what the image installs
templates/               job.gpu / job.cpu Batch job templates
scripts/00-06            setup, build, upload, submit, sync, watch
scripts/render_job.py    the step menu; fills a template

cloud/                   the old Workbench notebook route
notebooks/Firebrand_Colab.ipynb
```

---

## Known limits

- **Recall after acceptance is ~0.70** on the benchmark (0.45 before the
  2026-09-28 tracker change), against ~0.74 raw. That
  is by design — requiring three coherent frames costs detections and buys
  precision — and it is the reason to train the model at all: the network sees
  three frames at once and can recover faint, short streaks the shape gate
  rejects.
- **Track stitching is off by default.** `track.stitch()` exists and rejoins
  fragments, but on the benchmark (fragmentation already 1.12) it lost more
  tracks than it merged. Turn it on if your fragmentation exceeds ~1.3.
- **The benchmark is synthetic.** It proves the mechanics work and makes the
  ablations honest. It does not predict field accuracy, because real ember
  brightness and shape distributions differ from the generator's priors. Fit the
  generator to verified real tracks before trusting the numbers.
- **Everything photometric was tuned on one frame** (Left Front, 00:05:36).
  Re-run the audit on your own clips.
