#!/usr/bin/env python3
"""Flip through firebrand IDs one at a time and watch each ember's whole path.

    pip install opencv-python numpy pandas   # on your laptop; Cloud Shell has no screen
    python3 id_browser.py --clip clip5                  # the hop trajectories, clearest first
    python3 id_browser.py --clip clip5 --sort suspect   # the doubtful joins first
    python3 id_browser.py --clip clip5 --by track       # one track at a time, not one ember
    python3 id_browser.py --clip clip5 --whole-frame    # the camera's own view, not zoomed in
    python3 id_browser.py --clip clip5 --export 40      # no window: 40 stills to work/idcheck/

WHY THIS EXISTS
A trajectory_id is meant to be one ember from its first frame to where it comes
to rest, across every bounce. If a saltating ember instead comes out as three
IDs, every hop length is measured from the wrong pieces; if two embers in a
shower come out as one ID, so is every number taken from it. The overlay video
(path_overlay.py) draws all of them at once, which is the right picture for
"how busy was this clip" and the wrong one for "is THIS ember one ember". So:
one ID on screen at a time, its whole path, and the traffic around it drawn
faintly so you can see the neighbour it might have jumped to.

ON SCREEN
  * the ember's whole path in its own colour, a dot per frame, cropped and
    zoomed so a 7 px ember is actually visible on a 4K frame -- or the whole
    frame as the camera saw it, with `--whole-frame` or the `0` key;
  * its ID written beside it, and a ring round it whenever the path is too
    small on screen to find by eye (which the unzoomed view always is);
  * the green box on the frames it is detected in, a circle where it starts,
    a square where it ends, a cyan ring if it ended at a resting ember;
  * a diamond at each CONTACT -- the join between two tracks, i.e. exactly the
    place where this tool is asking "is the thing after the bounce the same
    ember as the thing before it?";
  * other embers' detections nearby in grey (`o`), the thing a path that hops
    between neighbours shows up against.

VERDICTS
Press 1-4 and the judgement goes to work/idcheck/<clip>_<by>.csv at once. That
file is the point of the tool: it is the first ground truth the project has
about identity, it turns "the IDs look about right" into a number, and the risk
score (firebrand/idcheck.py) stays a guess until it can be checked against it.

MOVE                                   JUDGE
  n / p    next / previous ember         1   good: one ember, whole path
  N / P    next / previous UNJUDGED      2   split: this ember is also under other IDs
  g        go to an ID (digits, Enter)   3   merged: this ID holds more than one ember
  x        zoom to the next CONTACT      4   unsure
  space    play / pause this ember       u   clear this ember's verdict
  d / .    next frame      a / ,  back
  ] / [    10 frames on / back
  + / =  - zoom     i j k l   pan        VIEW
  0        zoom to the ember / whole      w   whole path / only what has happened
           frame as the camera saw it
  s        save this view as a JPG       o   other embers on / off
  ? help   q / Esc  quit                 c   contact markers on / off

Runs on tags already made: no model, no GPU, no job. Trajectories are rebuilt
in memory from detections.csv with the same rules the tag stage uses, so this
works on any tag set, including the ones in the bucket whose detections.csv was
never given a trajectory_id column.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from firebrand import detect as D, idcheck as IC, pathoverlay as PO, track as T, trajectory as TJ  # noqa: E402
from firebrand.frames import VIDEO_EXTS  # noqa: E402
from firebrand.reallabels import read_csv_or_empty  # noqa: E402
from tag_tool import Frames  # noqa: E402   (the same frame cache the hand tagger uses)

GREY = (110, 110, 110)        # other embers: there to be seen past, not read
CYAN = (255, 255, 0)
WHITE = (255, 255, 255)
VERDICTS = {ord("1"): "good", ord("2"): "split", ord("3"): "merged", ord("4"): "unsure"}
COLUMNS = ["ember_id", "by", "verdict", "n_det", "n_tracks", "n_hops", "crowding",
           "risk_worst", "frame_start", "frame_end", "when"]


# ---------------------------------------------------------------------------
# the embers
# ---------------------------------------------------------------------------

@dataclass
class Ember:
    """One ID and everything the panel and the drawing need about it."""
    id: int
    frames: np.ndarray                  # (n,) frame numbers, rising
    rows: np.ndarray                    # (n, 5) x, y, L, W, theta
    track_ids: list = field(default_factory=list)
    contacts: list = field(default_factory=list)    # [(frame, x, y)] the joins
    crowding: float = 0.0
    risk_worst: float = 0.0
    joins: list = field(default_factory=list)       # idcheck rows for this ember
    landed: tuple | None = None                     # (x, y) of the resting ember it reached

    @property
    def n_det(self):
        return len(self.frames)

    @property
    def n_hops(self):
        return len(self.contacts)

    def bbox(self, pad):
        x0 = float(np.min(self.rows[:, 0])) - pad
        y0 = float(np.min(self.rows[:, 1])) - pad
        x1 = float(np.max(self.rows[:, 0])) + pad
        y1 = float(np.max(self.rows[:, 1])) + pad
        return x0, y0, x1, y1

    def at(self, frame):
        """The detection on this frame, or None."""
        k = int(np.searchsorted(self.frames, frame))
        return self.rows[k] if k < len(self.frames) and self.frames[k] == frame else None


def tracks_from(df):
    """detections.csv rows -> track objects, as trajectories.py builds them."""
    out = []
    for tid, g in df.sort_values("frame").groupby("track_id"):
        dets = [D.Detection(int(r.frame), r.x, r.y, r.L, r.W, r.theta, r.peak, int(r.area), r.flux)
                for r in g.itertuples()]
        out.append(T.Track(int(tid), dets))
    return out


def parse_contacts(spec):
    """'120:31.5,884.0;131:44.0,901.2' -> [(120, 31.5, 884.0), ...]"""
    out = []
    for part in str(spec or "").split(";"):
        if ":" not in part:
            continue
        f, _, xy = part.partition(":")
        x, _, y = xy.partition(",")
        try:
            out.append((int(f), float(x), float(y)))
        except ValueError:
            continue
    return out


def build_embers(df, tracks, resting, width, by):
    """(embers, label) -- one Ember per ID, by trajectory (an ember across its
    bounces) or by track (one unbroken piece).

    Trajectories are rebuilt here rather than read from trajectories.csv: the
    bucket's tag sets do not all carry a trajectory_id, and rebuilding keeps the
    IDs, the contacts and the risk scores all from one pass over one rule set.
    """
    scale = width / 1920.0
    cfg = TJ.TrajConfig()
    by_track = {int(t.id): t for t in tracks}
    if by == "track":
        traj_of = {int(t.id): int(t.id) for t in tracks}
        crowd = TJ.crowding(tracks, traj_of, scale=scale) if tracks else {}
        embers = []
        for t in tracks:
            dets = sorted(t.dets, key=lambda d: d.frame)
            embers.append(Ember(
                id=int(t.id),
                frames=np.array([d.frame for d in dets], int),
                rows=np.array([[d.x, d.y, d.L, d.W, d.theta] for d in dets], float),
                track_ids=[int(t.id)], crowding=round(float(crowd.get(int(t.id), 0.0)), 2)))
        return embers, "track"

    rows, traj_of = TJ.build(tracks, resting, cfg, scale=scale)
    crowd = TJ.crowding(tracks, traj_of, scale=scale) if tracks else {}
    joins = IC.join_rows(tracks, cfg, scale)
    IC.annotate(rows, joins)
    joins_by_from = {}
    for j in joins:
        joins_by_from.setdefault(j["from_track"], []).append(j)
    rest_by_id = {int(r["ember_id"]): r for r in (resting or [])}

    embers = []
    for r in rows:
        ids = [int(t) for t in str(r["track_ids"]).split()]
        dets = sorted((d for i in ids for d in by_track[i].dets), key=lambda d: d.frame)
        landed = rest_by_id.get(int(r.get("landed_resting_id", -1)))
        embers.append(Ember(
            id=int(r["trajectory_id"]),
            frames=np.array([d.frame for d in dets], int),
            rows=np.array([[d.x, d.y, d.L, d.W, d.theta] for d in dets], float),
            track_ids=ids, contacts=parse_contacts(r.get("contacts")),
            crowding=float(r.get("crowding", 0.0) or 0.0),
            risk_worst=float(r.get("risk_worst", 0.0) or 0.0),
            joins=[j for i in ids for j in joins_by_from.get(i, [])],
            landed=None if landed is None else (float(landed["x"]), float(landed["y"]))))
    return embers, "trajectory"


# ---------------------------------------------------------------------------
# which ones, in what order (kept pure: tests/test_id_browser.py)
# ---------------------------------------------------------------------------

def select(embers, only="hops", min_det=0, judged=()):
    """The embers worth flipping through.

    A clip holds tens of thousands of IDs and almost all of them are a two-frame
    streak crossing the sky, which says nothing about identity. "hops" keeps the
    ones that were joined across a contact -- the only ones where the question
    this tool asks can even be wrong."""
    judged = set(judged)
    out = []
    for e in embers:
        if e.n_det < min_det:
            continue
        if only == "hops" and e.n_hops < 1:
            continue
        if only == "landed" and e.landed is None:
            continue
        if only == "pending" and (e.n_hops < 1 or e.id in judged):
            continue
        out.append(e)
    return out


def order(embers, sort="crowding"):
    """crowding: emptiest patch of sky first, where the eye can actually judge.
    suspect: the doubtful joins first (firebrand/idcheck.py).
    hops / length / id: self-explanatory."""
    keys = {
        "crowding": lambda e: (e.crowding, -e.n_det),
        "suspect": lambda e: (-e.risk_worst, e.crowding),
        "hops": lambda e: (-e.n_hops, e.crowding),
        "length": lambda e: (-e.n_det, e.crowding),
        "id": lambda e: e.id,
    }
    if sort not in keys:
        raise SystemExit(f"--sort {sort!r}: one of {', '.join(sorted(keys))}")
    return sorted(embers, key=keys[sort])


# ---------------------------------------------------------------------------
# verdicts
# ---------------------------------------------------------------------------

def read_verdicts(path):
    df = read_csv_or_empty(Path(path))
    if not len(df) or "ember_id" not in df:
        return {}
    return {int(r.ember_id): str(r.verdict) for r in df.itertuples()}


def write_verdicts(path, by, embers_by_id, verdicts):
    """Rewritten whole each time: a few hundred rows, and never half a file."""
    import pandas as pd
    rows = []
    for eid, v in sorted(verdicts.items()):
        e = embers_by_id.get(eid)
        rows.append(dict(
            ember_id=eid, by=by, verdict=v,
            n_det=e.n_det if e else -1, n_tracks=len(e.track_ids) if e else -1,
            n_hops=e.n_hops if e else -1, crowding=e.crowding if e else -1,
            risk_worst=e.risk_worst if e else -1,
            frame_start=int(e.frames[0]) if e else -1,
            frame_end=int(e.frames[-1]) if e else -1,
            when=time.strftime("%Y-%m-%d %H:%M:%S")))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    pd.DataFrame(rows, columns=COLUMNS).to_csv(tmp, index=False)
    tmp.replace(path)


# ---------------------------------------------------------------------------
# drawing one ember
# ---------------------------------------------------------------------------

def marker(img, xy, kind, col, s, th):
    x, y = int(round(xy[0])), int(round(xy[1]))
    if kind == "start":
        cv2.circle(img, (x, y), s, col, th, cv2.LINE_AA)
    elif kind == "end":
        cv2.rectangle(img, (x - s, y - s), (x + s, y + s), col, th, cv2.LINE_AA)
    elif kind == "contact":
        pts = np.array([[x, y - s], [x + s, y], [x, y + s], [x - s, y]], np.int32)
        cv2.polylines(img, [pts], True, col, th, cv2.LINE_AA)
    elif kind == "rest":
        cv2.circle(img, (x, y), int(s * 1.4), CYAN, th, cv2.LINE_AA)


def id_label(img, xy, text, col):
    """The ember's ID written beside it, dark-outlined so it reads over fire glow."""
    x = int(round(xy[0])) + 11
    y = int(round(xy[1])) - 9
    x = max(2, min(x, img.shape[1] - 10 * len(text) - 4))
    y = max(14, min(y, img.shape[0] - 4))
    for colour_, th in (((0, 0, 0), 3), (col, 1)):
        cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour_, th, cv2.LINE_AA)


def render_ember(frame, ember, upto=None, others=None, contacts=True, crop=(0, 0), k=1.0,
                 at_frame=None, label=True):
    """The ember's path drawn on `frame`, which is the crop ALREADY SCALED by k.

    Everything is drawn after the scaling, at fixed screen sizes, so that a
    40 px hop magnified eight times gets the same thin line and the same small
    markers as a path across the whole frame. Drawing first and magnifying
    afterwards buries the ember under its own annotation, which defeats the
    tool.

    upto: None for the whole path, or a frame number to draw only as far as it.
    others: (n, 5) rows of OTHER embers' detections, put in as grey -- the
    traffic that a wrong join would have come from.
    at_frame: where to put the ID and the locator -- the ember's position on
    that frame, or the nearest it has. label: write the ID beside it.

    When the whole path covers only a few screen pixels, which is what the
    unzoomed view of a 4K frame gives, a thin ring goes round it: at that size
    the path itself is a smudge and the picture is useless without a pointer to
    where the ember actually is."""
    x0, y0 = crop[:2]

    def to_screen(xy):
        return (float(xy[0]) - x0) * k, (float(xy[1]) - y0) * k

    out = frame
    if others is not None and len(others):
        out = out.copy()
        for row in others:
            ox, oy = to_screen(row[:2])
            cv2.circle(out, (int(round(ox)), int(round(oy))), 2, GREY, -1, cv2.LINE_AA)

    rows = ember.rows.copy()
    rows[:, 0] = (rows[:, 0] - x0) * k
    rows[:, 1] = (rows[:, 1] - y0) * k
    rows[:, 2:4] *= k                                   # the box scales with the picture
    path = PO.EmberPath(ember.id, ember.frames, rows)
    out = PO.PathOverlay([path], out.shape, labels=False, thickness=1) \
        .draw(out, 10 ** 9 if upto is None else int(upto) + 1)

    col = PO.colour(ember.id)
    marker(out, rows[0, :2], "start", col, 7, 1)
    marker(out, rows[-1, :2], "end", col, 7, 1)
    if contacts:
        for _f, cx, cy in ember.contacts:
            marker(out, to_screen((cx, cy)), "contact", WHITE, 11, 1)
    if ember.landed is not None:
        marker(out, to_screen(ember.landed), "rest", CYAN, 8, 1)

    if upto is not None:
        row = ember.at(upto)
        if row is not None:
            d = D.Detection(int(upto), *to_screen(row[:2]), row[2] * k, row[3] * k, row[4], 0, 0, 0)
            out = D.draw(out, [d], thickness=1)

    # where the ember is now: the anchor for the ring and the ID
    j = 0 if at_frame is None else int(np.clip(
        np.searchsorted(ember.frames, int(at_frame)), 0, len(ember.frames) - 1))
    here = rows[j, :2]
    span = max(float(np.ptp(rows[:, 0])), float(np.ptp(rows[:, 1])))
    if span < 40:
        cv2.circle(out, (int(round(here[0])), int(round(here[1]))), 20, col, 1, cv2.LINE_AA)
    if label:
        id_label(out, here, str(ember.id), col)
    return out


def caption(img, text, height=22):
    """A line of text under a still, so an exported JPG says which ID it is."""
    bar = np.zeros((height, img.shape[1], 3), np.uint8)
    cv2.putText(bar, text[:160], (6, height - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                WHITE, 1, cv2.LINE_AA)
    return np.vstack([img, bar])


def others_near(df, ember, frame, window, by_col):
    """Other embers' detections within `window` frames of `frame`."""
    if not len(df):
        return np.empty((0, 5))
    m = (df["frame"] >= frame - window) & (df["frame"] <= frame + window) & (df[by_col] != ember.id)
    return df.loc[m, PO.COLS].to_numpy(float)


# ---------------------------------------------------------------------------
# the window
# ---------------------------------------------------------------------------

class Browser:
    HELP = [
        "n/p ember   N/P unjudged   g go to id   x next contact   space play   d/a frame",
        "0 zoom/whole frame   +/- zoom   ijkl pan   w whole path   o others   c contacts",
        "1 good   2 split (ember is under other ids too)   3 merged (id holds 2+ embers)",
        "4 unsure   u clear   s save jpg   ? help   q quit",
    ]

    def __init__(self, video, df, embers, by, out_csv, view=(1600, 900), pad=60, fit=True):
        self.frames = Frames(video)
        self.df, self.by, self.out_csv = df, by, out_csv
        self.by_col = "trajectory_id" if by == "trajectory" else "track_id"
        self.all = embers
        self.by_id = {e.id: e for e in embers}
        self.view = view
        self.pad = pad
        self.i = 0
        self.contact_i = -1
        self.f = int(embers[0].frames[0])
        self.fit = bool(fit)             # crop to the ember, or the whole frame
        self.zoom = 1.0
        self.centre = None
        self.whole = True                # whole path, or only up to the current frame
        self.others = True
        self.contacts = True
        self.playing = False
        self.help = False
        self.typing = None               # "go to id" digits
        self.msg = ""
        self.verdicts = read_verdicts(out_csv)

    # -- state ---------------------------------------------------------------
    @property
    def e(self):
        return self.all[self.i]

    def goto(self, i, reset=True):
        self.i = max(0, min(int(i), len(self.all) - 1))
        if reset:
            self.f = int(self.e.frames[0])
            self.centre = None
            self.zoom = 1.0
            self.contact_i = -1
        self.msg = ""

    def goto_id(self, eid):
        for k, e in enumerate(self.all):
            if e.id == eid:
                self.goto(k)
                return True
        self.msg = f"id {eid} is not in this selection"
        return False

    def next_contact(self):
        """Put the view on the next contact: the frame and the spot where this
        ember's two tracks were joined, which is the thing being judged."""
        if not self.e.contacts:
            self.msg = "no contacts on this ember"
            return
        self.contact_i = (self.contact_i + 1) % len(self.e.contacts)
        f, x, y = self.e.contacts[self.contact_i]
        self.f = int(f)
        self.fit, self.centre, self.zoom = True, (x, y), max(self.zoom, 4.0)
        self.msg = f"contact {self.contact_i + 1} of {len(self.e.contacts)} at frame {f}"

    def next_unjudged(self, step):
        n = len(self.all)
        for k in range(1, n + 1):
            j = (self.i + step * k) % n
            if self.all[j].id not in self.verdicts:
                self.goto(j)
                return
        self.msg = "every ember in this selection has a verdict"

    def step_frame(self, by):
        lo, hi = int(self.e.frames[0]), int(self.e.frames[-1])
        self.f = max(lo, min(hi, self.f + by))

    def judge(self, verdict):
        if verdict is None:
            self.verdicts.pop(self.e.id, None)
            self.msg = f"cleared {self.e.id}"
        else:
            self.verdicts[self.e.id] = verdict
            self.msg = f"{self.e.id}: {verdict}"
        write_verdicts(self.out_csv, self.by, self.by_id, self.verdicts)

    # -- drawing -------------------------------------------------------------
    def window_box(self, shape):
        H, W = shape[:2]
        if not self.fit:
            return 0, 0, W, H
        x0, y0, x1, y1 = self.e.bbox(self.pad)
        if self.zoom != 1.0 or self.centre is not None:
            cx, cy = self.centre or ((x0 + x1) / 2, (y0 + y1) / 2)
            w, h = (x1 - x0) / self.zoom, (y1 - y0) / self.zoom
            x0, y0, x1, y1 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
        x0, y0 = max(int(x0), 0), max(int(y0), 0)
        x1, y1 = min(int(x1), W), min(int(y1), H)
        if x1 - x0 < 16 or y1 - y0 < 16:        # never a degenerate crop
            return 0, 0, W, H
        return x0, y0, x1, y1

    def panel(self, img):
        e = self.e
        lines = [
            f"{self.by} {e.id}   {self.i + 1} of {len(self.all)}   "
            f"frames {e.frames[0]}-{e.frames[-1]} @ {self.f}",
            f"{e.n_det} det, {len(e.track_ids)} track(s), {e.n_hops} hop(s), "
            f"crowding {e.crowding:.2f}, risk {e.risk_worst:.2f}"
            + ("" if e.landed is None else ", ends at a resting ember"),
            "tracks " + " ".join(str(t) for t in e.track_ids[:12])
            + (" ..." if len(e.track_ids) > 12 else ""),
        ]
        for j in e.joins[:3]:
            lines.append(
                f"  join f{j['frame']}: {j['n_candidates']} candidate(s), "
                f"gate used {j['tightness']:.2f}, e {j['restitution']:.2f}, "
                f"flux x{j['flux_ratio']:.2f} -> risk {j['risk']:.2f}")
        v = self.verdicts.get(e.id)
        lines.append(("verdict: " + v if v else "no verdict yet (1 good  2 split  3 merged  4 unsure)")
                     + (f"   [{self.msg}]" if self.msg else ""))
        if self.typing is not None:
            lines.append(f"go to id: {self.typing}_")
        if self.help:
            lines += self.HELP

        pad = 6
        h = 20 * len(lines) + 2 * pad
        bar = np.zeros((h, img.shape[1], 3), np.uint8)
        for k, text in enumerate(lines):
            cv2.putText(bar, text[:160], (pad, pad + 15 + 20 * k), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, WHITE, 1, cv2.LINE_AA)
        return np.vstack([img, bar])

    def render(self):
        frame = self.frames.get(self.f)
        if frame is None:
            frame = np.zeros((self.view[1], self.view[0], 3), np.uint8)
        x0, y0, x1, y1 = self.window_box(frame.shape)
        crop = frame[y0:y1, x0:x1]
        k = min(self.view[0] / max(crop.shape[1], 1), self.view[1] / max(crop.shape[0], 1))
        k = min(k, 32.0)
        oth = others_near(self.df, self.e, self.f, 8, self.by_col) if self.others else None
        if oth is not None and len(oth):
            m = ((oth[:, 0] >= x0) & (oth[:, 0] < x1) & (oth[:, 1] >= y0) & (oth[:, 1] < y1))
            oth = oth[m]
        if abs(k - 1.0) > 1e-3:
            crop = cv2.resize(crop, None, fx=k, fy=k,
                              interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_NEAREST)
        img = render_ember(crop, self.e, None if self.whole else self.f, oth,
                           self.contacts, (x0, y0), k, at_frame=self.f)
        # Always the same size, centred: a window that resizes on every ember is
        # unusable for flipping through hundreds of them.
        canvas = np.zeros((self.view[1], self.view[0], 3), np.uint8)
        h, w = img.shape[:2]
        oy, ox = (self.view[1] - h) // 2, (self.view[0] - w) // 2
        canvas[oy:oy + h, ox:ox + w] = img[:self.view[1], :self.view[0]]
        return self.panel(canvas)

    # -- input ---------------------------------------------------------------
    def key(self, k):
        if k in (-1, 255):
            return True
        if self.typing is not None:
            if k in (13, 10):                       # Enter
                if self.typing.isdigit():
                    self.goto_id(int(self.typing))
                self.typing = None
            elif k == 27:                           # Esc
                self.typing = None
            elif chr(k).isdigit() if 32 <= k < 127 else False:
                self.typing += chr(k)
            elif k == 8:                            # Backspace
                self.typing = self.typing[:-1]
            return True
        if k in (ord("q"), 27):
            return False
        if k in VERDICTS:
            self.judge(VERDICTS[k])
        elif k == ord("u"):
            self.judge(None)
        elif k == ord("n"):
            self.goto(self.i + 1)
        elif k == ord("p"):
            self.goto(self.i - 1)
        elif k == ord("N"):
            self.next_unjudged(1)
        elif k == ord("P"):
            self.next_unjudged(-1)
        elif k == ord("g"):
            self.typing = ""
        elif k == ord(" "):
            self.playing = not self.playing
        elif k in (ord("d"), ord(".")):
            self.step_frame(1)
        elif k in (ord("a"), ord(",")):
            self.step_frame(-1)
        elif k == ord("]"):
            self.step_frame(10)
        elif k == ord("["):
            self.step_frame(-10)
        elif k == ord("0"):
            self.fit = not self.fit
            self.zoom, self.centre = 1.0, None
        elif k in (ord("+"), ord("=")):
            self.zoom *= 1.4
        elif k == ord("-"):
            self.zoom = max(self.zoom / 1.4, 0.2)
        elif k in (ord("i"), ord("j"), ord("k"), ord("l")):
            x0, y0, x1, y1 = self.e.bbox(self.pad)
            cx, cy = self.centre or ((x0 + x1) / 2, (y0 + y1) / 2)
            dx = (x1 - x0) / self.zoom * 0.25
            dy = (y1 - y0) / self.zoom * 0.25
            self.centre = {ord("i"): (cx, cy - dy), ord("k"): (cx, cy + dy),
                           ord("j"): (cx - dx, cy), ord("l"): (cx + dx, cy)}[k]
        elif k == ord("x"):
            self.next_contact()
        elif k == ord("w"):
            self.whole = not self.whole
        elif k == ord("o"):
            self.others = not self.others
        elif k == ord("c"):
            self.contacts = not self.contacts
        elif k == ord("?"):
            self.help = not self.help
        elif k == ord("s"):
            p = Path(self.out_csv).parent / f"{self.by}_{self.e.id}.jpg"
            cv2.imwrite(str(p), self.render(), [cv2.IMWRITE_JPEG_QUALITY, 90])
            self.msg = f"saved {p.name}"
        return True

    def run(self):
        win = "firebrand IDs"
        cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
        while True:
            cv2.imshow(win, self.render())
            k = cv2.waitKey(40 if self.playing else 20)
            if self.playing and k in (-1, 255):
                if self.f >= int(self.e.frames[-1]):
                    self.f = int(self.e.frames[0])
                else:
                    self.step_frame(1)
            if not self.key(k):
                break
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
        cv2.destroyAllWindows()
        n = len(self.verdicts)
        if n:
            print(f"{n} verdict(s) in {self.out_csv}")


# ---------------------------------------------------------------------------

def export(video, df, embers, by, out_dir, count, pad=60, box=(1600, 900), max_up=8.0):
    """No window: a still per ember, its whole path, for Cloud Shell or the lab.

    Scaled to fill `box` -- UP as well as down, because most embers are a few
    dozen pixels across and a still at native size is unreadable; `max_up`
    stops a two-frame streak becoming a poster."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = Frames(video)
    by_col = "trajectory_id" if by == "trajectory" else "track_id"
    made = []
    for e in embers[:count]:
        mid = int(e.frames[len(e.frames) // 2])
        frame = frames.get(mid)
        if frame is None:
            continue
        H, W = frame.shape[:2]
        x0, y0, x1, y1 = e.bbox(pad)
        x0, y0 = max(int(x0), 0), max(int(y0), 0)
        x1, y1 = min(int(x1), W), min(int(y1), H)
        if x1 - x0 < 16 or y1 - y0 < 16:
            continue
        crop = frame[y0:y1, x0:x1]
        k = min(box[0] / crop.shape[1], box[1] / crop.shape[0], max_up)
        oth = others_near(df, e, mid, 8, by_col)
        if abs(k - 1.0) > 1e-3:
            crop = cv2.resize(crop, None, fx=k, fy=k,
                              interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_NEAREST)
        img = render_ember(crop, e, None, oth, True, (x0, y0), k, at_frame=mid)
        img = caption(img, f"{by} {e.id}   frames {e.frames[0]}-{e.frames[-1]}   "
                           f"{e.n_det} det, {len(e.track_ids)} track(s), {e.n_hops} hop(s), "
                           f"crowding {e.crowding:.2f}, risk {e.risk_worst:.2f}")
        p = out_dir / f"{by}_{e.id}.jpg"
        cv2.imwrite(str(p), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        made.append(p)
    return made


def find_video(clips_dir, name):
    for p in sorted(Path(clips_dir).glob(name + ".*")):
        if p.suffix.lower() in VIDEO_EXTS:
            return p
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--work", default="work")
    ap.add_argument("--clip", required=True)
    ap.add_argument("--clips", default="clips")
    ap.add_argument("--tags", default=None, help="tag directory (default <work>/tags/<clip>)")
    ap.add_argument("--by", default="trajectory", choices=["trajectory", "track"],
                    help="one ember across its bounces, or one unbroken track")
    ap.add_argument("--only", default="hops", choices=["hops", "all", "landed", "pending"],
                    help="which embers to flip through (default: those with a bounce)")
    ap.add_argument("--sort", default="crowding",
                    help="crowding (default), suspect, hops, length, id")
    ap.add_argument("--min-det", type=int, default=0)
    ap.add_argument("--export", type=int, default=0, metavar="N",
                    help="no window: write N stills to <work>/idcheck/<clip>/")
    ap.add_argument("--out", default=None, help="verdict CSV (default <work>/idcheck/<clip>_<by>.csv)")
    ap.add_argument("--view", default="1600x900")
    ap.add_argument("--whole-frame", action="store_true",
                    help="start on the whole frame as the camera saw it, not zoomed to "
                         "the ember (the 0 key switches either way)")
    args = ap.parse_args()

    work = Path(args.work)
    d = Path(args.tags) if args.tags else work / "tags" / args.clip
    df = read_csv_or_empty(d / "detections.csv")
    if not len(df) or "track_id" not in df:
        raise SystemExit(f"no tagged detections in {d}/detections.csv")
    video = find_video(args.clips, args.clip)
    if video is None:
        raise SystemExit(f"no video for {args.clip} under {args.clips}/")

    rest = read_csv_or_empty(d / "resting.csv")
    rest = rest.to_dict("records") if len(rest) else []
    width = float(json.load(open(d / "done.json"))["shape"][1]) \
        if (d / "done.json").exists() else 3840.0

    tracks = tracks_from(df)
    embers, by = build_embers(df, tracks, rest, width, args.by)
    if by == "trajectory":
        # the ids this tool just built, not whatever a trajectories.py run once wrote
        df["trajectory_id"] = df["track_id"].map(
            {t: e.id for e in embers for t in e.track_ids})

    out_csv = Path(args.out) if args.out else work / "idcheck" / f"{args.clip}_{by}.csv"
    chosen = order(select(embers, args.only, args.min_det, read_verdicts(out_csv)), args.sort)
    if not chosen:
        raise SystemExit(f"{args.clip}: no embers match --only {args.only} "
                         f"(of {len(embers)} {by} ids)")
    print(f"{args.clip}: {len(embers)} {by} ids, {len(chosen)} to look at "
          f"(--only {args.only}, --sort {args.sort})")

    if args.export:
        made = export(video, df, chosen, by, work / "idcheck" / args.clip, args.export)
        print(f"  wrote {len(made)} still(s) to {work / 'idcheck' / args.clip}/")
        return
    w, _, h = args.view.partition("x")
    Browser(video, df, chosen, by, out_csv, view=(int(w), int(h)),
            fit=not args.whole_frame).run()


if __name__ == "__main__":
    main()
