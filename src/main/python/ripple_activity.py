"""Read RIPPLE activity logs: the record of how someone annotated, for analysis or
to train software that annotates.

RIPPLE writes one folder per session (Tools > Annotation activity > Open log folder):

    session.json   annotator ID, software, screen, settings, totals
    events.jsonl   one action per line, with what was on screen at that moment
    tracks.jsonl   every revision of every track, tied to the event that caused it
    pointer.csv    the cursor over the video: t_ms, frame, kind, x, y

Example::

    import ripple_activity as ra

    session = ra.load_session("path/to/2026-12-05_20-31-02_ab12cd34")
    for step in session.steps():          # every action that changes a track
        print(step.event["type"], step.state.get("frame"),
              step.before.n if step.before else 0, "->",
              step.after.n if step.after else 0)
    track = session.track_at("Track1", seq=120)   # the track just before event 120

A step's "after" is the track once the action and everything RIPPLE did in response
(re-fitting the track) had settled, that is, just before the annotator's next action.

Coordinates are pixels of the video as displayed in RIPPLE. Multiply by scale_x and
scale_y (in point_added events) for pixels of the original file. Docs: Help > Activity
log, or docs/activity-log.md in the RIPPLE repository.
"""

from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional, Tuple

#: Actions by the annotator that change tracks (track_updated is RIPPLE's response).
TRACK_ACTIONS = frozenset({
    "track_created", "point_added", "trim_applied", "occlusion_saved", "track_completed",
    "track_resumed", "tracks_deleted", "undo", "redo", "annotations_imported", "track_edited",
})


@dataclass(frozen=True)
class Track:
    """One revision of a track."""

    id: str
    rev: int
    seq: int                      # the event that caused this revision
    points: Dict[int, Tuple[int, int]] = field(default_factory=dict)  # frame -> (x, y)
    hidden: frozenset = frozenset()  # frames where the object is occluded
    deleted: bool = False

    @property
    def n(self) -> int:
        return len(self.points)


@dataclass(frozen=True)
class Step:
    """An action that changes a track, with the track before and after it."""

    event: dict
    state: dict                   # frame, selected track, zoom, visible region (roi), display range
    track: Optional[str]
    before: Optional[Track]
    after: Optional[Track]


class Session:
    """A session folder, loaded."""

    def __init__(self, folder: str):
        self.folder = folder
        self.info: dict = _read_json(os.path.join(folder, "session.json"), {})
        self.events: List[dict] = _read_jsonl(os.path.join(folder, "events.jsonl"))
        self.events.sort(key=lambda e: e.get("seq", 0))
        self.revisions: Dict[str, List[Track]] = {}
        for r in _read_jsonl(os.path.join(folder, "tracks.jsonl")):
            frames = r.get("frames", [])
            points = {int(f): (int(x), int(y)) for f, x, y in zip(frames, r.get("x", []), r.get("y", []))}
            track = Track(id=r["track"], rev=int(r.get("rev", 0)), seq=int(r.get("seq", 0)), points=points,
                          hidden=frozenset(int(f) for f in r.get("hidden", [])), deleted=bool(r.get("deleted")))
            self.revisions.setdefault(track.id, []).append(track)
        for revs in self.revisions.values():
            revs.sort(key=lambda t: (t.seq, t.rev))

    @property
    def annotator(self) -> str:
        return self.info.get("annotator", "")

    def track_at(self, track_id: str, seq: int) -> Optional[Track]:
        """The track as it was just before event `seq` (None if it did not exist)."""
        latest = None
        for revision in self.revisions.get(track_id, []):
            if revision.seq >= seq:
                break
            latest = revision
        return None if latest is None or latest.deleted else latest

    def steps(self) -> Iterator[Step]:
        """Every action that changes a track, with the track before and after."""
        actions = [e for e in self.events if e.get("type") in TRACK_ACTIONS]
        end = (self.events[-1]["seq"] + 1) if self.events else 0
        # Opening another video or clip writes every track of the old one as deleted:
        # the track "after" an action is the one before that point.
        borders = [e["seq"] for e in self.events
                   if e.get("type") in ("video_opened", "clip_switched", "session_end")]
        for i, event in enumerate(actions):
            seq = event["seq"]
            next_seq = actions[i + 1]["seq"] if i + 1 < len(actions) else end
            later = [b for b in borders if b > seq]
            if later:
                next_seq = min(next_seq, later[0])
            track = (event.get("data") or {}).get("track") or (event.get("state") or {}).get("track")
            yield Step(event=event, state=event.get("state") or {}, track=track,
                       before=self.track_at(track, seq) if track else None,
                       after=self.track_at(track, next_seq) if track else None)

    def navigation(self) -> List[Tuple[float, int, str]]:
        """(t_ms, frame, how) for every frame change the annotator made."""
        return [(e["t_ms"], e["data"].get("to", -1), e["data"].get("via", "other"))
                for e in self.events if e.get("type") == "frame_changed"]

    def pointer(self) -> List[Tuple[int, int, str, float, float]]:
        """Cursor samples over the video: (t_ms, frame, kind, x, y)."""
        path = os.path.join(self.folder, "pointer.csv")
        if not os.path.exists(path):
            return []
        out = []
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                try:
                    out.append((int(row["t_ms"]), int(row["frame"]), row["kind"],
                                float(row["x"]) if row["x"] else float("nan"),
                                float(row["y"]) if row["y"] else float("nan")))
                except (KeyError, ValueError):
                    continue
        return out


def load_session(folder: str) -> Session:
    return Session(os.path.expanduser(folder))


def find_sessions(root: str) -> List[str]:
    """Every session folder under `root` (for example the activity folder or an exported ZIP, unpacked)."""
    found = []
    for dirpath, _dirnames, filenames in os.walk(os.path.expanduser(root)):
        if "session.json" in filenames and "events.jsonl" in filenames:
            found.append(dirpath)
    return sorted(found)


def _read_json(path: str, default):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def _read_jsonl(path: str) -> List[dict]:
    out = []
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    out.append(json.loads(line))
                except ValueError:
                    continue  # a line cut short by a crash
    except OSError:
        pass
    return out
