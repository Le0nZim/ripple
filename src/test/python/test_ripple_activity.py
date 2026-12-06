import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "main", "python"))
sys.path.insert(0, ROOT)

import ripple_activity as ra


def _event(seq, event_type, frame, selected=None, /, **data):
    state = {"frame": frame}
    if selected:
        state["track"] = selected
    return {"v": 1, "seq": seq, "t_ms": seq * 100.0, "type": event_type, "actor": "human", "data": data,
            "state": state}


class ActivityLogReaderTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = os.path.join(self.tmp.name, "annotator-x", "2026-12-05_10-00-00_abcd1234")
        os.makedirs(self.folder)
        events = [
            _event(1, "session_start", 0),
            _event(2, "track_created", 0, "T1", track="T1"),
            _event(3, "point_added", 0, "T1", kind="seed", track="T1", frame=0, x=10, y=10),
            _event(4, "track_updated", 0, "T1", track="T1", operation="propagation"),
            _event(5, "frame_changed", 2, "T1", via="slider", to=2),
            _event(6, "point_added", 2, "T1", kind="correction", track="T1", frame=2, x=15, y=10, error_px=3.0),
            _event(7, "track_updated", 2, "T1", track="T1", operation="correction"),
            _event(8, "session_end", 2),
        ]
        revisions = [
            {"seq": 2, "track": "T1", "rev": 1, "n": 0, "frames": [], "x": [], "y": [], "hidden": []},
            {"seq": 3, "track": "T1", "rev": 2, "n": 1, "frames": [0], "x": [10], "y": [10], "hidden": []},
            {"seq": 4, "track": "T1", "rev": 3, "n": 3, "frames": [0, 1, 2], "x": [10, 11, 12], "y": [10, 10, 10],
             "hidden": []},
            {"seq": 7, "track": "T1", "rev": 4, "n": 3, "frames": [0, 1, 2], "x": [10, 13, 15], "y": [10, 10, 10],
             "hidden": [1]},
        ]
        with open(os.path.join(self.folder, "session.json"), "w") as f:
            json.dump({"schema": 1, "annotator": "annotator-x"}, f)
        with open(os.path.join(self.folder, "events.jsonl"), "w") as f:
            for e in events:
                f.write(json.dumps(e) + "\n")
            f.write('{"v": 1, "seq": 9, "ty')  # a line cut short by a crash
        with open(os.path.join(self.folder, "tracks.jsonl"), "w") as f:
            for r in revisions:
                f.write(json.dumps(r) + "\n")
        with open(os.path.join(self.folder, "pointer.csv"), "w") as f:
            f.write("t_ms,frame,kind,x,y\n120,0,move,10.5,9.5\n150,0,exit,,\n")

    def tearDown(self):
        self.tmp.cleanup()

    def test_steps_pair_each_action_with_the_track_before_and_after(self):
        session = ra.load_session(self.folder)
        self.assertEqual(session.annotator, "annotator-x")
        self.assertEqual(len(session.events), 8, "the cut-off line is skipped")
        steps = list(session.steps())
        self.assertEqual([s.event["type"] for s in steps], ["track_created", "point_added", "point_added"])
        seed = steps[1]
        self.assertEqual(seed.before.n, 0)
        self.assertEqual(seed.after.n, 3, "the seed's outcome includes the propagation it started")
        correction = steps[2]
        self.assertEqual(correction.state["frame"], 2)
        self.assertEqual(correction.before.points[2], (12, 10))
        self.assertEqual(correction.after.points[2], (15, 10))
        self.assertEqual(correction.after.hidden, frozenset({1}))

    def test_track_at_and_navigation_and_pointer(self):
        session = ra.load_session(self.folder)
        self.assertIsNone(session.track_at("T1", 2), "no track before it was created")
        self.assertEqual(session.track_at("T1", 6).rev, 3)
        self.assertEqual(session.navigation(), [(500.0, 2, "slider")])
        pointer = session.pointer()
        self.assertEqual(pointer[0], (120, 0, "move", 10.5, 9.5))
        self.assertEqual(pointer[1][2], "exit")
        self.assertEqual(ra.find_sessions(self.tmp.name), [self.folder])


if __name__ == "__main__":
    unittest.main()
