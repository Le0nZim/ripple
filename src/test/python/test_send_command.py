import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "main" / "python"))
import send_command


class SendCommandTest(unittest.TestCase):
    def test_expands_unicode_batch_and_preserves_clip_range_and_output_path(self):
        with tempfile.TemporaryDirectory() as directory:
            bundle = Path(directory) / "anchors α.json"
            tracks = [{"track_id": "neuron α", "anchors": [{"frame": 10, "x": 8, "y": 9}]}]
            bundle.write_text(json.dumps({"tracks": tracks}, ensure_ascii=False), encoding="utf-8")
            output = str(Path(directory) / "batch result.json")
            argv = ["send_command.py", "optimize_tracks", "--anchors-bundle", str(bundle),
                    "--tiff", "neurons_compressed.tif", "--video-name", "neurons",
                    "--output-dir", output, "--frame-start", "10", "--frame-end", "13"]
            with patch.object(sys, "argv", argv):
                request, _ = send_command.parse_args()
            self.assertEqual(tracks, request["tracks"])
            self.assertEqual(output, request["output_path"])
            self.assertEqual((10, 13), (request["frame_start"], request["frame_end"]))
            self.assertNotIn("anchors_bundle", request)

    def test_names_and_paths_stay_text_when_they_look_like_numbers(self):
        argv = ["send_command.py", "optimize_track", "--tiff", "007.tif", "--video-name", "007",
                "--output-dir", "1e5", "--frame-start", "3", "--use-blob-detection", "false"]
        with patch.object(sys, "argv", argv):
            request, _ = send_command.parse_args()
        self.assertEqual("007", request["video_name"])
        self.assertEqual("007.tif", request["video_path"])
        self.assertEqual("1e5", request["output_path"])
        self.assertEqual(3, request["frame_start"])
        self.assertIs(False, request["use_blob_detection"])
        with patch.object(sys, "argv", ["send_command.py", "optimize_track", "--video-name", "true"]):
            request, _ = send_command.parse_args()
        self.assertEqual("true", request["video_name"])

    def test_compute_flow_goes_to_dis_and_rejects_removed_methods(self):
        for flow_method, expected in ((None, "compute_dis_flow"), ("dis", "compute_dis_flow"),
                                      ("dis_fast", "compute_dis_fast_flow")):
            argv = ["send_command.py", "compute_flow", "--tiff", "neurons.tif"]
            if flow_method:
                argv += ["--flow-method", flow_method]
            with self.subTest(flow_method=flow_method), patch.object(sys, "argv", argv):
                request, _ = send_command.parse_args()
                self.assertEqual(expected, request["command"])
        for removed in ("raft", "locotrack", "trackpy"):
            stderr = io.StringIO()
            argv = ["send_command.py", "compute_flow", "--tiff", "neurons.tif", "--flow-method", removed]
            with self.subTest(removed=removed), patch.object(sys, "argv", argv), \
                    patch.object(send_command, "send_command") as send, contextlib.redirect_stderr(stderr):
                with self.assertRaises(SystemExit):
                    send_command.main()
                send.assert_not_called()
                self.assertIn("Use dis or dis_fast", json.loads(stderr.getvalue())["message"])

    def test_invalid_bundle_reports_local_error_without_contacting_server(self):
        with tempfile.TemporaryDirectory() as directory:
            bundle = Path(directory) / "bundle.json"
            for contents in (None, "{bad json", '{"tracks": "wrong type"}', '{"tracks": []}'):
                with self.subTest(contents=contents):
                    if contents is not None:
                        bundle.write_text(contents)
                    stderr = io.StringIO()
                    with patch.object(sys, "argv", ["send_command.py", "optimize_tracks", "--anchors-bundle", str(bundle)]), \
                            patch.object(send_command, "send_command") as send, contextlib.redirect_stderr(stderr):
                        with self.assertRaises(SystemExit) as raised:
                            send_command.main()
                    self.assertEqual(1, raised.exception.code)
                    send.assert_not_called()
                    self.assertEqual("error", json.loads(stderr.getvalue())["status"])

    def test_server_that_dies_mid_request_gets_an_explanation(self):
        import socket
        import threading

        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        self.addCleanup(listener.close)

        def accept_and_drop():
            conn, _ = listener.accept()
            with conn:
                conn.recv(65536)  # request read, then the "server" exits without replying

        thread = threading.Thread(target=accept_and_drop, daemon=True)
        thread.start()
        response = send_command.send_tcp_command("127.0.0.1", listener.getsockname()[1],
                                                 {"command": "compute_dis_flow"})
        thread.join(5)
        self.assertEqual("error", response["status"])
        self.assertIn("ran out of memory", response["message"])
        self.assertIn("Split video into clips", response["message"])


if __name__ == "__main__":
    unittest.main()
