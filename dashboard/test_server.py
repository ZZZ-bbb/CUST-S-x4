"""Run with py -3.11 -B dashboard/test_server.py. Uses isolated temporary files."""
from datetime import datetime, timedelta
from http.client import HTTPConnection
import json
from pathlib import Path
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import patch

import server


class DashboardTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dist = Path(tmp.name) / "dist"
        self.run = Path(tmp.name) / "run"
        (self.dist / "samples").mkdir(parents=True)
        (self.run / "baseline").mkdir(parents=True)
        (self.dist / "index.html").write_bytes(b"home")
        (self.dist / "samples" / "example.png").write_bytes(b"png")
        (self.dist / "samples" / "manifest.json").write_bytes(b"{}")
        (self.dist / "samples" / "no.js").write_bytes(b"never")
        (self.dist / "samples" / "compact").mkdir()
        (self.dist / "samples" / "compact" / "CUST-296K-x4.zip").write_bytes(b"model")
        (self.dist / "samples" / "compact" / "unpublished.zip").write_bytes(b"private")
        model_dir = self.dist / "samples" / "sub200"
        model_dir.mkdir()
        for name in ("CUST-Sub200-x4.zip", "per_image.csv", "fps.csv", "other.zip", "tmp.csv"):
            (model_dir / name).write_bytes(b"sub200")
        (self.dist / "secret.json").write_bytes(b"never")
        (self.run / "summary.csv").write_bytes(b"\xef\xbb\xbfstep,psnr\r\n")
        (self.run / "train.log").write_text("\n".join(map(str, range(200))), encoding="utf-8")
        (self.run / "verification.json").write_text('{"mean_psnr":28.1,"mean_ssim":0.77}')
        self.old = (datetime.now() - timedelta(hours=1)).isoformat()
        self.queue = dict(stage="running", active="baseline", models=["baseline", "joint6"],
                          steps_per_arm=50000, time=self.old, until=5000)
        self.status = dict(stage="training", step=200, elapsed_sec=2.0,
                           time=datetime.now().isoformat())
        self.save()
        base = self.run / "baseline"
        (base / "config.json").write_text(json.dumps(dict(params=354672, steps=50000, lr=.0005,
                                                         gpu="GPU", route_sha256="hidden", path="secret")))
        (base / "train.csv").write_text("step,loss,lr,elapsed_sec\n100,0.02,5e-4,1\n"
                                         "200,0.01,0.0005,2\n300,0.03,0.0005,3\n400,broken")
        (base / "validation.csv").write_text("step,psnr,ssim,elapsed_sec\n100,28.13,0.8,1.1\n"
                                              "200,NaN,0.9,2\n")

    def save(self):
        (self.run / "queue.json").write_text(json.dumps(self.queue))
        (self.run / "baseline" / "status.json").write_text(json.dumps(self.status))

    @patch.object(server, "worker_active", return_value=True)
    def test_active_model_heartbeat_and_curves(self, _):
        status = server.snapshot(self.run)
        self.assertTrue(datetime.fromisoformat(status["timestamp"]).tzinfo)
        self.assertEqual(status["queue"]["stage"], "running")
        self.assertFalse(status["queue"]["stale"])
        self.assertEqual(status["eta_sec"], 998)
        self.assertEqual(status["log"], list(map(str, range(100, 200))))
        self.assertEqual(status["bicubic"], {"psnr": 28.1, "ssim": 0.77})
        base, waiting = status["models"]
        self.assertEqual(base["params"], 354672)
        self.assertEqual(base["config"], {"steps": 50000, "lr": .0005, "gpu": "GPU"})
        self.assertEqual(waiting["config"], {})
        self.assertEqual(base["train"], [[100, .02, .0005, 1], [200, .01, .0005, 2]])
        self.assertEqual(base["validation"], [[100, 28.13, .8, 1.1]])
        self.assertEqual(waiting["stage"], "pending")
        self.status["time"] = self.old
        self.save()
        stale = server.snapshot(self.run)
        self.assertTrue(stale["queue"]["stale"])
        self.assertIsNone(stale["eta_sec"])

    def test_exited_paused_failed_complete_and_unreadable(self):
        q = server.snapshot(self.run)["queue"]
        self.assertEqual(q["stage"], "running")
        self.assertFalse(q["worker_active"])
        self.assertTrue(q["stale"] and q["warning"])
        self.assertFalse((self.run / "queue.lock").exists())
        for stage in ("paused", "failed", "complete"):
            self.queue["stage"] = stage
            self.save()
            status = server.snapshot(self.run)
            self.assertFalse(status["queue"]["stale"])
            self.assertEqual(status["eta_sec"], 0 if stage == "complete" else None)
        (self.run / "queue.json").write_text("{")
        self.assertTrue(server.snapshot(self.run)["queue"]["stale"])

    def v3_fixture(self):
        self.queue = dict(stage="complete", models=["baseline", "joint6"], steps_per_arm=50000,
                          time=datetime.now().isoformat())
        self.status.update(step=50000, elapsed_sec=500, stage="complete")
        self.save()
        # Orphan V3 directories are never added without explicit queue membership.
        for name in ("joint6", "v3joint12", "v3dino6"):
            folder = self.run / name
            folder.mkdir()
            status = self.status if name == "joint6" else dict(self.status, stage="training",
                                                                step=100, elapsed_sec=1)
            (folder / "status.json").write_text(json.dumps(status))
        (self.run / "PAUSE").touch()
        (self.run / "v3_train.log").write_text("v3 training\n")
        (self.run / "train.err").write_text("legacy error\n")
        (self.run / "v3_train.err").write_text("v3 error\n")
        return dict(stage="running", models=["v3joint12", "v3joint6"], active="v3joint12",
                    steps_per_arm=10000, time=self.old, until=1000, pid=3232)

    @patch.object(server, "worker_active", return_value=True)
    def test_v3_order_history_and_targets(self, active):
        v3 = self.v3_fixture()
        original = server.snapshot(self.run)
        active.assert_called_with(self.run, "queue.lock")
        self.assertEqual(original["queue"]["models"], ["baseline", "joint6"])
        v3["models"].extend(["v3joint6", "baseline", "../secret", None])
        (self.run / "v3_queue.json").write_text(json.dumps(v3))
        live = server.snapshot(self.run)
        active.assert_called_with(self.run, "v3_queue.lock")
        q = live["queue"]
        self.assertEqual(q["models"], ["baseline", "joint6", "v3joint12", "v3joint6"])
        self.assertEqual(q["models"], [m["name"] for m in live["models"]])
        self.assertEqual(live["models"][:2], original["models"])
        self.assertEqual([m["target"] for m in live["models"]], [50000, 50000, 10000, 10000])
        self.assertEqual(q["active"], "v3joint12")
        self.assertEqual(q["pid"], 3232)
        self.assertFalse(q["stale"] or q["pause_requested"])
        self.assertEqual(live["eta_sec"], 199)
        self.assertEqual(live["log"], ["v3 training"])
        (self.run / "V3_PAUSE").touch()
        self.assertTrue(server.snapshot(self.run)["queue"]["pause_requested"])
        self.assertIsNone(server.snapshot(self.run)["eta_sec"])

    @patch.object(server, "worker_active", return_value=True)
    def test_v3_heartbeat_and_failure(self, _):
        v3 = self.v3_fixture()
        (self.run / "v3_queue.json").write_text(json.dumps(v3))
        status = self.run / "v3joint12" / "status.json"
        status.write_text(json.dumps(dict(step=100, stage="training", time=self.old)))
        # The old arm's fresh timestamp must never mask a stalled V3 worker.
        stale = server.snapshot(self.run)
        self.assertTrue(stale["queue"]["stale"])
        self.assertEqual(stale["log"], ["v3 training", "v3 error"])
        v3.update(stage="failed", error="example")
        (self.run / "v3_queue.json").write_text(json.dumps(v3))
        failed = server.snapshot(self.run)
        self.assertEqual(failed["queue"]["warning"], "example")
        self.assertEqual(failed["log"], ["v3 training", "v3 error"])
        self.assertIsNone(failed["eta_sec"])
        (self.run / "v3_queue.json").write_text("{")
        partial = server.snapshot(self.run)
        self.assertEqual(partial["queue"]["models"], ["baseline", "joint6"])
        self.assertTrue(partial["queue"]["stale"])

    def test_gpu_timeout_and_numeric_units(self):
        with patch.object(subprocess, "run", side_effect=subprocess.TimeoutExpired("gpu", 3)):
            self.assertIsNone(server.gpu_reading())
        with patch.object(subprocess, "run") as execute:
            execute.return_value.stdout = b"GPU, 12000, 24000, 96, 78, 357.1\n"
            gpu = server.gpu_reading()
            self.assertEqual(gpu["power_w"], 357.1)
            self.assertEqual(gpu["total_mb"], 24000)
            self.assertEqual(execute.call_args.kwargs["creationflags"],
                             getattr(subprocess, "CREATE_NO_WINDOW", 0))

    def test_http_allowlist_and_download(self):
        with server.make_server(0, self.run, self.dist) as http:
            self.assertEqual(http.server_address[0], "127.0.0.1")
            thread = threading.Thread(target=http.serve_forever, kwargs={"poll_interval": .03})
            thread.start()

            def request(path, method="GET"):
                conn = HTTPConnection(*http.server_address, timeout=3)
                try:
                    conn.request(method, path)
                    res = conn.getresponse()
                    return res.status, res.read(), res.headers
                finally:
                    conn.close()

            try:
                self.assertEqual(request("/")[:2], (200, b"home"))
                self.assertEqual(request("/samples/example.png?v=1")[:2], (200, b"png"))
                self.assertEqual(request("/samples/manifest.json")[:2], (200, b"{}"))
                self.assertEqual(request("/samples/compact/CUST-296K-x4.zip")[:2], (200, b"model"))
                self.assertEqual(request("/samples/compact/unpublished.zip")[0],404)
                for name in ("CUST-Sub200-x4.zip", "per_image.csv", "fps.csv"):
                    self.assertEqual(request("/samples/sub200/" + name)[:2], (200, b"sub200"))
                for name in ("other.zip", "tmp.csv"):
                    self.assertEqual(request("/samples/sub200/" + name)[0], 404)
                content = json.loads(request("/api/status")[1])
                self.assertIsNone(content["gpu"])
                status, data, headers = request("/api/summary.csv")
                self.assertEqual(status, 200)
                self.assertIn("attachment", headers["Content-Disposition"])
                self.assertEqual(data, (self.run / "summary.csv").read_bytes())
                v3 = self.v3_fixture()
                (self.run / "v3_queue.json").write_text(json.dumps(v3))
                self.assertEqual(request("/api/summary.csv")[1], data)
                combined = b"experiment,step\r\nbaseline,50000\r\nv3joint12,1000\r\n"
                (self.run / "v3_summary.csv").write_bytes(combined)
                self.assertEqual(request("/api/summary.csv")[1], combined)
                http.state.due = 0
                content = json.loads(request("/api/status")[1])
                self.assertEqual(content["queue"]["models"], ["baseline", "joint6", "v3joint12", "v3joint6"])
                (self.run / "v3_queue.json").unlink()
                self.assertEqual(request("/api/summary.csv")[1], data)
                for path in ("/secret.json", "/samples/", "/samples/no.js", "/samples/../secret.json",
                             "/samples/%2e%2e/secret.json", "/samples/..%5Csecret.json",
                             "/samples/example.png:stream", "/api/queue.json", "/runs/x4/train.log"):
                    self.assertEqual(request(path)[0], 404, path)
                self.assertNotEqual(request("/api/status", "POST")[0], 200)
            finally:
                http.shutdown()
                thread.join()


if __name__ == "__main__":
    unittest.main()
