import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from threading import Barrier
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from app import evaluation as api
from pipeline import evaluation as pipeline


class ModeTests(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(TemporaryDirectory())
        self.store = Path(tmp)
        self.enterContext(patch.object(api, "STORE", self.store))
        self.enterContext(patch.dict(os.environ, {key: "test" for key in (
            "NEO4J_URI", "NEO4J_USER", "NEO4J_PASSWORD", "GROQ_API_KEY", "OPENAI_API_KEY")}))
        self.path = "/api/evaluation"
        self.headers = {"Origin": "http://testserver", "X-GraphLec-Evaluation": "1"}

    def client(self):
        return self.enterContext(TestClient(api.create_app(), headers=self.headers))

    def test_reject_before_spending(self):
        worker = self.enterContext(patch.object(api, "worker"))
        client = self.client()
        url = self.path + "?title=test"
        self.assertEqual(client.post(url, headers={"Origin": "http://other"}).status_code, 403)
        self.assertEqual(client.post(url).status_code, 415)
        bad = client.post(url, content=b"not a video", headers={"Content-Type": "video/mp4"})
        self.assertEqual(bad.status_code, 422)
        self.assertEqual(list(self.store.iterdir()), [])
        worker.assert_not_called()

    def test_upload_retry_and_query(self):
        calls = []

        def query(folder, level, question):
            calls.append((folder.name, level, question))
            return {"answer": "test"}

        async def fake(folder):
            calls.append((folder.name, None, None))
            if len(calls) == 1:
                raise RuntimeError("interrupted")
            job = api.read(folder / "job.json")
            job.update(status="ready", levels={lv: {} for lv in api.LEVELS})
            api.save(folder / "job.json", job)

        self.enterContext(patch.object(api, "worker", fake))
        self.enterContext(patch.object(pipeline, "ask", query))
        self.enterContext(patch.object(api, "validate_video"))
        client = self.client()

        def wait(status):
            for _ in range(100):
                if client.get(self.path).json()[0]["status"] == status:
                    return
                time.sleep(.01)
            self.fail(status)

        res = client.post(self.path + "?title=demo", content=b"video", headers={"Content-Type": "video/mp4"})
        self.assertEqual(res.status_code, 202)
        key = res.json()["id"]
        path = self.path + "/" + key
        wait("error")
        question = {"question": "sample"}
        self.assertEqual(client.post(path + "/ask/L4", json=question).status_code, 409)
        self.assertEqual(client.post(path + "/retry").status_code, 202)
        wait("ready")
        self.assertEqual(client.post(path + "/retry").status_code, 409)
        self.assertEqual(client.get(path + "/video", headers={"Range": "bytes=1-2"}).content, b"id")
        self.assertEqual(client.post(path + "/ask/L5", json=question).status_code, 422)
        for level in api.LEVELS:
            self.assertEqual(client.post(path + "/ask/" + level, json=question).json()["answer"], "test")
        self.assertEqual(calls[2:], [(key, lv, "sample") for lv in api.LEVELS])

    def test_parallel_batch_keeps_identity_and_isolates_failure(self):
        from query_service import query_paths

        client = self.client()
        root = self.store / ("ev-" + "a"*32)
        root.mkdir()
        api.save(root / "job.json", dict(status="ready", levels={lv: {} for lv in api.LEVELS}))
        url = self.path + "/" + root.name + "/batch"
        questions = ["같은 질문", "다른 질문", "같은 질문"]
        barrier = Barrier(len(questions) * 4, timeout=8)

        def fake(folder, level, question):
            where = folder / "levels" / level
            with query_paths.for_level(where):
                barrier.wait()
                self.assertEqual(query_paths.index("lancedb"), where / "lancedb")
                self.assertEqual(query_paths.lecture("plans"), root / "plans")
                if question == questions[1] and level == "L2":
                    raise RuntimeError("sample failure")
                return dict(answer=question + level)

        with patch.object(pipeline, "ask", side_effect=fake) as mock:
            for texts in ([], ["  "], ["good", " "], ["x"] * 101):
                self.assertEqual(client.post(url, json={"questions": [{"question": q} for q in texts]}).status_code, 422)
            mock.assert_not_called()
            response = client.post(url, json={"questions": [{"question": q} for q in questions]})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(mock.call_count, 12)
        rows = [json.loads(line) for line in response.content.splitlines()]
        self.assertEqual(len(rows), 12)
        self.assertEqual({(r["index"], r["level"]) for r in rows},
                         {(i, lv) for i in range(3) for lv in api.LEVELS})
        for row in rows:
            i, lv = row["index"], row["level"]
            if (i, lv) == (1, "L2"):
                self.assertIn("error", row)
            else:
                self.assertEqual(row["data"]["answer"], questions[i] + lv)

    def test_reject_wrong_lecture_or_mixed_profiles(self):
        folder = self.store / "ev-test"
        (folder / "levels").mkdir(parents=True)
        path = folder / "levels/manifest.json"
        profiles = {lv: dict(stem="ev-test-" + lv, structure=lv == "L4", concept_sha256="same")
                    for lv in api.LEVELS}
        api.save(path, dict(profiles=profiles))
        self.assertEqual(pipeline.profiles_for(folder), profiles)
        for level, changes in (("L1", {"structure": True}), ("L3", {"stem": "other-L3"}),
                               ("L4", {"concept_sha256": "different"})):
            with patch.dict(profiles[level], changes):
                api.save(path, dict(profiles=profiles))
                with self.assertRaises(ValueError):
                    pipeline.profiles_for(folder)

    def test_import_identity_and_review_boundary(self):
        for review in (False, True):
            profiles = {lv: dict(stem="original-" + lv, structure=lv == "L4", concept_sha256="same")
                        for lv in api.LEVELS}
            manifest = dict(profiles=profiles)
            if review:
                manifest.update(review_only=True, withheld_print={"2": "omitted"})
            path = self.store / "manifest.json"
            api.save(path, manifest)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            root = self.store / ("ev-" + digest[:32])
            (root / "levels").mkdir(parents=True)
            path = path.rename(root / "levels/manifest.json")
            with self.assertRaises(ValueError):
                pipeline.profiles_for(root)
            job = dict(id=root.name, import_sha256=digest, review_only=review,
                       title="[검토용] 강의" if review else "강의")
            api.save(root / "job.json", job)
            self.assertEqual(pipeline.profiles_for(root), profiles)
            for changes in (dict(review_only=not review), dict(id="ev-other"),
                            dict(import_sha256="wrong")):
                api.save(root / "job.json", dict(job, **changes))
                with self.assertRaises(ValueError):
                    pipeline.profiles_for(root)
            api.save(root / "job.json", job)
            api.save(path, dict(manifest, changed=True))
            with self.assertRaises(ValueError):
                pipeline.profiles_for(root)
