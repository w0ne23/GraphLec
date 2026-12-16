import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image
import numpy as np

from app.backend.pipeline import emphasis_audio, main, slide_textualizer as text


class NativeFusionTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cfg = text.Config(slides_dir=self.root, output_dir=self.root, provider="openai")
        self.args = SimpleNamespace(input="demo.mp4", slides=str(self.root), retries=1,
                                    force=False, transcript_source="raw")

    def write(self, name, data):
        path = self.root / name
        path.write_text(json.dumps(data))
        return path

    def test_first_base_and_structured_assets_survive_revisits(self):
        entries = []
        for scene, kind, color in [(1, "base", "white"), (1, "annot", "red"), (2, "base", "blue")]:
            name = f"scene_{scene:03d}_{kind}.png"
            Image.new("RGB", (8, 8), color).save(self.root / name)
            entries.append(dict(filename=name, capture_type=kind, scene_index=scene,
                                slide_canonical_index=1, timestamp_sec=scene * 10))
        self.write("metadata.json", entries)
        response = json.dumps({"raw_text": "A\nB", "structure": "A to B", "base_ink": "none",
                               "visual_assets": [{"asset_type": "diagram", "visual_relations": [
                                   {"source": "A", "target": "B", "relation": "feeds"}]}]})
        with patch("app.backend.pipeline.config.get_openai_client"), patch.object(
                text.T1Extractor, "_call_gemini", return_value=response) as call, patch.object(
                text, "get_topic_keyword_count_map", return_value={}):
            result = text.TextualizationPipeline(self.cfg).run()
        self.assertEqual(call.call_count, 1)
        self.assertEqual(call.call_args.args[0].getpixel((0, 0)), (255, 255, 255))
        self.assertIsNone(call.call_args.kwargs["base_image"])
        self.assertEqual([s["timestamp"] for s in result["scenes"]], [10, 20])
        self.assertEqual([s["has_teacher_annotation"] for s in result["scenes"]], [True, False])
        for scene in result["scenes"]:
            self.assertEqual(scene["t1"], "A\nB")
            self.assertEqual(scene["base_ink"], "none")
            self.assertIn("A -> B", scene["visual_assets"][0]["visual_relations_text"])
        path = self.root / self.cfg.output_filename
        text.validate_text_cache(self.cfg, path)
        Image.new("RGB", (8, 8), "black").save(self.root / entries[0]["filename"])
        with self.assertRaises(RuntimeError):
            text.validate_text_cache(self.cfg, path)

    def test_no_metadata_never_uses_an_annotation_as_the_slide(self):
        Image.new("RGB", (3, 3)).save(self.root / "scene_001_annot_01.png")
        with self.assertRaisesRegex(ValueError, "Missing base"):
            text.SlideLoader(self.root).load()
        Image.new("RGB", (3, 3)).save(self.root / "scene_001_base.png")
        scene, = text.SlideLoader(self.root).load()
        self.assertTrue(scene["has_annot"])
        self.assertEqual(scene["text_source"], "base")

    def test_windowed_pitch_and_individual_speech(self):
        sr = 16000
        y = np.sin(2 * np.pi * 440 * np.arange(35 * sr) / sr).astype("float32")
        y[:sr * 10] = 0
        features = emphasis_audio.acoustic_features(y, sr)
        pitches, strengths = emphasis_audio.librosa.piptrack(y=y, sr=sr, hop_length=512)
        np.testing.assert_array_equal(features[2], pitches[strengths.argmax(axis=0), np.arange(pitches.shape[1])])
        segs = [dict(text="quiet", start=0, end=8), dict(text="loud", start=12, end=35)]
        emphasis_audio.attach_segment_audio([{"contexts": [{"segments": segs}]}], y, sr, features)
        self.assertEqual([s["stressed"] for s in segs], [False, True])

    def test_raw_audio_never_calls_screen_correction(self):
        meta = self.write("metadata.json", [dict(scene_index=1, capture_type="base",
                                                  slide_number=1, timestamp_sec=0)])
        raw = self.write("raw.json", {"segments": [{"text": "original", "start": 0.0, "end": 1.5}]})
        with patch("app.backend.pipeline.text_processor.correct_segments_two_pass") as correct, patch(
            "app.backend.pipeline.audio_analyzer.extract_audio_from_video"
        ), patch.object(main.librosa, "load", return_value=(np.zeros(32000), 16000)), patch(
            "app.backend.pipeline.emphasis_keyword.get_topic_keywords_filtered_v2", return_value=set()
        ), patch("app.backend.pipeline.preprocess_llm.call_preprocess_llm", side_effect=AssertionError):
            audio = main.process_audio(self.args, str(meta), "", 2.0, self.root, str(raw))
            correct.assert_not_called()
        main.save_scene_structure(self.args, audio, self.root)
        saved = json.loads((self.root / "demo_by_scene.json").read_bytes())
        self.assertEqual(saved["transcript_source"], "raw")
        self.assertEqual(saved["audio_scope"], "context_and_segment")
        seg = saved["scenes"][0]["contexts"][0]["segments"][0]
        self.assertEqual(seg["text"], "original")
        self.assertFalse(seg["stressed"])
        self.args.transcript_source = "corrected"
        with self.assertRaisesRegex(RuntimeError, "transcript or audio scope"):
            main.process_audio(self.args, str(meta), "", 2.0, self.root, str(raw))

    def test_native_fusion_retains_context_and_measured_unstressed_speech(self):
        scene = dict(slide_id="slide_001", scene_number=1, scene_index=1, slide_number=1,
                     role="core", text_source="base", t1="ABC", base_ink="none",
                     t1_structure="first to second", visual_assets=[{"title": "diagram"}])
        self.write("demo_slide_classified.json", {"scenes": [scene], "metadata": {"source_policy": text.BASE_POLICY}})
        segment = dict(text="plain", start=0, end=2, audio_scope="segment", stressed=False,
                       audio_emphasis={"audio": {"std_based_score": 0}})
        ctx = dict(context_index=0, start=0, end=2, text="plain", detection_count=1,
                   audio_emphasis={"audio": {"std_based_score": 8}}, segments=[segment])
        self.write("demo_by_scene.json", {"transcript_source": "raw", "audio_scope": "context_and_segment",
                   "scenes": [dict(scene_index=1, start_sec=0, end_sec=2, contexts=[ctx])]})
        path = self.write("annotations.json", [])
        with patch.dict(os.environ, {"GRAPHLEC_GESTURE_DEIXIS": "off"}):
            out = main.fuse_preprocessed_data(self.args, "", str(path), {}, self.root)
            cached = main.fuse_preprocessed_data(self.args, "", str(path), {}, self.root)
            self.assertEqual(cached["elapsed"], 0)
            self.write("demo_slide_classified.json", {"scenes": []})
            with self.assertRaisesRegex(RuntimeError, "fusion inputs"):
                main.fuse_preprocessed_data(self.args, "", str(path), {}, self.root)
        data = json.loads(Path(out["fused_path"]).read_bytes())
        meta = data["fusion_metadata"]
        self.assertEqual(meta["motion_meaning"]["status"], "not_run")
        self.assertEqual(meta["contextual_deixis"]["status"], "no_candidates")
        self.assertEqual(meta["slide_extraction"]["source_policy"], text.BASE_POLICY)
        ctx = data["scenes"][0]["contexts"][0]
        self.assertTrue(ctx["stressed"])
        self.assertFalse(ctx["segments"][0]["stressed"])
        self.assertEqual(data["scenes"][0]["annotations_summary"], [])
        self.assertEqual(data["scenes"][0]["base_ink"], "none")
