import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from app.backend.pipeline.evidence_profiles import baseline_input, comparison_inputs, export_inputs
from app.backend.pipeline.fused_to_graphrag_text import fused_to_graphrag_text
from app.backend.pipeline.json_to_graph_triples import (
    Config, GraphPipeline, Preprocessor, StructureLayerBuilder, TripleCollector,
)
from app.backend.pipeline.lance_ingest import build_chunks_from_fused
from app.backend.pipeline.slide_textualizer import BASE_POLICY, PRINT_ONLY_PROMPT, T1_EXTRACTION_PROMPT, T1Extractor
from app.backend.pipeline.graphrag_neo4j_ingest import _source_ids
from app.backend.pipeline.fused_to_graphrag_text import comparison_document
from unittest.mock import Mock, patch


class ProfileTest(unittest.TestCase):
    def setUp(self):
        self.raw = {"segments": [dict(start=0, end=2, text="speech_only")]}
        speech = dict(**self.raw["segments"][0], segment_id="segment/0000", stressed=True,
                      audio_scope="segment", audio_emphasis={"audio": {"std_based_score": 7}},
                      deictic_mentions=[{"text": "this"}])
        self.fused = {
            "fusion_metadata": {
                "slide_extraction": {"source_policy": BASE_POLICY, "prompt_sha256": "sample",
                                     "base_sha256": {"1": "sample"}},
                "transcript_source": "raw", "audio_scope": "context_and_segment",
                "motion_meaning": {"status": "completed"}, "contextual_deixis": {"status": "no_candidates"},
            },
            "scenes": [{
                "scene_index": 1, "scene_number": 1, "slide_number": 1, "scene_id": "scene/0001",
                "slide_id": "slide_001", "base_ink": "none", "text_source": "base",
                "representative_scene_number": 1, "title": "printed", "slide_text": "literal_label",
                "start_sec": 0, "end_sec": 4, "t1_structure": "visual_structure",
                "visual_assets": [{"visual_relations_text": "diagram_relation"}],
                "contexts": [dict(context_index=0, start=0, end=2, text="do_not_copy", segments=[speech])],
                "annotations_summary": [dict(type="circle", timestamp_sec=1, target_content="ink_only")],
            }],
            "slides": [{"slide_id": "slide_001", "emphasized_keywords": [{"keyword": "extra_field"}]}],
        }
        self.printed = dict(source_policy=BASE_POLICY, base_sha256={"1": "sample"},
                            prompt_sha256=hashlib.sha256(PRINT_ONLY_PROMPT.encode()).hexdigest(),
                            pages={"1": "literal_label"})
        self.visuals = dict(metadata=dict(source_policy=BASE_POLICY, base_sha256={"1": "sample"},
                                         prompt_sha256=hashlib.sha256(T1_EXTRACTION_PROMPT.encode()).hexdigest()),
                            scenes=[dict(self.fused["scenes"][0], t1="ignored_joint_ocr")])

    def profiles(self):
        return dict(comparison_inputs(self.fused, self.raw, printed=self.printed, visuals=self.visuals))

    def test_withheld_screen_is_empty_for_every_modality_and_review_only(self):
        for meta in (self.printed, self.visuals["metadata"], self.fused["fusion_metadata"]["slide_extraction"]):
            meta["withheld_print"] = {"1": "sample"}
        self.printed["pages"]["1"] = ""
        for doc in (self.visuals, self.fused):
            doc["scenes"][0].update(text_source="withheld", base_ink="uncertain", title="", t1="",
                                    t1_structure="", slide_text="", visual_assets=[], annotations_summary=[])
        with patch.dict("os.environ", GRAPHLEC_REVIEW_ONLY_CACHED_PRINT="0"):
            with self.assertRaisesRegex(ValueError, "Review copy"):
                self.profiles()
        with patch.dict("os.environ", GRAPHLEC_REVIEW_ONLY_CACHED_PRINT="1"):
            for level, data in self.profiles().items():
                self.assertEqual(comparison_document(data)[0], "speech_only\n")
            self.fused["scenes"][0]["title"] = "leaked"
            with self.assertRaisesRegex(ValueError, "Unverified screen"):
                self.profiles()
            self.fused["scenes"][0]["title"] = ""
            self.printed["pages"]["1"] = "leaked"
            with self.assertRaisesRegex(ValueError, "Review copy"):
                self.profiles()

    def test_standalone_source_isolation(self):
        text = "First. Second."
        data = baseline_input("L1", text)
        self.assertEqual(data, {"transcript": text, "evidence_profile": "L1"})
        self.assertEqual(fused_to_graphrag_text(data), text + "\n")
        self.assertEqual(baseline_input("L1", {"segments": [{"text":"First."},{"text":"Second."}]}), data)
        with self.assertRaises(ValueError):
            baseline_input("L1", text, printed=self.printed)
        with self.assertRaises(ValueError):
            baseline_input("L2", text, printed=self.printed, visuals=self.visuals)
        with self.assertRaises(ValueError):
            fused_to_graphrag_text(dict(data, scenes=[]))
        l2 = baseline_input("L2", text, printed=self.printed)
        self.assertEqual(fused_to_graphrag_text(l2), text + "\n\nliteral_label\n")
        with self.assertRaises(ValueError):
            baseline_input("L2", text, printed=self.visuals)

    def test_ocr_is_a_separate_native_call(self):
        extractor = object.__new__(T1Extractor)
        extractor._call_gemini = Mock(return_value='{"raw_text":"P","base_ink":"none"}')
        scene = dict(scene_type="slide", text_source="base", image="frame", representative_scene_number=1)
        result = extractor.extract_printed([scene, scene], self.printed)
        self.assertEqual(result["pages"], {"1":"P"})
        extractor._call_gemini.assert_called_once_with("frame", print_only=True)
        extractor._call_gemini.return_value = '{"raw_text":"Q","base_ink":"none","structure":"leak"}'
        with self.assertRaises(ValueError):
            extractor.extract_printed([scene], self.printed)

    def test_only_l4_keeps_links_to_the_same_plain_text(self):
        for level, data in self.profiles().items():
            doc, spans = comparison_document(data)
            if level != "L4":
                self.assertFalse(spans)
                continue
            self.assertEqual(_source_ids(doc, doc, spans), (["slide_001"], ["segment/0000"]))
            self.assertEqual(_source_ids("speech_only", doc + doc, spans), ([], []))

    def test_profiles_drive_the_native_builders(self):
        profiles = self.profiles()
        concept_inputs = {}
        for i, (level, data) in enumerate(profiles.items(), 1):
            payload = json.dumps(data)
            self.assertEqual("literal_label" in payload, i >= 2)
            self.assertEqual("diagram_relation" in payload, i >= 3)
            for token in ("deictic_mentions", "ink_only", "do_not_copy", "extra_field", "audio_emphasis"):
                self.assertEqual(token in payload, i == 4)
            chunks = build_chunks_from_fused(data, f"sample-{level}", include_annotations=True)
            kinds = {c["chunk_type"] for c in chunks}
            self.assertEqual("annotation" in kinds, i == 4)
            self.assertEqual("slide" in kinds, i == 4)
            if i != 4:
                self.assertFalse(chunks)
                for key in ("scenes", "slides", "scene_id", "slide_id", "contexts",
                            "start", "end", "segments", "ignored_joint_ocr"):
                    self.assertNotIn(key, payload)
            pre = Preprocessor(GraphPipeline._merge_slide_level_fields(data))
            collector = TripleCollector()
            StructureLayerBuilder(pre, collector, Config(stem="sample")).build()
            self.assertEqual(len(pre.annot_data), int(i == 4))
            self.assertEqual(set(pre.segment_data), {"segment/0000"} if i == 4 else set())
            if i != 4:
                self.assertFalse(collector.triples)
            corpus = fused_to_graphrag_text(data, stem=f"sample-{level}")
            self.assertEqual("literal_label" in corpus, i >= 2)
            self.assertIn("speech_only", corpus)
            self.assertNotIn("ink_only", corpus)
            for token in ("diagram_relation", "visual_structure"):
                self.assertEqual(token in corpus, i >= 3)
                self.assertEqual(any(token in c["text"] for c in chunks), i == 4)
            concept_inputs[level] = corpus
        self.assertEqual(concept_inputs["L3"], concept_inputs["L4"])
        self.assertNotIn("evidence_profile", self.fused)

    def test_fail_closed_for_unclear_slide_unchecked_references_or_changed_speech(self):
        scene = self.fused["scenes"][0]
        for status in ("uncertain", "present"):
            scene["base_ink"] = status
            with self.assertRaisesRegex(ValueError, "marked slide"):
                self.profiles()
        scene["base_ink"] = "none"
        self.fused["fusion_metadata"]["motion_meaning"]["status"] = "not_run"
        with self.assertRaisesRegex(ValueError, "motion_meaning"):
            self.profiles()
        scene["annotations_summary"] = []
        self.assertEqual(len(self.profiles()), 4)
        self.raw["segments"][0]["text"] = "other"
        with self.assertRaisesRegex(ValueError, "raw ASR"):
            self.profiles()

    def test_export_new_directory_only(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "demo_fused.json"
            source.write_text(json.dumps(self.fused))
            raw = root / "raw.json"
            raw.write_text(json.dumps(self.raw))
            printed = root / "printed.json"
            printed.write_text(json.dumps(self.printed))
            visual = root / "visual.json"
            visual.write_text(json.dumps(self.visuals))
            manifest = export_inputs(source, raw, root / "levels", printed_path=printed, visual_path=visual)
            self.assertEqual(manifest["profiles"]["L4"]["chunks"]["annotation"], 1)
            self.assertEqual((root / "levels/L3/concept_input.txt").read_bytes(),
                             (root / "levels/L4/concept_input.txt").read_bytes())
            with self.assertRaises(FileExistsError):
                export_inputs(source, raw, root / "levels", printed_path=printed, visual_path=visual)
