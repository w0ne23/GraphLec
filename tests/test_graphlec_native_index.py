import hashlib
import json
import pyarrow as pa
import pyarrow.parquet as pq
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from app.backend.pipeline import graphrag_emphasis as emphasis
from app.backend.pipeline import lance_ingest, main


class NativeIndexTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.args = SimpleNamespace(input="one.mp4", force=False, lance_root=self.root / "db",
                                    embedding_model="test", embedding_provider="openai")
        self.fused = {
            "scenes": [{
                "slide_id": "slide/0001", "scene_number": 1, "slide_number": 1,
                "start_sec": 0, "end_sec": 10, "slide_text": "Input",
                "contexts": [{"segments": [{"text": "first", "start": 0.0, "end": 4.1}]}],
                "annotations_summary": [{"type": "circle", "target_content": "Input",
                                         "timestamp_sec": 3.2, "graph_annotation_id": "annotation/0019"}],
            }]
        }
        for stem in ("one", "two"):
            (self.root / f"{stem}_fused.json").write_text(json.dumps(self.fused))
        client = patch.object(lance_ingest, "get_embedding_client")
        vectors = patch.object(lance_ingest, "embed_documents",
                               side_effect=lambda _, texts, **kw: [[0.5, 0.5] for t in texts])
        self.addCleanup(client.stop)
        self.addCleanup(vectors.stop)
        client.start()
        self.embed = vectors.start()

    def index(self):
        return main.build_lance_index(self.args, self.root, self.root / "slides")

    def test_upload_and_reindex_keep_annotation_ids_and_other_stems(self):
        self.assertEqual(self.index()["chunk_counts"], {"segment": 1, "slide": 1, "annotation": 1})
        self.assertTrue(self.index()["skipped"])
        self.assertEqual(self.embed.call_count, 1)
        self.args.input = "two.mp4"
        self.index()
        self.args.input = "one.mp4"
        self.fused["scenes"][0]["annotations_summary"].clear()
        (self.root / "one_fused.json").write_text(json.dumps(self.fused))
        with self.assertRaisesRegex(RuntimeError, "Parquet"):
            self.index()
        self.args.force = True
        self.index()
        db = lance_ingest.lancedb.connect(str(self.args.lance_root))
        table = db.open_table("chunks")
        marks = table.search().where("chunk_type = 'annotation'").to_arrow().to_pylist()
        self.assertEqual([(m["stem"], m["linked_node_id"]) for m in marks], [("two", "annotation/0019")])
        self.assertEqual(table.count_rows(), 5)
        self.args.input = "two.mp4"
        self.args.force = False
        table.delete("chunk_type = 'annotation'")
        with self.assertRaisesRegex(RuntimeError, "LanceDB"):
            self.index()
        self.assertEqual(self.embed.call_count, 3)

    def test_legacy_speech_only_index_requires_explicit_rebuild(self):
        lance_ingest.ingest_stem_to_lance(
            stem="one", fused_path=self.root / "one_fused.json", output_dir=self.root,
            lance_root=self.args.lance_root, embedding_model="test", include_annotations=False)
        with self.assertRaisesRegex(RuntimeError, "Rebuild G4"):
            self.index()
        self.assertEqual(self.embed.call_count, 1)

    def test_baseline_only_indexes_graph_text_no_structure_or_playback(self):
        self.index()
        self.args.input = "plain-L1.mp4"
        source = self.root / "plain-L1_fused.json"
        source.write_text(json.dumps(dict(evidence_profile="L1", transcript="pure text")))
        result = main.generate_graph_triples(self.args, self.root, self.root)
        self.assertTrue(result["skipped"])
        self.assertFalse((self.root / "plain-L1_nodes.parquet").exists())
        session = Mock()
        self.assertEqual(emphasis.compute_graph_emphasis(session, "plain-L1", source),
                         {"skipped_emphasis":"text_only"})
        session.run.assert_not_called()
        directory = self.root / "graphrag/output"
        directory.mkdir(parents=True)
        for name in ("entities", "relationships"):
            (directory / (name + ".parquet")).touch()
        metrics = dict(stem="plain-L1", status="done", corpus_sha256=hashlib.sha256(b"pure text\n").hexdigest())
        (directory.parent / "graphrag_index_metrics.json").write_text(json.dumps(metrics))
        for text in ("other lecture", "pure text"):
            pq.write_table(pa.table({"id":["example"], "text":[text]}), directory / "text_units.parquet")
            if text != "pure text":
                with self.assertRaisesRegex(ValueError, "does not match"):
                    self.index()
        self.assertEqual(self.index()["chunk_counts"], {"text_unit": 1})
        self.assertTrue(self.index()["skipped"])
        self.assertEqual(self.embed.call_args.args[1], ["pure text"])
        df = lance_ingest.lance_search(stem="plain-L1", query="text", query_vector=[0.5, 0.5],
                                       lance_root=self.args.lance_root)
        self.assertEqual(df["text"].tolist(), ["pure text"])
        self.assertFalse({"start_sec", "slide_id", "slide_number", "end_sec", "scene_id"} & set(df.columns))

    def test_revisit_combines_signal_maxima_without_doubling(self):
        def page(terms):
            return {"slide_id": "s", "emphasized_keywords": [
                dict(keyword=k, visual_score=v, slide_text_score=t) for k, v, t in terms]}
        fused = {"slides": [page([("C", 1, 3)])],
                 "scenes": [page([("A", 1, 1), ("B", 1, 1)]), page([("B", 2, 1)])]}
        self.assertEqual(dict(emphasis._build_slide_keyword_map(fused)["s"]), {"a": 1, "b": 1, "c": 3})
        self.assertEqual(dict(emphasis._build_slide_visual_kw_map(fused)["s"]), {"a": 1, "b": 2, "c": 1})

    def test_graph_index_does_not_reuse_a_different_corpus(self):
        self.args.slides = self.root
        workspace = self.root / "graphrag"
        (workspace / "output").mkdir(parents=True)
        for name in ("entities", "relationships"):
            (workspace / "output" / (name + ".parquet")).write_bytes(b"old")
        with self.assertRaisesRegex(RuntimeError, "stale GraphRAG"):
            main.build_graphrag_index(self.args, self.root)
        (workspace / "input").mkdir()
        (workspace / "input/other.txt").write_text("other lecture")
        with self.assertRaisesRegex(RuntimeError, "unrelated"):
            main.build_graphrag_index(self.args, self.root)

    def test_full_import_runs_four_channels_before_weight_and_edges(self):
        session = Mock()
        funcs = ["compute_keyword_match", "compute_visual_match", "compute_annotation_match",
                 "compute_audio_segment_match", "compute_final_weight", "compute_relation_boost"]
        calls = []
        def step(name):
            def invoke(*args):
                calls.append((name, *args))
                return {name: 1}
            return invoke
        path = self.root / "one_fused.json"
        with patch.multiple(emphasis, **{name: step(name) for name in funcs}):
            stats = emphasis.compute_graph_emphasis(session, "one", path)
        self.assertEqual(list(stats), funcs)
        self.assertEqual(calls, [(n, session, "one", path) for n in funcs[:2]]
                         + [(n, session, "one") for n in funcs[2:]])
