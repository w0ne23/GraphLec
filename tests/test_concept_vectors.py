import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import lancedb
import pyarrow as pa

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app/backend"))
from query_service import concept_vectors as cv, content_retrieval as cr


class ConceptVectors(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name) / "L3"
        self.root = self.folder / "lancedb"
        self.stem = "lecture-L3"
        self.space = self.folder / "graphrag_concepts"
        path = self.space / "output/lancedb"
        path.mkdir(parents=True)
        self.manifest = {"stem": self.stem, "concept_layer": {"entities": 2}}
        (self.folder / "installed.json").write_text(json.dumps(self.manifest))
        # The best cosine match is a merged alias far away in Euclidean distance.
        vectors = pa.table({"id": ["alias", "a", "b", "weak", "orphan"],
                            "vector": pa.array([[10., 0.], [.98, .1], [.8, .6], [0., 1.], [.9, .3]],
                                               type=pa.list_(pa.float32(), 2))})
        lancedb.connect(str(path)).create_table("entity_description", data=vectors)
        self.session = Mock()
        self.session.run.side_effect = self.query
        self.a, self.b = ("graphrag/entity/" + name for name in ("a", "b"))
        self.aliases = [{"id": self.a, "aliases": '["a","alias"]'}]
        self.details = [{"graphrag_entity_id": node, "graphrag_title": title,
                         "graphrag_description": "Details of " + title}
                        for node, title in [(self.a, "Example"), (self.b, "Alternative")]]

    def query(self, cypher, *, stem, **params):
        self.assertEqual(stem, self.stem)
        if "ge.merged_entity_count" in cypher:
            return self.aliases
        if "ge.id IN $ids" in cypher:
            return [r for r in self.details if r["graphrag_entity_id"] in params["ids"]]
        self.fail("Unexpected database access: " + cypher[:100])

    def search(self, vector=(1., 0.), limit=4):
        return cv.search(self.session, self.stem, self.root, vector,
                         model=cr.DEFAULT_EMBEDDING_MODEL, limit=limit, min_cosine=.25)

    def test_cosine_merged_ids_and_threshold(self):
        rows, audit = self.search()
        self.assertEqual([r["graphrag_entity_id"] for r in rows], [self.a, self.b])
        self.assertEqual(rows[0]["vector_source_id"], "alias")
        self.assertAlmostEqual(rows[1]["vector_cosine"], .8, places=5)
        self.assertEqual(audit["unmapped_ids"], ["orphan"])
        self.assertEqual(len(self.search(limit=1)[0]), 1)
        self.assertEqual(self.search(limit=0)[1]["status"], "disabled")

    def test_wrong_graph_model_corpus_or_dimensions_not_used(self):
        for vector in ([1., 0., 0.], [0., 0.], [float("nan"), 1.]):
            with self.assertRaisesRegex(ValueError, "Invalid query vector"):
                self.search(vector)
        with self.assertRaisesRegex(ValueError, "different graph"):
            cv._index("other-L3", self.root, cr.DEFAULT_EMBEDDING_MODEL)
        verified = self.space / "verified.json"
        verified.write_text(json.dumps({"recipe": {"models": ["other"]}}))
        with self.assertRaisesRegex(ValueError, "model mismatch"):
            self.search()
        verified.write_text(json.dumps({"corpus_sha256": "other"}))
        (self.folder / "installed.json").write_text(json.dumps(dict(self.manifest, input_sha256="ours")))
        with self.assertRaisesRegex(ValueError, "corpus mismatch"):
            self.search()
        self.session.run.assert_not_called()

    def test_independent_native_index_requires_exact_input_and_model(self):
        workspace = self.folder / "graphrag"
        self.space.rename(workspace)
        corpus = self.folder / "concept_input.txt"
        corpus.write_bytes(b"transcript")
        metrics = {"stem": self.stem, "embedding_model": cr.DEFAULT_EMBEDDING_MODEL,
                   "status": "done", "corpus_sha256": hashlib.sha256(corpus.read_bytes()).hexdigest()}
        (workspace / "graphrag_index_metrics.json").write_text(json.dumps(metrics))
        self.assertEqual(self.search()[1]["status"], "searched")
        with self.assertRaises(ValueError):
            cv._index("different-L4", self.root, cr.DEFAULT_EMBEDDING_MODEL)
        with self.assertRaises(ValueError):
            cv._index(self.stem, self.root, "other")
        corpus.write_bytes(b"different")
        with self.assertRaises(ValueError):
            self.search()

    def test_legacy_shared_index_requires_identical_concepts(self):
        other = self.folder.parent / "L4"
        other.mkdir()
        (other / "installed.json").write_text(json.dumps(dict(self.manifest, stem="lecture-L4")))
        def resolve():
            return cv._index("lecture-L4", other / "lancedb", cr.DEFAULT_EMBEDDING_MODEL, session=self.session)
        rows = [dict(id=id_, aliases="[]", title=id_, description="original") for id_ in (self.a, self.b)]
        changed = [rows[0], dict(rows[1], description="changed")]
        self.session.run.side_effect = [rows, changed, rows, rows]
        with patch.dict(os.environ, {"GRAPHLEC_GRAPHRAG_ROOT": ""}):
            self.assertIsNone(resolve())
            self.assertEqual(resolve(), self.space / "output/lancedb")

    def test_does_not_evict_speech_marks_or_duplicate_keyword_hits(self):
        rows, audit = self.search()
        graph = {"segments": [{"segment_id": "segment/1", "segment_text": "spoken"}],
                 "annotations": [{"annotation_id": "annotation/1", "target_content": "marked"}],
                 "graphrag_entities": [self.details[0]], "_retrieval_audit": {"concept_vectors": audit}}
        original = cr._structured_to_items(graph)
        chosen = original.copy()
        cr._append_vector_concepts(chosen, graph, rows)
        self.assertEqual(chosen[:-1], original)
        self.assertEqual(chosen[-1].linked_node_id, self.b)
        self.assertEqual(audit["added_ids"], [self.b])
        self.assertEqual(len(graph["graphrag_entities"]), 2)

    def test_keyword_and_chunk_miss_still_returns_citable_concepts_from_plan_vector(self):
        question = "Different wording?"
        info = dict(time=None, marks=[], axis=None, contract={}, numbers=[], title_hint="",
                    intent={"general": 1.}, hints=[], keywords=[])
        plan = {"plan_id": "same", "info": info, "vectors": {question: [1., 0.]}}
        with patch.dict(os.environ, {"GRAPHLEC_LANCE_MODE": "context"}), \
                patch.object(cr, "default_lance_root", return_value=self.root), \
                patch.object(cr, "_lance_two_pass", return_value=([], [])), \
                patch.object(cr.reviewed_retrieval, "search_anchors", return_value=[]), \
                patch.object(cr, "retrieve_linked_bundles", return_value=[]), \
                patch.object(cr, "embed_query") as embed, patch.object(cr, "embed_documents") as docs:
            context, _, allowed, graph, selected = cr.run_enhanced_content_pipeline(
                self.session, self.stem, question, lambda _: [], None, plan=plan)
        embed.assert_not_called()
        docs.assert_not_called()
        self.assertEqual(allowed, {self.a, self.b})
        self.assertEqual([item.linked_node_id for item in selected], [self.a, self.b])
        self.assertIn("Details of Example", context)
        self.assertEqual(graph["_retrieval_audit"]["concept_vectors"]["added_ids"], [self.a, self.b])
