import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from app.backend.pipeline.graphrag_neo4j_ingest import load_graphrag_layer_tx


class RecordingTransaction:
    def __init__(self):
        self.calls = []

    def run(self, query, **parameters):
        self.calls.append((query, parameters))

        class Result:
            def single(self):
                return {"count": 0}

        return Result()


class IngestProvenanceTest(unittest.TestCase):
    def load(self, include_markers=True):
        frames = {
            "entities.parquet": pd.DataFrame([
                {"id": "memory", "title": "Memory", "text_unit_ids": ["unit1", "unit2"]},
                {"id": "cpu", "title": "CPU", "text_unit_ids": ["unit1"]},
            ]),
            "relationships.parquet": pd.DataFrame(),
            "text_units.parquet": pd.DataFrame([
                {"id": "unit1", "text": "slide_001\n" + (
                    "[graphlec_seg:segment/0001] Memory\n"
                    "[graphlec_seg:segment/0002] CPU\n" if include_markers else "Memory CPU"
                )},
                {"id": "unit2", "text": "slide_002\n" + (
                    "[graphlec_seg:segment/0002] CPU\n"
                    "[graphlec_seg:segment/0003] other topic\n" if include_markers else "other topic"
                )},
            ]),
        }
        tx = RecordingTransaction()
        with patch("app.backend.pipeline.graphrag_neo4j_ingest.pd.read_parquet",
                   side_effect=lambda path: frames[path.name]), patch.object(
                       Path, "is_file", lambda path: path.name == "text_units.parquet"):
            report = load_graphrag_layer_tx(tx, "lecture", Path("/unused/graphrag"))
        return tx, report

    def test_coarse_links_are_retained_and_explicitly_unverified(self):
        tx, report = self.load()
        query, parameters = next(call for call in tx.calls if "GRAPHRAG_MENTIONED_IN_SEGMENT" in call[0])
        self.assertIn("MERGE (e)-[r:GRAPHRAG_MENTIONED_IN_SEGMENT]->(seg)", query)
        self.assertIn("r.evidence_scope = 'shared_text_unit'", query)
        self.assertIn("r.semantic_alignment = 'unverified'", query)
        self.assertIn("r.match_method = 'text_unit_segment_marker'", query)
        self.assertIn("r.text_unit_ids = row.text_unit_ids", query)
        self.assertEqual(parameters["stem"], "lecture")
        self.assertEqual(report["entity_segment_links"], 5)
        rows = {(r["entity_id"], r["segment_id"]): r for r in parameters["rows"]}
        self.assertEqual(rows[("graphrag/entity/memory", "segment/0002")]["text_unit_ids"],
                         ["unit1", "unit2"])
        # Memory is absent in segment/0003, but the coarse retrieval path remains.
        self.assertIn(("graphrag/entity/memory", "segment/0003"), rows)
        self.assertIn(("graphrag/entity/cpu", "segment/0001"), rows)

    def test_does_not_delete_relations_or_break_temporal_paths(self):
        tx, _ = self.load()
        queries = "\n".join(query for query, _ in tx.calls)
        self.assertNotIn("DELETE", queries)
        self.assertNotIn("REMOVE", queries)
        self.assertNotIn("TEMPORALLY_OVERLAPS", queries)
        self.assertIn("MERGE (tu)-[:GRAPHRAG_MENTIONS_SEGMENT]->(seg)", queries)
        self.assertIn("MERGE (e)-[:GRAPHRAG_APPEARS_IN_SCENE]->(sc)", queries)

    def test_no_markers_means_no_segment_links(self):
        tx, report = self.load(include_markers=False)
        self.assertEqual(report["entity_segment_links"], 0)
        self.assertFalse(any("GRAPHRAG_MENTIONED_IN_SEGMENT" in query for query, _ in tx.calls))

    def test_link_provenance_is_deterministic_for_repeated_imports(self):
        first, _ = self.load()
        second, _ = self.load()
        first_link = next(call for call in first.calls if "GRAPHRAG_MENTIONED_IN_SEGMENT" in call[0])
        second_link = next(call for call in second.calls if "GRAPHRAG_MENTIONED_IN_SEGMENT" in call[0])
        self.assertEqual(first_link, second_link)


if __name__ == "__main__":
    unittest.main()
