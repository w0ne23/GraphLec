import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from app.backend.pipeline import main, evidence_profiles, paired_extraction
from unittest.mock import patch
from app.backend.pipeline.graphrag_neo4j_ingest import _merge_entity_rows
from app.backend.pipeline.json_to_graph_triples import ENTITY_TYPES, RELATION_TYPES, EXTRACTION_PROMPT


class LectureIndexTest(unittest.TestCase):
    @patch.dict("os.environ", GRAPHLEC_GRAPHRAG_MODEL="fixture")
    def test_only_identical_extraction_requests_are_reused(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            earlier = root/"previous"
            new = root/"new"
            common = "a"*64 + "_v4"
            other = "b"*64 + "_v4"
            added = "c"*64 + "_v4"
            def record(value):
                return json.dumps({"result":{"response":{"model":"fixture", "choices":[
                    {"finish_reason":"stop", "message":{"content":value}}]}}})
            def graph(level):
                d = new/level
                ws = d/"graphrag"
                stem = "lecture-"+level
                (ws/"input").mkdir(parents=True)
                (ws/"prompts").mkdir()
                (ws/"input"/(stem+".txt")).write_text(level)
                (d/"concept_input.txt").write_text(level)
                (d/(stem+"_fused.json")).write_text(level)
                main._patch_graphrag_extract_prompt(ws)
                sha = hashlib.sha256(level.encode()).hexdigest()
                (ws/"graphrag_index_metrics.json").write_text(json.dumps(
                    dict(stem=stem,status="done",method="standard",model="fixture",corpus_sha256=sha,
                         prompt_sha256=main._graph_prompt_hashes(ws))))
                return dict(stem=stem,concept_sha256=sha,fused_sha256=sha)
            profiles={lv:graph(lv) for lv in ("L1","L2","L3")}
            profiles["L4"]=dict(profiles["L3"],stem="lecture-L4")
            metadata = dict(profiles=profiles,transcript_sha256="speech",printed_sha256="print",
                            fusion_sha256="fusion",visual_sha256="visual")
            (new/"manifest.json").write_text(json.dumps(metadata))
            import shutil
            shutil.copytree(new,earlier)
            for lv, keys in (("L1",(common,other)),("L2",(common,added))):
                cache=earlier/lv/"graphrag/cache/extract_graph"
                cache.mkdir(parents=True)
                for k in keys:
                    (cache/k).write_text(record(lv))
                paired_extraction.seed(new/lv,earlier)
                paired_extraction.check(new/lv)
            cache=new/"L2/graphrag/cache/extract_graph"
            self.assertEqual((cache/common).read_text(),record("L1"))
            self.assertEqual((cache/added).read_text(),record("L2"))
            self.assertFalse((cache/other).exists())
            self.assertFalse((new/"L2/graphrag/output").exists())
            (cache/common).write_text(record("changed"))
            with self.assertRaisesRegex(ValueError,"preserve"):
                paired_extraction.check(new/"L2")
            (earlier/"manifest.json").write_text(json.dumps(dict(metadata,transcript_sha256="other")))
            with self.assertRaisesRegex(ValueError,"Different native"):
                paired_extraction.seed(new/"L1",earlier)

    def test_all_categories_and_relation_directions_reach_graphrag(self):
        prompts = main._lecture_prompts()
        extract = prompts["extract_graph.txt"].format(entity_types=",".join(sorted(ENTITY_TYPES)),
                                                       input_text="ONLY_THE_INPUT")
        self.assertEqual(extract.count("ONLY_THE_INPUT"), 1)
        self.assertNotIn("Verdantis", extract)
        for name in RELATION_TYPES:
            self.assertIn(f"- {name}:", extract)
        for name in ENTITY_TYPES:
            self.assertRegex(extract, rf"- {name}\s*:")
        self.assertIn("ONLY_THE_INPUT", EXTRACTION_PROMPT.format(
            content="ONLY_THE_INPUT", domain="a", subdomain="b"))
        prompts["summarize_descriptions.txt"].format(
            max_length=300, entity_name="a", description_list="b")

    def test_identical_prose_does_not_make_siblings_aliases(self):
        names = ["표본 조합 (37, 25)", "표본 조합 (37, 49)", "값 3.2", "값 32", "f(-x)",
                 "f(x)", "A[0]", "A[1]", "temp_sum", "tempsum", "분포 A", "분포 B",
                 "중심 극한 정리", "중심극한정리", "제어 블록(TCB)", "TCB"]
        df = pd.DataFrame([dict(id=str(i), title=name, description="같은 역할의 두 가지 예시." * 50,
                                text_unit_ids=["one"]) for i, name in enumerate(names)])
        rows, ids, _, merged = _merge_entity_rows(df)
        self.assertEqual(merged, 2)
        self.assertEqual(len({ids[str(i)] for i in range(12)}), 12)
        self.assertEqual(ids["12"], ids["13"])
        self.assertEqual(ids["14"], ids["15"])

    def test_shared_concepts_are_one_way_and_checked(self):
        with TemporaryDirectory() as tmp:
            bundle = Path(tmp)
            profiles = {}
            for level in ("L3","L4"):
                folder = bundle / level
                folder.mkdir()
                stem = "test-" + level
                (folder / "concept_input.txt").write_bytes(b"input")
                (folder / f"{stem}_fused.json").write_bytes(level.encode())
                profiles[level] = dict(stem=stem, concept_sha256=hashlib.sha256(b"input").hexdigest(),
                                       fused_sha256=hashlib.sha256(level.encode()).hexdigest())
            (bundle / "manifest.json").write_text(json.dumps({"profiles": profiles}))
            attach = lambda: evidence_profiles._attach_common_graph(bundle / "L4", "test-L4")
            with self.assertRaisesRegex(ValueError, "paired L3"):
                attach()
            src = bundle / "L3/graphrag"
            dst = bundle / "L4/graphrag"
            for name in ("input","output/lancedb/entity_description.lance/data","prompts"):
                (src / name).mkdir(parents=True)
            vector_path = "output/lancedb/entity_description.lance/data/part.lance"
            (src / vector_path).write_bytes(b"vectors")
            (src / ".env").write_text("private")
            (src / "settings.yaml").write_text("test")
            (src / "input/test-L3.txt").write_bytes(b"input")
            for name in ("entities","relationships","text_units","documents","communities","community_reports"):
                (src / "output" / f"{name}.parquet").write_text(name)
            main._patch_graphrag_extract_prompt(src)
            (src / "graphrag_index_metrics.json").write_text(json.dumps(dict(
                status="done", method="standard", stem="test-L3", corpus_sha256=profiles["L3"]["concept_sha256"],
                prompt_sha256=main._graph_prompt_hashes(src))))
            attach()
            attach()
            self.assertFalse((dst / ".env").exists())
            (dst / vector_path).write_bytes(b"wrong vectors")
            with self.assertRaisesRegex(ValueError, "paired L3"):
                attach()
            (dst / vector_path).write_bytes(b"vectors")
            (dst / "output/entities.parquet").write_text("different")
            self.assertEqual((src / "output/entities.parquet").read_text(), "entities")
            with self.assertRaisesRegex(ValueError, "paired L3"):
                attach()
            (src / "prompts/extract_graph.txt").write_text("changed")
            with self.assertRaisesRegex(ValueError, "unverified"):
                attach()
            (bundle / "L4/concept_input.txt").write_text("different")
            with self.assertRaisesRegex(ValueError, "different L3"):
                attach()
