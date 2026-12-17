import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from PIL import Image

from pipeline import slide_textualizer as slides
from pipeline.evidence_profiles import baseline_input
from pipeline.fused_to_graphrag_text import _format_visual_assets


class SlideStructureTests(unittest.TestCase):
    def test_structured_response_is_separate_from_printed_ocr(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        frame = root / "scene_001_base.png"
        Image.new("RGB", (8, 8)).save(frame)
        config = slides.Config(slides_dir=root, output_dir=root, provider="openai",
                               printed_output=root / "printed.json")
        client = Mock()
        self.enterContext(patch("pipeline.config.get_openai_client", return_value=client))
        self.enterContext(patch("pipeline.cost_report.record_model_call"))
        self.enterContext(patch.object(slides, "get_topic_keyword_count_map", return_value={}))
        structure = "input → output : signal"
        responses = [
            {"base_ink": "none", "raw_text": "input output"},
            {"base_ink": "none", "raw_text": "joint", "structure": structure,
             "visual_assets": [{"asset_type": "diagram", "visual_elements": [
                 {"id": "a", "label": "input", "type": "box", "fill_color": "sky blue"},
                 {"id": "b", "label": "output", "type": "box", "parent_id": "a"}],
                 "visual_relations": [{"source": "a", "target": "b", "visual_cue": "arrow"}]}]},
        ]
        create = client.chat.completions.create
        create.side_effect = [Mock(choices=[Mock(message=Mock(content=json.dumps(r)), finish_reason="stop")])
                              for r in responses]
        result = slides.TextualizationPipeline(config).run()
        prompts = [call.kwargs["messages"][-1]["content"][0]["text"] for call in create.call_args_list]
        self.assertEqual(prompts, [slides.PRINT_ONLY_PROMPT, slides.T1_EXTRACTION_PROMPT])
        self.assertEqual(result["scenes"][0]["t1_structure"], structure)
        printed = json.loads(config.printed_output.read_bytes())
        l2 = baseline_input("L2", "speech", printed=printed)
        l3 = baseline_input("L3", "speech", printed=printed, visuals=result)
        self.assertEqual(l2["printed_text"], ["input output"])
        self.assertNotIn("visual_text", l2)
        self.assertEqual(l2["printed_text"], l3["printed_text"])
        for token in (structure, "input -> output", "파랑(blue)", "상위: input"):
            self.assertIn(token, l3["visual_text"][0])

    def test_headers_legend_and_referenced_table_cells_survive(self):
        table, chart = slides.T1Extractor._normalize_visual_assets([
            {"asset_type": "table", "table": {"headers": ["N"], "rows": [["A", 0], ["B", 3]]},
             "visual_elements": [{"id": "x", "type": "table_cell", "label": "A"},
                                 {"id": "y", "type": "table_cell", "label": "B"},
                                 {"id": "z", "type": "table_cell", "label": "3"}],
             "visual_relations": [{"source": "x", "target": "y", "relation": "next"}]},
            {"asset_type": "chart", "chart": {"x_axis": "year", "unit": "%",
               "series": [{"name": "growth", "values": ["2024: 0", "2025: 3"]}]},
             "color_legend": [{"color": "red", "meaning": "growth"}]},
        ])
        self.assertEqual(table["table"]["headers"], ["", "N"])
        self.assertEqual([el["id"] for el in table["visual_elements"]], ["x", "y"])
        body = _format_visual_assets({"visual_assets": [table, chart]})
        for token in ("A | N: 0", "B | N: 3", "A -> B", "year", "%", "2025: 3", "빨강(red) = growth"):
            self.assertIn(token, body)

    def test_plain_list_filter_does_not_remove_spatial_evidence(self):
        assets = slides.T1Extractor._normalize_visual_assets([
            {"asset_type": "list", "raw_text": "A B"},
            {"asset_type": "list", "layout": {"left": ["A", "C"], "right": ["B"]}},
        ])
        self.assertEqual(len(assets), 1)
        self.assertEqual(assets[0]["layout_text"], "left: A, C\nright: B")
