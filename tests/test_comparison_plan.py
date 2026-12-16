import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock, patch

from query_service import comparison_plan as paired


class PairedPlanTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        env = patch.dict(os.environ, {"GRAPHLEC_PLAN_DIR": folder.name})
        env.start()
        self.addCleanup(env.stop)
        self.infer = Mock(return_value=({"general": 1.0}, ["term"]))
        self.embed = Mock(return_value=[0.25, -0.5])

    def plan(self, question, model="test", slide=None):
        return paired.get_plan(question, model=model, embedding="vector", prompt="prompt",
                               extract=str.split, infer=self.infer, vectorize=self.embed, current_slide=slide)

    def test_any_comparison_build_is_eligible_but_not_unlevelled_uploads(self):
        for prefix in ("lecture", "new-version-2027", "other-printed-v2"):
            for suffix in ("-L1", "-L2", "-L3", "-L4", "_l1", "_L4"):
                self.assertTrue(paired.is_comparison_stem(prefix + suffix))
        for stem in ("", "lecture", "L4", "lecture-L4-preview", "lecture-L10", "lecture-L5", "ML1"):
            self.assertFalse(paired.is_comparison_stem(stem))

    def test_concurrent_levels_share_only_the_question(self):
        with ThreadPoolExecutor(max_workers=4) as workers:
            results = list(workers.map(self.plan, ["one question"] * 4))
        self.assertEqual(len({r["plan_id"] for r in results}), 1)
        self.infer.assert_called_once()
        self.embed.assert_called_once()
        results[0]["info"]["keywords"].append("local")
        self.assertNotIn("local", self.plan("one question")["info"]["keywords"])
        self.assertEqual(len({self.plan("one question")["plan_id"],
                              self.plan("one question", slide=2)["plan_id"],
                              self.plan("one question", "other")["plan_id"]}), 3)

    def test_title_occurrences_are_resolved_independently_of_page_numbers(self):
        info = self.plan("예제 (2) 슬라이드에서 무슨 차이가 있어요?")["info"]
        self.assertEqual(info["numbers"], [])
        session = Mock()
        session.run.return_value = [{"title": title, "number": page}
                                    for page, title in [(1, "예제"), (2, "예제(1)"),
                                                        (7, "예제(2)"), (9, "예제 (2)")]]
        self.assertEqual(paired.resolve_title(session, "printed", info["title_hint"]), (7, 9))
        session.run.return_value = []
        self.assertEqual(paired.resolve_title(session, "transcript", info["title_hint"]), ())
        self.assertEqual(self.plan("슬라이드 2에서 뭐가 달라요?")["info"]["numbers"], [2])

    def test_selection_never_crosses_graph_or_content_boundary(self):
        call = Mock(side_effect=["a", "b", "c"])
        plan = self.plan("which")
        one = paired.stable_selector(plan, "first", call)
        two = paired.stable_selector(plan, "second", call)
        self.assertEqual(one("evidence", "rule"), "a")
        self.assertEqual(one("evidence", "rule"), "a")
        self.assertEqual(two("evidence", "rule"), "b")
        self.assertEqual(one("changed", "rule"), "c")
        self.assertEqual(call.call_count, 3)

    def test_bad_embeddings_do_not_poison_later_requests(self):
        self.embed.return_value = [float("nan")]
        with self.assertRaises(ValueError):
            self.plan("example")
        self.embed.return_value = [0.4]
        self.assertEqual(self.plan("example")["vectors"]["example"], [0.4])
