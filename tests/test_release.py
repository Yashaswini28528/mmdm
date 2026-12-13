import asyncio
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
import types
import unittest
from unittest.mock import patch

from mmdm_eval.common import actor as make_actor, file_sha
from mmdm_eval.grouped_choice import (
    PROTOCOL,
    ordered,
    partition,
    rank,
    select_hierarchical,
)
from mmdm_eval.download import DATASET_REVISION, resolve_dataset, resolve_tokenizer
from mmdm_eval.metrics import summarize
from mmdm_eval.runner import run
from mmdm_eval.scoring import score_predictions
from test_context import CharacterCounter, row

class GroupedChoiceTests(unittest.TestCase):

    def test_partition_preserves_every_option_without_overflow(self):
        ids = [str(i) for i in range(23)]

        groups = partition(ids, 8)

        self.assertEqual(groups, [
            ids[0:8],
            ids[8:16],
            ids[16:24],
        ])
        self.assertEqual(
            [item for group in groups for item in group],
            ids
        )
        self.assertTrue(all(len(group) <= 8 for group in groups))

    def test_ordered_is_deterministic(self):
        ids = [str(i) for i in range(20)]

        first = ordered(ids, 7, "case-1", "r0")
        second = ordered(ids, 7, "case-1", "r0")

        self.assertEqual(first, second)
        self.assertEqual(set(first), set(ids))

    def test_rank_selects_highest_probabilities(self):
        ids = ["A", "B", "C", "D"]
        probabilities = [0.1, 0.6, 0.2, 0.1]

        selected, tie = rank(ids, probabilities, 2)

        self.assertEqual(selected, ["B", "C"])
        self.assertFalse(tie)

    def test_rank_detects_cutoff_tie(self):
        ids = ["A", "B", "C", "D"]
        probabilities = [0.5, 0.3, 0.3, 0.1]

        selected, tie = rank(ids, probabilities, 2)

        self.assertEqual(selected, ["A", "B"])
        self.assertTrue(tie)

    def test_selection_does_not_depend_on_gold_labels(self):
        source = row(count=12)

        async def fake_query(subset, path):
            ids = [option["id"] for option in subset["options"]]
            weights = list(range(len(ids), 0, -1))
            total = sum(weights)
            return [w / total for w in weights], {}

        first_actor = make_actor(source)

        first = asyncio.run(
            select_hierarchical(
                first_actor, fake_query, cap=5, k=2, seed=7
            )
        )

        changed_source = deepcopy(source)
        changed_source["gold"] = [0.0] * 11 + [1.0]
        changed_source["correct_option_ids"] = ["11"]

        second_actor = make_actor(changed_source)

        second = asyncio.run(
            select_hierarchical(
                second_actor, fake_query, cap=5, k=2, seed=7
            )
        )

        self.assertEqual(first_actor, second_actor)
        self.assertEqual(first["selected"], second["selected"])
        self.assertEqual(first["trace"], second["trace"])

    def test_hierarchical_selection_reduces_catalog(self):
        actor = {
            "question": "Choose the best option",
            "options": [
                {"id": str(i), "name": f"Option {i}", "criteria": "Test"}
                for i in range(20)
            ],
        }

        calls = []

        async def fake_query(subset, path):
            ids = [option["id"] for option in subset["options"]]
            calls.append(ids)

            # Deterministic mock: lower option IDs get higher scores.
            weights = list(range(len(ids), 0, -1))
            total = sum(weights)
            probabilities = [w / total for w in weights]

            return probabilities, {"mock": True}

        result = asyncio.run(
            select_hierarchical(
                actor,
                fake_query,
                cap=8,
                k=2,
                seed=7,
            )
        )

        self.assertEqual(result["protocol"], PROTOCOL)
        self.assertEqual(result["original_option_count"], 20)
        self.assertEqual(result["probability_scope"], "final_survivor_set_only")
        self.assertEqual(len(result["selected"]), 2)
        self.assertLess(len(result["final_ids"]), 20)
        self.assertTrue(calls)
        self.assertTrue(all(len(call) <= 8 for call in calls))



class ScoringTests(unittest.TestCase):
    def test_missing_invalid_and_wrong_answers_keep_full_denominator(self):
        data = []
        for i in range(4):
            item = row(); item["id"] = str(i); data.append(item)
        predictions = [dict(id="0", probabilities={"0": .8, "1": .1, "2": .05, "3": .05}),
                       dict(id="1", probabilities=[0, 1, 0, 0]),
                       dict(id="2", probabilities=[float("nan"), 0, 0, 1])]
        values = score_predictions(data, predictions)
        summary = summarize(values)
        self.assertEqual(summary["hard_single"]["accuracy_all"], .25)
        self.assertEqual(summary["hard_single"]["accuracy_valid"], .5)
        self.assertEqual(summary["coverage"], .5)
        self.assertEqual(values[3]["status"], "missing_prediction")

    def test_soft_score_and_set_metrics(self):
        soft = row("score"); soft["id"] = "soft"; soft["gold"] = [.1, .2, .3, .4]
        hard_set = row("multichoice"); hard_set["id"] = "set"
        values = score_predictions([soft, hard_set], [
            dict(id="soft", probabilities=[.1, .2, .3, .4]),
            dict(id="set", probabilities=[.4, .4, .1, .1])])
        self.assertEqual(values[0]["brier"], 0)
        self.assertEqual(values[0]["score_mae"], 0)
        self.assertEqual(values[1]["correct"], 1)
        self.assertEqual(values[1]["native_set_balance"], 1)
        self.assertAlmostEqual(values[1]["sb_f"], 0.6)
        summary = summarize(values)
        self.assertEqual(summary["native_set_sb_f"]["n"], 1)
        self.assertAlmostEqual(summary["native_set_sb_f"]["mean"], 0.6)

        zero_mass = score_predictions(
            [hard_set],
            [dict(id="set", probabilities=[0, 0, 0.6, 0.4])]
        )
        self.assertEqual(zero_mass[0]["sb_f"], 0.0)
        tie = score_predictions([hard_set], [dict(id="set", probabilities=[.4, .2, .2, .2])])
        self.assertEqual(tie[0]["correct"], 0)

    def test_unknown_duplicate_or_changed_input_rejected(self):
        r = row()
        for records in [[dict(id="unknown")], [dict(id=r["id"])]*2,
                        [dict(id=r["id"], actor_sha256="wrong")]]:
            with self.assertRaises(ValueError): score_predictions([r], records)
    def test_unsupported_grouping_is_excluded_but_counted(self):
        data = []
        for i in range(2):
            item = row()
            item["id"] = str(i)
            data.append(item)

        predictions = [
            dict(id="0", probabilities=[1, 0, 0, 0]),
            dict(
                id="1",
                ok=False,
                status="unsupported_grouping"
            )
        ]

        values = score_predictions(data, predictions)
        summary = summarize(values)

        self.assertEqual(summary["coverage"], 0.5)
        self.assertEqual(summary["hard_single"]["accuracy_valid"], 1.0)
        self.assertEqual(summary["hard_single"]["accuracy_all"], 0.5)
        self.assertEqual(
            summary["invalid_statuses"]["unsupported_grouping"],
            1
        )


class DownloadTests(unittest.TestCase):
    def test_local_paths_need_no_network_and_do_not_change_data(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root/"local.jsonl"; data.write_text('{}\n')
            tok = root/"tokenizer.json"; tok.write_text('{}')
            with patch("huggingface_hub.hf_hub_download", side_effect=AssertionError("unexpected download")):
                self.assertEqual(resolve_dataset(data), data.resolve())
                self.assertEqual(resolve_tokenizer(root), tok.resolve())
            self.assertEqual(data.read_text(), '{}\n')
            with self.assertRaises(FileNotFoundError): resolve_dataset(root/"absent.jsonl")

    def test_download_uses_one_revision_and_validates_checksum(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root/"mmdm.jsonl"; data.write_text('{}\n')
            manifest = root/"release.json"
            manifest.write_text(json.dumps({"files": {"mmdm.jsonl": file_sha(data)}}))
            calls = []
            def download(**kwargs):
                calls.append(kwargs)
                return str(root/kwargs["filename"])
            with patch("huggingface_hub.hf_hub_download", side_effect=download):
                self.assertEqual(resolve_dataset(revision="a"*40), data)
                self.assertTrue(all(c["revision"] == "a"*40 and c["repo_type"] == "dataset" for c in calls))
                data.write_text('changed')
                with self.assertRaisesRegex(ValueError, "checksum"): resolve_dataset(revision="a"*40)
                with self.assertRaisesRegex(ValueError, "full Hugging Face commit"): resolve_dataset(revision="main")


class HttpIntegrationTests(unittest.TestCase):
    def test_real_transport_resume_and_gold_isolation(self):
        bodies = []
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args): pass
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                bodies.append(body)
                keys = list(body["questions"]["decision"]["criteria"])
                payload = json.dumps(dict(model="test-model", answers=dict(decision=dict(
                    type="choice", probabilities={k: 1/len(keys) for k in keys})))).encode()
                self.send_response(200); self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload))); self.end_headers(); self.wfile.write(payload)
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
        try:
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory); source = root/"data.jsonl"
                r = row(); source.write_text(json.dumps(r)+'\n')
                args = types.SimpleNamespace(input=source, output=root/"run", provider="custom",
                    model="test-model", expected_model="test-model", api_key_env=None,
                    endpoint=f"http://127.0.0.1:{server.server_port}/decide",
                    context_limit=900, service_overhead=16, output_reserve=0, tokenizer=None,
                    tokenizer_role="proxy", prepare_only=False, concurrency=2, seed=7, option_cap=255)
                with patch.dict("os.environ", {"NO_PROXY": "127.0.0.1", "no_proxy": "127.0.0.1"}):
                    asyncio.run(run(args, counter_override=CharacterCounter()))
                    asyncio.run(run(args, counter_override=CharacterCounter()))
                self.assertEqual(len(bodies), 1)
                self.assertEqual(set(bodies[0]), {"state", "questions", "model"})
                self.assertNotIn("gold", json.dumps(bodies[0]))
                result = json.loads((root/"run/summary.json").read_text())
                self.assertEqual(result["overall"]["valid"], 1)
                self.assertEqual(result["overall"]["hard_single"]["accuracy_all"], 0)
                self.assertTrue((root/"run/COMPLETE.json").exists())
        finally:
            server.shutdown(); server.server_close(); thread.join()


if __name__ == "__main__":
    unittest.main()
