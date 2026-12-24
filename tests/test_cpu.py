"""Small, offline checks for the public examples and turn-level behavior."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "DuplexMinds/src"))

from examples.score_turn import score_turn
from opcr_full.config import load_config
from opcr_full.data.schema import model_view
from opcr_full.paths import WORK, path
from opcr_full.rewards.interaction import measure
from opcr_full.rollout.protocol import parse_calls


class TurnTests(unittest.TestCase):
    def test_verified_handoff_beats_direct_only_when_it_adds_enough_value(self):
        low = score_turn(1)
        high = score_turn(4)
        self.assertEqual(low["p_hat"], 0.25)
        self.assertEqual(high["p_hat"], 1.0)
        direct, useful, unused, incorrect = low["free"]
        self.assertAlmostEqual(direct["R_main"], 1.0)
        self.assertAlmostEqual(useful["R_main"], 1.275)
        self.assertAlmostEqual(unused["R_main"], 0.9)
        self.assertAlmostEqual(incorrect["R_main"], 0.0)
        self.assertGreater(useful["advantage"], direct["advantage"])
        self.assertLess(high["free"][1]["advantage"], high["free"][0]["advantage"])
        self.assertAlmostEqual(sum(low["advantages"]["advantages"]), 0.0)

    def test_user_interruption_rewards_yielding_the_floor(self):
        trace = {
            "frame_seconds": 0.08, "initial_user_end_frame": 8,
            "bos_frames": [10], "eos_frames": [21], "content_frames": list(range(11, 21)),
            "overlap_events": [{"kind": "interruption", "start_frame": 20, "end_frame": 30}],
        }
        spec = {"measure_user_response_timing": False}
        self.assertGreater(measure(spec, trace, 1, {})["R_interaction"], 0)
        trace["eos_frames"] = [31]
        self.assertLess(measure(spec, trace, 1, {})["R_interaction"], 0)

    def test_reject_future_messages(self):
        task = {
            "schema_version": "grpo_turn_v1",
            "provenance": {"target_source_message_index": 1},
            "model_input": {"messages": [{"role": "user", "source_message_index": 0}]},
        }
        self.assertEqual(model_view(task)["messages"], [{"role": "user"}])
        task["model_input"]["messages"].append({"role": "assistant", "source_message_index": 1})
        with self.assertRaises(ValueError):
            model_view(task)

    def test_tool_channel_rejects_ambiguous_json(self):
        self.assertEqual(parse_calls('<TOOLCALL>{"name":"lookup","arguments":{}}</TOOLCALL>'),
                         [{"name": "lookup", "arguments": {}}])
        with self.assertRaises(ValueError):
            parse_calls('{"name":"a","name":"b","arguments":{}}')

    def test_example_plan_matches_training_constraints(self):
        cfg = load_config("examples/plan.yaml")
        self.assertEqual(cfg["training"]["world_size"], 8)
        self.assertEqual(cfg["opcr"]["G"], 4)
        self.assertEqual(cfg["opcr"]["K"], 4)

    def test_training_workspace_paths(self):
        self.assertEqual(WORK, ROOT / "DuplexMinds")
        self.assertTrue((WORK / "src/opcr_full/cli.py").is_file())
        self.assertEqual(path("DuplexMinds/runs/example", write=True), WORK / "runs/example")
        self.assertEqual(path("code/hf/example", write=True), ROOT / "code/hf/example")
        with self.assertRaises(ValueError):
            path("DuplexMinds/../README.md", write=True)


if __name__ == "__main__":
    unittest.main()
