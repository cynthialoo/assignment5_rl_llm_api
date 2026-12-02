import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from training.common import is_format_valid
from training.policy import PrefixBiasProcessor, bias_for_target_probability
from training.prepare_data import extract_qa
from training.rl import sample_first_action
from scripts.model_parts import assemble_checkpoint, split_checkpoint


class PipelineTests(unittest.TestCase):
    def test_nectar_rank_selection_and_single_turn_filter(self):
        row = {
            "turns": 1,
            "good_natured": True,
            "prompt": "\n\nHuman: What is RL?\n\nAssistant: ",
            "answers": [
                {"answer": "Worse answer", "rank": 2.0},
                {"answer": "Better answer", "rank": 1.0},
            ],
        }
        self.assertEqual(extract_qa(row)["answer"], "Better answer")
        self.assertIsNone(extract_qa({**row, "turns": 2}))

    def test_format_checker_rejects_repeated_markers(self):
        self.assertTrue(is_format_valid("Answer: RL learns from rewards."))
        self.assertFalse(is_format_valid(" Answer: RL learns from rewards."))
        self.assertFalse(is_format_valid("Answer: Answer RL learns from rewards."))
        self.assertFalse(is_format_valid("RL learns from rewards."))

    def test_bias_calibration_and_policy_gradient(self):
        logits = torch.tensor([0.0, -3.0, 0.0])
        bias_value = bias_for_target_probability(logits, 1, 0.25)
        shifted = logits.clone()
        shifted[1] += bias_value
        self.assertAlmostEqual(float(torch.softmax(shifted, dim=-1)[1]), 0.25, places=5)
        bias = torch.nn.Parameter(torch.tensor(bias_value))
        torch.manual_seed(5)
        _, logp = sample_first_action(logits, 1, bias)
        logp.backward()
        self.assertIsNotNone(bias.grad)
        self.assertNotEqual(float(bias.grad), 0.0)

    def test_processor_only_changes_format_positions(self):
        processor = PrefixBiasProcessor(3, first_id=4, second_id=5, first_bias=3.0, second_bias=2.0, alternate_first_id=6)
        first = processor(torch.tensor([[1, 2, 3]]), torch.zeros((1, 10)))
        self.assertEqual(float(first[0, 4]), 3.0)
        second = processor(torch.tensor([[1, 2, 3, 4]]), torch.zeros((1, 10)))
        self.assertEqual(float(second[0, 5]), 2.0)
        later = processor(torch.tensor([[1, 2, 3, 4, 5]]), torch.zeros((1, 10)))
        self.assertTrue(torch.isneginf(later[0, 4]))
        self.assertTrue(torch.isneginf(later[0, 6]))

    def test_checkpoint_parts_reassemble_and_detect_corruption(self):
        with TemporaryDirectory() as directory:
            model = Path(directory) / "sft.safetensors"
            original = bytes(range(256)) * 5
            model.write_bytes(original)
            manifest = split_checkpoint(model, part_size=500)
            parts = sorted(model.parent.glob("sft.safetensors.part-*"))
            self.assertEqual(len(parts), 3)
            model.unlink()
            self.assertEqual(assemble_checkpoint(manifest).read_bytes(), original)
            model.unlink()
            parts[0].write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "corrupt checkpoint part"):
                assemble_checkpoint(manifest)


if __name__ == "__main__":
    unittest.main()
