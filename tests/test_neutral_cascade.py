"""Check routing before running a full cascade experiment."""

import unittest
from unittest.mock import Mock

import torch

from classifier import remap_labels
from neutral_cascade import FOUR_CLASS_LABELS, NEUTRAL_LABELS, cascade_batch


class NeutralCascadeTests(unittest.TestCase):
    def test_same_training_rows_receive_binary_labels(self):
        samples = [(f"sentence {label}", label, f"id-{label}") for label in range(5)]
        binary = remap_labels(samples, NEUTRAL_LABELS)
        self.assertEqual([label for _, label, _ in binary], [0, 0, 1, 0, 0])
        self.assertEqual([(text, key) for text, _, key in binary],
                         [(text, key) for text, _, key in samples])

    def test_four_way_training_drops_neutral_and_remaps_head_indices(self):
        samples = [(f"sentence {label}", label, f"id-{label}") for label in range(5)]
        four = remap_labels(samples, FOUR_CLASS_LABELS)
        self.assertEqual([label for _, label, _ in four], [0, 1, 2, 3])
        self.assertEqual([key for _, _, key in four], ["id-0", "id-1", "id-3", "id-4"])

    def test_ood_gate_runs_before_neutral_and_non_neutral_routes(self):
        ids = torch.arange(5).view(-1, 1)
        mask = torch.ones_like(ids)
        sentiment = Mock(return_value={
            "last_hidden_state": torch.zeros((5, 1, 2)),
            "logits": torch.tensor([
                [0., 1., 2., 3., 4.],
                [4., 3., 2., 1., 0.],
                [2., 0., 9., 1., 4.],
                [4., 0., 1., 3., 2.],
                [1., 4., 3., 2., 0.],
            ]),
        })
        detector = Mock(return_value=torch.tensor([2., .5, .2, .7, float("nan")]))
        neutral = Mock(return_value=torch.tensor([[0., 9.], [9., 0.], [9., 0.]]))
        predicted, baseline = cascade_batch(sentiment, detector, .7, neutral, .5, ids, mask)
        self.assertEqual(predicted.tolist(), [-1, 2, 4, 0, -1])
        self.assertEqual(baseline.tolist(), [-1, 0, 2, 0, -1])
        neutral_ids, neutral_mask = neutral.call_args.args
        torch.testing.assert_close(neutral_ids, ids[1:4])
        torch.testing.assert_close(neutral_mask, mask[1:4])

        detector.return_value = torch.full((5,), 4.)
        neutral.reset_mock()
        predicted, _ = cascade_batch(sentiment, detector, .7, neutral, .5, ids, mask)
        self.assertEqual(predicted.tolist(), [-1] * 5)
        neutral.assert_not_called()

    def test_four_output_head_maps_back_to_original_grades(self):
        ids = torch.arange(4).view(-1, 1)
        mask = torch.ones_like(ids)
        sentiment = Mock(return_value={
            "last_hidden_state": torch.zeros((4, 1, 2)),
            "logits": torch.tensor([[0., 1., 2., 3.], [0., 1., 9., 3.],
                                    [0., 1., 2., 9.], [9., 1., 2., 3.]]),
        })
        detector = Mock(return_value=torch.tensor([2., .2, .3, .4]))
        neutral = Mock(return_value=torch.tensor([[9., 0.], [9., 0.], [0., 9.]]))
        predicted, baseline = cascade_batch(sentiment, detector, .7, neutral, .5, ids, mask)
        self.assertEqual(predicted.tolist(), [-1, 3, 4, 2])
        self.assertEqual(baseline.tolist(), [-1, 3, 4, 0])
        torch.testing.assert_close(neutral.call_args.args[0], ids[1:])


if __name__ == "__main__":
    unittest.main()
