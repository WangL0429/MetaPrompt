"""Reproduce the support-state semantics and the two-direction scoring rule."""
import os
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments.pure_state.support import candidate_weights, support_masks


class PureSupportTest(unittest.TestCase):
    @patch.dict(os.environ, {"METAPROMPT_SUPPORT": "pure"})
    def test_numpy_and_tensor_masks(self):
        for template in (np.arange(12), torch.arange(12)):
            sampled = [template] * 3
            for stage, states in [("prompt", (0, 1, 2)), ("candidate", (1, 2))]:
                masks = support_masks(sampled, stage)
                self.assertEqual(len(masks), len(states))
                for mask, state in zip(masks, states):
                    self.assertEqual(mask.shape, template.shape)
                    self.assertEqual(mask.dtype, template.dtype)
                    self.assertTrue((mask == state).all())
            np.testing.assert_array_equal(template, np.arange(12))

    @patch.dict(os.environ, {"METAPROMPT_SUPPORT": "mixed"})
    def test_archived_masks(self):
        masks = [np.arange(4)] * 3
        self.assertIs(support_masks(masks, "prompt"), masks)

    def test_candidate_weights(self):
        delta = np.array([[-1.] * 3, [1.] * 3])
        np.testing.assert_allclose(candidate_weights(delta), [.9, .1])
        np.testing.assert_allclose(candidate_weights(delta[::-1]), [.1, .9])
        np.testing.assert_allclose(candidate_weights(delta * 0), [.5, .5])
        with self.assertRaises(ValueError):
            candidate_weights(delta * np.nan)
