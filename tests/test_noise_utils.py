import json
import os
import tempfile
import unittest

import torch

from utils.noise_utils import add_noise_to_parameter, generate_noise_like
from utils.repro_seed import load_seed_record


class NoiseUtilsTest(unittest.TestCase):
    def test_dense_legacy_matches_previous_worker_generation(self):
        param = torch.empty((3, 4), dtype=torch.float32)
        spec = {"noise_shape": "dense", "noise_target": "all", "noise_seed_policy": "legacy"}

        noise = generate_noise_like("layer.weight", param, 123, spec)

        gen = torch.Generator(device=param.device)
        gen.manual_seed(123)
        expected = torch.randn(param.shape, dtype=param.dtype, device=param.device, generator=gen)
        self.assertTrue(torch.equal(noise, expected))

    def test_paramwise_seed_depends_on_parameter_name(self):
        param = torch.empty((8, 8), dtype=torch.float32)
        spec = {"noise_shape": "dense", "noise_target": "all", "noise_seed_policy": "paramwise"}

        first = generate_noise_like("a.weight", param, 123, spec)
        second = generate_noise_like("a.weight", param, 123, spec)
        other = generate_noise_like("b.weight", param, 123, spec)

        self.assertTrue(torch.equal(first, second))
        self.assertFalse(torch.equal(first, other))

    def test_low_rank_only_targets_2d_and_respects_rank(self):
        matrix = torch.zeros((6, 5), dtype=torch.float32)
        vector = torch.zeros(5, dtype=torch.float32)
        spec = {
            "noise_shape": "low_rank",
            "noise_rank": 2,
            "noise_target": "2d",
            "noise_seed_policy": "paramwise",
        }

        matrix_noise = generate_noise_like("layer.weight", matrix, 7, spec)
        vector_noise = generate_noise_like("layer.bias", vector, 7, spec)

        self.assertIsNotNone(matrix_noise)
        self.assertIsNone(vector_noise)
        self.assertLessEqual(int(torch.linalg.matrix_rank(matrix_noise.float()).item()), 2)

    def test_add_noise_round_trip_restores_weights(self):
        param = torch.randn((5, 4), dtype=torch.float32)
        original = param.clone()
        spec = {
            "noise_shape": "low_rank",
            "noise_rank": 3,
            "noise_target": "2d",
            "noise_seed_policy": "paramwise",
        }

        self.assertTrue(add_noise_to_parameter("layer.weight", param, 99, 0.01, spec))
        self.assertFalse(torch.equal(param, original))
        self.assertTrue(add_noise_to_parameter("layer.weight", param, 99, 0.01, spec, negate=True))
        self.assertTrue(torch.allclose(param, original, atol=1e-6, rtol=0.0))

    def test_repro_seed_loads_old_and_new_metadata(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            old_path = os.path.join(tmpdir, "old.json")
            with open(old_path, "w") as f:
                json.dump(
                    {
                        "base_model_path": "base",
                        "top_k_models": [{"rank": 1, "seed": 11, "sigma": 0.001, "train_reward": 0.5}],
                    },
                    f,
                )
            _, old_record = load_seed_record(old_path, 1)
            self.assertEqual(old_record["noise_spec"]["noise_shape"], "dense")
            self.assertIsNone(old_record["noise_spec"]["noise_rank"])
            self.assertEqual(old_record["noise_spec"]["noise_target"], "all")
            self.assertEqual(old_record["noise_spec"]["noise_seed_policy"], "legacy")

            new_path = os.path.join(tmpdir, "new.json")
            with open(new_path, "w") as f:
                json.dump(
                    {
                        "base_model_path": "base",
                        "top_k_models": [
                            {
                                "rank": 1,
                                "seed": 12,
                                "sigma": 0.002,
                                "noise_shape": "low_rank",
                                "noise_rank": 4,
                                "noise_target": "2d",
                                "noise_seed_policy": "paramwise",
                                "train_reward": 0.6,
                            }
                        ],
                    },
                    f,
                )
            _, new_record = load_seed_record(new_path, 1)
            self.assertEqual(new_record["noise_spec"]["noise_shape"], "low_rank")
            self.assertEqual(new_record["noise_spec"]["noise_rank"], 4)
            self.assertEqual(new_record["noise_spec"]["noise_target"], "2d")
            self.assertEqual(new_record["noise_spec"]["noise_seed_policy"], "paramwise")


if __name__ == "__main__":
    unittest.main()
