import csv
import os
import tempfile
import unittest

import numpy as np
import torch

from algorithms.mappo import MAPPO
from envs.make_env import make_env
from evaluate_mappo_zero_shot import (
    ZERO_SHOT_CONSTRAINTS,
    get_zero_shot_config,
    make_environment_args,
    make_main_policy_args,
    run_zero_shot,
)


class MAPPOZeroShotTest(unittest.TestCase):
    def make_args(self):
        args = get_zero_shot_config().parse_args([])
        args.device = torch.device("cpu")
        args.evaluate_nums = 1
        args.episode_limit = 2
        args.constraints = list(ZERO_SHOT_CONSTRAINTS)
        return args

    def save_main_checkpoint(self, args, checkpoint_dir):
        env_args = make_environment_args(args, "main")
        env = make_env(env_args)
        try:
            policy_args = make_main_policy_args(env_args, env)
            policy = MAPPO(policy_args)
            self.assertFalse(policy.actor.use_middle)
            policy.save_model(checkpoint_dir)
        finally:
            env.close()

    def test_constraint_environment_profiles(self):
        args = self.make_args()
        main_args = make_environment_args(args, "main")
        angle_args = make_environment_args(args, "angle")
        range_args = make_environment_args(args, "range")
        speed_args = make_environment_args(args, "speed")
        cbf_args = make_environment_args(args, "cbf")

        self.assertEqual(main_args.algorithm, "MAPPO_aaai")
        self.assertEqual(main_args.obstacle_num, 0)
        self.assertEqual(angle_args.algorithm, "MAPPO_aaai_angle")
        self.assertEqual(angle_args.obstacle_num, 0)
        self.assertEqual(angle_args.angle_cover, 100)
        self.assertEqual(angle_args.r_cover, 0.30)
        self.assertEqual(range_args.algorithm, "MAPPO_aaai_range")
        self.assertEqual(range_args.obstacle_num, 0)
        self.assertEqual(range_args.angle_cover, 120)
        self.assertEqual(range_args.r_cover, 0.25)
        self.assertEqual(speed_args.algorithm, "MAPPO_aaai_speed")
        self.assertEqual(speed_args.obstacle_num, 0)
        self.assertEqual(cbf_args.algorithm, "MAPPO_aaai_cbf")
        self.assertEqual(cbf_args.obstacle_num, 3)

        for env_args, expected_profile in (
                (angle_args, np.array([0.30, 100.0])),
                (range_args, np.array([0.25, 120.0]))):
            with self.subTest(algorithm=env_args.algorithm):
                env = make_env(env_args)
                try:
                    _, obs_new_n = env.reset()
                    self.assertEqual(env.observation_new_space[0].shape, (2,))
                    for obs_new in obs_new_n:
                        np.testing.assert_allclose(obs_new, expected_profile)
                finally:
                    env.close()

    def test_zero_shot_evaluates_all_environments_without_training(self):
        args = self.make_args()
        with tempfile.TemporaryDirectory() as temp_dir:
            args.load_path = temp_dir
            args.output_csv = os.path.join(temp_dir, "zero_shot.csv")
            self.save_main_checkpoint(args, temp_dir)
            checkpoint_mtime = os.path.getmtime(os.path.join(temp_dir, "mappo.pth"))

            results, output_csv = run_zero_shot(args, argv=[])

            self.assertEqual([row["constraint"] for row in results], list(ZERO_SHOT_CONSTRAINTS))
            self.assertTrue(os.path.isfile(output_csv))
            self.assertEqual(os.path.getmtime(os.path.join(temp_dir, "mappo.pth")), checkpoint_mtime)
            with open(output_csv, newline="", encoding="utf-8") as file_obj:
                self.assertTrue({
                    "speed_violation_rate",
                    "linear_speed_violation_rate",
                    "angular_speed_violation_rate",
                }.issubset(set(csv.DictReader(file_obj).fieldnames)))
            for row in results:
                for key, value in row.items():
                    if key != "constraint":
                        self.assertTrue(np.isfinite(value), msg="{} is non-finite for {}".format(key, row))
                self.assertGreaterEqual(row["coverage"], 0.0)
                self.assertLessEqual(row["coverage"], 1.0)
                for key in (
                        "speed_violation_rate",
                        "linear_speed_violation_rate",
                        "angular_speed_violation_rate"):
                    self.assertGreaterEqual(row[key], 0.0)
                    self.assertLessEqual(row[key], 1.0)


if __name__ == "__main__":
    unittest.main()
