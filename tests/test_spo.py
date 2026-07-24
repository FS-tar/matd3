import copy
import csv
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch
from torch.distributions import Normal

from algorithms.mappo import CONSTRAINT_ADAPTER_VERSION, MAPPO
from algorithms.spo import SPO
from train_on_policy import ALGORITHMS
from train_on_policy_common import (
    checkpoint_filename_for_algorithm,
    collect_stage_points,
    get_on_policy_config,
    make_stage_args,
    make_policy,
    policy_class_for_algorithm,
    run_on_policy_curriculum,
    stage_specs,
)


def make_args(algorithm, obs_new_dim=0, seed=None):
    return SimpleNamespace(
        algorithm=algorithm,
        N=2,
        obs_dim_n=[3, 3],
        obs_new_dim_n=[obs_new_dim, obs_new_dim],
        action_dim_n=[2, 2],
        hidden_dim=16,
        max_action=1.0,
        actor_output_gain=0.01,
        device=torch.device("cpu"),
        lr_a=3e-4,
        lr_c=5e-4,
        constraint_log_std_lr=5e-5,
        ppo_epochs=2,
        mini_batch_size=4,
        clip_coef=0.2,
        spo_epsilon=0.2,
        value_clip_coef=0.2,
        use_value_clip=True,
        entropy_coef=0.01,
        value_coef=0.5,
        use_grad_clip=True,
        max_grad_norm=0.5,
        seed=seed,
    )


class SPOLossTest(unittest.TestCase):
    def test_spo_objective_matches_formula(self):
        ratio_values = torch.tensor([[1.1, 0.8], [1.3, 0.9]])
        new_logprobs = ratio_values.log()
        old_logprobs = torch.zeros_like(new_logprobs)
        advantages = torch.tensor([2.0, -1.0])
        epsilon = 0.2

        loss, _, ratio = SPO._policy_surrogate_loss(
            new_logprobs, old_logprobs, advantages, epsilon)
        advantages_2d = advantages.unsqueeze(-1)
        expected_objective = (
            ratio_values * advantages_2d
            - advantages_2d.abs() * torch.square(ratio_values - 1.0)
            / (2.0 * epsilon)
        )

        self.assertTrue(torch.allclose(ratio, ratio_values))
        self.assertTrue(torch.allclose(loss, -expected_objective.mean()))

    def test_spo_gradient_targets_signed_epsilon_boundary(self):
        epsilon = 0.2
        target_ratios = torch.tensor([[1.0 + epsilon], [1.0 - epsilon]])
        new_logprobs = target_ratios.log().requires_grad_(True)
        old_logprobs = torch.zeros_like(new_logprobs)
        advantages = torch.tensor([1.0, -1.0])

        loss, _, _ = SPO._policy_surrogate_loss(
            new_logprobs, old_logprobs, advantages, epsilon)
        loss.backward()

        self.assertTrue(torch.allclose(
            new_logprobs.grad, torch.zeros_like(new_logprobs.grad), atol=1e-6))

    def test_non_positive_spo_epsilon_is_rejected(self):
        args = make_args("SPO")
        args.spo_epsilon = 0.0
        with self.assertRaisesRegex(ValueError, "greater than zero"):
            SPO(args)


class SPOIntegrationTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        np.random.seed(11)

    def test_policy_factory_routes_all_algorithm_variants(self):
        suffixes = (
            "", "_cbf", "_speed", "_angle", "_range", "_aaai", "_aaai_cbf",
            "_aaai_speed", "_aaai_angle", "_aaai_range", "_aaai_speed_head",
            "_aaai_angle_head",
        )
        for family, expected_class in (("MAPPO", MAPPO), ("SPO", SPO)):
            for suffix in suffixes:
                algorithm = family + suffix
                with self.subTest(algorithm=algorithm):
                    self.assertIs(
                        policy_class_for_algorithm(algorithm), expected_class)
                    self.assertEqual(
                        checkpoint_filename_for_algorithm(algorithm),
                        family.lower() + ".pth",
                    )
        self.assertTrue({
            "MAPPO_range", "MAPPO_aaai_range", "SPO_range", "SPO_aaai_range",
        }.issubset(ALGORITHMS))

    def test_mappo_and_spo_share_identical_initial_networks(self):
        seed = 2026
        for suffix, obs_new_dim in (
                ("_aaai", 0),
                ("_aaai_cbf", 2),
                ("_aaai_speed", 4),
                ("_aaai_angle", 2),
                ("_aaai_range", 2)):
            with self.subTest(suffix=suffix):
                torch.manual_seed(seed)
                mappo = MAPPO(make_args("MAPPO" + suffix, obs_new_dim, seed=seed))
                torch.manual_seed(seed)
                spo = SPO(make_args("SPO" + suffix, obs_new_dim, seed=seed))

                for mappo_value, spo_value in zip(
                        mappo.actor.state_dict().values(),
                        spo.actor.state_dict().values()):
                    self.assertTrue(torch.equal(mappo_value, spo_value))
                for mappo_value, spo_value in zip(
                        mappo.critic.state_dict().values(),
                        spo.critic.state_dict().values()):
                    self.assertTrue(torch.equal(mappo_value, spo_value))

                if suffix.endswith(("cbf", "speed", "angle", "range")):
                    obs = torch.randn(3, mappo.N, mappo.obs_dim)
                    obs_new = torch.randn(3, mappo.N, mappo.obs_new_dim)
                    with torch.no_grad():
                        mappo_correction = mappo.actor.constraint_correction(
                            obs.reshape(-1, mappo.obs_dim),
                            obs_new.reshape(-1, mappo.obs_new_dim),
                            torch.arange(mappo.N).repeat(obs.shape[0]),
                        )
                        spo_correction = spo.actor.constraint_correction(
                            obs.reshape(-1, spo.obs_dim),
                            obs_new.reshape(-1, spo.obs_new_dim),
                            torch.arange(spo.N).repeat(obs.shape[0]),
                        )
                    self.assertTrue(torch.equal(mappo_correction, spo_correction))
                    self.assertTrue(torch.equal(
                        mappo_correction, torch.zeros_like(mappo_correction)))
                    mappo_mean, mappo_main_mean = mappo.actor.constraint_outputs(
                        obs.reshape(-1, mappo.obs_dim),
                        obs_new.reshape(-1, mappo.obs_new_dim),
                        torch.arange(mappo.N).repeat(obs.shape[0]),
                    )
                    spo_mean, spo_main_mean = spo.actor.constraint_outputs(
                        obs.reshape(-1, spo.obs_dim),
                        obs_new.reshape(-1, spo.obs_new_dim),
                        torch.arange(spo.N).repeat(obs.shape[0]),
                    )
                    self.assertTrue(torch.equal(mappo_mean, mappo_main_mean))
                    self.assertTrue(torch.equal(spo_mean, spo_main_mean))

    def test_four_dim_spo_speed_adapter_loads_the_spo_main_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            base = SPO(make_args("SPO_aaai", obs_new_dim=0, seed=2026))
            base.save_model(directory)
            constraint = SPO(make_args("SPO_aaai_speed", obs_new_dim=4, seed=2026))
            constraint.load_aaai_backbone(directory)

            obs = torch.randn(2, constraint.N, constraint.obs_dim)
            obs_new = torch.randn(2, constraint.N, constraint.obs_new_dim)
            with torch.no_grad():
                base_mean, _ = base.actor_distribution(
                    obs, torch.empty(2, constraint.N, 0))
                constraint_mean, _ = constraint.actor_distribution(
                    obs, obs_new, main_obs=obs)
            self.assertTrue(torch.equal(base_mean, constraint_mean))

    def test_two_dim_spo_range_adapter_loads_the_spo_main_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            base = SPO(make_args("SPO_aaai", obs_new_dim=0, seed=2026))
            base.save_model(directory)
            constraint = SPO(make_args("SPO_aaai_range", obs_new_dim=2, seed=2026))
            constraint.load_aaai_backbone(directory)

            obs = torch.randn(2, constraint.N, constraint.obs_dim)
            obs_new = torch.randn(2, constraint.N, constraint.obs_new_dim)
            with torch.no_grad():
                base_mean, _ = base.actor_distribution(
                    obs, torch.empty(2, constraint.N, 0))
                constraint_mean, _ = constraint.actor_distribution(
                    obs, obs_new, main_obs=obs)
                correction = constraint.actor.constraint_correction(
                    obs.reshape(-1, constraint.obs_dim),
                    obs_new.reshape(-1, constraint.obs_new_dim),
                    torch.arange(constraint.N).repeat(obs.shape[0]),
                    main_obs=obs.reshape(-1, constraint.obs_dim),
                )
            self.assertTrue(torch.equal(base_mean, constraint_mean))
            self.assertTrue(torch.equal(correction, torch.zeros_like(correction)))

    def test_spo_checkpoint_and_finite_update(self):
        policy = make_policy(make_args("SPO_aaai_cbf", obs_new_dim=2))
        batch_size = 8
        obs = torch.randn(batch_size, policy.N, policy.obs_dim)
        obs_new = torch.randn(batch_size, policy.N, policy.obs_new_dim)
        with torch.no_grad():
            mean, log_std = policy.actor_distribution(obs, obs_new)
            dist = Normal(mean, log_std.exp())
            raw_actions = dist.rsample()
            actions = policy.args.max_action * torch.tanh(raw_actions)
            logprobs = policy._squashed_logprob(
                dist, raw_actions, actions).sum(dim=-1).reshape(
                    batch_size, policy.N)
            values = policy.value_rms.denormalize_tensor(
                policy.critic(obs, obs_new))

        rollout = {
            "obs": np.asarray(obs, dtype=np.float32),
            "main_obs": np.asarray(obs, dtype=np.float32),
            "obs_new": np.asarray(obs_new, dtype=np.float32),
            "raw_obs": np.asarray(obs, dtype=np.float32),
            "raw_obs_new": np.asarray(obs_new, dtype=np.float32),
            "actions": np.asarray(
                actions.reshape(batch_size, policy.N, policy.action_dim),
                dtype=np.float32,
            ),
            "raw_actions": np.asarray(
                raw_actions.reshape(batch_size, policy.N, policy.action_dim),
                dtype=np.float32,
            ),
            "logprobs": np.asarray(logprobs, dtype=np.float32),
            "values": np.asarray(values, dtype=np.float32),
            "returns": np.asarray(values + torch.randn_like(values), dtype=np.float32),
            "advantages": np.asarray(torch.randn(batch_size), dtype=np.float32),
        }
        metrics = policy.update(rollout)
        self.assertTrue(all(np.isfinite(value) for value in metrics.values()))
        self.assertLessEqual(metrics["initial_ratio_error"], 1e-3)
        self.assertEqual(metrics["residual_output_norm"], 0.0)
        self.assertEqual(metrics["correction_l2_mean"], 0.0)
        with torch.no_grad():
            correction_after = policy.actor.constraint_correction(
                obs.reshape(-1, policy.obs_dim),
                obs_new.reshape(-1, policy.obs_new_dim),
                torch.arange(policy.N).repeat(batch_size),
            )
        self.assertGreater(float(correction_after.abs().sum().item()), 0.0)

        with tempfile.TemporaryDirectory() as directory:
            policy.save_model(directory)
            self.assertTrue(os.path.isfile(os.path.join(directory, "spo.pth")))
            restored = SPO(make_args("SPO_aaai_cbf", obs_new_dim=2))
            restored.load_model(directory)

        state = policy.state_dict()
        self.assertEqual(CONSTRAINT_ADAPTER_VERSION, 7)
        self.assertEqual(state["constraint_adapter_version"], CONSTRAINT_ADAPTER_VERSION)
        round_trip = SPO(make_args("SPO_aaai_cbf", obs_new_dim=2))
        round_trip.load_state_dict(state)
        legacy_v6_state = copy.deepcopy(state)
        legacy_v6_state["constraint_adapter_version"] = 6
        with self.assertRaisesRegex(ValueError, "another adapter architecture"):
            round_trip.load_state_dict(legacy_v6_state)

    def test_curriculum_specs_use_requested_stage_order_and_steps(self):
        self.assertEqual(
            get_on_policy_config().parse_args([]).constraint_train_steps,
            10_000_000,
        )
        self.assertEqual(
            [item[1] for item in stage_specs("baseline", "SPO")],
            ["SPO", "SPO_angle", "SPO_range", "SPO_cbf"],
        )
        self.assertEqual(
            [item[1] for item in stage_specs("ours", "SPO")],
            [
                "SPO_aaai",
                "SPO_aaai_angle",
                "SPO_aaai_range",
                "SPO_aaai_cbf",
            ],
        )

    def test_curriculum_stage_args_keep_angle_and_range_pure(self):
        base_args = get_on_policy_config().parse_args([])
        angle_args = make_stage_args(
            base_args, "SPO_angle", max_train_steps=10, obstacle_num=0)
        range_args = make_stage_args(
            base_args, "SPO_range", max_train_steps=10, obstacle_num=0)

        self.assertEqual((angle_args.r_cover, angle_args.angle_cover), (0.30, 100))
        self.assertEqual((range_args.r_cover, range_args.angle_cover), (0.25, 120))

    def test_aaai_curriculum_constraints_share_the_same_base_checkpoint(self):
        base_args = SimpleNamespace(
            algorithm="SPO_aaai",
            actor_output_gain=0.01,
            constraint_train_steps=2,
            max_train_steps=3,
            env_name="coverage",
            load_path="",
        )
        calls = []

        def fake_training(args, argv, require_constraint_checkpoint):
            calls.append((
                args.algorithm,
                args.load_path,
                require_constraint_checkpoint,
            ))
            save_root = os.path.abspath(
                os.path.join("fake_runs", args.algorithm))
            data_path = os.path.join(save_root, "data")
            checkpoint_path = os.path.join(save_root, "checkpoint")
            os.makedirs(data_path, exist_ok=True)
            os.makedirs(checkpoint_path, exist_ok=True)
            with open(
                    os.path.join(data_path, "evaluation_summary.csv"),
                    "w",
                    newline="",
                    encoding="utf-8",
            ) as file_obj:
                fields = [
                    "step", "reward", "coverage", "collision",
                    "obstacle_collision", "agent_collision",
                    "speed_violation", "out_range", "done_steps",
                ]
                writer = csv.DictWriter(file_obj, fieldnames=fields)
                writer.writeheader()
                writer.writerow({
                    "step": 1,
                    "reward": 0,
                    "coverage": 0,
                    "collision": 0,
                    "obstacle_collision": 0,
                    "agent_collision": 0,
                    "speed_violation": 0,
                    "out_range": 0,
                    "done_steps": 1,
                })
            if args.algorithm == "SPO_aaai":
                open(os.path.join(checkpoint_path, "spo.pth"), "wb").close()
            return {
                "algorithm": args.algorithm,
                "save_root": save_root,
                "model_path": checkpoint_path,
                "data_path": data_path,
                "run_path": os.path.join(save_root, "runs"),
                "last_model_path": checkpoint_path,
                "total_steps": 1,
                "total_episodes": 1,
            }

        old_cwd = os.getcwd()
        curve_rows = []
        with tempfile.TemporaryDirectory() as directory:
            try:
                os.chdir(directory)
                with mock.patch(
                        "train_mappo_common.run_on_policy_training_from_args",
                        side_effect=fake_training):
                    output_root = run_on_policy_curriculum(base_args, "ours", argv=[])
                with open(
                        os.path.join(output_root, "ours_curve.csv"),
                        newline="",
                        encoding="utf-8",
                ) as file_obj:
                    curve_rows = list(csv.DictReader(file_obj))
            finally:
                os.chdir(old_cwd)

        self.assertEqual(
            [call[0] for call in calls],
            [
                "SPO_aaai",
                "SPO_aaai_angle",
                "SPO_aaai_range",
                "SPO_aaai_cbf",
            ],
        )
        base_checkpoint = calls[0][1]
        self.assertEqual(base_checkpoint, "")
        shared_checkpoint = calls[1][1]
        self.assertTrue(shared_checkpoint.endswith(
            os.path.join("SPO_aaai", "checkpoint")))
        self.assertEqual(
            [call[1] for call in calls[1:]],
            [shared_checkpoint, shared_checkpoint, shared_checkpoint],
        )
        self.assertEqual(
            [call[2] for call in calls],
            [False, True, True, True],
        )
        self.assertEqual(len(curve_rows), 4)
        for row in curve_rows:
            self.assertEqual(float(row["linear_speed_violation"]), 0.0)
            self.assertEqual(float(row["angular_speed_violation"]), 0.0)

    def test_baseline_curriculum_constraints_start_from_scratch(self):
        base_args = SimpleNamespace(
            algorithm="SPO",
            actor_output_gain=0.01,
            constraint_train_steps=2,
            max_train_steps=3,
            env_name="coverage",
            load_path="",
        )
        calls = []

        def fake_training(args, argv, require_constraint_checkpoint):
            calls.append((
                args.algorithm,
                args.load_path,
                require_constraint_checkpoint,
            ))
            save_root = os.path.abspath(
                os.path.join("fake_runs", args.algorithm))
            data_path = os.path.join(save_root, "data")
            checkpoint_path = os.path.join(save_root, "checkpoint")
            os.makedirs(data_path, exist_ok=True)
            os.makedirs(checkpoint_path, exist_ok=True)
            with open(
                    os.path.join(data_path, "evaluation_summary.csv"),
                    "w",
                    newline="",
                    encoding="utf-8",
            ) as file_obj:
                fields = [
                    "step", "reward", "coverage", "collision",
                    "obstacle_collision", "agent_collision",
                    "speed_violation", "out_range", "done_steps",
                ]
                writer = csv.DictWriter(file_obj, fieldnames=fields)
                writer.writeheader()
                writer.writerow({
                    "step": 1,
                    "reward": 0,
                    "coverage": 0,
                    "collision": 0,
                    "obstacle_collision": 0,
                    "agent_collision": 0,
                    "speed_violation": 0,
                    "out_range": 0,
                    "done_steps": 1,
                })
            return {
                "algorithm": args.algorithm,
                "save_root": save_root,
                "model_path": checkpoint_path,
                "data_path": data_path,
                "run_path": os.path.join(save_root, "runs"),
                "last_model_path": checkpoint_path,
                "total_steps": 1,
                "total_episodes": 1,
            }

        old_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as directory:
            try:
                os.chdir(directory)
                with mock.patch(
                        "train_mappo_common.run_on_policy_training_from_args",
                        side_effect=fake_training):
                    run_on_policy_curriculum(base_args, "baseline", argv=[])
            finally:
                os.chdir(old_cwd)

        self.assertEqual(
            [call[0] for call in calls],
            ["SPO", "SPO_angle", "SPO_range", "SPO_cbf"],
        )
        self.assertEqual([call[1] for call in calls], ["", "", "", ""])
        self.assertEqual([call[2] for call in calls], [False, False, False, False])

    def test_collect_stage_points_preserves_joint_speed_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            data_path = os.path.join(directory, "data")
            os.makedirs(data_path)
            summary_path = os.path.join(data_path, "evaluation_summary.csv")
            fields = [
                "step", "reward", "coverage", "collision", "obstacle_collision",
                "agent_collision", "speed_violation", "linear_speed_violation",
                "angular_speed_violation", "out_range", "done_steps",
            ]
            with open(summary_path, "w", newline="", encoding="utf-8") as file_obj:
                writer = csv.DictWriter(file_obj, fieldnames=fields)
                writer.writeheader()
                writer.writerow({
                    "step": 5,
                    "reward": 1,
                    "coverage": 0.5,
                    "collision": 0,
                    "obstacle_collision": 0,
                    "agent_collision": 0,
                    "speed_violation": 0.3,
                    "linear_speed_violation": 0.2,
                    "angular_speed_violation": 0.1,
                    "out_range": 0,
                    "done_steps": 12,
                })

            points = collect_stage_points(
                "ours",
                "speed",
                {"algorithm": "SPO_aaai_speed", "data_path": data_path, "save_root": directory},
                stage_offset=10,
            )

        self.assertEqual(len(points), 1)
        self.assertEqual(points[0]["global_step"], 15)
        self.assertEqual(points[0]["linear_speed_violation"], 0.2)
        self.assertEqual(points[0]["angular_speed_violation"], 0.1)


if __name__ == "__main__":
    unittest.main()
