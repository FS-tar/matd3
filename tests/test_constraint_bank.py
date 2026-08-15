"""Environment and schema tests for the task-aware constraint bank.

These tests intentionally exercise the explicit ``constraint_task`` wiring
without depending on the correction-network implementation.  Network/bank
round-trip tests live beside the MAPPO tests because they require the policy
implementation.
"""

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

from algorithms.constraint_bank import (
    CONSTRAINT_TASK_DIMS,
    CONSTRAINT_TASKS,
    constraint_task_one_hot,
    load_constraint_bank,
    new_constraint_bank,
    save_constraint_bank_atomic,
    task_from_one_hot,
    validate_constraint_bank,
)
from algorithms.mappo import CONSTRAINT_BANK_ADAPTER_VERSION, MAPPO
from algorithms.spo import SPO
from configs import get_config
from envs.coverage.CoverageWorld import is_constraint_algorithm
from envs.make_env import make_env
from train_mappo_common import (
    MAPPOTrainer,
    constraint_bank_stage_specs,
    load_constraint_bank_policy_from_one_hot,
    run_on_policy_curriculum,
)


def make_bank_args(task, obstacle_num=3):
    parser = get_config()
    return parser.parse_args([
        "--algorithm", "MAPPO_aaai_bank",
        "--constraint_task", task,
        "--obstacle_num", str(obstacle_num),
        "--constraint_max_obstacles", "3",
    ])


def make_policy_args(task, family="MAPPO"):
    obs_new_dim = CONSTRAINT_TASK_DIMS[task]
    return SimpleNamespace(
        algorithm="{}_aaai_bank".format(family),
        constraint_task=task,
        constraint_embedding_dim=64,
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
        ppo_epochs=1,
        mini_batch_size=4,
        clip_coef=0.2,
        spo_epsilon=0.2,
        value_clip_coef=0.2,
        use_value_clip=True,
        entropy_coef=0.01,
        value_coef=0.5,
        use_grad_clip=True,
        max_grad_norm=0.5,
        seed=None,
    )


def assert_nested_equal(test_case, left, right):
    test_case.assertEqual(type(left), type(right))
    if isinstance(left, torch.Tensor):
        test_case.assertTrue(torch.equal(left, right))
    elif isinstance(left, np.ndarray):
        test_case.assertTrue(np.array_equal(left, right))
    elif isinstance(left, dict):
        test_case.assertEqual(set(left), set(right))
        for key in left:
            assert_nested_equal(test_case, left[key], right[key])
    elif isinstance(left, (list, tuple)):
        test_case.assertEqual(len(left), len(right))
        for left_item, right_item in zip(left, right):
            assert_nested_equal(test_case, left_item, right_item)
    else:
        test_case.assertEqual(left, right)


class ConstraintBankSchemaTest(unittest.TestCase):
    def test_one_hot_round_trip_and_fixed_task_order(self):
        self.assertEqual(CONSTRAINT_TASKS, ("angle", "range", "speed", "cbf"))
        for task in CONSTRAINT_TASKS:
            with self.subTest(task=task):
                one_hot = constraint_task_one_hot(task)
                self.assertEqual(one_hot.shape, (4,))
                self.assertEqual(float(one_hot.sum()), 1.0)
                self.assertEqual(task_from_one_hot(one_hot), task)

    def test_rejects_zero_multi_hot_and_non_binary_task_indicators(self):
        invalid_values = (
            np.zeros(4, dtype=np.float32),
            np.array([1, 1, 0, 0], dtype=np.float32),
            np.array([0.5, 0, 0, 0], dtype=np.float32),
            np.array([1, 0, 0], dtype=np.float32),
        )
        for one_hot in invalid_values:
            with self.subTest(one_hot=one_hot.tolist()):
                with self.assertRaises(ValueError):
                    task_from_one_hot(one_hot)


class ConstraintBankEnvironmentTest(unittest.TestCase):
    def _reset_new_obs(self, task, obstacle_num=3):
        env = make_env(make_bank_args(task, obstacle_num=obstacle_num))
        try:
            _, obs_new = env.reset()
            return np.asarray(obs_new, dtype=np.float32)
        finally:
            env.close()

    def test_each_explicit_task_selects_its_expected_environment_features(self):
        for task, expected_dim in CONSTRAINT_TASK_DIMS.items():
            with self.subTest(task=task):
                obs_new = self._reset_new_obs(task)
                self.assertEqual(obs_new.shape, (4, expected_dim))
                self.assertTrue(np.isfinite(obs_new).all())

    def test_bank_cbf_zero_pads_fewer_than_three_obstacles(self):
        obs_new = self._reset_new_obs("cbf", obstacle_num=1)
        self.assertEqual(obs_new.shape, (4, CONSTRAINT_TASK_DIMS["cbf"]))
        # The last two fixed CBF slots are padding.  They remain exact zero so
        # the encoder never mistakes absent obstacles for real observations.
        self.assertTrue(np.array_equal(obs_new[:, 3:], np.zeros((4, 6), dtype=np.float32)))

    def test_bank_cbf_rejects_more_than_fixed_schema_capacity(self):
        with self.assertRaisesRegex(ValueError, "at most 3 obstacles"):
            make_env(make_bank_args("cbf", obstacle_num=4))

    def test_explicit_task_drives_environment_constraint_logic_not_bank_suffix(self):
        speed_args = make_bank_args("speed")
        cbf_args = make_bank_args("cbf")
        self.assertTrue(is_constraint_algorithm(speed_args.algorithm, "speed", speed_args))
        self.assertFalse(is_constraint_algorithm(speed_args.algorithm, "cbf", speed_args))
        self.assertTrue(is_constraint_algorithm(cbf_args.algorithm, "cbf", cbf_args))
        self.assertFalse(is_constraint_algorithm(cbf_args.algorithm, "speed", cbf_args))
        # The legacy two-argument behavior remains stable for historical runs.
        self.assertTrue(is_constraint_algorithm("MAPPO_aaai_speed", "speed"))

    def test_constraint_task_is_required_for_bank_environment(self):
        args = get_config().parse_args(["--algorithm", "MAPPO_aaai_bank"])
        with self.assertRaisesRegex(ValueError, "requires --constraint_task"):
            make_env(args)


class ConstraintBankCurriculumTest(unittest.TestCase):
    def test_curriculum_runs_main_then_three_slots_with_one_bank(self):
        self.assertEqual(
            constraint_bank_stage_specs("SPO"),
            (
                ("base", "SPO_aaai", 0, None),
                ("angle", "SPO_aaai_bank", 0, "angle"),
                ("range", "SPO_aaai_bank", 0, "range"),
                ("cbf", "SPO_aaai_bank", 3, "cbf"),
            ),
        )
        base_args = SimpleNamespace(
            algorithm="SPO_aaai_bank",
            actor_output_gain=0.01,
            constraint_train_steps=2,
            max_train_steps=3,
            env_name="coverage",
            load_path="",
            load_old_model=False,
            constraint_task=None,
            constraint_bank_path=None,
            constraint_bank_mode="train",
            overwrite_constraint_slot=False,
        )
        calls = []

        def fake_training(args, argv, require_constraint_checkpoint):
            calls.append((copy.deepcopy(args), require_constraint_checkpoint))
            task = getattr(args, "constraint_task", None) or "base"
            save_root = os.path.abspath(os.path.join(
                "fake_runs", "{}_{}".format(args.algorithm, task)))
            data_path = os.path.join(save_root, "data")
            checkpoint_path = os.path.join(save_root, "checkpoint")
            os.makedirs(data_path, exist_ok=True)
            os.makedirs(checkpoint_path, exist_ok=True)
            with open(
                    os.path.join(data_path, "evaluation_summary.csv"),
                    "w", newline="", encoding="utf-8") as file_obj:
                fields = [
                    "step", "reward", "coverage", "collision",
                    "obstacle_collision", "agent_collision",
                    "speed_violation", "out_range", "done_steps",
                ]
                writer = csv.DictWriter(file_obj, fieldnames=fields)
                writer.writeheader()
                writer.writerow({field: 0 for field in fields})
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
        with tempfile.TemporaryDirectory() as directory:
            try:
                os.chdir(directory)
                with mock.patch(
                        "train_mappo_common.run_on_policy_training_from_args",
                        side_effect=fake_training):
                    output_root = run_on_policy_curriculum(
                        base_args, "ours", argv=[])
                bank_path = os.path.abspath(
                    os.path.join(output_root, "constraint_bank.pth"))
            finally:
                os.chdir(old_cwd)

        args_calls = [item[0] for item in calls]
        self.assertEqual(
            [args.algorithm for args in args_calls],
            ["SPO_aaai"] + ["SPO_aaai_bank"] * 3,
        )
        self.assertEqual(
            [getattr(args, "constraint_task", None) for args in args_calls],
            [None, "angle", "range", "cbf"],
        )
        self.assertEqual(
            [args.constraint_bank_path for args in args_calls[1:]],
            [bank_path, bank_path, bank_path],
        )
        self.assertTrue(args_calls[1].load_path.endswith(
            os.path.join("SPO_aaai_base", "checkpoint")))
        self.assertTrue(args_calls[1].load_old_model)
        self.assertFalse(args_calls[2].load_old_model)
        self.assertFalse(args_calls[3].load_old_model)
        self.assertEqual([item[1] for item in calls], [False] * 4)


class ConstraintBankPolicyTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)

    def test_all_tasks_encode_to_fixed_width_and_start_at_base_action(self):
        middle_shapes = None
        for task in CONSTRAINT_TASKS:
            with self.subTest(task=task):
                policy = MAPPO(make_policy_args(task))
                encoded = policy.actor.constraint_encoder(torch.randn(
                    5, CONSTRAINT_TASK_DIMS[task]))
                self.assertEqual(tuple(encoded.shape), (5, 64))
                current_shapes = {
                    key: tuple(value.shape)
                    for key, value in policy.actor.middle.state_dict().items()
                }
                if middle_shapes is None:
                    middle_shapes = current_shapes
                self.assertEqual(current_shapes, middle_shapes)

                obs = torch.randn(5, policy.obs_dim)
                obs_new = torch.randn(5, policy.obs_new_dim)
                agent_id = torch.arange(5) % policy.N
                with torch.no_grad():
                    final_mean, base_mean = policy.actor.constraint_outputs(
                        obs, obs_new, agent_id)
                self.assertTrue(torch.equal(final_mean, base_mean))
                self.assertTrue(all(
                    not parameter.requires_grad
                    for parameter in policy.actor.base.parameters()))
                self.assertTrue(all(
                    not parameter.requires_grad
                    for parameter in policy.actor.head.parameters()))

    def test_bank_template_is_identical_for_every_new_task(self):
        angle = MAPPO(make_policy_args("angle"))
        bank = new_constraint_bank(angle, "MAPPO", 64)
        expected = copy.deepcopy(bank["correction_init_state"])

        speed = MAPPO(make_policy_args("speed"))
        speed.load_constraint_bank_template(bank)
        for key, value in speed.actor.middle.state_dict().items():
            self.assertTrue(torch.equal(value, expected[key]))

    def test_slot_round_trip_and_adding_new_slot_does_not_change_old_slot(self):
        angle = MAPPO(make_policy_args("angle"))
        bank = new_constraint_bank(angle, "MAPPO", 64)
        with torch.no_grad():
            angle.actor.middle[-1].bias.fill_(0.125)
        bank["slots"]["angle"] = angle.constraint_bank_slot_state()
        old_angle = copy.deepcopy(bank["slots"]["angle"])

        speed = MAPPO(make_policy_args("speed"))
        speed.load_constraint_bank_template(bank)
        with torch.no_grad():
            speed.actor.middle[-1].bias.fill_(-0.25)
        bank["slots"]["speed"] = speed.constraint_bank_slot_state()

        assert_nested_equal(self, old_angle, bank["slots"]["angle"])

        restored = MAPPO(make_policy_args("angle"))
        restored.activate_constraint_bank_slot(bank)
        obs = torch.randn(4, restored.N, restored.obs_dim)
        obs_new = torch.randn(4, restored.N, restored.obs_new_dim)
        with torch.no_grad():
            expected_mean, _ = angle.actor_distribution(obs, obs_new)
            restored_mean, _ = restored.actor_distribution(obs, obs_new)
        self.assertTrue(torch.equal(expected_mean, restored_mean))

    def test_atomic_bank_save_load_and_schema_validation(self):
        policy = MAPPO(make_policy_args("range"))
        bank = new_constraint_bank(policy, "MAPPO", 64)
        bank["slots"]["range"] = policy.constraint_bank_slot_state()
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "constraint_bank.pth")
            save_constraint_bank_atomic(bank, path)
            loaded = load_constraint_bank(path)
            validate_constraint_bank(loaded, "MAPPO", 64)
            self.assertEqual(set(loaded["slots"]), {"range"})
            leftovers = [name for name in os.listdir(directory) if name.endswith(".tmp")]
            self.assertEqual(leftovers, [])

    def test_bank_adapter_version_and_spo_share_the_same_implementation(self):
        for policy_class, family in ((MAPPO, "MAPPO"), (SPO, "SPO")):
            with self.subTest(family=family):
                policy = policy_class(make_policy_args("angle", family=family))
                state = policy.state_dict()
                self.assertEqual(
                    state["constraint_adapter_version"],
                    CONSTRAINT_BANK_ADAPTER_VERSION)
                self.assertTrue(policy.actor.use_bank)

    def test_optimizer_contains_no_frozen_base_or_head_parameters(self):
        policy = MAPPO(make_policy_args("cbf"))
        optimized = {
            id(parameter)
            for group in policy.actor_optimizer.param_groups
            for parameter in group["params"]
        }
        frozen = list(policy.actor.base.parameters()) + list(policy.actor.head.parameters())
        self.assertTrue(all(id(parameter) not in optimized for parameter in frozen))
        self.assertTrue(all(
            id(parameter) in optimized
            for parameter in policy.actor.constraint_encoder.parameters()))

    def test_one_hot_factory_rebuilds_and_loads_the_selected_active_policy(self):
        args = make_bank_args("angle")
        env = make_env(args)
        try:
            args.N = args.agent_num
            args.obs_dim_n = [space.shape[0] for space in env.observation_space]
            args.obs_new_dim_n = [space.shape[0] for space in env.observation_new_space]
            args.action_dim_n = [space.shape[0] for space in env.action_space]
        finally:
            env.close()
        source = MAPPO(args)
        bank = new_constraint_bank(source, "MAPPO", 64)
        bank["slots"]["angle"] = source.constraint_bank_slot_state()
        with tempfile.TemporaryDirectory() as directory:
            args.constraint_bank_path = os.path.join(directory, "bank.pth")
            save_constraint_bank_atomic(bank, args.constraint_bank_path)
            loaded = load_constraint_bank_policy_from_one_hot(
                args, np.array([1, 0, 0, 0], dtype=np.float32))
        self.assertEqual(loaded.actor.constraint_task, "angle")
        self.assertEqual(
            loaded._constraint_bank_profile()["one_hot"], [1.0, 0.0, 0.0, 0.0])

    def test_bank_policy_update_is_finite_and_only_changes_active_adaptation(self):
        policy = MAPPO(make_policy_args("speed"))
        batch_size = 8
        obs = torch.randn(batch_size, policy.N, policy.obs_dim)
        obs_new = torch.randn(batch_size, policy.N, policy.obs_new_dim)
        with torch.no_grad():
            mean, log_std = policy.actor_distribution(obs, obs_new)
            distribution = Normal(mean, log_std.exp())
            raw_actions = distribution.rsample()
            actions = policy.args.max_action * torch.tanh(raw_actions)
            logprobs = policy._squashed_logprob(
                distribution, raw_actions, actions).sum(dim=-1).reshape(
                    batch_size, policy.N)
            values = policy.value_rms.denormalize_tensor(
                policy.critic(obs, obs_new))
        base_before = copy.deepcopy(policy.actor.base.state_dict())
        head_before = copy.deepcopy(policy.actor.head.state_dict())
        encoder_before = copy.deepcopy(policy.actor.constraint_encoder.state_dict())
        correction_before = copy.deepcopy(policy.actor.middle.state_dict())
        rollout = {
            "obs": obs.numpy().astype(np.float32),
            "main_obs": obs.numpy().astype(np.float32),
            "obs_new": obs_new.numpy().astype(np.float32),
            "raw_obs": obs.numpy().astype(np.float32),
            "raw_obs_new": obs_new.numpy().astype(np.float32),
            "actions": actions.reshape(
                batch_size, policy.N, policy.action_dim).numpy().astype(np.float32),
            "raw_actions": raw_actions.reshape(
                batch_size, policy.N, policy.action_dim).numpy().astype(np.float32),
            "logprobs": logprobs.numpy().astype(np.float32),
            "values": values.numpy().astype(np.float32),
            "returns": (values + torch.randn_like(values)).numpy().astype(np.float32),
            "advantages": torch.randn(batch_size).numpy().astype(np.float32),
        }
        metrics = policy.update(rollout)
        self.assertTrue(all(np.isfinite(value) for value in metrics.values()))
        assert_nested_equal(self, base_before, policy.actor.base.state_dict())
        assert_nested_equal(self, head_before, policy.actor.head.state_dict())
        self.assertTrue(any(
            not torch.equal(value, encoder_before[key])
            for key, value in policy.actor.constraint_encoder.state_dict().items()))
        self.assertTrue(any(
            not torch.equal(value, correction_before[key])
            for key, value in policy.actor.middle.state_dict().items()))

    def test_trainer_creates_bank_then_next_task_reloads_original_template(self):
        with tempfile.TemporaryDirectory() as directory:
            base_args = make_bank_args("angle")
            base_args.algorithm = "MAPPO_aaai"
            base_env = make_env(base_args)
            try:
                base_args.N = base_args.agent_num
                base_args.obs_dim_n = [space.shape[0] for space in base_env.observation_space]
                base_args.obs_new_dim_n = [
                    space.shape[0] for space in base_env.observation_new_space]
                base_args.action_dim_n = [space.shape[0] for space in base_env.action_space]
            finally:
                base_env.close()
            base_path = os.path.join(directory, "base")
            os.makedirs(base_path)
            MAPPO(base_args).save_model(base_path)

            bank_path = os.path.join(directory, "constraint_bank.pth")
            angle_args = make_bank_args("angle")
            angle_args.load_old_model = True
            angle_args.load_path = base_path
            angle_args.constraint_bank_path = bank_path
            angle_trainer = MAPPOTrainer(angle_args)
            try:
                template = copy.deepcopy(
                    angle_trainer.constraint_bank["correction_init_state"])
                angle_trainer.constraint_bank["slots"]["angle"] = (
                    angle_trainer.policy.constraint_bank_slot_state())
                save_constraint_bank_atomic(angle_trainer.constraint_bank, bank_path)
            finally:
                angle_trainer.env.close()
                angle_trainer.env_evaluate.close()

            speed_args = make_bank_args("speed")
            speed_args.constraint_bank_path = bank_path
            speed_trainer = MAPPOTrainer(speed_args)
            try:
                for key, value in speed_trainer.policy.actor.middle.state_dict().items():
                    self.assertTrue(torch.equal(value, template[key]))
                self.assertEqual(
                    set(speed_trainer.constraint_bank["slots"]), {"angle"})
            finally:
                speed_trainer.env.close()
                speed_trainer.env_evaluate.close()


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
