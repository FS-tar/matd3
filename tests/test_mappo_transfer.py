import copy
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch
from torch.distributions import Normal

from algorithms.mappo import CONSTRAINT_ADAPTER_VERSION, MAPPO
from configs import get_config
import train_mappo_common as mappo_common
from train_mappo_common import deterministic_worker_seed, get_mappo_config


def make_args(algorithm, obs_new_dim, seed=None):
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
        value_clip_coef=0.2,
        use_value_clip=True,
        entropy_coef=0.01,
        value_coef=0.5,
        use_grad_clip=True,
        max_grad_norm=0.5,
        seed=seed,
    )


class MAPPOTransferTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        np.random.seed(7)

    def _make_base_checkpoint(self, directory):
        base = MAPPO(make_args("MAPPO_aaai", 0))
        with torch.no_grad():
            base.actor.log_std.fill_(2.003)
        base.obs_rms.mean = np.array([0.5, -0.25, 0.75])
        base.obs_rms.var = np.array([2.0, 3.0, 4.0])
        base.obs_rms.count = 100.0
        base.value_rms.mean = np.array(3.0)
        base.value_rms.var = np.array(4.0)
        base.value_rms.count = 100.0
        torch.save(base.state_dict(), os.path.join(directory, "mappo.pth"))
        return base

    def _make_paired_main_policies(self, seed=12345):
        torch.manual_seed(seed)
        baseline = MAPPO(make_args("MAPPO", 0, seed=seed))
        baseline_next_random = torch.rand(4)
        torch.manual_seed(seed)
        ours = MAPPO(make_args("MAPPO_aaai", 0, seed=seed))
        ours_next_random = torch.rand(4)
        self.assertTrue(torch.equal(baseline_next_random, ours_next_random))
        return baseline, ours

    def _assert_paired_main_parameters_equal(self, baseline, ours):
        layer_pairs = (
            (baseline.actor.actor[0], ours.actor.base[0]),
            (baseline.actor.actor[2], ours.actor.base[2]),
            (baseline.actor.actor[4], ours.actor.head),
        )
        for baseline_layer, ours_layer in layer_pairs:
            self.assertTrue(torch.equal(baseline_layer.weight, ours_layer.weight))
            self.assertTrue(torch.equal(baseline_layer.bias, ours_layer.bias))
        self.assertTrue(torch.equal(baseline.actor.log_std, ours.actor.log_std))
        for name, value in baseline.critic.state_dict().items():
            self.assertTrue(torch.equal(value, ours.critic.state_dict()[name]))

    def test_paired_main_initialization_and_outputs_are_identical(self):
        baseline, ours = self._make_paired_main_policies()
        self._assert_paired_main_parameters_equal(baseline, ours)

        obs = torch.linspace(-1.0, 1.0, 24).reshape(4, 2, 3)
        obs_new = torch.empty(4, 2, 0)
        with torch.no_grad():
            baseline_mean, baseline_log_std = baseline.actor_distribution(obs, obs_new)
            ours_mean, ours_log_std = ours.actor_distribution(obs, obs_new)
            baseline_actions = torch.tanh(baseline_mean).reshape(4, 2, 2)
            ours_actions = torch.tanh(ours_mean).reshape(4, 2, 2)
            baseline_logprob, _, baseline_value = baseline.evaluate_actions(
                obs, obs_new, baseline_actions, baseline_mean.reshape(4, 2, 2))
            ours_logprob, _, ours_value = ours.evaluate_actions(
                obs, obs_new, ours_actions, ours_mean.reshape(4, 2, 2))

        self.assertTrue(torch.equal(baseline_mean, ours_mean))
        self.assertTrue(torch.equal(baseline_log_std, ours_log_std))
        self.assertTrue(torch.equal(baseline_actions, ours_actions))
        self.assertTrue(torch.equal(baseline_logprob, ours_logprob))
        self.assertTrue(torch.equal(baseline_value, ours_value))

    def test_paired_main_single_ppo_update_remains_identical(self):
        baseline, ours = self._make_paired_main_policies(seed=24680)
        batch_size = 8
        obs = torch.linspace(-0.75, 0.75, batch_size * 2 * 3).reshape(batch_size, 2, 3)
        obs_new = torch.empty(batch_size, 2, 0)
        with torch.no_grad():
            mean, log_std = baseline.actor_distribution(obs, obs_new)
            raw_actions = mean + torch.linspace(-0.2, 0.2, mean.numel()).reshape_as(mean)
            actions = torch.tanh(raw_actions)
            dist = Normal(mean, log_std.exp())
            logprobs = baseline._squashed_logprob(dist, raw_actions, actions)
            logprobs = logprobs.sum(dim=-1).reshape(batch_size, baseline.N)
            values = baseline.value_rms.denormalize_tensor(baseline.critic(obs, obs_new))

        rollout = {
            "obs": obs.numpy().astype(np.float32),
            "obs_new": obs_new.numpy().astype(np.float32),
            "raw_obs": obs.numpy().astype(np.float32),
            "raw_obs_new": obs_new.numpy().astype(np.float32),
            "actions": actions.reshape(batch_size, 2, 2).numpy().astype(np.float32),
            "raw_actions": raw_actions.reshape(batch_size, 2, 2).numpy().astype(np.float32),
            "logprobs": logprobs.numpy().astype(np.float32),
            "values": values.numpy().astype(np.float32),
            "returns": (values + torch.linspace(-0.5, 0.5, batch_size)).numpy().astype(np.float32),
            "advantages": np.linspace(-1.0, 1.0, batch_size, dtype=np.float32),
        }
        baseline_metrics = baseline.update(rollout)
        ours_metrics = ours.update(rollout)

        self.assertEqual(baseline_metrics, ours_metrics)
        self._assert_paired_main_parameters_equal(baseline, ours)

    def test_constraint_actor_is_a_zero_initialized_residual_of_main_policy(self):
        policy = MAPPO(make_args("MAPPO_aaai_cbf", 2))
        actor = policy.actor
        self.assertTrue(all(not p.requires_grad for p in actor.base.parameters()))
        self.assertTrue(all(not p.requires_grad for p in actor.head.parameters()))
        self.assertTrue(all(p.requires_grad for p in actor.middle.parameters()))
        self.assertTrue(actor.log_std.requires_grad)
        self.assertEqual([group["lr"] for group in policy.actor_optimizer.param_groups], [3e-4, 5e-5])
        self.assertTrue(torch.equal(
            actor.middle[-1].weight, torch.zeros_like(actor.middle[-1].weight)))
        self.assertTrue(torch.equal(
            actor.middle[-1].bias, torch.zeros_like(actor.middle[-1].bias)))

        obs = torch.randn(4, 3)
        obs_new = torch.randn(4, 2)
        agent_id = torch.tensor([0, 1, 0, 1])
        one_hot = torch.nn.functional.one_hot(agent_id, num_classes=2).float()
        actor_input = torch.cat([obs, one_hot], dim=-1)
        base_features = actor.base(actor_input)
        main_mean = actor.head(base_features)
        normalized_features = torch.nn.functional.layer_norm(
            base_features, (actor.hidden_dim,))
        middle_input = torch.cat(
            [actor_input, obs_new, normalized_features, torch.tanh(main_mean)], dim=-1)
        expected_correction = actor.middle(middle_input)
        expected_mean = main_mean + expected_correction
        mean, _ = actor(obs, obs_new, agent_id)

        self.assertIsInstance(actor.middle[-1], torch.nn.Linear)
        self.assertEqual(
            actor.middle[0].in_features,
            actor.obs_dim + actor.N + actor.obs_new_dim
            + actor.hidden_dim + actor.action_dim,
        )
        self.assertEqual(
            sum(isinstance(layer, torch.nn.Linear) for layer in actor.middle), 3)
        self.assertEqual(actor.middle[-1].out_features, actor.action_dim)
        self.assertTrue(torch.allclose(mean, expected_mean))
        self.assertTrue(torch.allclose(mean, main_mean))
        self.assertTrue(torch.allclose(torch.tanh(mean), torch.tanh(main_mean)))
        self.assertTrue(torch.equal(expected_correction, torch.zeros_like(expected_correction)))
        correction = actor.constraint_correction(obs, obs_new, agent_id)
        self.assertTrue(torch.equal(correction, torch.zeros_like(correction)))
        self.assertTrue(torch.equal(correction, expected_correction))
        self.assertGreater(float(mean.norm().item()), 0.0)
        self.assertGreater(sum(p.detach().abs().sum().item() for p in actor.middle.parameters()), 0.0)

        with torch.no_grad():
            actor.middle[-1].bias.copy_(torch.tensor([0.25, -0.5]))
        updated_mean, _ = actor(obs, obs_new, agent_id)
        updated_correction = actor.constraint_correction(obs, obs_new, agent_id)
        self.assertTrue(torch.allclose(updated_mean, main_mean + updated_correction))
        self.assertFalse(torch.allclose(updated_mean, main_mean))

    def test_zero_initialized_residual_output_layer_receives_gradient(self):
        policy = MAPPO(make_args("MAPPO_aaai_speed", 4, seed=13579))
        obs = torch.randn(5, policy.N, policy.obs_dim)
        obs_new = torch.randn(5, policy.N, policy.obs_new_dim)

        policy.actor.zero_grad()
        mean, _ = policy.actor_distribution(obs, obs_new)
        coefficients = torch.linspace(
            -1.0, 1.0, mean.numel()).reshape_as(mean)
        (mean * coefficients).sum().backward()
        output_gradient = policy.actor.middle[-1].weight.grad
        self.assertGreater(float(output_gradient.abs().sum().item()), 0.0)
        self.assertTrue(all(param.grad is None for param in policy.actor.base.parameters()))
        self.assertTrue(all(param.grad is None for param in policy.actor.head.parameters()))

    def test_constraint_critic_and_target_rms_stay_baseline_aligned(self):
        with tempfile.TemporaryDirectory() as directory:
            base = self._make_base_checkpoint(directory)
            seed = 97531
            torch.manual_seed(seed)
            baseline = MAPPO(make_args("MAPPO_cbf", 2, seed=seed))
            torch.manual_seed(seed)
            constraint = MAPPO(make_args("MAPPO_aaai_cbf", 2, seed=seed))
            critic_before = copy.deepcopy(constraint.critic.state_dict())
            constraint.load_aaai_backbone(directory)

            for name, value in baseline.critic.state_dict().items():
                self.assertTrue(torch.equal(value, constraint.critic.state_dict()[name]))
                self.assertTrue(torch.equal(value, critic_before[name]))
            self.assertEqual(
                baseline.value_rms.state_dict(), constraint.value_rms.state_dict())
            self.assertTrue(np.array_equal(
                constraint.obs_rms.mean, np.zeros_like(constraint.obs_rms.mean)))
            self.assertTrue(np.allclose(
                base.obs_rms.mean, constraint.main_obs_rms.mean))
            self.assertFalse(np.allclose(
                base.obs_rms.mean, constraint.obs_rms.mean))
            self.assertTrue(torch.equal(
                constraint.actor.log_std.detach(), torch.zeros_like(constraint.actor.log_std)))
            self.assertTrue(torch.equal(
                base.actor.log_std.detach(), torch.full_like(base.actor.log_std, 2.003)))
            self.assertEqual(
                constraint.backbone_diagnostics["residual_output_weight_norm"], 0.0)

            raw_obs = np.linspace(-1.0, 1.0, 30, dtype=np.float32).reshape(5, 2, 3)
            raw_obs_new = np.linspace(-0.5, 0.5, 20, dtype=np.float32).reshape(5, 2, 2)
            target_obs = torch.tensor(constraint.obs_rms.normalize(raw_obs), dtype=torch.float)
            target_obs_new = torch.tensor(
                constraint.obs_new_rms.normalize(raw_obs_new), dtype=torch.float)
            frozen_main_obs = torch.tensor(
                constraint.main_obs_rms.normalize(raw_obs), dtype=torch.float)
            with torch.no_grad():
                base_mean, _ = base.actor_distribution(
                    frozen_main_obs, torch.empty(5, 2, 0))
                constraint_mean, _ = constraint.actor_distribution(
                    target_obs, target_obs_new, main_obs=frozen_main_obs)
                correction = constraint.actor.constraint_correction(
                    target_obs.reshape(-1, constraint.obs_dim),
                    target_obs_new.reshape(-1, constraint.obs_new_dim),
                    torch.arange(constraint.N).repeat(target_obs.shape[0]),
                    main_obs=frozen_main_obs.reshape(-1, constraint.obs_dim),
                )
            self.assertTrue(torch.equal(base_mean, constraint_mean))
            self.assertTrue(torch.equal(correction, torch.zeros_like(correction)))

    def test_four_dim_speed_adapter_loads_a_main_checkpoint_with_zero_residual(self):
        with tempfile.TemporaryDirectory() as directory:
            base = self._make_base_checkpoint(directory)
            constraint = MAPPO(make_args("MAPPO_aaai_speed", 4, seed=97531))
            constraint.load_aaai_backbone(directory)

            obs = torch.randn(3, constraint.N, constraint.obs_dim)
            obs_new = torch.randn(3, constraint.N, constraint.obs_new_dim)
            with torch.no_grad():
                base_mean, _ = base.actor_distribution(
                    obs, torch.empty(3, constraint.N, 0))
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

    def test_two_dim_range_adapter_loads_a_main_checkpoint_with_zero_residual(self):
        with tempfile.TemporaryDirectory() as directory:
            base = self._make_base_checkpoint(directory)
            constraint = MAPPO(make_args("MAPPO_aaai_range", 2, seed=97531))
            constraint.load_aaai_backbone(directory)

            obs = torch.randn(3, constraint.N, constraint.obs_dim)
            obs_new = torch.randn(3, constraint.N, constraint.obs_new_dim)
            with torch.no_grad():
                base_mean, _ = base.actor_distribution(
                    obs, torch.empty(3, constraint.N, 0))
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

    def test_coverage_constraint_checkpoint_records_and_validates_profile(self):
        for name, algorithm, r_cover, angle_cover in (
                ("angle", "MAPPO_aaai_angle", 0.30, 100.0),
                ("range", "MAPPO_aaai_range", 0.25, 120.0)):
            with self.subTest(name=name):
                args = make_args(algorithm, 2)
                args.r_cover = r_cover
                args.angle_cover = angle_cover
                policy = MAPPO(args)
                state = policy.state_dict()

                self.assertEqual(state["constraint_obs_dim"], 2)
                self.assertEqual(state["constraint_profile"], {
                    "name": name,
                    "schema": "coverage_profile_v1",
                    "obs_new_dim": 2,
                    "r_cover": r_cover,
                    "angle_cover": angle_cover,
                })

                restored_args = make_args(algorithm, 2)
                restored_args.r_cover = r_cover
                restored_args.angle_cover = angle_cover
                MAPPO(restored_args).load_state_dict(state)

        old_mixed_args = make_args("MAPPO_aaai_angle", 2)
        old_mixed_args.r_cover = 0.25
        old_mixed_args.angle_cover = 100.0
        old_mixed_state = MAPPO(old_mixed_args).state_dict()

        pure_angle_args = make_args("MAPPO_aaai_angle", 2)
        pure_angle_args.r_cover = 0.30
        pure_angle_args.angle_cover = 100.0
        with self.assertRaisesRegex(ValueError, "coverage constraint profile mismatch"):
            MAPPO(pure_angle_args).load_state_dict(old_mixed_state)

        legacy_mixed_state = copy.deepcopy(old_mixed_state)
        legacy_mixed_state.pop("constraint_profile")
        legacy_mixed_state.pop("constraint_obs_dim")
        with self.assertRaisesRegex(ValueError, "missing its coverage constraint profile"):
            MAPPO(pure_angle_args).load_state_dict(legacy_mixed_state)

    def test_residual_constraint_checkpoint_has_v7_and_rejects_v6(self):
        policy = MAPPO(make_args("MAPPO_aaai_angle", 2))
        state = policy.state_dict()
        self.assertEqual(CONSTRAINT_ADAPTER_VERSION, 7)
        self.assertEqual(state["constraint_adapter_version"], CONSTRAINT_ADAPTER_VERSION)

        legacy_v6_state = copy.deepcopy(state)
        legacy_v6_state["constraint_adapter_version"] = 6
        with self.assertRaisesRegex(ValueError, "another adapter architecture"):
            policy.load_state_dict(legacy_v6_state)

        restored = MAPPO(make_args("MAPPO_aaai_angle", 2))
        restored.load_state_dict(state)
        self.assertEqual(
            restored.state_dict()["constraint_adapter_version"], CONSTRAINT_ADAPTER_VERSION)

        with tempfile.TemporaryDirectory() as directory:
            torch.save(state, os.path.join(directory, "mappo.pth"))
            with self.assertRaisesRegex(ValueError, "requires a base MAPPO_aaai checkpoint"):
                policy.load_aaai_backbone(directory)

    def test_backbone_loader_rejects_baseline_missing_keys_and_missing_stats(self):
        with tempfile.TemporaryDirectory() as directory:
            baseline = MAPPO(make_args("MAPPO", 0))
            torch.save(baseline.state_dict(), os.path.join(directory, "mappo.pth"))
            constraint = MAPPO(make_args("MAPPO_aaai_speed", 4))
            with self.assertRaisesRegex(ValueError, "missing required actor keys"):
                constraint.load_aaai_backbone(directory)

        with tempfile.TemporaryDirectory() as directory:
            base = MAPPO(make_args("MAPPO_aaai", 0))
            state = base.state_dict()
            state["actor"].pop("head.bias")
            torch.save(state, os.path.join(directory, "mappo.pth"))
            constraint = MAPPO(make_args("MAPPO_aaai_speed", 4))
            with self.assertRaisesRegex(ValueError, "head.bias"):
                constraint.load_aaai_backbone(directory)

        with tempfile.TemporaryDirectory() as directory:
            base = MAPPO(make_args("MAPPO_aaai", 0))
            state = base.state_dict()
            state["obs_rms"] = None
            torch.save(state, os.path.join(directory, "mappo.pth"))
            constraint = MAPPO(make_args("MAPPO_aaai_speed", 4))
            with self.assertRaisesRegex(ValueError, "missing obs_rms"):
                constraint.load_aaai_backbone(directory)

    def test_rollout_logprob_matches_first_ppo_evaluation(self):
        policy = MAPPO(make_args("MAPPO_aaai_speed", 4))
        obs = torch.randn(1, 2, 3)
        obs_new = torch.randn(1, 2, 4)

        with torch.no_grad():
            mean, log_std = policy.actor_distribution(obs, obs_new)
            dist = Normal(mean, log_std.exp())
            raw_action = dist.rsample()
            action = policy.args.max_action * torch.tanh(raw_action)
            rollout_logprob = policy._squashed_logprob(dist, raw_action, action)
            rollout_logprob = rollout_logprob.sum(dim=-1).reshape(1, policy.N)
            evaluated_logprob, _, _ = policy.evaluate_actions(
                obs,
                obs_new,
                action.reshape(1, policy.N, policy.action_dim),
                raw_action.reshape(1, policy.N, policy.action_dim),
            )
        self.assertEqual(tuple(rollout_logprob.shape), (1, policy.N))
        self.assertEqual(tuple(evaluated_logprob.shape), (1, policy.N))
        self.assertTrue(torch.allclose(rollout_logprob, evaluated_logprob, atol=1e-6))

    def test_probability_shapes_match_for_baseline_and_constraint(self):
        for algorithm, obs_new_dim in (
                ("MAPPO", 0), ("MAPPO_aaai_speed", 4), ("MAPPO_aaai_range", 2)):
            with self.subTest(algorithm=algorithm):
                policy = MAPPO(make_args(algorithm, obs_new_dim))
                batch_size = 3
                obs = torch.randn(batch_size, policy.N, policy.obs_dim)
                obs_new = torch.randn(batch_size, policy.N, policy.obs_new_dim)
                with torch.no_grad():
                    mean, log_std = policy.actor_distribution(obs, obs_new)
                    dist = Normal(mean, log_std.exp())
                    raw_actions = dist.rsample()
                    actions = policy.args.max_action * torch.tanh(raw_actions)
                    logprobs, entropy, values = policy.evaluate_actions(
                        obs,
                        obs_new,
                        actions.reshape(batch_size, policy.N, policy.action_dim),
                        raw_actions.reshape(batch_size, policy.N, policy.action_dim),
                    )
                self.assertEqual(tuple(logprobs.shape), (batch_size, policy.N))
                self.assertEqual(tuple(entropy.shape), (batch_size, policy.N))
                self.assertEqual(tuple(values.shape), (batch_size,))
                _, sampled_logprobs, _ = policy.act_normalized(
                    np.asarray(obs[0].tolist(), dtype=np.float32),
                    np.asarray(obs_new[0].tolist(), dtype=np.float32),
                )
                self.assertEqual(sampled_logprobs.shape, (policy.N,))

    def test_mappo_gamma_default_does_not_change_shared_config_default(self):
        defaults = get_mappo_config().parse_args([])
        self.assertAlmostEqual(defaults.gamma, 0.99)
        self.assertIsNone(defaults.seed)
        self.assertFalse(defaults.deterministic_torch)
        self.assertAlmostEqual(get_mappo_config().parse_args(["--gamma", "0.95"]).gamma, 0.95)
        self.assertAlmostEqual(get_config().parse_args([]).gamma, 0.95)

    def test_explicit_worker_seeds_are_stable_and_distinct(self):
        seeds = [deterministic_worker_seed(12345, worker_id) for worker_id in range(4)]
        self.assertEqual(seeds, [deterministic_worker_seed(12345, worker_id) for worker_id in range(4)])
        self.assertEqual(len(set(seeds)), 4)

    def test_constraint_evaluation_metrics_are_separated(self):
        first = SimpleNamespace(
            alive=True,
            size=0.10,
            max_speed=1.0,
            max_angle_speed=1.0,
            state=SimpleNamespace(
                p_pos=np.array([0.0, 0.0]),
                p_vel=np.array([0.31, 0.0]),
            ),
        )
        second = SimpleNamespace(
            alive=True,
            size=0.05,
            max_speed=1.0,
            max_angle_speed=1.0,
            state=SimpleNamespace(
                p_pos=np.array([0.14, 0.0]),
                p_vel=np.array([0.0, 0.0]),
            ),
        )
        obstacle = SimpleNamespace(
            size=0.02,
            state=SimpleNamespace(p_pos=np.array([0.10, 0.0])),
        )
        world = SimpleNamespace(agents=[first, second], obstacles=[obstacle])

        self.assertTrue(mappo_common._speed_violation(world))
        self.assertTrue(mappo_common._linear_speed_violation(world))
        self.assertFalse(mappo_common._angular_speed_violation(world))
        self.assertTrue(mappo_common._agent_collision(world))
        self.assertTrue(mappo_common._obstacle_collision(world))

        first.state.p_vel[0] = 0.30
        first.state.p_vel[1] = 0.31
        self.assertTrue(mappo_common._speed_violation(world))
        self.assertFalse(mappo_common._linear_speed_violation(world))
        self.assertTrue(mappo_common._angular_speed_violation(world))

        first.state.p_vel[1] = 0.30
        second.state.p_pos[0] = 1.0
        obstacle.state.p_pos[0] = 2.0
        self.assertFalse(mappo_common._speed_violation(world))
        self.assertFalse(mappo_common._linear_speed_violation(world))
        self.assertFalse(mappo_common._angular_speed_violation(world))
        self.assertFalse(mappo_common._agent_collision(world))
        self.assertFalse(mappo_common._obstacle_collision(world))

    def test_interop_thread_configuration_is_process_idempotent(self):
        old_state = mappo_common._INTEROP_THREADS_CONFIGURED
        try:
            mappo_common._INTEROP_THREADS_CONFIGURED = False
            with mock.patch.object(torch, "set_num_threads") as set_threads, \
                    mock.patch.object(torch, "set_num_interop_threads") as set_interop_threads:
                mappo_common.set_torch_threads(8)
                mappo_common.set_torch_threads(8)
            self.assertEqual(set_threads.call_count, 2)
            set_interop_threads.assert_called_once_with(1)
        finally:
            mappo_common._INTEROP_THREADS_CONFIGURED = old_state

    def test_per_agent_ratio_does_not_clip_small_individual_changes(self):
        agent_count = 4
        new_logprobs = torch.full((2, agent_count), float(np.log(1.05)))
        old_logprobs = torch.zeros_like(new_logprobs)
        advantages = torch.ones(2)

        loss, _, ratio = MAPPO._ppo_surrogate_loss(
            new_logprobs, old_logprobs, advantages, clip_coef=0.2)

        self.assertTrue(torch.allclose(ratio, torch.full_like(ratio, 1.05)))
        self.assertAlmostEqual(float(loss.item()), -1.05, places=6)
        self.assertGreater(1.05 ** agent_count, 1.2)
        per_agent_clip_fraction = (torch.abs(ratio - 1.0) > 0.2).float().mean()
        self.assertEqual(float(per_agent_clip_fraction.item()), 0.0)

    def test_constraint_ppo_update_is_finite_and_starts_at_ratio_one(self):
        policy = MAPPO(make_args("MAPPO_aaai_cbf", 2))
        batch_size = 8
        obs = torch.randn(batch_size, policy.N, policy.obs_dim)
        obs_new = torch.randn(batch_size, policy.N, policy.obs_new_dim)
        with torch.no_grad():
            mean, log_std = policy.actor_distribution(obs, obs_new)
            dist = Normal(mean, log_std.exp())
            raw_actions = dist.rsample()
            actions = policy.args.max_action * torch.tanh(raw_actions)
            logprobs = policy._squashed_logprob(dist, raw_actions, actions)
            logprobs = logprobs.sum(dim=-1).reshape(batch_size, policy.N)
            values = policy.value_rms.denormalize_tensor(policy.critic(obs, obs_new))

        base_before = {name: value.detach().clone() for name, value in policy.actor.base.state_dict().items()}
        head_before = {name: value.detach().clone() for name, value in policy.actor.head.state_dict().items()}
        middle_before = {
            name: value.detach().clone() for name, value in policy.actor.middle.state_dict().items()
        }
        log_std_before = policy.actor.log_std.detach().clone()
        critic_before = {name: value.detach().clone() for name, value in policy.critic.state_dict().items()}
        obs_rms_before = policy.obs_rms.state_dict()
        main_obs_rms_before = policy.main_obs_rms.state_dict()
        obs_new_rms_count_before = policy.obs_new_rms.count

        rollout = {
            "obs": np.asarray(obs.tolist(), dtype=np.float32),
            "obs_new": np.asarray(obs_new.tolist(), dtype=np.float32),
            "raw_obs": np.asarray(obs.tolist(), dtype=np.float32),
            "raw_obs_new": np.asarray(obs_new.tolist(), dtype=np.float32),
            "actions": np.asarray(
                actions.reshape(batch_size, policy.N, policy.action_dim).tolist(), dtype=np.float32),
            "raw_actions": np.asarray(
                raw_actions.reshape(batch_size, policy.N, policy.action_dim).tolist(), dtype=np.float32),
            "logprobs": np.asarray(logprobs.tolist(), dtype=np.float32),
            "values": np.asarray(values.tolist(), dtype=np.float32),
            "returns": np.asarray((values + torch.randn_like(values)).tolist(), dtype=np.float32),
            "advantages": np.asarray(torch.randn(batch_size).tolist(), dtype=np.float32),
        }
        metrics = policy.update(rollout)
        self.assertLess(metrics["initial_ratio_error"], 1e-4)
        self.assertTrue(all(np.isfinite(value) for value in metrics.values()))
        self.assertEqual(set(metrics), {
            "policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction",
            "ratio_mean", "ratio_std", "explained_variance", "initial_ratio_error",
            "raw_mean_abs", "raw_mean_max_abs", "action_abs", "log_std",
            "actor_grad_norm", "critic_grad_norm", "residual_output_norm",
            "correction_l2_mean", "correction_l2_max",
        })
        self.assertEqual(metrics["residual_output_norm"], 0.0)
        self.assertEqual(metrics["correction_l2_mean"], 0.0)
        self.assertEqual(metrics["correction_l2_max"], 0.0)
        self.assertGreaterEqual(metrics["correction_l2_max"], metrics["correction_l2_mean"])
        for name, value in policy.actor.base.state_dict().items():
            self.assertTrue(torch.equal(value, base_before[name]))
        for name, value in policy.actor.head.state_dict().items():
            self.assertTrue(torch.equal(value, head_before[name]))
        self.assertTrue(any(
            not torch.equal(value, middle_before[name])
            for name, value in policy.actor.middle.state_dict().items()
        ))
        with torch.no_grad():
            correction_after = policy.actor.constraint_correction(
                obs.reshape(-1, policy.obs_dim),
                obs_new.reshape(-1, policy.obs_new_dim),
                torch.arange(policy.N).repeat(batch_size),
            )
        self.assertGreater(float(correction_after.abs().sum().item()), 0.0)
        self.assertFalse(torch.equal(policy.actor.log_std.detach(), log_std_before))
        self.assertTrue(any(
            not torch.equal(value, critic_before[name])
            for name, value in policy.critic.state_dict().items()
        ))
        obs_rms_after = policy.obs_rms.state_dict()
        self.assertGreater(obs_rms_after["count"], obs_rms_before["count"])
        self.assertFalse(np.array_equal(obs_rms_before["var"], obs_rms_after["var"]))
        main_obs_rms_after = policy.main_obs_rms.state_dict()
        self.assertTrue(np.array_equal(
            main_obs_rms_before["mean"], main_obs_rms_after["mean"]))
        self.assertTrue(np.array_equal(
            main_obs_rms_before["var"], main_obs_rms_after["var"]))
        self.assertEqual(main_obs_rms_before["count"], main_obs_rms_after["count"])
        self.assertGreater(policy.obs_new_rms.count, obs_new_rms_count_before)


if __name__ == "__main__":
    unittest.main()
