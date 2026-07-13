import os
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
import torch
from torch.distributions import Normal

from algorithms.mappo import CONSTRAINT_ADAPTER_VERSION, MAPPO


def make_args(algorithm, obs_new_dim):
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
        ppo_epochs=2,
        mini_batch_size=4,
        clip_coef=0.2,
        value_clip_coef=0.2,
        use_value_clip=True,
        entropy_coef=0.01,
        value_coef=0.5,
        use_grad_clip=True,
        max_grad_norm=0.5,
    )


class MAPPOTransferTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        np.random.seed(7)

    def _make_base_checkpoint(self, directory):
        base = MAPPO(make_args("MAPPO_aaai", 0))
        base.obs_rms.mean = np.array([0.5, -0.25, 0.75])
        base.obs_rms.var = np.array([2.0, 3.0, 4.0])
        base.obs_rms.count = 100.0
        base.value_rms.mean = np.array(3.0)
        base.value_rms.var = np.array(4.0)
        base.value_rms.count = 100.0
        torch.save(base.state_dict(), os.path.join(directory, "mappo.pth"))
        return base

    def test_constraint_actor_uses_random_direct_middle_only(self):
        actor = MAPPO(make_args("MAPPO_aaai_cbf", 2)).actor
        self.assertTrue(all(not p.requires_grad for p in actor.base.parameters()))
        self.assertTrue(all(not p.requires_grad for p in actor.head.parameters()))
        self.assertTrue(all(p.requires_grad for p in actor.middle.parameters()))
        self.assertFalse(actor.log_std.requires_grad)

        obs = torch.randn(4, 3)
        obs_new = torch.randn(4, 2)
        agent_id = torch.tensor([0, 1, 0, 1])
        one_hot = torch.nn.functional.one_hot(agent_id, num_classes=2).float()
        base_features = actor.base(torch.cat([obs, one_hot], dim=-1))
        middle_features = actor.middle(torch.cat([base_features, obs_new], dim=-1))
        mean, _ = actor(obs, obs_new, agent_id)

        self.assertTrue(torch.allclose(mean, actor.head(middle_features)))
        self.assertFalse(torch.allclose(mean, actor.head(base_features + middle_features)))
        self.assertGreater(sum(p.detach().abs().sum().item() for p in actor.middle.parameters()), 0.0)

    def test_base_critic_is_preserved_when_constraint_input_is_appended(self):
        with tempfile.TemporaryDirectory() as directory:
            base = self._make_base_checkpoint(directory)
            constraint = MAPPO(make_args("MAPPO_aaai_cbf", 2))
            constraint.load_aaai_backbone(directory)

            obs = torch.randn(5, 2, 3)
            empty_obs_new = torch.empty(5, 2, 0)
            constraint_obs = torch.randn(5, 2, 2)
            with torch.no_grad():
                base_value = base.critic(obs, empty_obs_new)
                transferred_value = constraint.critic(obs, constraint_obs)

            self.assertTrue(torch.allclose(base_value, transferred_value, atol=1e-6))
            self.assertTrue(np.allclose(base.value_rms.mean, constraint.value_rms.mean))
            self.assertTrue(np.allclose(base.obs_rms.mean, constraint.obs_rms.mean))

    def test_direct_middle_checkpoint_has_version_and_old_one_is_rejected(self):
        policy = MAPPO(make_args("MAPPO_aaai_angle", 2))
        state = policy.state_dict()
        self.assertEqual(state["constraint_adapter_version"], CONSTRAINT_ADAPTER_VERSION)

        old_state = dict(state)
        old_state.pop("constraint_adapter_version")
        with self.assertRaisesRegex(ValueError, "Residual-middle checkpoints"):
            policy.load_state_dict(old_state)

        with tempfile.TemporaryDirectory() as directory:
            torch.save(state, os.path.join(directory, "mappo.pth"))
            with self.assertRaisesRegex(ValueError, "requires a base MAPPO_aaai checkpoint"):
                policy.load_aaai_backbone(directory)

    def test_rollout_logprob_matches_first_ppo_evaluation(self):
        policy = MAPPO(make_args("MAPPO_aaai_speed", 2))
        obs = torch.randn(1, 2, 3)
        obs_new = torch.randn(1, 2, 2)

        with torch.no_grad():
            mean, log_std = policy.actor_distribution(obs, obs_new)
            dist = Normal(mean, log_std.exp())
            raw_action = dist.rsample()
            action = policy.args.max_action * torch.tanh(raw_action)
            rollout_logprob = policy._squashed_logprob(dist, raw_action, action)
            rollout_logprob = rollout_logprob.sum(dim=-1).reshape(1, policy.N).sum(dim=-1)
            evaluated_logprob, _, _ = policy.evaluate_actions(
                obs,
                obs_new,
                action.reshape(1, policy.N, policy.action_dim),
                raw_action.reshape(1, policy.N, policy.action_dim),
            )
        self.assertTrue(torch.allclose(rollout_logprob, evaluated_logprob, atol=1e-6))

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
            logprobs = logprobs.sum(dim=-1).reshape(batch_size, policy.N).sum(dim=-1)
            values = policy.value_rms.denormalize_tensor(policy.critic(obs, obs_new))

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


if __name__ == "__main__":
    unittest.main()
