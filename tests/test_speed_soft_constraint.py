import contextlib
import io
import unittest

import numpy as np

from configs import get_config
from envs.coverage.CoverageWorld import angular_speed_limit, speed_limit
from envs.make_env import make_env
from train_mappo_common import (
    _angular_speed_violation,
    _linear_speed_violation,
    _speed_violation,
)


def make_env_args(
        algorithm="SPO_speed", linear_ratio=0.3, angular_ratio=0.3,
        rew_out_speed=-10):
    return get_config().parse_args([
        "--algorithm", algorithm,
        "--obstacle_num", "0",
        "--speed_limit_ratio", str(linear_ratio),
        "--angular_speed_limit_ratio", str(angular_ratio),
        "--rew_out_speed", str(rew_out_speed),
    ])


class SoftSpeedConstraintTest(unittest.TestCase):
    def _make_env(self, **kwargs):
        env = make_env(make_env_args(**kwargs))
        self.addCleanup(env.close)
        return env

    def _clear_reward_noise(self, env):
        for agent in env.agents:
            agent.state.p_vel = np.array([agent.min_speed, 0.0], dtype=np.float64)
        for poi in env.world.landmarks:
            poi.just = False
            poi.consume = 0.0
            poi.done = False

    def test_speed_variants_keep_the_normal_action_mapping(self):
        for algorithm in ("SPO_speed", "SPO_aaai_speed", "SPO_aaai_speed_head"):
            with self.subTest(algorithm=algorithm):
                env = self._make_env(algorithm=algorithm)
                agent = env.agents[0]
                action = np.array([1.0, 1.0], dtype=np.float32)
                action_before = action.copy()

                env._set_action(action, agent)

                self.assertTrue(np.array_equal(action, action_before))
                self.assertAlmostEqual(float(agent.action.u[0]), agent.max_speed, places=7)
                self.assertAlmostEqual(
                    float(agent.action.u[1]), agent.max_angle_speed, places=7)
                self.assertGreater(float(agent.action.u[0]), speed_limit(agent, env.world.arglist))
                self.assertGreater(
                    abs(float(agent.action.u[1])), angular_speed_limit(agent, env.world.arglist))
                agent.state.p_vel = agent.action.u.copy()
                self.assertTrue(_linear_speed_violation(env.world))
                self.assertTrue(_angular_speed_violation(env.world))
                self.assertTrue(_speed_violation(env.world))

    def test_joint_speed_defaults_are_thirty_percent_and_minus_ten_per_component(self):
        args = get_config().parse_args([])
        self.assertEqual(args.speed_limit_ratio, 0.3)
        self.assertEqual(args.angular_speed_limit_ratio, 0.3)
        self.assertEqual(args.rew_out_speed, -10)

    def test_joint_speed_reward_penalizes_each_component(self):
        env = self._make_env()
        agent = env.agents[0]
        self._clear_reward_noise(env)

        cases = (
            (np.array([agent.max_speed, 0.0]), -10.0),
            (np.array([agent.min_speed, agent.max_angle_speed]), -10.0),
            (np.array([agent.min_speed, -agent.max_angle_speed]), -10.0),
            (np.array([agent.max_speed, -agent.max_angle_speed]), -20.0),
            (np.array([
                speed_limit(agent, env.world.arglist),
                angular_speed_limit(agent, env.world.arglist),
            ]), 0.0),
        )
        for velocity, expected_reward in cases:
            with self.subTest(velocity=velocity):
                self._clear_reward_noise(env)
                agent.state.p_vel = velocity
                reward = env.reward_callback(agent, env.world)
                self.assertAlmostEqual(reward, expected_reward, places=7)

    def test_joint_speed_constraint_observation_has_four_components(self):
        env = self._make_env()
        agent = env.agents[0]
        linear_limit = speed_limit(agent, env.world.arglist)
        angular_limit = angular_speed_limit(agent, env.world.arglist)
        agent.state.p_vel = np.array([0.20, -0.60], dtype=np.float64)

        constraint_obs = env.observation_callback(agent, env.world)[1]

        self.assertEqual(env.observation_new_space[0].shape, (4,))
        self.assertEqual(constraint_obs.shape, (4,))
        np.testing.assert_allclose(
            constraint_obs,
            np.array([
                0.20 / linear_limit,
                (linear_limit - 0.20) / linear_limit,
                0.60 / angular_limit,
                (angular_limit - 0.60) / angular_limit,
            ]),
        )

    def test_joint_violation_metrics_report_union_and_components(self):
        env = self._make_env()
        agent = env.agents[0]
        for other in env.agents:
            other.state.p_vel = np.array([other.min_speed, 0.0], dtype=np.float64)

        agent.state.p_vel = np.array([agent.max_speed, 0.0], dtype=np.float64)
        self.assertTrue(_linear_speed_violation(env.world))
        self.assertFalse(_angular_speed_violation(env.world))
        self.assertTrue(_speed_violation(env.world))

        agent.state.p_vel = np.array([agent.min_speed, -agent.max_angle_speed], dtype=np.float64)
        self.assertFalse(_linear_speed_violation(env.world))
        self.assertTrue(_angular_speed_violation(env.world))
        self.assertTrue(_speed_violation(env.world))

    def test_non_speed_algorithms_keep_original_action_and_constraint_observations(self):
        for algorithm, expected_obs_new_dim in (
                ("SPO", 0),
                ("SPO_angle", 2),
                ("SPO_range", 2),
                ("SPO_cbf", 0),
                ("SPO_aaai_angle", 2),
                ("SPO_aaai_range", 2),
                ("SPO_aaai_cbf", 0)):
            with self.subTest(algorithm=algorithm):
                env = self._make_env(algorithm=algorithm)
                agent = env.agents[0]
                env._set_action(np.array([1.0, 0.0], dtype=np.float32), agent)
                self.assertAlmostEqual(float(agent.action.u[0]), agent.max_speed, places=7)
                self.assertEqual(
                    env.observation_new_space[0].shape[0], expected_obs_new_dim)

    def test_invalid_joint_speed_ratios_are_rejected(self):
        for keyword, value, expected_message in (
                ("linear_ratio", 0.0, "speed_limit_ratio"),
                ("linear_ratio", -0.1, "speed_limit_ratio"),
                ("linear_ratio", 1.01, "speed_limit_ratio"),
                ("angular_ratio", 0.0, "angular_speed_limit_ratio"),
                ("angular_ratio", -0.1, "angular_speed_limit_ratio"),
                ("angular_ratio", 1.01, "angular_speed_limit_ratio")):
            with self.subTest(keyword=keyword, value=value):
                with self.assertRaisesRegex(ValueError, expected_message):
                    self._make_env(**{keyword: value})

    def test_hard_speed_option_is_removed(self):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                get_config().parse_args(["--speed_constraint_mode", "hard"])


if __name__ == "__main__":
    unittest.main()
