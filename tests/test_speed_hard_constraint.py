import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from configs import get_config
from envs.coverage.CoverageWorld import speed_limit
import envs.coverage.environment as coverage_environment
from envs.make_env import make_env
from train_mappo_common import _speed_violation


def make_env_args(
        algorithm, mode="hard", min_speed=0.1, ratio=0.3,
        safe_control=False):
    argv = [
        "--algorithm", algorithm,
        "--obstacle_num", "0",
        "--speed_constraint_mode", mode,
        "--min_speed", str(min_speed),
        "--speed_limit_ratio", str(ratio),
    ]
    if safe_control:
        argv.extend(["--safe_control", "true"])
    return get_config().parse_args(argv)


class HardSpeedConstraintTest(unittest.TestCase):
    def _assert_hard_speed_mapping(self, algorithm):
        env = make_env(make_env_args(algorithm))
        agent = env.agents[0]
        limit = speed_limit(agent, env.world.arglist)

        for command, expected_speed in ((-1.0, 0.1), (0.0, 0.125), (1.0, 0.15), (2.0, 0.15)):
            action = np.array([command, 0.25], dtype=np.float32)
            action_before = action.copy()
            env._set_action(action, agent)
            self.assertTrue(np.array_equal(action, action_before))
            self.assertAlmostEqual(float(agent.action.u[0]), expected_speed, places=7)
            self.assertLessEqual(float(agent.action.u[0]), limit + 1e-12)
            self.assertAlmostEqual(
                float(agent.action.u[1]), 0.25 * agent.max_angle_speed, places=7)

        for other in env.agents:
            env._set_action(np.array([1.0, 0.0], dtype=np.float32), other)
            other.state.p_vel = other.action.u.copy()
        self.assertFalse(_speed_violation(env.world))

    def test_hard_speed_mapping_covers_spo_speed_variants(self):
        for algorithm in ("SPO_speed", "SPO_aaai_speed", "SPO_aaai_speed_head"):
            with self.subTest(algorithm=algorithm):
                self._assert_hard_speed_mapping(algorithm)

    def test_hard_mapping_does_not_limit_non_speed_algorithms(self):
        for algorithm in ("SPO", "SPO_angle", "SPO_cbf", "SPO_aaai_angle", "SPO_aaai_cbf"):
            with self.subTest(algorithm=algorithm):
                env = make_env(make_env_args(algorithm))
                agent = env.agents[0]
                env._set_action(np.array([1.0, 0.0], dtype=np.float32), agent)
                self.assertAlmostEqual(float(agent.action.u[0]), agent.max_speed, places=7)

    def test_hard_speed_limit_rejects_an_infeasible_minimum_speed(self):
        args = make_env_args("SPO_speed", min_speed=0.150001)
        with self.assertRaisesRegex(ValueError, "Hard speed limit is infeasible"):
            make_env(args)

    def test_hard_speed_limit_is_preserved_by_the_cbf_path(self):
        env = make_env(make_env_args("SPO_speed", safe_control=True))
        agent = env.agents[0]
        limit = speed_limit(agent, env.world.arglist)
        self.assertEqual(env._speed_safety_bounds(agent), (agent.min_speed, limit))

        def keep_requested_command(*args, **kwargs):
            return SimpleNamespace(success=True, x=np.asarray(args[1], dtype=np.float64))

        with mock.patch.object(coverage_environment, "minimize", side_effect=keep_requested_command):
            safe_action = env.update_CBF(agent, np.array([1.0, 0.0], dtype=np.float32))
        env._set_action(safe_action, agent)
        self.assertLessEqual(float(agent.action.u[0]), limit + 1e-12)

    def test_soft_mode_preserves_the_original_speed_mapping(self):
        env = make_env(make_env_args("SPO_speed", mode="soft"))
        agent = env.agents[0]
        env._set_action(np.array([1.0, 0.0], dtype=np.float32), agent)
        self.assertAlmostEqual(float(agent.action.u[0]), agent.max_speed, places=7)


if __name__ == "__main__":
    unittest.main()
