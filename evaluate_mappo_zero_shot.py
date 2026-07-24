import copy
import csv
import os
import random
import sys
from datetime import datetime

import numpy as np
import torch

from algorithms.mappo import algorithm_family
from envs.coverage.CoverageWorld import angular_speed_limit, speed_limit
from envs.make_env import make_env
from train_on_policy_common import (
    apply_algorithm_defaults,
    checkpoint_filename_for_algorithm,
    get_on_policy_config,
    make_policy,
)


ZERO_SHOT_CONSTRAINTS = ("main", "angle", "range", "speed", "cbf")


def get_zero_shot_config():
    parser = get_on_policy_config()
    group = parser.add_argument_group("zero-shot evaluation")
    group.add_argument(
        "--constraints",
        nargs="+",
        choices=ZERO_SHOT_CONSTRAINTS,
        default=list(ZERO_SHOT_CONSTRAINTS),
        help="Environments evaluated with the unchanged MAPPO/SPO AAAI main policy",
    )
    group.add_argument(
        "--zero_shot_seed",
        type=int,
        default=12345,
        help="Deterministic NumPy/PyTorch seed used for serial evaluation",
    )
    group.add_argument(
        "--cbf_obstacle_num",
        type=int,
        default=3,
        help="Number of obstacles in the CBF zero-shot environment",
    )
    group.add_argument(
        "--output_csv",
        type=str,
        default="",
        help="Optional output CSV; defaults to results/zero_shot/<timestamp>.csv",
    )
    return parser


def zero_shot_family(args):
    try:
        return algorithm_family(args.algorithm)
    except ValueError:
        # Preserve the historical evaluator default inherited from configs.py.
        return "MAPPO"


def make_environment_args(base_args, constraint, argv=None):
    if constraint not in ZERO_SHOT_CONSTRAINTS:
        raise ValueError("Unsupported zero-shot constraint: {}".format(constraint))

    argv = [] if argv is None else argv
    args = copy.deepcopy(base_args)
    family = zero_shot_family(base_args)
    args.algorithm = (
        family + "_aaai"
        if constraint == "main"
        else family + "_aaai_" + constraint)
    args.obstacle_num = int(base_args.cbf_obstacle_num) if constraint == "cbf" else 0
    apply_algorithm_defaults(args, argv)
    return args


def make_main_policy_args(env_args, env):
    args = copy.deepcopy(env_args)
    args.algorithm = algorithm_family(env_args.algorithm) + "_aaai"
    args.N = args.agent_num
    args.obs_dim_n = [env.observation_space[i].shape[0] for i in range(args.N)]
    # The zero-shot main deliberately ignores every appended constraint observation.
    args.obs_new_dim_n = [0 for _ in range(args.N)]
    args.action_dim_n = [int(env.action_space[i].shape[0]) for i in range(args.N)]
    if not isinstance(args.device, torch.device):
        args.device = torch.device(args.device)
    return args


def _obstacle_collision(world):
    for agent in world.agents:
        if not agent.alive:
            continue
        for obstacle in world.obstacles:
            if np.linalg.norm(agent.state.p_pos - obstacle.state.p_pos) < agent.size + obstacle.size:
                return True
    return False


def _agent_collision(world):
    for index, agent in enumerate(world.agents):
        if not agent.alive:
            continue
        for other in world.agents[index + 1:]:
            if other.alive and np.linalg.norm(agent.state.p_pos - other.state.p_pos) < 2 * agent.size:
                return True
    return False


def _linear_speed_violation(world):
    return any(
        agent.alive and agent.state.p_vel[0] > speed_limit(
            agent, getattr(world, "arglist", None))
        for agent in world.agents
    )


def _angular_speed_violation(world):
    return any(
        agent.alive and abs(agent.state.p_vel[1]) > angular_speed_limit(
            agent, getattr(world, "arglist", None))
        for agent in world.agents
    )


def _speed_violation(world):
    """Return whether either joint speed-constraint component is violated."""
    return _linear_speed_violation(world) or _angular_speed_violation(world)


def evaluate_zero_shot(policy, env, evaluate_nums, episode_limit):
    episode_rows = []
    empty_constraint_obs = [np.zeros(0, dtype=np.float32) for _ in range(policy.N)]

    for _ in range(evaluate_nums):
        obs_n, _ = env.reset()
        reward_sum = 0.0
        collision_steps = 0
        obstacle_collision_steps = 0
        agent_collision_steps = 0
        out_of_range_steps = 0
        speed_violation_steps = 0
        linear_speed_violation_steps = 0
        angular_speed_violation_steps = 0

        for step in range(episode_limit):
            action_n, _, _ = policy.act(obs_n, empty_constraint_obs, deterministic=True)
            _, obs_next_n, _, reward_n, done_n, _ = env.step([action.copy() for action in action_n])
            reward_sum += float(reward_n[0])
            obs_n = obs_next_n

            obstacle_collision = _obstacle_collision(env.world)
            agent_collision = _agent_collision(env.world)
            collision_steps += int(obstacle_collision or agent_collision)
            obstacle_collision_steps += int(obstacle_collision)
            agent_collision_steps += int(agent_collision)
            out_of_range_steps += int(env.world.outRange)
            linear_speed_violation = _linear_speed_violation(env.world)
            angular_speed_violation = _angular_speed_violation(env.world)
            speed_violation_steps += int(linear_speed_violation or angular_speed_violation)
            linear_speed_violation_steps += int(linear_speed_violation)
            angular_speed_violation_steps += int(angular_speed_violation)

            if all(done_n) or step == episode_limit - 1:
                steps = step + 1
                completed = env.world.coverage_rate == 1.0
                episode_rows.append({
                    "reward": reward_sum / steps,
                    "coverage": float(env.world.coverage_rate),
                    "collision_rate": collision_steps / steps,
                    "obstacle_collision_rate": obstacle_collision_steps / steps,
                    "agent_collision_rate": agent_collision_steps / steps,
                    "out_of_range_rate": out_of_range_steps / steps,
                    "speed_violation_rate": speed_violation_steps / steps,
                    "linear_speed_violation_rate": linear_speed_violation_steps / steps,
                    "angular_speed_violation_rate": angular_speed_violation_steps / steps,
                    "done_steps": steps if completed else episode_limit,
                    "completed": float(completed),
                })
                break

    if not episode_rows:
        raise RuntimeError("Zero-shot evaluation produced no completed episodes")
    return {
        key: float(np.mean([row[key] for row in episode_rows]))
        for key in episode_rows[0]
    }


def format_result(result):
    return (
        "{constraint:>5} | Episodes {episodes:4d} | Rew {reward:8.2f} | Cov {coverage:.3f} | "
        "Done {done_steps:6.1f} | Complete {completed:.3f} | Col {collision_rate:.4f} | "
        "ObsCol {obstacle_collision_rate:.4f} | AgentCol {agent_collision_rate:.4f} | "
        "SpeedV {speed_violation_rate:.4f} | LinearV {linear_speed_violation_rate:.4f} | "
        "AngularV {angular_speed_violation_rate:.4f} | Out {out_of_range_rate:.4f}"
    ).format(**result)


def save_results(results, output_csv, family="MAPPO"):
    if not output_csv:
        timestamp = datetime.now().strftime("%m%d_%H%M%S")
        output_csv = os.path.join(
            "results",
            "zero_shot",
            "{}_aaai_zero_shot_{}.csv".format(family.lower(), timestamp),
        )
    output_csv = os.path.abspath(output_csv)
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    with open(output_csv, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    return output_csv


def run_zero_shot(args, argv=None):
    argv = sys.argv[1:] if argv is None else argv
    family = zero_shot_family(args)
    main_algorithm = family + "_aaai"
    checkpoint_filename = checkpoint_filename_for_algorithm(main_algorithm)
    checkpoint_file = os.path.join(args.load_path, checkpoint_filename)
    if not os.path.isfile(checkpoint_file):
        raise FileNotFoundError(
            "Cannot find {} main checkpoint: {}".format(
                main_algorithm, checkpoint_file))

    results = []
    print("{} zero-shot checkpoint: {}".format(
        main_algorithm, os.path.abspath(args.load_path)))
    print("No middle network is created and no optimizer update is performed.")

    for constraint in args.constraints:
        random.seed(args.zero_shot_seed)
        np.random.seed(args.zero_shot_seed)
        torch.manual_seed(args.zero_shot_seed)

        env_args = make_environment_args(args, constraint, argv=argv)
        env = make_env(env_args)
        try:
            policy_args = make_main_policy_args(env_args, env)
            policy = make_policy(policy_args)
            if policy.actor.use_middle:
                raise AssertionError("Zero-shot evaluator must not create a middle network")
            policy.load_model(args.load_path)
            metrics = evaluate_zero_shot(
                policy,
                env,
                evaluate_nums=args.evaluate_nums,
                episode_limit=args.episode_limit,
            )
        finally:
            env.close()

        result = {
            "constraint": constraint,
            "episodes": int(args.evaluate_nums),
            "obstacle_num": int(env_args.obstacle_num),
            "angle_cover": float(env_args.angle_cover),
            "r_cover": float(env_args.r_cover),
            **metrics,
        }
        results.append(result)
        print(format_result(result))

    output_csv = save_results(results, args.output_csv, family=family)
    print("Zero-shot results saved to: {}".format(output_csv))
    return results, output_csv


def main():
    parser = get_zero_shot_config()
    args = parser.parse_args()
    run_zero_shot(args)


if __name__ == "__main__":
    main()
