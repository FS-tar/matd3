import copy
import csv
import json
import multiprocessing as mp
import os
import random
import sys
import time
import traceback

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from algorithms.constraint_bank import (
    load_constraint_bank,
    new_constraint_bank,
    save_constraint_bank_atomic,
    task_from_one_hot,
    validate_constraint_bank,
    validate_constraint_task,
)
from algorithms.mappo import MAPPO, algorithm_family, is_constraint_bank_algorithm
from algorithms.spo import SPO
from configs import get_config, str2bool
from envs.coverage.CoverageWorld import angular_speed_limit, speed_limit
from envs.make_env import make_env


_INTEROP_THREADS_CONFIGURED = False
POLICY_CLASSES = {
    "MAPPO": MAPPO,
    "SPO": SPO,
}


def policy_class_for_algorithm(algorithm):
    return POLICY_CLASSES[algorithm_family(algorithm)]


def checkpoint_filename_for_algorithm(algorithm):
    return policy_class_for_algorithm(algorithm).checkpoint_filename


def make_policy(args):
    return policy_class_for_algorithm(args.algorithm)(args)


def load_constraint_bank_policy_from_one_hot(args, one_hot):
    """Build one active bank policy selected at an episode boundary."""
    active_args = copy.deepcopy(args)
    active_args.constraint_task = task_from_one_hot(one_hot)
    active_args.constraint_bank_mode = "eval"
    if not isinstance(active_args.device, torch.device):
        active_args.device = torch.device(active_args.device)
    apply_algorithm_defaults(active_args, [])
    env = make_env(active_args)
    try:
        active_args.N = active_args.agent_num
        active_args.obs_dim_n = [
            env.observation_space[index].shape[0]
            for index in range(active_args.N)]
        active_args.obs_new_dim_n = [
            env.observation_new_space[index].shape[0]
            for index in range(active_args.N)]
        active_args.action_dim_n = [
            (int(env.action_space[index].shape[0])
             if hasattr(env.action_space[index], "shape")
             and env.action_space[index].shape
             else int(env.action_space[index].n))
            for index in range(active_args.N)]
    finally:
        env.close()
    policy = make_policy(active_args)
    bank = load_constraint_bank(
        active_args.constraint_bank_path, device=active_args.device)
    validate_constraint_bank(
        bank, algorithm_family(active_args.algorithm),
        active_args.constraint_embedding_dim)
    policy.activate_constraint_bank_slot(bank)
    return policy


def set_torch_threads(num_threads):
    global _INTEROP_THREADS_CONFIGURED
    if num_threads and num_threads > 0:
        torch.set_num_threads(num_threads)
        if not _INTEROP_THREADS_CONFIGURED:
            try:
                torch.set_num_interop_threads(1)
            except RuntimeError:
                pass
            _INTEROP_THREADS_CONFIGURED = True


def configure_reproducibility(args):
    seed = getattr(args, "seed", None)
    deterministic = bool(getattr(args, "deterministic_torch", False))
    if seed is None:
        if deterministic:
            raise ValueError("--deterministic_torch true requires an explicit --seed")
        return

    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed % (2 ** 32 - 1))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
    print("Seed: {}, deterministic_torch: {}".format(seed, deterministic))


def deterministic_worker_seed(base_seed, worker_id):
    return (int(base_seed) + int(worker_id) * 104729) % (2 ** 31 - 1)


def is_aaai_constraint_algorithm(algorithm):
    algorithm = str(algorithm)
    family = algorithm_family(algorithm)
    return algorithm.startswith(family + "_aaai_") and algorithm.endswith((
        "_cbf", "_speed", "_angle", "_range", "_speed_head", "_angle_head", "_bank"))


def is_angle_algorithm(algorithm):
    return str(algorithm).endswith(("_angle", "_angle_head"))


def is_range_algorithm(algorithm):
    return str(algorithm).endswith("_range")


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
            if (other.alive and np.linalg.norm(agent.state.p_pos - other.state.p_pos)
                    < agent.size + other.size):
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
    """Return whether either constrained motion-rate component is violated."""
    return _linear_speed_violation(world) or _angular_speed_violation(world)


def rollout_worker(worker_id, args, conn):
    env = None
    try:
        set_torch_threads(args.worker_torch_threads)
        worker_args = copy.deepcopy(args)
        worker_args.device = torch.device("cpu")
        base_seed = getattr(worker_args, "seed", None)
        if base_seed is None:
            np.random.seed((os.getpid() + worker_id * 104729) % (2 ** 32 - 1))
            torch.manual_seed((os.getpid() + worker_id * 15485863) % (2 ** 31 - 1))
            action_seed = None
        else:
            worker_seed = deterministic_worker_seed(base_seed, worker_id)
            np.random.seed(worker_seed)
            torch.manual_seed(worker_seed)
            action_seed = (worker_seed + 1000003) % (2 ** 31 - 1)

        env = make_env(worker_args)
        policy = make_policy(worker_args)
        if action_seed is not None:
            # Decouple action sampling from any random numbers consumed while
            # constructing the local policy replica.
            torch.manual_seed(action_seed)
        obs_n, obs_new_n = env.reset()
        episode_steps = 0

        while True:
            message = conn.recv()
            command = message.get("cmd")
            if command == "close":
                break
            if command != "rollout":
                raise ValueError("Unknown on-policy worker command: {}".format(command))

            policy.load_state_dict(message["policy_state"])
            rollout = {
                "obs": [],
                "main_obs": [],
                "obs_new": [],
                "raw_obs": [],
                "raw_obs_new": [],
                "actions": [],
                "raw_actions": [],
                "logprobs": [],
                "rewards": [],
                "dones": [],
                "timeouts": [],
                "timeout_values": [],
                "values": [],
            }
            episodes = 0
            last_done = False

            for _ in range(worker_args.rollout_length):
                normalized_obs, normalized_obs_new = policy.normalize_obs(obs_n, obs_new_n)
                normalized_main_obs = policy.normalize_main_obs(obs_n)
                action_n, raw_action_n, logprob, value = policy.act_normalized(
                    normalized_obs, normalized_obs_new, deterministic=False,
                    return_raw_action=True, main_obs=normalized_main_obs)
                _, obs_next_n, obs_next_new_n, r_n, done_n, _ = env.step([a.copy() for a in action_n])

                episode_steps += 1
                env_done = all(done_n)
                timeout = (episode_steps >= worker_args.episode_limit) and not env_done
                done = env_done or timeout
                rollout["obs"].append(normalized_obs)
                rollout["main_obs"].append(normalized_main_obs)
                rollout["obs_new"].append(normalized_obs_new)
                rollout["raw_obs"].append(np.asarray(obs_n, dtype=np.float32))
                rollout["raw_obs_new"].append(np.asarray(obs_new_n, dtype=np.float32))
                rollout["actions"].append(np.asarray(action_n, dtype=np.float32))
                rollout["raw_actions"].append(np.asarray(raw_action_n, dtype=np.float32))
                rollout["logprobs"].append(logprob)
                rollout["rewards"].append(float(r_n[0]))
                rollout["dones"].append(env_done)
                rollout["timeouts"].append(timeout)
                rollout["values"].append(value)

                if done:
                    if timeout:
                        _, _, timeout_value = policy.act(obs_next_n, obs_next_new_n, deterministic=True)
                    else:
                        timeout_value = 0.0
                    rollout["timeout_values"].append(float(timeout_value))
                    episodes += 1
                    obs_n, obs_new_n = env.reset()
                    episode_steps = 0
                    last_done = True
                else:
                    rollout["timeout_values"].append(0.0)
                    obs_n, obs_new_n = obs_next_n, obs_next_new_n
                    last_done = False

            if last_done:
                next_value = 0.0
            else:
                _, _, next_value = policy.act(obs_n, obs_new_n, deterministic=True)

            for key in rollout:
                rollout[key] = np.asarray(rollout[key], dtype=np.float32)
            rollout["next_value"] = float(next_value)
            rollout["episodes"] = episodes
            rollout["steps"] = worker_args.rollout_length
            conn.send({"type": "rollout", "worker_id": worker_id, "rollout": rollout})
    except (EOFError, BrokenPipeError):
        pass
    except BaseException:
        try:
            conn.send({
                "type": "error",
                "worker_id": worker_id,
                "traceback": traceback.format_exc(),
            })
        except Exception:
            pass
    finally:
        if env is not None:
            env.close()
        conn.close()


class MAPPOTrainer:
    def __init__(self, args):
        self.args = args
        self.env_name = args.env_name
        self.env = make_env(args)
        self.env_evaluate = make_env(args)
        self.args.N = args.agent_num
        self.args.obs_dim_n = [self.env.observation_space[i].shape[0] for i in range(self.args.N)]
        self.args.obs_new_dim_n = [self.env.observation_new_space[i].shape[0] for i in range(self.args.N)]
        self.args.action_dim_n = [self._action_dim(self.env.action_space[i]) for i in range(self.args.N)]

        print("observation_space=", self.env.observation_space)
        print("obs_dim_n={}".format(self.args.obs_dim_n))
        print("obs_new_dim_n={}".format(self.args.obs_new_dim_n))
        print("action_space=", self.env.action_space)
        print("action_dim_n={}".format(self.args.action_dim_n))
        print("device:", self.args.device)
        print("Algorithm:", self.args.algorithm)

        self.policy = make_policy(self.args)
        self.algorithm_family = algorithm_family(self.args.algorithm)
        self.constraint_bank = None
        self.constraint_bank_path = None
        if is_constraint_bank_algorithm(self.args.algorithm):
            self._configure_constraint_bank()
        elif is_aaai_constraint_algorithm(self.args.algorithm):
            self.policy.load_aaai_backbone(self.args.load_path)
            print(
                "load {}_aaai base/head guidance; ".format(self.algorithm_family) +
                "keep baseline-aligned target critic success")
        elif self.args.load_old_model:
            self.policy.load_model(self.args.load_path)
            print("load trained {} model success".format(self.algorithm_family))

        self.total_steps = 0
        self.total_episodes = 0
        self.rewards, self.coverage, self.collision, self.done_steps, self.outRange = [], [], [], [], []
        self.speed_violation, self.linear_speed_violation, self.angular_speed_violation = [], [], []
        self.obstacle_collision, self.agent_collision = [], []
        self.evaluation_records = []
        self.save_root, self.model_path, self.data_path, self.run_path = None, None, None, None
        self.last_model_path = None
        self.step_offset = int(getattr(args, "curriculum_step_offset", 0))
        self.writer = None
        self.workers = []
        self.conns = []
        self.ctx = mp.get_context("spawn")

    def _configure_constraint_bank(self):
        task = validate_constraint_task(getattr(self.args, "constraint_task", None))
        mode = str(getattr(self.args, "constraint_bank_mode", "train"))
        if mode not in ("train", "eval", "resume"):
            raise ValueError("unsupported constraint_bank_mode {!r}".format(mode))
        bank_path = getattr(self.args, "constraint_bank_path", None)
        if not bank_path:
            raise ValueError("bank algorithms require --constraint_bank_path")
        self.constraint_bank_path = os.path.abspath(bank_path)
        embedding_dim = int(getattr(self.args, "constraint_embedding_dim", 64))
        if embedding_dim <= 0:
            raise ValueError("constraint_embedding_dim must be greater than zero")

        if os.path.isfile(self.constraint_bank_path):
            bank = load_constraint_bank(
                self.constraint_bank_path, device=self.args.device)
            validate_constraint_bank(bank, self.algorithm_family, embedding_dim)
            if mode == "train":
                if task in bank["slots"] and not bool(
                        getattr(self.args, "overwrite_constraint_slot", False)):
                    raise ValueError(
                        "constraint bank slot {!r} already exists; pass "
                        "--overwrite_constraint_slot true to retrain it".format(task))
                self.policy.load_constraint_bank_template(bank)
            else:
                self.policy.activate_constraint_bank_slot(
                    bank, load_optimizers=(mode == "resume"))
        else:
            if mode != "train":
                raise FileNotFoundError(
                    "constraint_bank_mode {} requires an existing bank: {}".format(
                        mode, self.constraint_bank_path))
            if not self.args.load_old_model or not self.args.load_path:
                raise ValueError(
                    "creating a constraint bank requires --load_old_model true and "
                    "--load_path <{}_aaai main checkpoint directory>".format(
                        self.algorithm_family.lower()))
            self.policy.load_aaai_backbone(self.args.load_path)
            bank = new_constraint_bank(
                self.policy, self.algorithm_family, embedding_dim)
            save_constraint_bank_atomic(bank, self.constraint_bank_path)
        self.constraint_bank = bank
        print(
            "Constraint bank mode={} task={} one_hot={} path={}".format(
                mode,
                task,
                self.policy._constraint_bank_profile()["one_hot"],
                self.constraint_bank_path,
            ))

    @staticmethod
    def _action_dim(action_space):
        if hasattr(action_space, "shape") and action_space.shape:
            return int(action_space.shape[0])
        return int(action_space.n)

    def run(self):
        self.create_dir()
        set_torch_threads(self.args.torch_threads)
        if (self.constraint_bank is not None
                and str(getattr(self.args, "constraint_bank_mode", "train")) == "eval"):
            try:
                self.evaluate_policy()
                self.save_record_data()
            finally:
                if self.writer is not None:
                    self.writer.flush()
                    self.writer.close()
                self.env.close()
                self.env_evaluate.close()
            return self.run_result()
        save_final_checkpoint = False
        try:
            self.start_workers()
            next_eval_step = self.args.eval_freq_steps
            next_save_step = self.args.save_model_freq_steps

            while self.total_steps < self.args.max_train_steps:
                rollouts = self.collect_rollouts()
                batch = self.prepare_batch(rollouts)
                metrics = self.policy.update(batch)
                if not all(np.isfinite(value) for value in metrics.values()):
                    raise FloatingPointError(
                        "{} update produced non-finite metrics: {}".format(
                            self.algorithm_family, metrics))
                self.total_steps += int(sum(r["steps"] for r in rollouts))
                self.total_episodes += int(sum(r["episodes"] for r in rollouts))

                if self.total_steps >= next_eval_step:
                    self.evaluate_policy()
                    while next_eval_step <= self.total_steps:
                        next_eval_step += self.args.eval_freq_steps

                if self.total_steps >= next_save_step:
                    self.save_model()
                    while next_save_step <= self.total_steps:
                        next_save_step += self.args.save_model_freq_steps

                if self.writer is not None:
                    log_step = self.global_step
                    namespace = self.algorithm_family
                    self.writer.add_scalar(namespace + "/policy_loss", metrics["policy_loss"], log_step)
                    self.writer.add_scalar(namespace + "/value_loss", metrics["value_loss"], log_step)
                    self.writer.add_scalar(namespace + "/entropy", metrics["entropy"], log_step)
                    self.writer.add_scalar(namespace + "/approx_kl", metrics["approx_kl"], log_step)
                    ratio_fraction_tag = (
                        "clip_fraction" if namespace == "MAPPO"
                        else "ratio_outside_fraction")
                    self.writer.add_scalar(
                        namespace + "/" + ratio_fraction_tag,
                        metrics["clip_fraction"],
                        log_step,
                    )
                    self.writer.add_scalar(namespace + "/ratio_mean", metrics["ratio_mean"], log_step)
                    self.writer.add_scalar(namespace + "/ratio_std", metrics["ratio_std"], log_step)
                    self.writer.add_scalar(namespace + "/explained_variance", metrics["explained_variance"], log_step)
                    self.writer.add_scalar(namespace + "/initial_ratio_error", metrics["initial_ratio_error"], log_step)
                    self.writer.add_scalar(namespace + "/raw_mean_abs", metrics["raw_mean_abs"], log_step)
                    self.writer.add_scalar(namespace + "/raw_mean_max_abs", metrics["raw_mean_max_abs"], log_step)
                    self.writer.add_scalar(namespace + "/action_abs", metrics["action_abs"], log_step)
                    self.writer.add_scalar(namespace + "/log_std", metrics["log_std"], log_step)
                    self.writer.add_scalar(namespace + "/actor_grad_norm", metrics["actor_grad_norm"], log_step)
                    self.writer.add_scalar(namespace + "/critic_grad_norm", metrics["critic_grad_norm"], log_step)
                    self.writer.add_scalar(
                        namespace + "/residual_output_norm", metrics["residual_output_norm"], log_step)
                    self.writer.add_scalar(
                        namespace + "/correction_l2_mean", metrics["correction_l2_mean"], log_step)
                    self.writer.add_scalar(
                        namespace + "/correction_l2_max", metrics["correction_l2_max"], log_step)
            save_final_checkpoint = True
        except KeyboardInterrupt:
            print("\nProgram interrupted by user (KeyboardInterrupt).")
            save_final_checkpoint = True
            raise
        except Exception as exc:
            print(f"An error occurred: {exc}")
            raise
        finally:
            self.close_workers()
            if save_final_checkpoint and self.model_path is not None and self.total_steps > 0:
                self.save_model()
            self.save_record_data()
            if self.writer is not None:
                self.writer.flush()
                self.writer.close()
            self.env.close()
            self.env_evaluate.close()
        return self.run_result()

    def start_workers(self):
        worker_count = max(1, int(self.args.num_env_workers or self.args.num_workers))
        worker_args = copy.deepcopy(self.args)
        worker_args.device = torch.device("cpu")
        for worker_id in range(worker_count):
            parent_conn, child_conn = self.ctx.Pipe()
            process = self.ctx.Process(target=rollout_worker, args=(worker_id, worker_args, child_conn), daemon=True)
            process.start()
            child_conn.close()
            self.conns.append(parent_conn)
            self.workers.append(process)

    def collect_rollouts(self):
        policy_state = self.policy.state_dict()
        for conn in self.conns:
            conn.send({"cmd": "rollout", "policy_state": policy_state})

        rollouts = []
        for conn in self.conns:
            message = conn.recv()
            if message.get("type") == "error":
                raise RuntimeError("{} worker {} failed:\n{}".format(
                    self.algorithm_family,
                    message.get("worker_id"), message.get("traceback")))
            rollouts.append(message["rollout"])
        return rollouts

    def prepare_batch(self, rollouts):
        rewards = np.asarray([rollout["rewards"] for rollout in rollouts], dtype=np.float32)
        dones = np.asarray([rollout["dones"] for rollout in rollouts], dtype=np.float32)
        timeouts = np.asarray([rollout["timeouts"] for rollout in rollouts], dtype=np.float32)
        timeout_values = np.asarray([rollout["timeout_values"] for rollout in rollouts], dtype=np.float32)
        values = np.asarray([rollout["values"] for rollout in rollouts], dtype=np.float32)
        next_values = np.asarray([rollout["next_value"] for rollout in rollouts], dtype=np.float32)
        advantages = np.zeros_like(rewards, dtype=np.float32)
        last_gae = np.zeros((len(rollouts),), dtype=np.float32)

        for step in reversed(range(self.args.rollout_length)):
            if step == self.args.rollout_length - 1:
                next_value = next_values
            else:
                next_value = values[:, step + 1]
            next_value = np.where(timeouts[:, step] > 0.0, timeout_values[:, step], next_value)
            next_non_terminal = 1.0 - dones[:, step]
            next_advantage_mask = 1.0 - np.maximum(dones[:, step], timeouts[:, step])
            delta = rewards[:, step] + self.args.gamma * next_value * next_non_terminal - values[:, step]
            last_gae = delta + self.args.gamma * self.args.gae_lambda * next_advantage_mask * last_gae
            advantages[:, step] = last_gae

        returns = advantages + values
        batch = {
            "obs": np.concatenate([rollout["obs"] for rollout in rollouts], axis=0),
            "main_obs": np.concatenate([
                rollout.get("main_obs", rollout["obs"])
                for rollout in rollouts], axis=0),
            "obs_new": np.concatenate([rollout["obs_new"] for rollout in rollouts], axis=0),
            "raw_obs": np.concatenate([rollout["raw_obs"] for rollout in rollouts], axis=0),
            "raw_obs_new": np.concatenate([rollout["raw_obs_new"] for rollout in rollouts], axis=0),
            "actions": np.concatenate([rollout["actions"] for rollout in rollouts], axis=0),
            "raw_actions": np.concatenate([rollout["raw_actions"] for rollout in rollouts], axis=0),
            "logprobs": np.concatenate([rollout["logprobs"] for rollout in rollouts], axis=0),
            "values": values.reshape(-1),
            "advantages": advantages.reshape(-1),
            "returns": returns.reshape(-1),
        }
        return batch

    def evaluate_policy(self):
        eval_rewards, eval_coverage = [], []
        eval_collision, eval_out_range, eval_done_steps = [], [], []
        eval_speed_violation, eval_linear_speed_violation, eval_angular_speed_violation = [], [], []
        eval_obstacle_collision, eval_agent_collision = [], []
        for _ in range(self.args.evaluate_nums):
            obs_n, obs_new_n = self.env_evaluate.reset()
            rew, col, out = 0, 0, 0
            speed_violation, linear_speed_violation, angular_speed_violation = 0, 0, 0
            obstacle_collision, agent_collision = 0, 0
            for step in range(self.args.episode_limit):
                action_n, _, _ = self.policy.act(obs_n, obs_new_n, deterministic=True)
                _, obs_next_n, obs_next_new_n, r_n, done_n, _ = self.env_evaluate.step([a.copy() for a in action_n])
                rew += float(r_n[0])
                obs_n = obs_next_n
                obs_new_n = obs_next_new_n
                if self.env_evaluate.world.collision:
                    col += 1
                if self.env_evaluate.world.outRange:
                    out += 1
                linear_violation = _linear_speed_violation(self.env_evaluate.world)
                angular_violation = _angular_speed_violation(self.env_evaluate.world)
                speed_violation += int(linear_violation or angular_violation)
                linear_speed_violation += int(linear_violation)
                angular_speed_violation += int(angular_violation)
                obstacle_collision += int(_obstacle_collision(self.env_evaluate.world))
                agent_collision += int(_agent_collision(self.env_evaluate.world))
                if all(done_n) or (step == self.args.episode_limit - 1):
                    eval_rewards.append(rew / (step + 1))
                    eval_coverage.append(self.env_evaluate.world.coverage_rate)
                    eval_collision.append(col / (step + 1))
                    eval_out_range.append(out / (step + 1))
                    eval_speed_violation.append(speed_violation / (step + 1))
                    eval_linear_speed_violation.append(linear_speed_violation / (step + 1))
                    eval_angular_speed_violation.append(angular_speed_violation / (step + 1))
                    eval_obstacle_collision.append(obstacle_collision / (step + 1))
                    eval_agent_collision.append(agent_collision / (step + 1))
                    eval_done_steps.append((step + 1) if self.env_evaluate.world.coverage_rate == 1.0
                                           else self.args.episode_limit)
                    break

        self.rewards.extend(eval_rewards)
        self.coverage.extend(eval_coverage)
        self.collision.extend(eval_collision)
        self.outRange.extend(eval_out_range)
        self.done_steps.extend(eval_done_steps)
        self.speed_violation.extend(eval_speed_violation)
        self.linear_speed_violation.extend(eval_linear_speed_violation)
        self.angular_speed_violation.extend(eval_angular_speed_violation)
        self.obstacle_collision.extend(eval_obstacle_collision)
        self.agent_collision.extend(eval_agent_collision)
        summary = {
            "step": int(self.total_steps),
            "reward": float(np.mean(eval_rewards)),
            "coverage": float(np.mean(eval_coverage)),
            "collision": float(np.mean(eval_collision)),
            "out_range": float(np.mean(eval_out_range)),
            "done_steps": float(np.mean(eval_done_steps)),
            "speed_violation": float(np.mean(eval_speed_violation)),
            "linear_speed_violation": float(np.mean(eval_linear_speed_violation)),
            "angular_speed_violation": float(np.mean(eval_angular_speed_violation)),
            "obstacle_collision": float(np.mean(eval_obstacle_collision)),
            "agent_collision": float(np.mean(eval_agent_collision)),
            "episodes": len(eval_rewards),
        }
        self.evaluation_records.append(summary)
        output = format("Steps: %.2fM, Episodes: %d, Rew: %.2f, Cov:%.2f, Col:%.3f, "
                        "ObsCol:%.3f, AgentCol:%.3f, SpeedV:%.3f, LinearV:%.3f, AngularV:%.3f, "
                        "Out: %.3f, States: %d"
                        % (self.total_steps / 1e6, self.total_episodes,
                            summary["reward"], summary["coverage"], summary["collision"],
                            summary["obstacle_collision"], summary["agent_collision"],
                            summary["speed_violation"],
                            summary["linear_speed_violation"], summary["angular_speed_violation"],
                            summary["out_range"], summary["done_steps"],
                           ))
        print(output)
        with open(self.data_path + '/log.txt', 'a') as f:
            f.write(output + '\n')

        if self.writer is None:
            self.writer = SummaryWriter(log_dir=self.run_path)
        tags = ["Mean Reward", "Mean Coverage Rate", "Mean Collision Rate", "Mean Out Range Rate", "Mean done steps"]
        log_step = self.global_step
        self.writer.add_scalar(tags[0], summary["reward"], log_step)
        self.writer.add_scalar(tags[1], summary["coverage"], log_step)
        self.writer.add_scalar(tags[2], summary["collision"], log_step)
        self.writer.add_scalar(tags[3], summary["out_range"], log_step)
        self.writer.add_scalar(tags[4], summary["done_steps"], log_step)
        self.writer.add_scalar("Mean Speed Violation Rate", summary["speed_violation"], log_step)
        self.writer.add_scalar(
            "Mean Linear Speed Violation Rate", summary["linear_speed_violation"], log_step)
        self.writer.add_scalar(
            "Mean Angular Speed Violation Rate", summary["angular_speed_violation"], log_step)
        self.writer.add_scalar("Mean Obstacle Collision Rate", summary["obstacle_collision"], log_step)
        self.writer.add_scalar("Mean Agent Collision Rate", summary["agent_collision"], log_step)

    def create_dir(self):
        curriculum_root = getattr(self.args, "curriculum_output_root", None)
        if curriculum_root:
            stage_index = int(getattr(self.args, "curriculum_stage_index"))
            phase = str(getattr(self.args, "curriculum_phase"))
            save_root = os.path.join(
                curriculum_root,
                "stages",
                "{:02d}_{}_{}".format(stage_index, phase, self.args.algorithm),
            )
            self.run_path = os.path.join(
                curriculum_root, "runs", str(getattr(self.args, "curriculum_method")))
        else:
            time_now = time.strftime('%m%d_%H%M%S')
            save_root = "./results/{}/{}_FS-tar_{}".format(self.env_name, self.args.algorithm, time_now)
            self.run_path = save_root + "/runs"
        os.makedirs(save_root, exist_ok=True)
        self.save_root = save_root
        self.model_path = save_root + "/model"
        self.data_path = save_root + "/data_train"
        os.makedirs(self.model_path, exist_ok=True)
        os.makedirs(self.data_path, exist_ok=True)
        os.makedirs(self.run_path, exist_ok=True)
        self.save_config()

    def save_config(self):
        """Save the fully resolved arguments used by this training stage."""
        config = {}
        for key, value in sorted(vars(self.args).items()):
            if value is None or isinstance(value, (bool, int, float, str)):
                config[key] = value
            else:
                config[key] = str(value)
        config_path = os.path.join(self.save_root, "config.json")
        with open(config_path, "w", encoding="utf-8") as file_obj:
            json.dump(config, file_obj, ensure_ascii=False, indent=2)

    @property
    def global_step(self):
        return self.step_offset + self.total_steps

    def save_model(self):
        time_now = time.strftime('%m%d_%H%M%S')
        save_path = os.path.join(self.model_path, "steps_{:07d}_{}".format(self.total_steps, time_now))
        os.makedirs(save_path, exist_ok=True)
        self.policy.save_model(save_path)
        if self.constraint_bank is not None:
            task = validate_constraint_task(
                getattr(self.args, "constraint_task", None))
            self.constraint_bank["slots"][task] = (
                self.policy.constraint_bank_slot_state())
            save_constraint_bank_atomic(
                self.constraint_bank, self.constraint_bank_path)
        self.last_model_path = save_path
        print('=time:{} steps:{} episode:{} save'.format(time_now, self.total_steps, self.total_episodes))
        return save_path

    def save_record_data(self):
        if self.data_path is None:
            return
        names = [
            "reward.csv", "coverage.csv", "collision.csv", "outRange.csv", "done_steps.csv",
            "speed_violation.csv", "linear_speed_violation.csv", "angular_speed_violation.csv",
            "obstacle_collision.csv", "agent_collision.csv",
        ]
        datas = [
            self.rewards, self.coverage, self.collision, self.outRange, self.done_steps,
            self.speed_violation, self.linear_speed_violation, self.angular_speed_violation,
            self.obstacle_collision, self.agent_collision,
        ]
        for name, data in zip(names, datas):
            np.savetxt(self.data_path + "/" + name, data)
        summary_path = os.path.join(self.data_path, "evaluation_summary.csv")
        with open(summary_path, "w", newline="") as file_obj:
            fields = [
                "step", "reward", "coverage", "collision", "obstacle_collision",
                "agent_collision", "speed_violation", "linear_speed_violation",
                "angular_speed_violation", "out_range", "done_steps", "episodes",
            ]
            writer = csv.DictWriter(file_obj, fieldnames=fields)
            writer.writeheader()
            writer.writerows(self.evaluation_records)
        time_now = time.strftime('%m%d_%H%M%S')
        print('=time:{} steps:{} episode:{} save record data success'.
              format(time_now, self.total_steps, self.total_episodes))

    def close_workers(self):
        for conn in self.conns:
            try:
                conn.send({"cmd": "close"})
            except (EOFError, BrokenPipeError, OSError):
                pass
        for process in self.workers:
            process.join(timeout=5)
            if process.is_alive():
                process.terminate()
                process.join(timeout=2)
        for conn in self.conns:
            conn.close()

    def run_result(self):
        return {
            "algorithm": self.args.algorithm,
            "save_root": self.save_root,
            "model_path": self.model_path,
            "data_path": self.data_path,
            "run_path": self.run_path,
            "last_model_path": self.last_model_path,
            "total_steps": self.total_steps,
            "total_episodes": self.total_episodes,
        }


def has_cli_arg(argv, name):
    return any(arg == name or arg.startswith(name + "=") for arg in argv)


def apply_algorithm_defaults(args, argv):
    bank_task = (
        validate_constraint_task(getattr(args, "constraint_task", None))
        if is_constraint_bank_algorithm(args.algorithm) else None)
    if is_angle_algorithm(args.algorithm) or bank_task == "angle":
        if not has_cli_arg(argv, "--angle_cover"):
            args.angle_cover = 60
        if not has_cli_arg(argv, "--r_cover"):
            args.r_cover = 0.30
    elif is_range_algorithm(args.algorithm) or bank_task == "range":
        if not has_cli_arg(argv, "--angle_cover"):
            args.angle_cover = 120
        if not has_cli_arg(argv, "--r_cover"):
            args.r_cover = 0.25
    if bank_task is not None and not has_cli_arg(argv, "--obstacle_num"):
        args.obstacle_num = 3 if bank_task == "cbf" else 0


def run_on_policy_training_from_args(
        args, argv=None, require_constraint_checkpoint=False):
    argv = [] if argv is None else argv
    apply_algorithm_defaults(args, argv)
    if (require_constraint_checkpoint
            and is_aaai_constraint_algorithm(args.algorithm)
            and not is_constraint_bank_algorithm(args.algorithm)):
        if not args.load_old_model or not args.load_path:
            raise ValueError(
                "{} requires --load_old_model true and --load_path <{}_aaai model dir>"
                .format(args.algorithm, algorithm_family(args.algorithm)))
        checkpoint_filename = checkpoint_filename_for_algorithm(args.algorithm)
        if not os.path.exists(os.path.join(args.load_path, checkpoint_filename)):
            raise FileNotFoundError(
                "Cannot find {} under {}".format(
                    checkpoint_filename, args.load_path))

    if not isinstance(args.device, torch.device):
        args.device = torch.device(args.device)
    set_torch_threads(args.torch_threads)
    configure_reproducibility(args)
    trainer = MAPPOTrainer(args)
    return trainer.run()


run_mappo_training_from_args = run_on_policy_training_from_args


def make_stage_args(base_args, algorithm, max_train_steps, obstacle_num, load_path=None):
    args = copy.deepcopy(base_args)
    args.algorithm = algorithm
    args.max_train_steps = max_train_steps
    args.obstacle_num = obstacle_num
    args.load_old_model = load_path is not None
    args.load_path = load_path if load_path is not None else getattr(args, "load_path", "")
    if is_angle_algorithm(algorithm):
        args.angle_cover = 60
        args.r_cover = 0.30
    elif is_range_algorithm(algorithm):
        args.angle_cover = 120
        args.r_cover = 0.25
    return args


def stage_specs(method, family="MAPPO"):
    if family not in POLICY_CLASSES:
        raise ValueError("Unknown on-policy algorithm family: {}".format(family))
    if method == "baseline":
        return (
            ("base", family, 0),
            ("angle", family + "_angle", 0),
            ("range", family + "_range", 0),
            ("cbf", family + "_cbf", 3),
        )
    if method == "ours":
        return (
            ("base", family + "_aaai", 0),
            ("angle", family + "_aaai_angle", 0),
            ("range", family + "_aaai_range", 0),
            ("cbf", family + "_aaai_cbf", 3),
        )
    raise ValueError("Unknown curriculum method: {}".format(method))


def constraint_bank_stage_specs(family="MAPPO"):
    """Return the full positive-transfer curriculum for a bank experiment."""
    if family not in POLICY_CLASSES:
        raise ValueError("Unknown on-policy algorithm family: {}".format(family))
    return (
        ("base", family + "_aaai", 0, None),
        ("angle", family + "_aaai_bank", 0, "angle"),
        ("range", family + "_aaai_bank", 0, "range"),
        ("cbf", family + "_aaai_bank", 3, "cbf"),
    )


def collect_stage_points(method, phase, result, stage_offset):
    summary_path = os.path.join(result["data_path"], "evaluation_summary.csv")
    if not os.path.exists(summary_path):
        raise FileNotFoundError(
            "Missing on-policy evaluation summary: {}".format(summary_path))
    points = []
    with open(summary_path, newline="") as file_obj:
        for row in csv.DictReader(file_obj):
            local_step = int(row["step"])
            points.append({
                "method": method,
                "phase": phase,
                "algorithm": result["algorithm"],
                "global_step": stage_offset + local_step,
                "local_step": local_step,
                "reward": float(row["reward"]),
                "coverage": float(row["coverage"]),
                "collision": float(row["collision"]),
                "obstacle_collision": float(row["obstacle_collision"]),
                "agent_collision": float(row["agent_collision"]),
                "speed_violation": float(row["speed_violation"]),
                "linear_speed_violation": float(row.get("linear_speed_violation", 0.0)),
                "angular_speed_violation": float(row.get("angular_speed_violation", 0.0)),
                "out_range": float(row["out_range"]),
                "done_steps": float(row["done_steps"]),
                "run_dir": result["save_root"],
            })
    return points


def write_curriculum_curve(method, output_root, stage_results, points):
    fields = [
        "method", "phase", "algorithm", "global_step", "local_step", "reward", "coverage",
        "collision", "obstacle_collision", "agent_collision", "speed_violation",
        "linear_speed_violation", "angular_speed_violation",
        "out_range", "done_steps", "run_dir",
    ]
    curve_path = os.path.join(output_root, "{}_curve.csv".format(method))
    with open(curve_path, "w", newline="") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=fields)
        writer.writeheader()
        writer.writerows(points)

    manifest_path = os.path.join(output_root, "manifest.csv")
    with open(manifest_path, "w", newline="") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=[
            "method", "phase", "algorithm", "run_dir", "data_path", "model_path",
            "last_model_path", "total_steps", "total_episodes",
        ])
        writer.writeheader()
        for item in stage_results:
            result = item["result"]
            writer.writerow({
                "method": method,
                "phase": item["phase"],
                "algorithm": result["algorithm"],
                "run_dir": result["save_root"],
                "data_path": result["data_path"],
                "model_path": result["model_path"],
                "last_model_path": result["last_model_path"],
                "total_steps": result["total_steps"],
                "total_episodes": result["total_episodes"],
            })

    print("{} curriculum curve saved to {}".format(method, output_root))
    return output_root


def run_on_policy_curriculum(base_args, method, argv):
    if not has_cli_arg(argv, "--actor_output_gain"):
        base_args.actor_output_gain = 0.01

    family = algorithm_family(base_args.algorithm)
    use_constraint_bank = (
        method == "ours" and is_constraint_bank_algorithm(base_args.algorithm))
    stage_results = []
    all_points = []
    stage_offset = 0
    aaai_base_path = None
    constraint_steps = int(base_args.constraint_train_steps)
    time_now = time.strftime('%m%d_%H%M%S')
    if method == "baseline":
        run_name = family + "_curriculum"
    elif use_constraint_bank:
        run_name = family + "_aaai_bank_curriculum"
    else:
        run_name = family + "_aaai_curriculum"
    output_root = "./results/{}/{}_FS-tar_{}".format(base_args.env_name, run_name, time_now)
    os.makedirs(os.path.join(output_root, "stages"), exist_ok=True)
    os.makedirs(os.path.join(output_root, "runs", method), exist_ok=True)
    constraint_bank_path = os.path.abspath(
        os.path.join(output_root, "constraint_bank.pth"))

    if use_constraint_bank:
        stages = constraint_bank_stage_specs(family)
    else:
        stages = tuple(
            (phase, algorithm, obstacle_num, None)
            for phase, algorithm, obstacle_num in stage_specs(
                method, family=family))

    for stage_index, (phase, algorithm, obstacle_num, constraint_task) in enumerate(
            stages, start=1):
        max_steps = int(base_args.max_train_steps if phase == "base" else constraint_steps)
        load_path = None
        if method == "ours" and phase != "base" and not use_constraint_bank:
            load_path = aaai_base_path
        elif use_constraint_bank and constraint_task == "angle":
            # The first bank slot creates the bank from the freshly trained main.
            # Later slots reopen that bank and recover the same correction template.
            load_path = aaai_base_path
        args = make_stage_args(base_args, algorithm, max_steps, obstacle_num, load_path=load_path)
        if use_constraint_bank and constraint_task is not None:
            args.constraint_task = constraint_task
            args.constraint_bank_path = constraint_bank_path
            args.constraint_bank_mode = "train"
            args.overwrite_constraint_slot = False
        args.curriculum_output_root = output_root
        args.curriculum_method = method
        args.curriculum_phase = phase
        args.curriculum_stage_index = stage_index
        args.curriculum_step_offset = stage_offset

        print("\n===== {} {} ({}) =====".format(method, phase, algorithm))
        result = run_on_policy_training_from_args(
            args,
            argv=[],
            require_constraint_checkpoint=(
                method == "ours" and phase != "base" and not use_constraint_bank),
        )
        if method == "ours" and phase == "base":
            aaai_base_path = result["last_model_path"]
            checkpoint_filename = checkpoint_filename_for_algorithm(algorithm)
            if (not aaai_base_path or not os.path.exists(
                    os.path.join(aaai_base_path, checkpoint_filename))):
                raise FileNotFoundError(
                    "Cannot find final {}_aaai checkpoint for ours curriculum"
                    .format(family))

        stage_results.append({"phase": phase, "result": result})
        all_points.extend(collect_stage_points(
            method, phase, result, stage_offset))
        stage_offset += int(result["total_steps"])

    result_root = write_curriculum_curve(
        method, output_root, stage_results, all_points)
    if use_constraint_bank:
        print("constraint bank saved to {}".format(constraint_bank_path))
    return result_root


run_mappo_curriculum = run_on_policy_curriculum


def get_on_policy_config():
    parser = get_config()
    parser.set_defaults(gamma=0.99)
    group = parser.add_argument_group("on-policy reproducibility")
    group.add_argument("--seed", type=int, default=None,
                       help="Optional seed for paired deterministic MAPPO/SPO runs")
    group.add_argument("--deterministic_torch", type=str2bool, default=False,
                       help="Use deterministic torch operations; requires --seed")
    return parser


get_mappo_config = get_on_policy_config


def run_on_policy_training(
        default_algorithm,
        allowed_algorithms,
        require_constraint_checkpoint=False,
        curriculum_method=None,
        always_curriculum=False,
):
    parser = get_on_policy_config()
    args = parser.parse_args()
    argv = sys.argv[1:]
    if args.algorithm == "MATD3_aaai":
        args.algorithm = default_algorithm

    if curriculum_method is not None and (
            always_curriculum or not has_cli_arg(argv, "--algorithm")):
        if not has_cli_arg(argv, "--algorithm"):
            args.algorithm = default_algorithm
        if args.algorithm not in allowed_algorithms:
            raise ValueError(
                "Unsupported curriculum root {}. Allowed: {}".format(
                    args.algorithm, ", ".join(allowed_algorithms)))
        run_on_policy_curriculum(args, curriculum_method, argv)
        return

    if args.algorithm not in allowed_algorithms:
        raise ValueError("Unsupported algorithm {} for this entrypoint. Allowed: {}".format(
            args.algorithm, ", ".join(allowed_algorithms)))
    run_on_policy_training_from_args(
        args,
        argv=argv,
        require_constraint_checkpoint=require_constraint_checkpoint,
    )


def run_mappo_training(
        default_algorithm,
        allowed_algorithms,
        require_constraint_checkpoint=False,
        curriculum_method=None,
):
    return run_on_policy_training(
        default_algorithm=default_algorithm,
        allowed_algorithms=allowed_algorithms,
        require_constraint_checkpoint=require_constraint_checkpoint,
        curriculum_method=curriculum_method,
    )


OnPolicyTrainer = MAPPOTrainer
