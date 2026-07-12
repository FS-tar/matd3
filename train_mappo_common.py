import copy
import multiprocessing as mp
import os
import sys
import time
import traceback

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from algorithms.mappo import MAPPO
from configs import get_config
from envs.make_env import make_env


def set_torch_threads(num_threads):
    if num_threads and num_threads > 0:
        torch.set_num_threads(num_threads)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass


def is_aaai_constraint_algorithm(algorithm):
    algorithm = str(algorithm)
    return algorithm.startswith("MAPPO_aaai_") and algorithm.endswith((
        "_cbf", "_speed", "_angle", "_speed_head", "_angle_head"))


def is_angle_algorithm(algorithm):
    return str(algorithm).endswith(("_angle", "_angle_head"))


def rollout_worker(worker_id, args, conn):
    env = None
    try:
        set_torch_threads(args.worker_torch_threads)
        worker_args = copy.deepcopy(args)
        worker_args.device = torch.device("cpu")
        np.random.seed((os.getpid() + worker_id * 104729) % (2 ** 32 - 1))
        torch.manual_seed((os.getpid() + worker_id * 15485863) % (2 ** 31 - 1))

        env = make_env(worker_args)
        policy = MAPPO(worker_args)
        obs_n, obs_new_n = env.reset()
        episode_steps = 0

        while True:
            message = conn.recv()
            command = message.get("cmd")
            if command == "close":
                break
            if command != "rollout":
                raise ValueError("Unknown MAPPO worker command: {}".format(command))

            policy.load_state_dict(message["policy_state"])
            rollout = {
                "obs": [],
                "obs_new": [],
                "actions": [],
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
                action_n, logprob, value = policy.act(obs_n, obs_new_n, deterministic=False)
                _, obs_next_n, obs_next_new_n, r_n, done_n, _ = env.step([a.copy() for a in action_n])

                episode_steps += 1
                env_done = all(done_n)
                timeout = (episode_steps >= worker_args.episode_limit) and not env_done
                done = env_done or timeout
                rollout["obs"].append(np.asarray(obs_n, dtype=np.float32))
                rollout["obs_new"].append(np.asarray(obs_new_n, dtype=np.float32))
                rollout["actions"].append(np.asarray(action_n, dtype=np.float32))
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

        self.policy = MAPPO(self.args)
        if is_aaai_constraint_algorithm(self.args.algorithm):
            self.policy.load_aaai_backbone(self.args.load_path)
            print("load MAPPO_aaai base/head success")
        elif self.args.load_old_model:
            self.policy.load_model(self.args.load_path)
            print("load trained MAPPO model success")

        self.total_steps = 0
        self.total_episodes = 0
        self.rewards, self.coverage, self.collision, self.done_steps, self.outRange = [], [], [], [], []
        self.model_path, self.data_path, self.run_path = None, None, None
        self.writer = None
        self.workers = []
        self.conns = []
        self.ctx = mp.get_context("spawn")

    @staticmethod
    def _action_dim(action_space):
        if hasattr(action_space, "shape") and action_space.shape:
            return int(action_space.shape[0])
        return int(action_space.n)

    def run(self):
        self.create_dir()
        set_torch_threads(self.args.torch_threads)
        try:
            self.start_workers()
            next_eval_step = self.args.eval_freq_steps
            next_save_step = self.args.save_model_freq_steps

            while self.total_steps < self.args.max_train_steps:
                rollouts = self.collect_rollouts()
                batch = self.prepare_batch(rollouts)
                metrics = self.policy.update(batch)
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
                    self.writer.add_scalar("MAPPO/policy_loss", metrics["policy_loss"], self.total_steps)
                    self.writer.add_scalar("MAPPO/value_loss", metrics["value_loss"], self.total_steps)
                    self.writer.add_scalar("MAPPO/entropy", metrics["entropy"], self.total_steps)
                    self.writer.add_scalar("MAPPO/approx_kl", metrics["approx_kl"], self.total_steps)
                    self.writer.add_scalar("MAPPO/clip_fraction", metrics["clip_fraction"], self.total_steps)
                    self.writer.add_scalar("MAPPO/explained_variance", metrics["explained_variance"], self.total_steps)
        except KeyboardInterrupt:
            print("\nProgram interrupted by user (KeyboardInterrupt).")
        except Exception as exc:
            print(f"An error occurred: {exc}")
            raise
        finally:
            self.close_workers()
            self.save_record_data()
            self.env.close()
            self.env_evaluate.close()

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
                raise RuntimeError("MAPPO worker {} failed:\n{}".format(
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
            "obs_new": np.concatenate([rollout["obs_new"] for rollout in rollouts], axis=0),
            "actions": np.concatenate([rollout["actions"] for rollout in rollouts], axis=0),
            "logprobs": np.concatenate([rollout["logprobs"] for rollout in rollouts], axis=0),
            "values": values.reshape(-1),
            "advantages": advantages.reshape(-1),
            "returns": returns.reshape(-1),
        }
        return batch

    def evaluate_policy(self):
        for _ in range(self.args.evaluate_nums):
            obs_n, obs_new_n = self.env_evaluate.reset()
            rew, col, out = 0, 0, 0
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
                if all(done_n) or (step == self.args.episode_limit - 1):
                    self.rewards.append(rew / (step + 1))
                    self.coverage.append(self.env_evaluate.world.coverage_rate)
                    self.collision.append(col / (step + 1))
                    self.outRange.append(out / (step + 1))
                    self.done_steps.append((step + 1) if self.env_evaluate.world.coverage_rate == 1.0
                                           else self.args.episode_limit)
                    break

        print_freq = self.args.evaluate_nums
        output = format("Steps: %.2fM, Episodes: %d, Rew: %.2f, Cov:%.2f, Col:%.3f, Out: %.3f, States: %d"
                        % (self.total_steps / 1e6, self.total_episodes,
                           float(np.mean(self.rewards[-print_freq:])),
                           float(np.mean(self.coverage[-print_freq:])),
                           float(np.mean(self.collision[-print_freq:])),
                           float(np.mean(self.outRange[-print_freq:])),
                           float(np.mean(self.done_steps[-print_freq:])),
                           ))
        print(output)
        with open(self.data_path + '/log.txt', 'a') as f:
            f.write(output + '\n')

        if self.writer is None:
            self.writer = SummaryWriter(log_dir=self.run_path)
        tags = ["Mean Reward", "Mean Coverage Rate", "Mean Collision Rate", "Mean Out Range Rate", "Mean done steps"]
        self.writer.add_scalar(tags[0], np.mean(self.rewards[-print_freq:]), self.total_steps)
        self.writer.add_scalar(tags[1], np.mean(self.coverage[-print_freq:]), self.total_steps)
        self.writer.add_scalar(tags[2], np.mean(self.collision[-print_freq:]), self.total_steps)
        self.writer.add_scalar(tags[3], np.mean(self.outRange[-print_freq:]), self.total_steps)
        self.writer.add_scalar(tags[4], np.mean(self.done_steps[-print_freq:]), self.total_steps)

    def create_dir(self):
        time_now = time.strftime('%m%d_%H%M%S')
        save_root = "./results/{}/{}_FS-tar_{}".format(self.env_name, self.args.algorithm, time_now)
        os.makedirs(save_root, exist_ok=True)
        self.model_path = save_root + "/model"
        self.data_path = save_root + "/data_train"
        self.run_path = save_root + "/runs"
        os.makedirs(self.model_path, exist_ok=True)
        os.makedirs(self.data_path, exist_ok=True)
        os.makedirs(self.run_path, exist_ok=True)

    def save_model(self):
        time_now = time.strftime('%m%d_%H%M%S')
        save_path = os.path.join(self.model_path, "steps_{:07d}_{}".format(self.total_steps, time_now))
        os.makedirs(save_path, exist_ok=True)
        self.policy.save_model(save_path)
        print('=time:{} steps:{} episode:{} save'.format(time_now, self.total_steps, self.total_episodes))

    def save_record_data(self):
        if self.data_path is None:
            return
        names = ["reward.csv", "coverage.csv", "collision.csv", "outRange.csv", "done_steps.csv"]
        datas = [self.rewards, self.coverage, self.collision, self.outRange, self.done_steps]
        for name, data in zip(names, datas):
            np.savetxt(self.data_path + "/" + name, data)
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


def run_mappo_training(default_algorithm, allowed_algorithms, require_constraint_checkpoint=False):
    parser = get_config()
    args = parser.parse_args()
    if args.algorithm == "MATD3_aaai":
        args.algorithm = default_algorithm
    if args.algorithm not in allowed_algorithms:
        raise ValueError("Unsupported algorithm {} for this entrypoint. Allowed: {}".format(
            args.algorithm, ", ".join(allowed_algorithms)))
    argv = sys.argv[1:]
    if is_angle_algorithm(args.algorithm):
        if "--angle_cover" not in argv:
            args.angle_cover = 100
        if "--r_cover" not in argv:
            args.r_cover = 0.25
    if require_constraint_checkpoint and is_aaai_constraint_algorithm(args.algorithm):
        if not args.load_old_model or not args.load_path:
            raise ValueError("{} requires --load_old_model true and --load_path <MAPPO_aaai model dir>".format(
                args.algorithm))
        if not os.path.exists(os.path.join(args.load_path, "mappo.pth")):
            raise FileNotFoundError("Cannot find mappo.pth under {}".format(args.load_path))

    if not isinstance(args.device, torch.device):
        args.device = torch.device(args.device)
    trainer = MAPPOTrainer(args)
    trainer.run()
