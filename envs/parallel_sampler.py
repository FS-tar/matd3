import multiprocessing as mp
import os
import queue
import traceback

import numpy as np
import torch

from algorithms.networks import Actor, ActorBase, ActorHead, ActorMiddle
from envs.make_env import make_env


def _set_torch_threads(num_threads):
    if num_threads and num_threads > 0:
        torch.set_num_threads(num_threads)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass


def _cpu_state_dict(module):
    return {key: value.detach().cpu() for key, value in module.state_dict().items()}


def build_policy_state(agent_n):
    policy_state = []
    for agent in agent_n:
        state = {}
        if hasattr(agent, "actor"):
            state["actor"] = _cpu_state_dict(agent.actor)
        if hasattr(agent, "base"):
            state["base"] = _cpu_state_dict(agent.base)
        if hasattr(agent, "middle"):
            state["middle"] = _cpu_state_dict(agent.middle)
        if hasattr(agent, "head"):
            state["head"] = _cpu_state_dict(agent.head)
        policy_state.append(state)
    return policy_state


class WorkerPolicy:
    def __init__(self, args):
        self.args = args
        self.device = torch.device("cpu")
        self.algorithm = args.algorithm
        self.max_action = args.max_action
        self.action_dim_n = args.action_dim_n
        self.modules = []

        args.device = self.device
        for agent_id in range(args.N):
            if self.algorithm in ("MADDPG", "MATD3"):
                actor = Actor(args, agent_id).to(self.device)
                actor.eval()
                self.modules.append({"actor": actor})
            elif self.algorithm == "MATD3_aaai":
                base = ActorBase(args, agent_id).to(self.device)
                head = ActorHead(args, agent_id).to(self.device)
                base.eval()
                head.eval()
                self.modules.append({"base": base, "head": head})
            else:
                base = ActorBase(args, agent_id).to(self.device)
                middle = ActorMiddle(args, agent_id).to(self.device)
                head = ActorHead(args, agent_id).to(self.device)
                base.eval()
                middle.eval()
                head.eval()
                self.modules.append({"base": base, "middle": middle, "head": head})

    def load_state(self, policy_state):
        for modules, state in zip(self.modules, policy_state):
            for name, module_state in state.items():
                if name in modules:
                    modules[name].load_state_dict(module_state)

    def choose_actions(self, obs_n, obs_new_n, noise_std):
        actions = []
        with torch.no_grad():
            for agent_id, modules in enumerate(self.modules):
                obs = torch.tensor(obs_n[agent_id], dtype=torch.float, device=self.device).unsqueeze(0)
                if "actor" in modules:
                    action = modules["actor"](obs)
                elif "middle" in modules:
                    obs_new = torch.tensor(obs_new_n[agent_id], dtype=torch.float, device=self.device).unsqueeze(0)
                    features = modules["base"](obs)
                    features = modules["middle"](features, obs_new)
                    action = modules["head"](features)
                else:
                    features = modules["base"](obs)
                    action = modules["head"](features)

                action = action.cpu().numpy().flatten()
                if noise_std > 0:
                    action = action + np.random.normal(0, noise_std, size=self.action_dim_n[agent_id])
                actions.append(np.clip(action, -self.max_action, self.max_action))
        return actions


def _drain_control_queue(control_queue, policy, noise_std):
    while True:
        try:
            message = control_queue.get_nowait()
        except queue.Empty:
            return noise_std

        if message["cmd"] == "policy":
            policy.load_state(message["policy_state"])
            noise_std = message["noise_std"]
        elif message["cmd"] == "close":
            raise KeyboardInterrupt


def _put_chunk(sample_queue, stop_event, message):
    while not stop_event.is_set():
        try:
            sample_queue.put(message, timeout=0.1)
            return
        except queue.Full:
            continue


def sampler_worker(worker_id, args, initial_policy_state, initial_noise_std,
                   sample_queue, control_queue, stop_event):
    env = None
    try:
        _set_torch_threads(args.worker_torch_threads)
        np.random.seed((os.getpid() + worker_id * 7919) % (2 ** 32 - 1))

        env = make_env(args)
        policy = WorkerPolicy(args)
        policy.load_state(initial_policy_state)
        noise_std = initial_noise_std

        obs_n, obs_new_n = env.reset()
        episode_steps = 0
        chunk = []
        finished_episodes = 0

        while not stop_event.is_set():
            noise_std = _drain_control_queue(control_queue, policy, noise_std)
            action_n = policy.choose_actions(obs_n, obs_new_n, noise_std)
            action_n, obs_next_n, obs_next_new_n, r_n, done_n, _ = env.step(action_n)
            chunk.append((obs_n, obs_new_n, action_n, r_n, obs_next_n, obs_next_new_n, done_n))

            episode_steps += 1
            episode_finished = all(done_n) or episode_steps >= args.episode_limit
            if episode_finished:
                finished_episodes += 1
                obs_n, obs_new_n = env.reset()
                episode_steps = 0
            else:
                obs_n, obs_new_n = obs_next_n, obs_next_new_n

            if len(chunk) >= args.sampler_chunk_size:
                _put_chunk(sample_queue, stop_event, {
                    "type": "chunk",
                    "worker_id": worker_id,
                    "transitions": chunk,
                    "episodes": finished_episodes,
                })
                chunk = []
                finished_episodes = 0

        if chunk:
            _put_chunk(sample_queue, stop_event, {
                "type": "chunk",
                "worker_id": worker_id,
                "transitions": chunk,
                "episodes": finished_episodes,
            })
    except KeyboardInterrupt:
        pass
    except BaseException:
        _put_chunk(sample_queue, stop_event, {
            "type": "error",
            "worker_id": worker_id,
            "traceback": traceback.format_exc(),
        })
    finally:
        if env is not None:
            env.close()


class AsyncParallelSampler:
    def __init__(self, args, worker_count, initial_policy_state, initial_noise_std):
        self.args = args
        self.worker_count = worker_count
        self.initial_policy_state = initial_policy_state
        self.initial_noise_std = initial_noise_std
        self.ctx = mp.get_context("spawn")
        self.sample_queue = self.ctx.Queue(maxsize=args.sampler_queue_size)
        self.control_queues = []
        self.processes = []
        self.stop_event = self.ctx.Event()

    def start(self):
        for worker_id in range(self.worker_count):
            control_queue = self.ctx.Queue(maxsize=2)
            process = self.ctx.Process(
                target=sampler_worker,
                args=(worker_id, self.args, self.initial_policy_state, self.initial_noise_std,
                      self.sample_queue, control_queue, self.stop_event),
                daemon=True,
            )
            process.start()
            self.control_queues.append(control_queue)
            self.processes.append(process)

    def get_chunk(self, timeout):
        message = self.sample_queue.get(timeout=timeout)
        if message.get("type") == "error":
            raise RuntimeError("Sampler worker {} failed:\n{}".format(
                message.get("worker_id"), message.get("traceback")))
        return message

    def sync_policy(self, policy_state, noise_std):
        for control_queue in self.control_queues:
            while True:
                try:
                    control_queue.get_nowait()
                except queue.Empty:
                    break
            control_queue.put({"cmd": "policy", "policy_state": policy_state, "noise_std": noise_std})

    def close(self):
        self.stop_event.set()
        for control_queue in self.control_queues:
            try:
                control_queue.put_nowait({"cmd": "close"})
            except queue.Full:
                pass

        for process in self.processes:
            process.join(timeout=5)
            if process.is_alive():
                process.terminate()
                process.join(timeout=2)
