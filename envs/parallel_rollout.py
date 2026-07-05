import multiprocessing as mp
import os
import traceback

import numpy as np
import torch

from envs.make_env import make_env


def _set_worker_threads():
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


def rollout_worker(worker_id, args, conn):
    env = None
    try:
        _set_worker_threads()
        np.random.seed((os.getpid() + worker_id * 9973) % (2 ** 32 - 1))

        env = make_env(args)
        obs_n, obs_new_n = env.reset()
        episode_steps = 0
        conn.send({
            "type": "ready",
            "worker_id": worker_id,
            "obs_n": obs_n,
            "obs_new_n": obs_new_n,
        })

        while True:
            msg = conn.recv()
            command = msg.get("cmd")
            if command == "close":
                break
            if command != "step":
                raise ValueError("Unknown rollout worker command: {}".format(command))

            action_n = msg["actions"]
            action_n, obs_next_n, obs_next_new_n, r_n, done_n, _ = env.step(action_n)
            transition = (obs_n, obs_new_n, action_n, r_n, obs_next_n, obs_next_new_n, done_n)

            episode_steps += 1
            episode_finished = all(done_n) or episode_steps >= args.episode_limit
            if episode_finished:
                obs_n, obs_new_n = env.reset()
                episode_steps = 0
            else:
                obs_n, obs_new_n = obs_next_n, obs_next_new_n

            conn.send({
                "type": "step",
                "worker_id": worker_id,
                "transition": transition,
                "obs_n": obs_n,
                "obs_new_n": obs_new_n,
                "episode_finished": episode_finished,
            })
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


class ParallelRolloutWorkers:
    def __init__(self, args, num_workers):
        self.args = args
        self.num_workers = num_workers
        self.ctx = mp.get_context("spawn")
        self.processes = []
        self.parent_conns = []

    def start(self):
        for worker_id in range(self.num_workers):
            parent_conn, child_conn = self.ctx.Pipe()
            process = self.ctx.Process(
                target=rollout_worker,
                args=(worker_id, self.args, child_conn),
                daemon=True,
            )
            process.start()
            child_conn.close()
            self.parent_conns.append(parent_conn)
            self.processes.append(process)

        ready_messages = []
        for conn in self.parent_conns:
            ready_messages.append(self._recv(conn))
        return ready_messages

    def step(self, actions_by_worker):
        if len(actions_by_worker) != self.num_workers:
            raise ValueError("Expected {} action batches, got {}".format(
                self.num_workers, len(actions_by_worker)))

        for conn, actions in zip(self.parent_conns, actions_by_worker):
            conn.send({"cmd": "step", "actions": actions})

        return [self._recv(conn) for conn in self.parent_conns]

    def close(self):
        for conn in self.parent_conns:
            try:
                conn.send({"cmd": "close"})
            except (EOFError, BrokenPipeError, OSError):
                pass

        for process in self.processes:
            process.join(timeout=5)
            if process.is_alive():
                process.terminate()
                process.join(timeout=2)

        for conn in self.parent_conns:
            conn.close()

    def _recv(self, conn):
        try:
            msg = conn.recv()
        except EOFError as exc:
            raise RuntimeError("Rollout worker exited before sending a response") from exc
        if msg.get("type") == "error":
            raise RuntimeError("Rollout worker {} failed:\n{}".format(
                msg.get("worker_id"), msg.get("traceback")))
        return msg