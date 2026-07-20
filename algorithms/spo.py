import torch

from algorithms.mappo import MAPPO


class SPO(MAPPO):
    """Simple Policy Optimization using the shared MAPPO implementation."""

    algorithm_name = "SPO"
    checkpoint_filename = "spo.pth"

    def __init__(self, args):
        epsilon = float(getattr(args, "spo_epsilon", 0.2))
        if epsilon <= 0.0:
            raise ValueError("spo_epsilon must be greater than zero")
        super().__init__(args)

    @property
    def policy_epsilon(self):
        return self.args.spo_epsilon

    @staticmethod
    def _policy_surrogate_loss(
            new_logprobs, old_logprobs, advantages, epsilon):
        if new_logprobs.ndim != 2 or old_logprobs.shape != new_logprobs.shape:
            raise ValueError(
                "Per-agent SPO log probabilities must both have shape [batch, agents]; "
                "got new={} old={}".format(
                    tuple(new_logprobs.shape), tuple(old_logprobs.shape))
            )
        if advantages.ndim != 1 or advantages.shape[0] != new_logprobs.shape[0]:
            raise ValueError(
                "Team advantages must have shape [batch]; got {} for log probabilities {}"
                .format(tuple(advantages.shape), tuple(new_logprobs.shape))
            )
        if epsilon <= 0.0:
            raise ValueError("SPO epsilon must be greater than zero")

        log_ratio = new_logprobs - old_logprobs
        ratio = log_ratio.exp()
        advantages = advantages.unsqueeze(-1)
        objective = (
            ratio * advantages
            - advantages.abs() * torch.square(ratio - 1.0) / (2.0 * epsilon)
        )
        return -objective.mean(), log_ratio, ratio
