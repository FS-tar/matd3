import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

from algorithms.constraint_bank import (
    CONSTRAINT_TASK_DIMS,
    CONSTRAINT_TASKS,
    constraint_task_one_hot,
    copy_to_cpu,
    validate_constraint_task,
)


LOG_STD_MIN = -5.0
LOG_STD_MAX = 2.0
EPS = 1e-6
POLICY_VERSION = 2
CONSTRAINT_ADAPTER_VERSION = 7
CONSTRAINT_BANK_ADAPTER_VERSION = 8
INITIAL_RATIO_TOLERANCE = 1e-3
CONSTRAINT_SUFFIXES = (
    "_cbf", "_speed", "_angle", "_range", "_speed_head", "_angle_head", "_bank")


def algorithm_family(algorithm):
    algorithm = str(algorithm)
    for family in ("MAPPO", "SPO"):
        if algorithm == family or algorithm.startswith(family + "_"):
            return family
    raise ValueError("Unsupported on-policy algorithm: {}".format(algorithm))


def has_constraint_layer(algorithm):
    return str(algorithm).endswith(CONSTRAINT_SUFFIXES)


def trains_constraint_head(algorithm):
    return str(algorithm).endswith(("_speed_head", "_angle_head"))


def is_constraint_bank_algorithm(algorithm):
    algorithm = str(algorithm)
    return algorithm.endswith("_aaai_bank")


def coverage_constraint_name(algorithm):
    """Return the coverage-profile constraint carried by an algorithm, if any."""
    algorithm = str(algorithm)
    if algorithm.endswith(("_angle", "_angle_head")):
        return "angle"
    if algorithm.endswith("_range"):
        return "range"
    return None


def is_aaai_algorithm(algorithm):
    algorithm = str(algorithm)
    family = algorithm_family(algorithm)
    return algorithm == family + "_aaai" or algorithm.startswith(family + "_aaai_")


def explained_variance(y_pred, y_true):
    y_true_var = np.var(y_true)
    if y_true_var < 1e-8:
        return 0.0
    return float(1.0 - np.var(y_true - y_pred) / y_true_var)


def orthogonal_init(layer, gain=1.0):
    if isinstance(layer, nn.Linear):
        nn.init.orthogonal_(layer.weight, gain=gain)
        nn.init.constant_(layer.bias, 0.0)


def mlp(input_dim, hidden_dim, output_dim, output_gain=1.0):
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, output_dim),
    ).apply(lambda layer: orthogonal_init(layer, output_gain if isinstance(layer, nn.Linear) and layer.out_features == output_dim else 1.0))


class RunningMeanStd:
    def __init__(self, shape):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = 1e-4

    def update(self, x):
        x = np.asarray(x, dtype=np.float64)
        if x.size == 0:
            return
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = x.shape[0]
        self._update_from_moments(batch_mean, batch_var, batch_count)

    def normalize(self, x):
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -10.0, 10.0)

    def state_dict(self):
        return {
            "mean": self.mean.copy(),
            "var": self.var.copy(),
            "count": float(self.count),
        }

    def load_state_dict(self, state):
        self.mean = np.asarray(state["mean"], dtype=np.float64)
        self.var = np.asarray(state["var"], dtype=np.float64)
        self.count = float(state["count"])

    def _update_from_moments(self, batch_mean, batch_var, batch_count):
        delta = batch_mean - self.mean
        total_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / total_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m_2 = m_a + m_b + np.square(delta) * self.count * batch_count / total_count
        self.mean = new_mean
        self.var = m_2 / total_count
        self.count = total_count


class ValueNorm(RunningMeanStd):
    def __init__(self):
        super().__init__(())

    def normalize_tensor(self, x):
        mean = torch.tensor(float(np.asarray(self.mean)), dtype=torch.float, device=x.device)
        std = torch.tensor(float(np.sqrt(np.asarray(self.var) + 1e-8)), dtype=torch.float, device=x.device)
        return torch.clamp((x - mean) / std, -10.0, 10.0)

    def denormalize_tensor(self, x):
        mean = torch.tensor(float(np.asarray(self.mean)), dtype=torch.float, device=x.device)
        std = torch.tensor(float(np.sqrt(np.asarray(self.var) + 1e-8)), dtype=torch.float, device=x.device)
        return x * std + mean


class MAPPOActor(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.algorithm = args.algorithm
        self.N = args.N
        self.obs_dim = args.obs_dim_n[0]
        self.obs_new_dim = args.obs_new_dim_n[0]
        self.action_dim = args.action_dim_n[0]
        self.hidden_dim = args.hidden_dim
        self.max_action = args.max_action
        self.actor_output_gain = getattr(args, "actor_output_gain", 0.1)
        self.use_bank = is_constraint_bank_algorithm(args.algorithm)
        self.constraint_task = (
            validate_constraint_task(getattr(args, "constraint_task", None))
            if self.use_bank else None)
        self.constraint_embedding_dim = int(
            getattr(args, "constraint_embedding_dim", 64))
        self.use_split = is_aaai_algorithm(args.algorithm)
        self.use_middle = self.use_split and has_constraint_layer(args.algorithm)
        self.use_constraint_obs = has_constraint_layer(args.algorithm)

        if self.use_split:
            self.base = nn.Sequential(
                nn.Linear(self.obs_dim + self.N, self.hidden_dim),
                nn.ReLU(),
                nn.Linear(self.hidden_dim, self.hidden_dim),
                nn.ReLU(),
            )
            if self.use_middle:
                if self.use_bank:
                    self.constraint_encoder = nn.Sequential(
                        nn.Linear(self.obs_new_dim, self.hidden_dim),
                        nn.ReLU(),
                        nn.Linear(self.hidden_dim, self.constraint_embedding_dim),
                        nn.ReLU(),
                    )
                    constraint_input_dim = (
                        self.constraint_embedding_dim + len(CONSTRAINT_TASKS))
                    self.register_buffer(
                        "constraint_task_one_hot",
                        torch.tensor(
                            constraint_task_one_hot(self.constraint_task),
                            dtype=torch.float32,
                        ),
                    )
                else:
                    constraint_input_dim = self.obs_new_dim
                # The constraint adapter predicts a signed residual around the
                # frozen main-policy mean.  It receives the target-task inputs plus
                # frozen main features and the bounded main action as guidance.
                self.middle = nn.Sequential(
                    nn.Linear(
                        self.obs_dim + self.N + constraint_input_dim
                        + self.hidden_dim + self.action_dim,
                        self.hidden_dim,
                    ),
                    nn.ReLU(),
                    nn.Linear(self.hidden_dim, self.hidden_dim),
                    nn.ReLU(),
                    nn.Linear(self.hidden_dim, self.action_dim),
                )
            self.head = nn.Linear(self.hidden_dim, self.action_dim)
            if not self.use_middle:
                # Plain MAPPO builds its actor through mlp(), which performs one
                # initialization pass before the common Actor-wide pass below.
                # Mirror that pass for the split main so an identical torch seed
                # produces exactly the same base/head weights and RNG state.
                self.base.apply(orthogonal_init)
                orthogonal_init(self.head, gain=self.actor_output_gain)
        else:
            input_dim = self.obs_dim + self.N
            if self.use_constraint_obs:
                input_dim += self.obs_new_dim
            self.actor = mlp(input_dim, self.hidden_dim, self.action_dim, output_gain=self.actor_output_gain)

        self.log_std = nn.Parameter(torch.zeros(self.action_dim))
        self.apply(orthogonal_init)
        if self.use_split:
            orthogonal_init(self.head, gain=self.actor_output_gain)
            if self.use_middle:
                # Preserve the existing initialization path, then force the final
                # residual output to zero so the initial policy is exactly the
                # frozen main policy.
                orthogonal_init(self.middle[-1], gain=self.actor_output_gain)
                self._initialize_residual_middle()
        else:
            actor_layers = [module for module in self.actor.modules() if isinstance(module, nn.Linear)]
            orthogonal_init(actor_layers[-1], gain=self.actor_output_gain)
        if self.use_middle:
            self.freeze_constraint_backbone()

    def _initialize_residual_middle(self):
        """Make the constraint residual an exact zero at initialization."""
        with torch.no_grad():
            self.middle[-1].weight.zero_()
            self.middle[-1].bias.zero_()

    def freeze_constraint_backbone(self):
        for param in self.base.parameters():
            param.requires_grad = False
        if not trains_constraint_head(self.algorithm):
            for param in self.head.parameters():
                param.requires_grad = False

    def forward(self, obs, obs_new, agent_id, main_obs=None):
        one_hot = F.one_hot(agent_id, num_classes=self.N).float()
        x = torch.cat([obs, one_hot], dim=-1)
        if self.use_split:
            main_x = torch.cat([
                obs if main_obs is None else main_obs,
                one_hot,
            ], dim=-1)
            features = self.base(main_x)
            if self.use_middle:
                mean, _ = self._constraint_outputs_from_features(x, features, obs_new)
            else:
                mean = self.head(features)
        else:
            if self.use_constraint_obs:
                x = torch.cat([x, obs_new], dim=-1)
            mean = self.actor(x)
        log_std = self.log_std.clamp(LOG_STD_MIN, LOG_STD_MAX).expand_as(mean)
        return mean, log_std

    def _constraint_outputs_from_features(self, actor_input, features, obs_new):
        main_mean = self.head(features)
        normalized_features = F.layer_norm(features, (self.hidden_dim,))
        bounded_main_action = torch.tanh(main_mean)
        if self.use_bank:
            embedding = self.constraint_encoder(obs_new)
            task_one_hot = self.constraint_task_one_hot.to(
                device=embedding.device, dtype=embedding.dtype)
            task_one_hot = task_one_hot.unsqueeze(0).expand(
                embedding.shape[0], -1)
            constraint_input = torch.cat(
                [embedding, task_one_hot], dim=-1)
        else:
            constraint_input = obs_new
        middle_input = torch.cat(
            [actor_input, constraint_input, normalized_features, bounded_main_action], dim=-1)
        correction = self.middle(middle_input)
        return main_mean + correction, main_mean

    def constraint_outputs(self, obs, obs_new, agent_id, main_obs=None):
        """Return the residual-composed mean and frozen main-policy mean."""
        if not self.use_middle:
            raise RuntimeError("constraint_outputs is only available for constraint actors")
        one_hot = F.one_hot(agent_id, num_classes=self.N).float()
        actor_input = torch.cat([obs, one_hot], dim=-1)
        main_input = torch.cat([
            obs if main_obs is None else main_obs,
            one_hot,
        ], dim=-1)
        features = self.base(main_input)
        return self._constraint_outputs_from_features(actor_input, features, obs_new)

    def constraint_correction(self, obs, obs_new, agent_id, main_obs=None):
        """Return the signed residual correction around the main-policy mean."""
        constraint_mean, main_mean = self.constraint_outputs(
            obs, obs_new, agent_id, main_obs=main_obs)
        return constraint_mean - main_mean


class MAPPOCritic(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.N = args.N
        self.obs_dim = args.obs_dim_n[0]
        self.obs_new_dim = args.obs_new_dim_n[0]
        input_dim = self.N * (self.obs_dim + self.obs_new_dim)
        self.net = mlp(input_dim, args.hidden_dim, 1)

    def forward(self, obs, obs_new):
        batch_size = obs.shape[0]
        if obs_new.shape[-1] > 0:
            x = torch.cat([obs.reshape(batch_size, -1), obs_new.reshape(batch_size, -1)], dim=-1)
        else:
            x = obs.reshape(batch_size, -1)
        return self.net(x).squeeze(-1)

    @property
    def output_layer(self):
        return self.net[-1]

    def update_popart(self, old_mean, old_std, new_mean, new_std):
        scale = old_std / new_std
        with torch.no_grad():
            self.output_layer.weight.mul_(scale)
            self.output_layer.bias.mul_(old_std).add_(old_mean).sub_(new_mean).div_(new_std)
        return float(scale)


class MAPPO:
    algorithm_name = "MAPPO"
    checkpoint_filename = "mappo.pth"

    def __init__(self, args):
        self.args = args
        self.N = args.N
        self.obs_dim = args.obs_dim_n[0]
        self.obs_new_dim = args.obs_new_dim_n[0]
        self.action_dim = args.action_dim_n[0]
        self.device = args.device
        if is_constraint_bank_algorithm(args.algorithm):
            task = validate_constraint_task(getattr(args, "constraint_task", None))
            expected_dim = CONSTRAINT_TASK_DIMS[task]
            if self.obs_new_dim != expected_dim:
                raise ValueError(
                    "{} bank input width mismatch: task {} requires {}, environment provides {}"
                    .format(self.algorithm_name, task, expected_dim, self.obs_new_dim))
        self.actor = MAPPOActor(args).to(self.device)
        self.critic = MAPPOCritic(args).to(self.device)
        if self.actor.use_middle:
            self._align_constraint_critic_with_baseline(args)
        self.minibatch_generator = None
        seed = getattr(args, "seed", None)
        if seed is not None:
            generator_device = self.device if self.device.type == "cuda" else torch.device("cpu")
            self.minibatch_generator = torch.Generator(device=generator_device)
            self.minibatch_generator.manual_seed(int(seed) + 2000003)
        if self.actor.use_middle:
            actor_network_params = [
                param for name, param in self.actor.named_parameters()
                if param.requires_grad and name != "log_std"
            ]
            self.actor_optimizer = torch.optim.Adam([
                {"params": actor_network_params, "lr": args.lr_a},
                {
                    "params": [self.actor.log_std],
                    "lr": getattr(args, "constraint_log_std_lr", 5e-5),
                },
            ], eps=1e-5)
        else:
            actor_params = [param for param in self.actor.parameters() if param.requires_grad]
            self.actor_optimizer = torch.optim.Adam(actor_params, lr=args.lr_a, eps=1e-5)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=args.lr_c, eps=1e-5)
        self.obs_rms = RunningMeanStd((self.obs_dim,))
        # Constraint policies need two coordinate systems: a target-task RMS for
        # their baseline-aligned trainable path and the frozen main-policy RMS for
        # base/head guidance.  Sharing one RMS made either path misaligned.
        self.main_obs_rms = (
            RunningMeanStd((self.obs_dim,)) if self.actor.use_middle else None)
        self.obs_new_rms = RunningMeanStd((self.obs_new_dim,)) if self.obs_new_dim > 0 else None
        self.value_rms = ValueNorm()

    @property
    def policy_epsilon(self):
        return self.args.clip_coef

    def _align_constraint_critic_with_baseline(self, args):
        """Recreate the same-seed baseline actor RNG path, then copy its critic."""
        seed = getattr(args, "seed", None)
        if seed is None:
            return
        reference_args = copy.copy(args)
        if is_constraint_bank_algorithm(args.algorithm):
            reference_args.algorithm = "{}_{}".format(
                algorithm_family(args.algorithm),
                validate_constraint_task(getattr(args, "constraint_task", None)),
            )
        else:
            reference_args.algorithm = str(args.algorithm).replace("_aaai", "", 1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed))
            MAPPOActor(reference_args)
            reference_critic = MAPPOCritic(reference_args)
        self.critic.load_state_dict(reference_critic.state_dict())

    def _coverage_constraint_profile(self):
        """Describe a coverage constraint checkpoint independently of tensor shapes."""
        constraint_name = coverage_constraint_name(self.args.algorithm)
        if constraint_name is None:
            return None
        r_cover = getattr(self.args, "r_cover", None)
        angle_cover = getattr(self.args, "angle_cover", None)
        return {
            "name": constraint_name,
            "schema": "coverage_profile_v1",
            "obs_new_dim": int(self.obs_new_dim),
            "r_cover": None if r_cover is None else float(r_cover),
            "angle_cover": None if angle_cover is None else float(angle_cover),
        }

    def _constraint_bank_profile(self):
        if not self.actor.use_bank:
            return None
        task = validate_constraint_task(getattr(self.args, "constraint_task", None))
        return {
            "schema": "constraint_bank_slot_v1",
            "task": task,
            "task_order": list(CONSTRAINT_TASKS),
            "one_hot": constraint_task_one_hot(task).tolist(),
            "obs_new_dim": int(self.obs_new_dim),
            "embedding_dim": int(self.actor.constraint_embedding_dim),
        }

    def _saved_constraint_obs_dim(self, state):
        """Read a saved constraint-observation width, including pre-metadata checkpoints."""
        saved_dim = state.get("constraint_obs_dim")
        if saved_dim is not None:
            return int(saved_dim)

        actor_state = state.get("actor")
        if not isinstance(actor_state, dict):
            return None
        if "middle.0.weight" in actor_state:
            middle_input_dim = int(actor_state["middle.0.weight"].shape[1])
            return middle_input_dim - (
                self.obs_dim + self.N + self.actor.hidden_dim + self.action_dim)
        if "actor.0.weight" in actor_state:
            actor_input_dim = int(actor_state["actor.0.weight"].shape[1])
            return actor_input_dim - (self.obs_dim + self.N)
        return None

    def _validate_constraint_checkpoint(self, state):
        if not has_constraint_layer(self.args.algorithm):
            return

        saved_dim = self._saved_constraint_obs_dim(state)
        if saved_dim is not None and saved_dim != self.obs_new_dim:
            raise ValueError(
                "{} constraint observation width mismatch: checkpoint uses {}, "
                "current task uses {}. This constraint checkpoint cannot be resumed."
                .format(self.algorithm_name, saved_dim, self.obs_new_dim))

        current_profile = self._coverage_constraint_profile()
        if current_profile is None:
            return
        saved_profile = state.get("constraint_profile")
        if not isinstance(saved_profile, dict):
            raise ValueError(
                "{} {} checkpoint is missing its coverage constraint profile. "
                "Legacy mixed angle checkpoints must be retrained from the main policy."
                .format(self.algorithm_name, current_profile["name"]))

        profile_keys = ("name", "schema", "obs_new_dim")
        if any(saved_profile.get(key) != current_profile[key] for key in profile_keys):
            raise ValueError(
                "{} coverage constraint profile is incompatible with the current {} task. "
                "Retrain this layer from the main policy."
                .format(self.algorithm_name, current_profile["name"]))
        for key in ("r_cover", "angle_cover"):
            saved_value = saved_profile.get(key)
            current_value = current_profile[key]
            if saved_value is None or current_value is None:
                if saved_value != current_value:
                    raise ValueError(
                        "{} coverage constraint profile is missing {}. "
                        "Retrain this layer from the main policy."
                        .format(self.algorithm_name, key))
            elif not np.isclose(float(saved_value), float(current_value)):
                raise ValueError(
                    "{} coverage constraint profile mismatch for {}: checkpoint={}, current={}. "
                    "Retrain this layer from the main policy."
                    .format(
                        self.algorithm_name, key, saved_value, current_value))

    def state_dict(self):
        state = {
            "policy_version": POLICY_VERSION,
            "constraint_adapter_version": (
                (CONSTRAINT_BANK_ADAPTER_VERSION
                 if self.actor.use_bank else CONSTRAINT_ADAPTER_VERSION)
                if self.actor.use_middle else None),
            "constraint_obs_dim": (
                int(self.obs_new_dim)
                if has_constraint_layer(self.args.algorithm) else None),
            "constraint_profile": self._coverage_constraint_profile(),
            "constraint_bank_profile": self._constraint_bank_profile(),
            "actor": copy.deepcopy(self.actor.state_dict()),
            "critic": copy.deepcopy(self.critic.state_dict()),
            "obs_rms": self.obs_rms.state_dict(),
            "main_obs_rms": (
                self.main_obs_rms.state_dict()
                if self.main_obs_rms is not None else None),
            "obs_new_rms": self.obs_new_rms.state_dict() if self.obs_new_rms is not None else None,
            "value_rms": self.value_rms.state_dict(),
        }
        return state

    def load_state_dict(self, state):
        version = state.get("policy_version")
        if version != POLICY_VERSION:
            raise ValueError(
                "Unsupported {} checkpoint policy version {}. Expected {}. "
                "Checkpoints created before the single-tanh fix must be retrained."
                .format(self.algorithm_name, version, POLICY_VERSION)
            )
        if self.actor.use_middle:
            adapter_version = state.get("constraint_adapter_version")
            expected_adapter_version = (
                CONSTRAINT_BANK_ADAPTER_VERSION
                if self.actor.use_bank else CONSTRAINT_ADAPTER_VERSION)
            if adapter_version != expected_adapter_version:
                raise ValueError(
                    "Unsupported {} constraint adapter version {}. Expected {}. "
                    "Checkpoints from another adapter architecture cannot be resumed as "
                    "residual main-action-guided constraint policies."
                    .format(
                        self.algorithm_name,
                        adapter_version,
                        expected_adapter_version,
                    )
                )
        if self.actor.use_bank:
            saved_profile = state.get("constraint_bank_profile")
            if saved_profile != self._constraint_bank_profile():
                raise ValueError(
                    "{} constraint bank slot profile mismatch: saved={} current={}"
                    .format(
                        self.algorithm_name,
                        saved_profile,
                        self._constraint_bank_profile(),
                    ))
        self._validate_constraint_checkpoint(state)
        self.actor.load_state_dict(state["actor"])
        self.critic.load_state_dict(state["critic"])
        self.obs_rms.load_state_dict(state["obs_rms"])
        if self.main_obs_rms is not None:
            if state.get("main_obs_rms") is None:
                raise ValueError(
                    "{} constraint checkpoint is missing frozen main_obs_rms."
                    .format(self.algorithm_name))
            self.main_obs_rms.load_state_dict(state["main_obs_rms"])
        if self.obs_new_rms is not None and state.get("obs_new_rms") is not None:
            self.obs_new_rms.load_state_dict(state["obs_new_rms"])
        if state.get("value_rms") is not None:
            self.value_rms.load_state_dict(state["value_rms"])

    def constraint_bank_base_state(self):
        if not self.actor.use_bank:
            raise RuntimeError("constraint_bank_base_state requires a bank policy")
        actor_state = self.actor.state_dict()
        base_actor = {
            key: copy_to_cpu(value)
            for key, value in actor_state.items()
            if key.startswith("base.") or key.startswith("head.")
        }
        return {
            "policy_version": POLICY_VERSION,
            "actor": base_actor,
            "main_obs_rms": copy_to_cpu(self.main_obs_rms.state_dict()),
            "obs_dim": int(self.obs_dim),
            "action_dim": int(self.action_dim),
            "agents": int(self.N),
            "hidden_dim": int(self.actor.hidden_dim),
            "max_action": float(self.args.max_action),
        }

    def load_constraint_bank_base_state(self, state):
        if not self.actor.use_bank:
            raise RuntimeError("load_constraint_bank_base_state requires a bank policy")
        if state.get("policy_version") != POLICY_VERSION:
            raise ValueError("constraint bank frozen base policy version mismatch")
        expected = {
            "obs_dim": int(self.obs_dim),
            "action_dim": int(self.action_dim),
            "agents": int(self.N),
            "hidden_dim": int(self.actor.hidden_dim),
        }
        for key, value in expected.items():
            if int(state.get(key, -1)) != value:
                raise ValueError(
                    "constraint bank frozen base {} mismatch: bank={} current={}"
                    .format(key, state.get(key), value))
        if not np.isclose(float(state.get("max_action", np.nan)), float(self.args.max_action)):
            raise ValueError(
                "constraint bank frozen base max_action mismatch: bank={} current={}"
                .format(state.get("max_action"), self.args.max_action))
        source = state.get("actor")
        if not isinstance(source, dict):
            raise ValueError("constraint bank frozen base is missing actor parameters")
        own_state = self.actor.state_dict()
        required = {
            key for key in own_state
            if key.startswith("base.") or key.startswith("head.")
        }
        if set(source) != required:
            raise ValueError(
                "constraint bank frozen base actor keys mismatch: missing={} unexpected={}"
                .format(sorted(required - set(source)), sorted(set(source) - required)))
        mismatched = [
            key for key in required if source[key].shape != own_state[key].shape
        ]
        if mismatched:
            raise ValueError(
                "constraint bank frozen base actor shapes mismatch: {}".format(
                    ", ".join(sorted(mismatched))))
        self.actor.load_state_dict(source, strict=False)
        main_obs_rms = state.get("main_obs_rms")
        if not isinstance(main_obs_rms, dict):
            raise ValueError("constraint bank frozen base is missing main_obs_rms")
        self.main_obs_rms.load_state_dict(main_obs_rms)

    def load_constraint_bank_template(self, bank):
        if not self.actor.use_bank:
            raise RuntimeError("load_constraint_bank_template requires a bank policy")
        self.load_constraint_bank_base_state(bank["base"])
        self.actor.middle.load_state_dict(bank["correction_init_state"])
        with torch.no_grad():
            self.actor.log_std.zero_()

    def constraint_bank_slot_state(self):
        if not self.actor.use_bank:
            raise RuntimeError("constraint_bank_slot_state requires a bank policy")
        task = validate_constraint_task(getattr(self.args, "constraint_task", None))
        return {
            "profile": copy.deepcopy(self._constraint_bank_profile()),
            "task": task,
            "encoder": copy_to_cpu(self.actor.constraint_encoder.state_dict()),
            "correction": copy_to_cpu(self.actor.middle.state_dict()),
            "log_std": copy_to_cpu(self.actor.log_std),
            "critic": copy_to_cpu(self.critic.state_dict()),
            "obs_rms": copy_to_cpu(self.obs_rms.state_dict()),
            "obs_new_rms": copy_to_cpu(self.obs_new_rms.state_dict()),
            "value_rms": copy_to_cpu(self.value_rms.state_dict()),
            "actor_optimizer": copy_to_cpu(self.actor_optimizer.state_dict()),
            "critic_optimizer": copy_to_cpu(self.critic_optimizer.state_dict()),
        }

    def load_constraint_bank_slot_state(self, state, load_optimizers=False):
        if not self.actor.use_bank:
            raise RuntimeError("load_constraint_bank_slot_state requires a bank policy")
        if not isinstance(state, dict):
            raise ValueError("constraint bank slot must be a dictionary")
        required = {
            "profile", "task", "encoder", "correction", "log_std", "critic",
            "obs_rms", "obs_new_rms", "value_rms",
        }
        if load_optimizers:
            required.update(("actor_optimizer", "critic_optimizer"))
        missing = sorted(required - set(state))
        if missing:
            raise ValueError(
                "constraint bank slot is missing fields: {}".format(
                    ", ".join(missing)))
        if state.get("profile") != self._constraint_bank_profile():
            raise ValueError(
                "constraint bank slot profile mismatch: saved={} current={}".format(
                    state.get("profile"), self._constraint_bank_profile()))
        if not isinstance(state["log_std"], torch.Tensor):
            raise ValueError("constraint bank slot log_std must be a tensor")
        try:
            self.actor.constraint_encoder.load_state_dict(state["encoder"])
            self.actor.middle.load_state_dict(state["correction"])
            with torch.no_grad():
                self.actor.log_std.copy_(
                    state["log_std"].to(self.actor.log_std.device))
            self.critic.load_state_dict(state["critic"])
            self.obs_rms.load_state_dict(state["obs_rms"])
            self.obs_new_rms.load_state_dict(state["obs_new_rms"])
            self.value_rms.load_state_dict(state["value_rms"])
            if load_optimizers:
                self.actor_optimizer.load_state_dict(state["actor_optimizer"])
                self.critic_optimizer.load_state_dict(state["critic_optimizer"])
        except (KeyError, RuntimeError, TypeError, ValueError) as exc:
            raise ValueError(
                "constraint bank slot tensor/state mismatch: {}".format(exc)) from exc

    def activate_constraint_bank_slot(self, bank, load_optimizers=False):
        if not self.actor.use_bank:
            raise RuntimeError("activate_constraint_bank_slot requires a bank policy")
        task = validate_constraint_task(getattr(self.args, "constraint_task", None))
        slots = bank.get("slots", {})
        if task not in slots:
            raise KeyError("constraint bank has no trained slot for {!r}".format(task))
        self.load_constraint_bank_base_state(bank["base"])
        self.load_constraint_bank_slot_state(
            slots[task], load_optimizers=load_optimizers)

    def save_model(self, save_path):
        torch.save(self.state_dict(), save_path + "/" + self.checkpoint_filename)

    def load_model(self, load_path):
        self.load_state_dict(torch.load(
            load_path + "/" + self.checkpoint_filename,
            map_location=self.device,
            weights_only=False,
        ))

    def load_aaai_backbone(self, load_path):
        state = torch.load(
            load_path + "/" + self.checkpoint_filename,
            map_location=self.device,
            weights_only=False,
        )
        version = state.get("policy_version")
        if version != POLICY_VERSION:
            raise ValueError(
                "Unsupported {}_aaai checkpoint policy version {}. Expected {}. "
                "Retrain {}_aaai before training constraint stages."
                .format(
                    self.algorithm_name,
                    version,
                    POLICY_VERSION,
                    self.algorithm_name,
                )
            )
        actor_state = state.get("actor")
        if not isinstance(actor_state, dict):
            raise ValueError(
                "{}_aaai base checkpoint is missing a valid actor state dictionary."
                .format(self.algorithm_name))
        if any(key.startswith("middle.") for key in actor_state):
            raise ValueError(
                "Constraint training requires a base {}_aaai checkpoint without a middle "
                "network; a constraint-stage checkpoint was provided instead."
                .format(self.algorithm_name)
            )
        own_state = self.actor.state_dict()
        required_actor_keys = {
            key for key in own_state
            if key == "log_std" or key.startswith("base.") or key.startswith("head.")
        }
        missing_actor_keys = sorted(required_actor_keys - set(actor_state))
        if missing_actor_keys:
            raise ValueError(
                "{}_aaai base checkpoint is missing required actor keys: {}"
                .format(self.algorithm_name, ", ".join(missing_actor_keys))
            )
        mismatched_actor_keys = sorted(
            key for key in required_actor_keys
            if own_state[key].shape != actor_state[key].shape
        )
        if mismatched_actor_keys:
            details = ", ".join(
                "{} source={} target={}".format(
                    key, tuple(actor_state[key].shape), tuple(own_state[key].shape))
                for key in mismatched_actor_keys
            )
            raise ValueError(
                "{}_aaai base checkpoint actor shape mismatch: {}"
                .format(self.algorithm_name, details))
        source_log_std = actor_state["log_std"].detach().float().cpu().clone()
        loadable_actor_state = {key: actor_state[key] for key in required_actor_keys}
        self.actor.load_state_dict(loadable_actor_state, strict=False)
        # Exploration scale is task-specific.  A converged main checkpoint can sit
        # above LOG_STD_MAX, where clamp() has zero gradient, so transferring it can
        # permanently lock constraint exploration at exp(LOG_STD_MAX).  Transfer the
        # deterministic mean network, but restart the constraint log_std at zero.
        with torch.no_grad():
            self.actor.log_std.zero_()
        if state.get("obs_rms") is None:
            raise ValueError(
                "{}_aaai base checkpoint is missing obs_rms."
                .format(self.algorithm_name))
        self.main_obs_rms.load_state_dict(state["obs_rms"])
        self._validate_main_critic_state(state)
        self.backbone_diagnostics = self._backbone_diagnostics()
        print(
            "Loaded {}_aaai backbone: head_singular_values={}, "
            "head_condition={:.6g}, source_log_std={}, "
            "constraint_log_std=[{:.6g}, {:.6g}] (mean={:.6g}), "
            "residual_output_weight_norm={:.6g}, critic_init=baseline_aligned"
            .format(
                self.algorithm_name,
                self.backbone_diagnostics["head_singular_values"],
                self.backbone_diagnostics["head_condition"],
                [float(value) for value in source_log_std.tolist()],
                self.backbone_diagnostics["log_std_min"],
                self.backbone_diagnostics["log_std_max"],
                self.backbone_diagnostics["log_std_mean"],
                self.backbone_diagnostics["residual_output_weight_norm"],
            )
        )

    def _backbone_diagnostics(self):
        with torch.no_grad():
            singular_values = torch.linalg.svdvals(self.actor.head.weight.detach().float()).cpu()
            smallest = float(singular_values.min().item())
            condition = float("inf") if smallest == 0.0 else float(
                singular_values.max().item() / smallest)
            log_std = self.actor.log_std.detach().float().cpu()
            residual_output_weight = self.actor.middle[-1].weight.detach().float().cpu()
        return {
            "head_singular_values": [float(value) for value in singular_values.tolist()],
            "head_condition": condition,
            "log_std_min": float(log_std.min().item()),
            "log_std_max": float(log_std.max().item()),
            "log_std_mean": float(log_std.mean().item()),
            "residual_output_weight_norm": float(residual_output_weight.norm().item()),
        }

    def _validate_main_critic_state(self, state):
        """Validate the source critic without overwriting the target-task critic."""
        source_state = state.get("critic")
        if not isinstance(source_state, dict):
            raise ValueError(
                "{}_aaai base checkpoint is missing a valid critic state dictionary."
                .format(self.algorithm_name))
        target_state = self.critic.state_dict()
        first_weight_key = "net.0.weight"
        missing_critic_keys = sorted(set(target_state) - set(source_state))
        unexpected_critic_keys = sorted(set(source_state) - set(target_state))
        if missing_critic_keys or unexpected_critic_keys:
            raise ValueError(
                "{}_aaai base checkpoint critic keys mismatch: missing={} unexpected={}"
                .format(
                    self.algorithm_name,
                    missing_critic_keys,
                    unexpected_critic_keys,
                )
            )
        for key, target in target_state.items():
            source = source_state[key]
            if target.shape == source.shape:
                continue
            if (key == first_weight_key and target.ndim == 2 and source.ndim == 2
                    and target.shape[0] == source.shape[0]
                    and target.shape[1] >= source.shape[1]):
                continue
            raise ValueError(
                "{}_aaai base checkpoint critic shape mismatch for {}: source={} target={}"
                .format(
                    self.algorithm_name,
                    key,
                    tuple(source.shape),
                    tuple(target.shape),
                )
            )
    def update_obs_rms(self, obs, obs_new):
        # obs_rms belongs to the trainable target path.  main_obs_rms is loaded
        # once from the main checkpoint and intentionally remains frozen.
        self.obs_rms.update(obs.reshape(-1, self.obs_dim))
        if self.obs_new_rms is not None:
            self.obs_new_rms.update(obs_new.reshape(-1, self.obs_new_dim))

    def _normalize_obs_np(self, obs, obs_new):
        obs_norm = self.obs_rms.normalize(obs)
        if self.obs_new_rms is not None:
            obs_new_norm = self.obs_new_rms.normalize(obs_new)
        else:
            obs_new_norm = obs_new
        return obs_norm.astype(np.float32), obs_new_norm.astype(np.float32)

    def normalize_obs(self, obs_n, obs_new_n):
        obs = np.asarray(obs_n, dtype=np.float32)
        obs_new = np.asarray(obs_new_n, dtype=np.float32)
        if obs_new.size == 0:
            obs_new = np.zeros((self.N, 0), dtype=np.float32)
        return self._normalize_obs_np(obs, obs_new)

    def normalize_main_obs(self, obs_n):
        obs = np.asarray(obs_n, dtype=np.float32)
        rms = self.main_obs_rms if self.main_obs_rms is not None else self.obs_rms
        return rms.normalize(obs).astype(np.float32)

    def act(self, obs_n, obs_new_n, deterministic=False):
        obs, obs_new = self.normalize_obs(obs_n, obs_new_n)
        main_obs = self.normalize_main_obs(obs_n)
        return self.act_normalized(
            obs, obs_new, deterministic=deterministic, main_obs=main_obs)

    def act_normalized(
            self, obs, obs_new, deterministic=False, return_raw_action=False,
            main_obs=None):
        obs_t = torch.tensor(obs, dtype=torch.float, device=self.device)
        obs_new_t = torch.tensor(obs_new, dtype=torch.float, device=self.device)
        main_obs_t = (
            obs_t if main_obs is None else
            torch.tensor(main_obs, dtype=torch.float, device=self.device))
        agent_id = torch.arange(self.N, dtype=torch.long, device=self.device)
        with torch.no_grad():
            mean, log_std = self.actor(
                obs_t, obs_new_t, agent_id, main_obs=main_obs_t)
            std = log_std.exp()
            dist = Normal(mean, std)
            if deterministic:
                raw_action = mean
                action = self.args.max_action * torch.tanh(raw_action)
            else:
                raw_action = dist.rsample()
                action = self.args.max_action * torch.tanh(raw_action)
            logprob = self._squashed_logprob(dist, raw_action, action).sum(dim=-1)
            value = self.critic(obs_t.unsqueeze(0), obs_new_t.unsqueeze(0)).squeeze(0)
            value = self.value_rms.denormalize_tensor(value)
        action_np = np.asarray(action.cpu().tolist(), dtype=np.float32)
        logprob_np = np.asarray(logprob.cpu().tolist(), dtype=np.float32)
        result = (action_np, logprob_np, float(value.cpu().item()))
        if return_raw_action:
            raw_action_np = np.asarray(raw_action.cpu().tolist(), dtype=np.float32)
            return action_np, raw_action_np, result[1], result[2]
        return result

    def evaluate_actions(
            self, obs, obs_new, actions, raw_actions=None, main_obs=None):
        batch_size = obs.shape[0]
        obs_flat = obs.reshape(batch_size * self.N, self.obs_dim)
        obs_new_flat = obs_new.reshape(batch_size * self.N, self.obs_new_dim)
        main_obs_flat = (
            obs_flat if main_obs is None else
            main_obs.reshape(batch_size * self.N, self.obs_dim))
        agent_id = torch.arange(self.N, dtype=torch.long, device=self.device).repeat(batch_size)
        mean, log_std = self.actor(
            obs_flat, obs_new_flat, agent_id, main_obs=main_obs_flat)
        std = log_std.exp()
        dist = Normal(mean, std)
        action_flat = actions.reshape(batch_size * self.N, self.action_dim)
        if raw_actions is None:
            raw_action = self._atanh(action_flat / self.args.max_action)
        else:
            raw_action = raw_actions.reshape(batch_size * self.N, self.action_dim)
        logprob = self._squashed_logprob(dist, raw_action, action_flat)
        logprob = logprob.sum(dim=-1).reshape(batch_size, self.N)
        entropy = dist.entropy().sum(dim=-1).reshape(batch_size, self.N)
        value = self.critic(obs, obs_new)
        return logprob, entropy, value

    @staticmethod
    def _policy_surrogate_loss(new_logprobs, old_logprobs, advantages, clip_coef):
        if new_logprobs.ndim != 2 or old_logprobs.shape != new_logprobs.shape:
            raise ValueError(
                "Per-agent PPO log probabilities must both have shape [batch, agents]; "
                "got new={} old={}".format(tuple(new_logprobs.shape), tuple(old_logprobs.shape))
            )
        if advantages.ndim != 1 or advantages.shape[0] != new_logprobs.shape[0]:
            raise ValueError(
                "Team advantages must have shape [batch]; got {} for log probabilities {}"
                .format(tuple(advantages.shape), tuple(new_logprobs.shape))
            )
        log_ratio = new_logprobs - old_logprobs
        ratio = log_ratio.exp()
        advantages = advantages.unsqueeze(-1)
        pg_loss_1 = -advantages * ratio
        pg_loss_2 = -advantages * torch.clamp(ratio, 1 - clip_coef, 1 + clip_coef)
        return torch.max(pg_loss_1, pg_loss_2).mean(), log_ratio, ratio

    # Backward-compatible public helper used by the existing MAPPO tests.
    _ppo_surrogate_loss = _policy_surrogate_loss

    def update(self, rollout):
        obs = rollout["obs"].astype(np.float32)
        main_obs = rollout.get("main_obs", rollout["obs"]).astype(np.float32)
        obs_new = rollout["obs_new"].astype(np.float32)
        raw_obs = rollout["raw_obs"].astype(np.float32)
        raw_obs_new = rollout["raw_obs_new"].astype(np.float32)
        actions = rollout["actions"].astype(np.float32)
        raw_actions = rollout["raw_actions"].astype(np.float32)
        old_logprobs = rollout["logprobs"].astype(np.float32)
        old_values = rollout["values"].astype(np.float32)
        returns = rollout["returns"].astype(np.float32)
        advantages = rollout["advantages"].astype(np.float32)

        expected_logprob_shape = (obs.shape[0], self.N)
        if old_logprobs.shape != expected_logprob_shape:
            raise ValueError(
                "{} rollout log probabilities must have shape {}; got {}"
                .format(
                    self.algorithm_name,
                    expected_logprob_shape,
                    old_logprobs.shape,
                )
            )

        self.update_value_rms(returns)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        obs_t = torch.tensor(obs, dtype=torch.float, device=self.device)
        main_obs_t = torch.tensor(main_obs, dtype=torch.float, device=self.device)
        obs_new_t = torch.tensor(obs_new, dtype=torch.float, device=self.device)
        actions_t = torch.tensor(actions, dtype=torch.float, device=self.device)
        raw_actions_t = torch.tensor(raw_actions, dtype=torch.float, device=self.device)
        old_logprobs_t = torch.tensor(old_logprobs, dtype=torch.float, device=self.device)
        old_values_t = torch.tensor(old_values, dtype=torch.float, device=self.device)
        returns_t = torch.tensor(returns, dtype=torch.float, device=self.device)
        normalized_returns_t = self.value_rms.normalize_tensor(returns_t)
        normalized_old_values_t = self.value_rms.normalize_tensor(old_values_t)
        advantages_t = torch.tensor(advantages, dtype=torch.float, device=self.device)

        batch_size = obs_t.shape[0]
        metrics = {
            "policy_loss": 0.0,
            "value_loss": 0.0,
            "entropy": 0.0,
            "approx_kl": 0.0,
            "clip_fraction": 0.0,
            "ratio_mean": 0.0,
            "ratio_std": 0.0,
            "explained_variance": 0.0,
            "initial_ratio_error": 0.0,
            "raw_mean_abs": 0.0,
            "raw_mean_max_abs": 0.0,
            "action_abs": float(np.mean(np.abs(actions))),
            "log_std": 0.0,
            "actor_grad_norm": 0.0,
            "critic_grad_norm": 0.0,
            "residual_output_norm": 0.0,
            "correction_l2_mean": 0.0,
            "correction_l2_max": 0.0,
        }
        update_count = 0

        with torch.no_grad():
            initial_logprob, _, _ = self.evaluate_actions(
                obs_t, obs_new_t, actions_t, raw_actions_t, main_obs=main_obs_t)
            initial_ratio = torch.exp(initial_logprob - old_logprobs_t)
            metrics["initial_ratio_error"] = float(torch.max(torch.abs(initial_ratio - 1.0)).cpu().item())
            if metrics["initial_ratio_error"] > INITIAL_RATIO_TOLERANCE:
                raise RuntimeError(
                    "{} rollout/update probability mismatch: max initial ratio error={:.6g}, "
                    "tolerance={:.6g}"
                    .format(
                        self.algorithm_name,
                        metrics["initial_ratio_error"],
                        INITIAL_RATIO_TOLERANCE,
                    )
                )
            raw_mean, log_std = self.actor_distribution(
                obs_t, obs_new_t, main_obs=main_obs_t)
            metrics["raw_mean_abs"] = float(raw_mean.abs().mean().cpu().item())
            metrics["raw_mean_max_abs"] = float(raw_mean.abs().max().cpu().item())
            metrics["log_std"] = float(log_std.mean().cpu().item())
            if self.actor.use_middle:
                obs_flat = obs_t.reshape(batch_size * self.N, self.obs_dim)
                obs_new_flat = obs_new_t.reshape(batch_size * self.N, self.obs_new_dim)
                main_obs_flat = main_obs_t.reshape(
                    batch_size * self.N, self.obs_dim)
                agent_id = torch.arange(
                    self.N, dtype=torch.long, device=self.device).repeat(batch_size)
                correction = self.actor.constraint_correction(
                    obs_flat, obs_new_flat, agent_id, main_obs=main_obs_flat)
                correction_l2 = correction.norm(p=2, dim=-1)
                metrics["residual_output_norm"] = float(correction_l2.mean().cpu().item())
                metrics["correction_l2_mean"] = metrics["residual_output_norm"]
                metrics["correction_l2_max"] = float(correction_l2.max().cpu().item())

        for _ in range(self.args.ppo_epochs):
            indexes = torch.randperm(
                batch_size,
                device=self.device,
                generator=self.minibatch_generator,
            )
            for start in range(0, batch_size, self.args.mini_batch_size):
                mb_idx = indexes[start:start + self.args.mini_batch_size]
                new_logprob, entropy, value = self.evaluate_actions(
                    obs_t[mb_idx], obs_new_t[mb_idx], actions_t[mb_idx],
                    raw_actions_t[mb_idx], main_obs=main_obs_t[mb_idx])
                policy_loss, log_ratio, ratio = self._policy_surrogate_loss(
                    new_logprob,
                    old_logprobs_t[mb_idx],
                    advantages_t[mb_idx],
                    self.policy_epsilon,
                )
                value_pred_clipped = normalized_old_values_t[mb_idx] + torch.clamp(
                    value - normalized_old_values_t[mb_idx],
                    -self.args.value_clip_coef,
                    self.args.value_clip_coef,
                )
                value_loss_unclipped = torch.square(value - normalized_returns_t[mb_idx])
                value_loss_clipped = torch.square(value_pred_clipped - normalized_returns_t[mb_idx])
                if self.args.use_value_clip:
                    value_loss = 0.5 * torch.max(value_loss_unclipped, value_loss_clipped).mean()
                else:
                    value_loss = 0.5 * value_loss_unclipped.mean()
                entropy_loss = entropy.mean()

                actor_loss = policy_loss - self.args.entropy_coef * entropy_loss
                critic_loss = self.args.value_coef * value_loss

                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                if self.args.use_grad_clip:
                    actor_grad_norm = nn.utils.clip_grad_norm_(self.actor.parameters(), self.args.max_grad_norm)
                else:
                    actor_grad_norm = self.grad_norm(self.actor.parameters())
                self.actor_optimizer.step()

                self.critic_optimizer.zero_grad()
                critic_loss.backward()
                if self.args.use_grad_clip:
                    critic_grad_norm = nn.utils.clip_grad_norm_(self.critic.parameters(), self.args.max_grad_norm)
                else:
                    critic_grad_norm = self.grad_norm(self.critic.parameters())
                self.critic_optimizer.step()

                with torch.no_grad():
                    approx_kl = ((ratio - 1) - log_ratio).mean()
                    clip_fraction = (
                        torch.abs(ratio - 1.0) > self.policy_epsilon
                    ).float().mean()
                    ratio_mean = ratio.mean()
                    ratio_std = ratio.std(unbiased=False)

                metrics["policy_loss"] += float(policy_loss.detach().cpu().item())
                metrics["value_loss"] += float(value_loss.detach().cpu().item())
                metrics["entropy"] += float(entropy_loss.detach().cpu().item())
                metrics["approx_kl"] += float(approx_kl.detach().cpu().item())
                metrics["clip_fraction"] += float(clip_fraction.detach().cpu().item())
                metrics["ratio_mean"] += float(ratio_mean.detach().cpu().item())
                metrics["ratio_std"] += float(ratio_std.detach().cpu().item())
                metrics["actor_grad_norm"] += float(actor_grad_norm.detach().cpu().item())
                metrics["critic_grad_norm"] += float(critic_grad_norm.detach().cpu().item())
                update_count += 1

        if update_count > 0:
            averaged_keys = (
                "policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction",
                "ratio_mean", "ratio_std", "actor_grad_norm", "critic_grad_norm",
            )
            for key in averaged_keys:
                metrics[key] /= update_count
        with torch.no_grad():
            value_pred = self.evaluate_values(obs_t, obs_new_t)
            value_pred = np.asarray(
                self.value_rms.denormalize_tensor(value_pred).detach().cpu().tolist(),
                dtype=np.float32,
            )
        metrics["explained_variance"] = explained_variance(value_pred, returns)
        self.update_obs_rms(raw_obs, raw_obs_new)
        return metrics

    def evaluate_values(self, obs, obs_new):
        return self.critic(obs, obs_new)

    def actor_distribution(self, obs, obs_new, main_obs=None):
        batch_size = obs.shape[0]
        obs_flat = obs.reshape(batch_size * self.N, self.obs_dim)
        obs_new_flat = obs_new.reshape(batch_size * self.N, self.obs_new_dim)
        main_obs_flat = (
            obs_flat if main_obs is None else
            main_obs.reshape(batch_size * self.N, self.obs_dim))
        agent_id = torch.arange(self.N, dtype=torch.long, device=self.device).repeat(batch_size)
        return self.actor(
            obs_flat, obs_new_flat, agent_id, main_obs=main_obs_flat)

    def update_value_rms(self, returns):
        old_mean = float(np.asarray(self.value_rms.mean))
        old_std = float(np.sqrt(np.asarray(self.value_rms.var) + 1e-8))
        self.value_rms.update(returns)
        new_mean = float(np.asarray(self.value_rms.mean))
        new_std = float(np.sqrt(np.asarray(self.value_rms.var) + 1e-8))
        scale = self.critic.update_popart(old_mean, old_std, new_mean, new_std)
        for parameter in (self.critic.output_layer.weight, self.critic.output_layer.bias):
            state = self.critic_optimizer.state.get(parameter)
            if not state:
                continue
            if "exp_avg" in state:
                state["exp_avg"].mul_(scale)
            if "exp_avg_sq" in state:
                state["exp_avg_sq"].mul_(scale * scale)

    @staticmethod
    def grad_norm(parameters):
        norms = [param.grad.detach().norm(2) for param in parameters if param.grad is not None]
        if not norms:
            return torch.tensor(0.0)
        return torch.stack(norms).norm(2)

    def _squashed_logprob(self, dist, raw_action, action):
        logprob = dist.log_prob(raw_action)
        correction = torch.log(1 - torch.square(action / self.args.max_action) + EPS)
        return logprob - correction

    def _atanh(self, x):
        x = torch.clamp(x, -1 + EPS, 1 - EPS)
        return 0.5 * (torch.log1p(x) - torch.log1p(-x))
