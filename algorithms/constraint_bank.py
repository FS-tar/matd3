import copy
import os
import tempfile

import numpy as np
import torch


CONSTRAINT_BANK_SCHEMA = "constraint_bank_v1"
CONSTRAINT_BANK_VERSION = 1
CONSTRAINT_TASKS = ("angle", "range", "speed", "cbf")
CONSTRAINT_TASK_DIMS = {
    "angle": 2,
    "range": 2,
    "speed": 4,
    "cbf": 9,
}


def validate_constraint_task(task):
    task = str(task or "").lower()
    if task not in CONSTRAINT_TASKS:
        raise ValueError(
            "constraint_task must be one of {}; got {!r}".format(
                ", ".join(CONSTRAINT_TASKS), task))
    return task


def constraint_task_one_hot(task):
    task = validate_constraint_task(task)
    result = np.zeros(len(CONSTRAINT_TASKS), dtype=np.float32)
    result[CONSTRAINT_TASKS.index(task)] = 1.0
    return result


def task_from_one_hot(one_hot):
    values = np.asarray(one_hot, dtype=np.float32)
    if values.shape != (len(CONSTRAINT_TASKS),):
        raise ValueError(
            "constraint one-hot must have shape ({},); got {}".format(
                len(CONSTRAINT_TASKS), tuple(values.shape)))
    if not np.all(np.logical_or(values == 0.0, values == 1.0)):
        raise ValueError("constraint one-hot values must be exactly 0 or 1")
    active = np.flatnonzero(values == 1.0)
    if len(active) != 1:
        raise ValueError(
            "constraint one-hot must activate exactly one task; got {}".format(
                values.tolist()))
    return CONSTRAINT_TASKS[int(active[0])]


def _copy_cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _copy_cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_copy_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_copy_cpu(item) for item in value)
    return copy.deepcopy(value)


def new_constraint_bank(policy, family, embedding_dim):
    return {
        "schema": CONSTRAINT_BANK_SCHEMA,
        "version": CONSTRAINT_BANK_VERSION,
        "family": str(family),
        "embedding_dim": int(embedding_dim),
        "task_order": list(CONSTRAINT_TASKS),
        "task_input_dims": copy.deepcopy(CONSTRAINT_TASK_DIMS),
        "one_hot_only": True,
        "base": _copy_cpu(policy.constraint_bank_base_state()),
        "correction_init_state": _copy_cpu(policy.actor.middle.state_dict()),
        "slots": {},
    }


def validate_constraint_bank(bank, family, embedding_dim):
    if not isinstance(bank, dict):
        raise ValueError("constraint bank must be a dictionary")
    if bank.get("schema") != CONSTRAINT_BANK_SCHEMA:
        raise ValueError(
            "unsupported constraint bank schema {!r}; expected {!r}".format(
                bank.get("schema"), CONSTRAINT_BANK_SCHEMA))
    if bank.get("version") != CONSTRAINT_BANK_VERSION:
        raise ValueError(
            "unsupported constraint bank version {}; expected {}".format(
                bank.get("version"), CONSTRAINT_BANK_VERSION))
    if bank.get("family") != str(family):
        raise ValueError(
            "constraint bank family mismatch: bank={} current={}".format(
                bank.get("family"), family))
    if int(bank.get("embedding_dim", -1)) != int(embedding_dim):
        raise ValueError(
            "constraint bank embedding_dim mismatch: bank={} current={}".format(
                bank.get("embedding_dim"), embedding_dim))
    if tuple(bank.get("task_order", ())) != CONSTRAINT_TASKS:
        raise ValueError("constraint bank task order is incompatible")
    if bank.get("task_input_dims") != CONSTRAINT_TASK_DIMS:
        raise ValueError("constraint bank task input schema is incompatible")
    if bank.get("one_hot_only") is not True:
        raise ValueError("constraint bank must use exactly-one task routing")
    if not isinstance(bank.get("base"), dict):
        raise ValueError("constraint bank is missing its frozen base state")
    if not isinstance(bank.get("correction_init_state"), dict):
        raise ValueError("constraint bank is missing correction_init_state")
    if not isinstance(bank.get("slots"), dict):
        raise ValueError("constraint bank slots must be a dictionary")
    unknown = sorted(set(bank["slots"]) - set(CONSTRAINT_TASKS))
    if unknown:
        raise ValueError("constraint bank contains unknown slots: {}".format(unknown))
    return bank


def load_constraint_bank(path, device="cpu"):
    if not path:
        raise ValueError("constraint_bank_path is required")
    if not os.path.isfile(path):
        raise FileNotFoundError("constraint bank does not exist: {}".format(path))
    return torch.load(path, map_location=device, weights_only=False)


def save_constraint_bank_atomic(bank, path):
    if not path:
        raise ValueError("constraint_bank_path is required")
    absolute_path = os.path.abspath(path)
    parent = os.path.dirname(absolute_path)
    os.makedirs(parent, exist_ok=True)
    descriptor, temporary_path = tempfile.mkstemp(
        prefix=os.path.basename(absolute_path) + ".",
        suffix=".tmp",
        dir=parent,
    )
    os.close(descriptor)
    try:
        torch.save(_copy_cpu(bank), temporary_path)
        os.replace(temporary_path, absolute_path)
    finally:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)


def copy_to_cpu(value):
    return _copy_cpu(value)
