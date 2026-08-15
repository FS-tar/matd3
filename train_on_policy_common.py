"""Shared MAPPO/SPO training API.

The implementation remains in ``train_mappo_common`` so existing imports keep
working; new code should import this neutral module.
"""

from train_mappo_common import (  # noqa: F401
    OnPolicyTrainer,
    apply_algorithm_defaults,
    checkpoint_filename_for_algorithm,
    collect_stage_points,
    constraint_bank_stage_specs,
    configure_reproducibility,
    deterministic_worker_seed,
    get_on_policy_config,
    has_cli_arg,
    is_aaai_constraint_algorithm,
    load_constraint_bank_policy_from_one_hot,
    make_policy,
    make_stage_args,
    policy_class_for_algorithm,
    rollout_worker,
    run_on_policy_curriculum,
    run_on_policy_training,
    run_on_policy_training_from_args,
    stage_specs,
    write_curriculum_curve,
)
