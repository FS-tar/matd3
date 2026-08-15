import multiprocessing as mp

from train_on_policy_common import run_on_policy_training


ALGORITHMS = (
    "MAPPO",
    "MAPPO_cbf",
    "MAPPO_speed",
    "MAPPO_angle",
    "MAPPO_range",
    "MAPPO_aaai",
    "MAPPO_aaai_cbf",
    "MAPPO_aaai_speed",
    "MAPPO_aaai_angle",
    "MAPPO_aaai_range",
    "MAPPO_aaai_speed_head",
    "MAPPO_aaai_angle_head",
    "MAPPO_aaai_bank",
    "SPO",
    "SPO_cbf",
    "SPO_speed",
    "SPO_angle",
    "SPO_range",
    "SPO_aaai",
    "SPO_aaai_cbf",
    "SPO_aaai_speed",
    "SPO_aaai_angle",
    "SPO_aaai_range",
    "SPO_aaai_speed_head",
    "SPO_aaai_angle_head",
    "SPO_aaai_bank",
)


if __name__ == "__main__":
    mp.freeze_support()
    run_on_policy_training(
        default_algorithm="MAPPO",
        allowed_algorithms=ALGORITHMS,
        require_constraint_checkpoint=True,
    )
