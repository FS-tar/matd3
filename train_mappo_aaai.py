import multiprocessing as mp

from train_mappo_common import run_mappo_training


if __name__ == '__main__':
    mp.freeze_support()
    run_mappo_training(
        default_algorithm="MAPPO_aaai",
        allowed_algorithms=(
            "MAPPO_aaai",
            "MAPPO_aaai_cbf",
            "MAPPO_aaai_speed",
            "MAPPO_aaai_angle",
            "MAPPO_aaai_range",
            "MAPPO_aaai_speed_head",
            "MAPPO_aaai_angle_head",
            "MAPPO_aaai_bank",
        ),
        require_constraint_checkpoint=True,
        curriculum_method="ours",
    )
