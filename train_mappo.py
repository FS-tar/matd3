import multiprocessing as mp

from train_mappo_common import run_mappo_training


if __name__ == '__main__':
    mp.freeze_support()
    run_mappo_training(
        default_algorithm="MAPPO_aaai",
        allowed_algorithms=(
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
        ),
        require_constraint_checkpoint=True,
    )
