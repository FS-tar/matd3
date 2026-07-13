import multiprocessing as mp

from train_mappo_common import run_mappo_training


if __name__ == '__main__':
    mp.freeze_support()
    run_mappo_training(
        default_algorithm="MAPPO",
        allowed_algorithms=("MAPPO", "MAPPO_cbf", "MAPPO_speed", "MAPPO_angle"),
        curriculum_method="baseline",
    )
