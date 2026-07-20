import multiprocessing as mp

from train_on_policy_common import run_on_policy_training


if __name__ == "__main__":
    mp.freeze_support()
    run_on_policy_training(
        default_algorithm="MAPPO",
        allowed_algorithms=("MAPPO", "SPO"),
        curriculum_method="baseline",
        always_curriculum=True,
    )
