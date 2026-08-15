import multiprocessing as mp

from train_on_policy_common import run_on_policy_training


if __name__ == "__main__":
    mp.freeze_support()
    run_on_policy_training(
        default_algorithm="MAPPO_aaai",
        allowed_algorithms=(
            "MAPPO_aaai", "SPO_aaai",
            "MAPPO_aaai_bank", "SPO_aaai_bank",
        ),
        curriculum_method="ours",
        always_curriculum=True,
    )
