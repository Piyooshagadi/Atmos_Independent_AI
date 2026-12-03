import argparse
from pathlib import Path
import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback
from atomas_env import AtomasEnv

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1500000)
    args = parser.parse_args()

    torch.set_num_threads(2)

    Path("models/extended").mkdir(parents=True, exist_ok=True)
    Path("results").mkdir(exist_ok=True)

    env = Monitor(
        AtomasEnv(),
        "results/training_extended",
        info_keywords=("score", "turns")
    )

    try:
        model = MaskablePPO.load(
            "models/atomas_ppo_500k.zip",
            env=env,
            device="cpu"
        )

        model.verbose = 1

        print("Resuming training from:", model.num_timesteps)

        model.learn(
            total_timesteps=args.steps,
            reset_num_timesteps=False,
            callback=CheckpointCallback(
                save_freq=250000,
                save_path="models/extended",
                name_prefix="ppo_extended"
            )
        )

        model.save("models/atomas_ppo_2m")

        print("Total timesteps:", model.num_timesteps)
        print("Saved models/atomas_ppo_2m.zip")

    finally:
        env.close()
