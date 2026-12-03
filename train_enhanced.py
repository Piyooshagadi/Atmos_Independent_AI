import argparse
from pathlib import Path
import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback
from enhanced_env import EnhancedAtomasEnv

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1000000)
    args = parser.parse_args()

    torch.set_num_threads(2)

    Path("models/enhanced").mkdir(
        parents=True, exist_ok=True
    )
    Path("results").mkdir(exist_ok=True)

    env = Monitor(
        EnhancedAtomasEnv(),
        "results/training_enhanced",
        info_keywords=("score", "turns")
    )

    try:
        model = MaskablePPO(
            "MlpPolicy",
            env,
            learning_rate=0.0003,
            n_steps=1024,
            batch_size=128,
            gamma=0.99,
            gae_lambda=0.95,
            ent_coef=0.01,
            policy_kwargs=dict(net_arch=[128, 128]),
            seed=42,
            device="cpu",
            verbose=1
        )

        model.learn(
            total_timesteps=args.steps,
            callback=CheckpointCallback(
                save_freq=100000,
                save_path="models/enhanced",
                name_prefix="enhanced_ppo"
            )
        )

        model.save("models/atomas_ppo_enhanced")

        print("Total timesteps:", model.num_timesteps)
        print("Enhanced PPO training completed.")
        print("Saved models/atomas_ppo_enhanced.zip")

    finally:
        env.close()
