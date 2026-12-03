import argparse
import csv
from pathlib import Path
import numpy as np
from sb3_contrib import MaskablePPO
from atomas_env import AtomasEnv
from enhanced_env import EnhancedAtomasEnv
from evaluate import heuristic


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--seed-start", type=int, default=300000)
    args = parser.parse_args()

    if args.games < 1:
        parser.error("games must be positive")

    models = {
        "PPO 10K": "models/atomas_ppo_10k.zip",
        "PPO 500K": "models/atomas_ppo_500k.zip",
        "PPO 2M": "models/atomas_ppo_2m.zip",
        "Enhanced PPO": "models/atomas_ppo_enhanced.zip"
    }

    rows = []

    for name in ["Random", "Heuristic", *models]:
        print(f"Evaluating {name}...", flush=True)

        if name == "Enhanced PPO":
            env = EnhancedAtomasEnv()
        else:
            env = AtomasEnv()

        try:
            model = None

            if name in models:
                model = MaskablePPO.load(
                    models[name], device="cpu"
                )

            for seed in range(
                args.seed_start,
                args.seed_start + args.games
            ):
                rng = np.random.default_rng(seed)
                obs, info = env.reset(seed=seed)

                while True:
                    if name == "Random":
                        action = rng.choice(
                            np.flatnonzero(env.action_masks())
                        )
                    elif name == "Heuristic":
                        action = heuristic(info, rng)
                    else:
                        action, _ = model.predict(
                            obs,
                            action_masks=env.action_masks(),
                            deterministic=True
                        )

                    obs, reward, done, truncated, info = (
                        env.step(action)
                    )

                    if done or truncated:
                        break

                rows.append({
                    "agent": name,
                    "seed": seed,
                    "score": info["score"],
                    "turns": info["turns"],
                    "truncated": truncated
                })

            group = [
                r for r in rows if r["agent"] == name
            ]

            scores = [r["score"] for r in group]
            turns = [r["turns"] for r in group]

            print(f"Games: {len(group)}")
            print(f"Mean score: {np.mean(scores):.2f}")
            print(f"Highest score: {max(scores)}")
            print(f"Score SD: {np.std(scores):.2f}")
            print(f"Mean turns: {np.mean(turns):.2f}")
            print(f"Games scoring 100+: {sum(s >= 100 for s in scores)}")
            print(f"Truncated games: {sum(r['truncated'] for r in group)}")
            print("-" * 40)

        finally:
            env.close()

    Path("results").mkdir(exist_ok=True)

    path = Path("results") / (
        f"final_evaluation_{args.games}_{args.seed_start}.csv"
    )

    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved {path}")


if __name__ == "__main__":
    main()
