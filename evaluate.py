import argparse
import csv
from pathlib import Path
import numpy as np
from sb3_contrib import MaskablePPO
from atomas_env import AtomasEnv

def heuristic(state, rng):
    board = state["board"]
    center = state["center"]
    legal = state["legal"]
    n = len(board)

    def value(i):
        if i == -1:
            return 2 if any(
                board[j] == board[(j+1)%n] and board[j] > 0
                for j in range(n)
            ) else -1

        if not n:
            return 0

        left = board[(i-1)%n]
        right = board[i]

        if center == 0:
            return 10 + left if left == right and left > 0 else 0

        if center == -2:
            return 10 + max(left, right)

        if center == -1:
            return 5 if n > 2 and board[(i-1)%n] == board[(i+1)%n] else 0

        if center == -3:
            return 3 if right == 0 else 0

        return 2 * (left == center) + 2 * (right == center)

    best = max(map(value, legal))
    return int(rng.choice([i for i in legal if value(i) == best])) + 1

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--seed-start", type=int, default=100000)
    args = parser.parse_args()

    if args.games < 1:
        parser.error("games must be positive")

    models = {
        "PPO 10K": MaskablePPO.load(
            "models/atomas_ppo_10k.zip", device="cpu"
        ),
        "PPO 500K": MaskablePPO.load(
            "models/atomas_ppo_500k.zip", device="cpu"
        )
    }

    models["PPO 2M"] = MaskablePPO.load("models/atomas_ppo_2m.zip", device="cpu")

    env = AtomasEnv()
    rows = []

    try:
        for name in ["Random", "Heuristic", *models]:
            print(f"Evaluating {name}...", flush=True)

            for seed in range(
                args.seed_start, args.seed_start + args.games
            ):
                rng = np.random.default_rng(seed)
                obs, info = env.reset(seed=seed)
                total = 0.0

                while True:
                    if name == "Random":
                        action = rng.choice(
                            np.flatnonzero(env.action_masks())
                        )
                    elif name == "Heuristic":
                        action = heuristic(info, rng)
                    else:
                        action, _ = models[name].predict(
                            obs,
                            action_masks=env.action_masks(),
                            deterministic=True
                        )

                    obs, reward, done, truncated, info = env.step(action)
                    total += reward

                    if done or truncated:
                        break

                rows.append({
                    "agent": name,
                    "seed": seed,
                    "score": info["score"],
                    "turns": info["turns"],
                    "reward": total,
                    "truncated": truncated
                })

            group = [r for r in rows if r["agent"] == name]
            scores = [r["score"] for r in group]
            turns = [r["turns"] for r in group]

            print(f"Games: {len(group)}")
            print(f"Mean score: {np.mean(scores):.2f}")
            print(f"Highest score: {max(scores)}")
            print(f"Score SD: {np.std(scores):.2f}")
            print(f"Mean turns: {np.mean(turns):.2f}")
            print("-" * 40)

    finally:
        env.close()

    Path("results").mkdir(exist_ok=True)

    path = Path("results") / (
        f"evaluation_{args.games}_{args.seed_start}.csv"
    )

    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved {path}")

if __name__ == "__main__":
    main()

