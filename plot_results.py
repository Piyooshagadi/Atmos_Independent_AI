import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

out = Path("results")

with open(out / "final_evaluation_100_300000.csv") as f:
    rows = list(csv.DictReader(f))

agents = [
    "Random", "Heuristic", "PPO 10K",
    "PPO 500K", "PPO 2M", "Enhanced PPO"
]

colors = [
    "gray", "orange", "skyblue",
    "royalblue", "purple", "seagreen"
]

for agent in agents:
    assert sum(r["agent"] == agent for r in rows) == 100

for metric, title, ylabel in [
    ("score", "Average Game Score", "Mean Score"),
    ("turns", "Average Survival Duration", "Mean Turns")
]:
    groups = [
        [float(r[metric]) for r in rows if r["agent"] == a]
        for a in agents
    ]

    means = [np.mean(g) for g in groups]
    errors = [
        np.std(g, ddof=1)/np.sqrt(len(g))
        for g in groups
    ]

    plt.figure(figsize=(11, 6))
    bars = plt.bar(
        agents, means, color=colors,
        yerr=errors, capsize=5
    )

    plt.bar_label(bars, fmt="%.2f", padding=15)
    plt.title(title + " (100 Games per Agent)")
    plt.ylabel(ylabel)
    plt.ylim(0, max(means)*1.30)
    plt.grid(axis="y", alpha=0.2)

    if metric == "score":
        plt.axhline(
            100, color="red", linestyle="--",
            label="Target Score: 100"
        )
        plt.legend()

    plt.tight_layout()
    plt.savefig(out / f"{metric}_comparison.png", dpi=300)
    plt.close()

plt.figure(figsize=(11, 6))
plt.boxplot([
    [float(r["score"]) for r in rows if r["agent"] == a]
    for a in agents
])
plt.xticks(range(1, 7), agents)
plt.title("Game Score Distribution")
plt.ylabel("Game Score")
plt.grid(axis="y", alpha=0.2)
plt.tight_layout()
plt.savefig(out / "score_distribution.png", dpi=300)
plt.close()

rates = [
    100 * np.mean([
        float(r["score"]) >= 100
        for r in rows if r["agent"] == a
    ])
    for a in agents
]

plt.figure(figsize=(11, 6))
bars = plt.bar(agents, rates, color=colors)
plt.bar_label(bars, fmt="%.0f%%", padding=5)
plt.title("Percentage of Games Scoring 100 or Higher")
plt.ylabel("Percentage of Games")
plt.ylim(0, 110)
plt.grid(axis="y", alpha=0.2)
plt.tight_layout()
plt.savefig(out / "success_rate.png", dpi=300)
plt.close()

with open(out / "training_enhanced.monitor.csv") as f:
    next(f)
    training = list(csv.DictReader(f))

steps = np.cumsum([int(r["l"]) for r in training])

for field, title, ylabel, filename in [
    ("r", "Enhanced PPO Training Reward",
     "Mean Shaped Episode Reward", "training_reward.png"),
    ("l", "Enhanced PPO Training Survival",
     "Mean Episode Length", "training_survival.png"),
    ("score", "Enhanced PPO Training Game Score",
     "Mean Game Score", "training_score.png")
]:
    values = np.array([float(r[field]) for r in training])
    window = min(100, len(values))
    smooth = np.convolve(
        values, np.ones(window)/window, mode="valid"
    )

    plt.figure(figsize=(11, 6))
    plt.plot(steps[window-1:], smooth, color="seagreen")
    plt.title(title + " (100-Episode Moving Average)")
    plt.xlabel("Completed Episode Timesteps")
    plt.ylabel(ylabel)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out / filename, dpi=300)
    plt.close()

print("All seven final project graphs generated successfully.")
