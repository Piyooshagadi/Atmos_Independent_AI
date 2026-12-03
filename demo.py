import tkinter as tk
from tkinter import ttk
import math
import numpy as np
from sb3_contrib import MaskablePPO
from atomas_env import AtomasEnv
from enhanced_env import EnhancedAtomasEnv
from evaluate import heuristic

BG = "#101827"
PANEL = "#1e293b"
WHITE = "#f8fafc"

SYMBOLS = {
    -3: "N", -2: "D+", -1: "-", 0: "+",
    1: "H", 2: "He", 3: "Li", 4: "Be",
    5: "B", 6: "C", 7: "N", 8: "O",
    9: "F", 10: "Ne", 11: "Na", 12: "Mg",
    13: "Al", 14: "Si", 15: "P", 16: "S",
    17: "Cl", 18: "Ar", 19: "K", 20: "Ca"
}

COLORS = [
    "#ef4444", "#3b82f6", "#22c55e",
    "#eab308", "#a855f7", "#ec4899",
    "#06b6d4", "#f97316"
]

class AtomasDemo:
    def __init__(self, root):
        self.root = root
        root.title("Atomas - Reinforcement Learning Agent")
        root.geometry("1000x760")
        root.configure(bg=BG)

        self.env = EnhancedAtomasEnv()
        self.models = {
            "PPO 10K": MaskablePPO.load(
                "models/atomas_ppo_10k.zip", device="cpu"),
            "PPO 500K": MaskablePPO.load(
                "models/atomas_ppo_500k.zip", device="cpu"),
            "PPO 2M": MaskablePPO.load(
                "models/atomas_ppo_2m.zip", device="cpu"),
            "Enhanced PPO": MaskablePPO.load(
                "models/atomas_ppo_enhanced.zip", device="cpu")
        }

        self.running = False
        self.finished = False
        self.job = None
        self.rng = np.random.default_rng(2026)
        self.agent = tk.StringVar(value="Enhanced PPO")
        self.speed = tk.IntVar(value=500)
        self.seed = tk.StringVar(value="2026")

        tk.Label(
            root, text="ATOMAS AI",
            font=("Segoe UI", 30, "bold"),
            bg=BG, fg=WHITE
        ).pack(pady=(12, 0))

        tk.Label(
            root,
            text="Reinforcement Learning | Maskable PPO",
            font=("Segoe UI", 13),
            bg=BG, fg="#94a3b8"
        ).pack()

        self.stats = tk.Label(
            root, font=("Segoe UI", 18, "bold"),
            bg=BG, fg="#38bdf8"
        )
        self.stats.pack(pady=8)

        self.canvas = tk.Canvas(
            root, width=900, height=450,
            bg=BG, highlightthickness=0
        )
        self.canvas.pack()

        self.status = tk.Label(
            root, font=("Segoe UI", 12),
            bg=BG, fg=WHITE
        )
        self.status.pack(pady=5)

        controls = tk.Frame(root, bg=PANEL)
        controls.pack(pady=10, padx=15, fill="x")

        ttk.Combobox(
            controls, textvariable=self.agent,
            values=["Random", "Heuristic",
                    "PPO 10K", "PPO 500K", "PPO 2M", "Enhanced PPO"],
            state="readonly", width=14
        ).pack(side="left", padx=8, pady=12)

        ttk.Button(
            controls, text="Start", command=self.start
        ).pack(side="left", padx=4)

        ttk.Button(
            controls, text="Pause", command=self.pause
        ).pack(side="left", padx=4)

        ttk.Button(
            controls, text="Restart", command=self.reset
        ).pack(side="left", padx=4)

        ttk.Label(controls, text="Seed:").pack(
            side="left", padx=4)

        ttk.Entry(
            controls, textvariable=self.seed, width=8
        ).pack(side="left", padx=4)

        ttk.Label(controls, text="Delay (ms):").pack(
            side="left", padx=4)

        tk.Scale(
            controls, from_=50, to=1500,
            orient="horizontal", variable=self.speed,
            length=140, bg=PANEL, fg=WHITE,
            highlightthickness=0
        ).pack(side="left")

        root.protocol("WM_DELETE_WINDOW", self.close)
        self.reset()

    def atom(self, x, y, number, radius):
        color = COLORS[number % len(COLORS)]
        if number == 0:
            color = "#ef4444"
        elif number < 0:
            color = "#64748b"

        self.canvas.create_oval(
            x-radius, y-radius, x+radius, y+radius,
            fill=color, outline=WHITE, width=2
        )

        self.canvas.create_text(
            x, y-4,
            text=SYMBOLS.get(number, str(number)),
            fill=WHITE, font=("Segoe UI", 16, "bold")
        )

        if number > 0:
            self.canvas.create_text(
                x, y+15, text=str(number),
                fill=WHITE, font=("Segoe UI", 9)
            )

    def draw(self):
        self.canvas.delete("all")
        board = self.info["board"]
        cx, cy, radius = 450, 225, 175

        self.canvas.create_oval(
            cx-radius, cy-radius,
            cx+radius, cy+radius,
            outline="#334155", width=3, dash=(5, 5)
        )

        n = len(board)
        for i, number in enumerate(board):
            angle = 2*math.pi*i/max(n, 1)-math.pi/2
            x = cx + radius*math.cos(angle)
            y = cy + radius*math.sin(angle)
            self.atom(x, y, number, 27)
            self.canvas.create_text(
                cx+(radius+43)*math.cos(angle),
                cy+(radius+43)*math.sin(angle),
                text=str(i), fill="#94a3b8"
            )

        self.atom(cx, cy, self.info["center"], 38)

        self.canvas.create_text(
            cx, cy+62, text="CURRENT ATOM",
            fill="#94a3b8",
            font=("Segoe UI", 10, "bold")
        )

        self.stats.config(
            text=f"Score: {self.info['score']}     "
                 f"Turns: {self.info['turns']}     "
                 f"Atoms: {n}/18"
        )

        if self.finished:
            self.canvas.create_text(
                cx, 345, text="GAME OVER",
                fill="#f87171",
                font=("Segoe UI", 22, "bold")
            )

    def reset(self):
        self.pause()
        try:
            seed = int(self.seed.get())
            self.env.close()
            self.env = (
                EnhancedAtomasEnv()
                if self.agent.get() == "Enhanced PPO"
                else AtomasEnv()
            )
            self.active_agent = self.agent.get()
            self.obs, self.info = self.env.reset(seed=seed)
            self.rng = np.random.default_rng(seed)
        except Exception as error:
            self.status.config(text=str(error))
            return

        self.finished = False
        self.status.config(text="Ready - press Start")
        self.draw()

    def start(self):
        if self.agent.get() != self.active_agent:
            self.reset()
        if self.running or self.finished:
            return
        self.running = True
        self.tick()

    def pause(self):
        self.running = False
        if self.job is not None:
            self.root.after_cancel(self.job)
            self.job = None

    def tick(self):
        self.job = None
        if not self.running:
            return

        name = self.active_agent

        if name == "Random":
            action = self.rng.choice(
                np.flatnonzero(self.env.action_masks())
            )
        elif name == "Heuristic":
            action = heuristic(self.info, self.rng)
        else:
            action, _ = self.models[name].predict(
                self.obs,
                action_masks=self.env.action_masks(),
                deterministic=True
            )

        move = int(action)-1
        self.obs, reward, done, truncated, self.info = (
            self.env.step(action)
        )

        self.status.config(
            text=f"Agent: {name} | Move: {move} | "
                 f"Reward: {reward:.2f}"
        )

        self.finished = done or truncated
        self.draw()

        if self.finished:
            self.running = False
            self.status.config(
                text=f"{name} finished | "
                     f"Final score: {self.info['score']} | "
                     f"Turns: {self.info['turns']}"
            )
        else:
            self.job = self.root.after(
                self.speed.get(), self.tick
            )

    def close(self):
        self.pause()
        self.env.close()
        self.root.destroy()

if __name__ == "__main__":
    root = tk.Tk()
    app = AtomasDemo(root)
    root.mainloop()

