import numpy as np
from gymnasium import spaces
from atomas_env import AtomasEnv


class EnhancedAtomasEnv(AtomasEnv):

    def __init__(self, max_turns=2000):
        super().__init__(max_turns=max_turns)
        self.observation_space = spaces.Box(
            -1.0, 1.0, shape=(168,), dtype=np.float32
        )

    def _obs(self):
        s = self.state
        board = s["board"]
        center = s["center"]
        n = len(board)

        x = np.zeros(168, dtype=np.float32)

        for i in range(min(n, 18)):
            left = board[(i-1) % n]
            right = board[i]
            after = board[(i+1) % n]

            k = i * 9

            x[k] = np.tanh(left / 20.0)
            x[k+1] = np.tanh(right / 20.0)
            x[k+2] = float(left == right and left > 0)
            x[k+3] = float(left == center and center > 0)
            x[k+4] = float(right == center and center > 0)
            x[k+5] = float(left == 0)
            x[k+6] = float(right == 0)
            x[k+7] = float(left == after and left > 0 and n > 2)
            x[k+8] = 1.0

        x[162] = np.tanh(center / 20.0)
        x[163] = min(n, 18) / 18.0
        x[164] = float(-1 in s["legal"])
        x[165] = float(center == 0)
        x[166] = float(center == -1)
        x[167] = float(center < -1)

        return x

    def potential(self):
        board = self.state["board"]
        n = len(board)

        if n < 2:
            return 0.0

        pairs = sum(
            board[i] == board[(i+1) % n]
            and board[i] > 0
            for i in range(n)
        )

        congestion = max(0, n-12)

        return 0.20 * pairs - 0.15 * congestion

    def step(self, action):
        before = self.potential()

        obs, reward, done, truncated, info = (
            super().step(action)
        )

        after = 0.0 if done else self.potential()

        reward += 0.99 * after - before

        return obs, float(reward), done, truncated, info
