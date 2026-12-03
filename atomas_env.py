"""Gymnasium wrapper for the existing Java Atomas simulator."""
import json
import subprocess
from pathlib import Path
import gymnasium as gym
import numpy as np
from gymnasium import spaces

class AtomasEnv(gym.Env):
    def __init__(self, max_turns=2000):
        super().__init__()
        self.max_turns = max_turns
        self.action_space = spaces.Discrete(19) # 0 maps to -1; 1..18 map to 0..17
        self.observation_space = spaces.Box(-1., 1., shape=(21,), dtype=np.float32)
        root = Path(__file__).resolve().parent
        self.proc = subprocess.Popen(['java','-cp',str(root/'build'),'training.TrainingBridge'], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        self.state = None

    def _request(self, command):
        self.proc.stdin.write(command+'\n')
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line: raise RuntimeError('Java bridge stopped unexpectedly')
        state = json.loads(line)
        if 'error' in state: raise RuntimeError(state['error'])
        return state

    def _obs(self):
        s = self.state
        x = np.zeros(21, dtype=np.float32)
        board = s['board'][:18]
        x[:len(board)] = np.tanh(np.asarray(board)/20.)
        x[18] = np.tanh(s['center']/20.)
        x[19] = len(board)/18.
        x[20] = float(-1 in s['legal'])
        return x

    def action_masks(self):
        mask = np.zeros(19, dtype=bool)
        for move in self.state['legal']: mask[move+1] = True
        return mask

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.state = self._request(f'reset {int(seed)}' if seed is not None else 'reset')
        return self._obs(), dict(self.state)

    def step(self, action):
        move = int(action)-1
        if move not in self.state['legal']: raise ValueError('Illegal action')
        old_score = self.state['score']
        self.state = self._request(f'step {move}')
        done = self.state['done']
        truncated = self.state['turns'] >= self.max_turns and not done
        reward = (self.state['score']-old_score)/10. + 0.01 - float(done)
        return self._obs(), float(reward), done, truncated, dict(self.state)

    def close(self):
        if self.proc.poll() is None:
            try:
                self.proc.stdin.write('quit\n'); self.proc.stdin.flush()
                self.proc.wait(timeout=3)
            except (OSError, subprocess.TimeoutExpired):
                self.proc.kill(); self.proc.wait()
        self.proc.stdin.close(); self.proc.stdout.close()

if __name__ == '__main__':
    env = AtomasEnv()
    try:
        for episode in range(10):
            obs, info = env.reset()
            while True:
                action = env.np_random.choice(np.flatnonzero(env.action_masks()))
                obs, reward, done, truncated, info = env.step(action)
                if done or truncated: break
            print(f"Game {episode+1}: score={info['score']}, turns={info['turns']}")
    finally: env.close()

