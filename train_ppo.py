import argparse
from pathlib import Path
import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback
from atomas_env import AtomasEnv

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--steps', type=int, default=50000)
    args = parser.parse_args()
    torch.set_num_threads(2)
    Path('models').mkdir(exist_ok=True)
    Path('results').mkdir(exist_ok=True)
    env = Monitor(AtomasEnv(), 'results/training', info_keywords=('score','turns'))
    try:
        model = MaskablePPO('MlpPolicy', env, learning_rate=0.0003, n_steps=1024, batch_size=64, gamma=0.99, seed=42, device='cpu', verbose=1)
        model.learn(total_timesteps=args.steps, callback=CheckpointCallback(save_freq=10000, save_path='models', name_prefix='ppo'))
        model.save('models/atomas_ppo')
        print('Saved models/atomas_ppo.zip')
    finally: env.close()
