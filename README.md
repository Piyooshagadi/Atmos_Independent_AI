# Atomas AI - Reinforcement Learning Agent

## CS 530 - Independent Final Project

### Project Overview

This project investigates reinforcement learning for Atomas, a
circular atom-merging puzzle game. The objective is to develop
an intelligent agent that learns to maximize game score and
survival duration through interaction with a game simulator.

The project integrates an existing Java game simulator with
a Python reinforcement learning environment using Maskable
Proximal Policy Optimization (PPO).

## Objectives

- Develop an agent that learns through simulator interaction.
- Compare reinforcement learning against random and heuristic agents.
- Prevent illegal actions through action masking.
- Improve performance using enhanced state representation.
- Investigate reward shaping and longer training durations.
- Achieve an average game score above 100.

## Technologies Used

- Java
- Python 3.11
- Gymnasium
- Stable Baselines3
- SB3 Contrib
- PyTorch
- NumPy
- Matplotlib
- Tkinter

## System Architecture

Java Atomas Simulator
        |
Java Training Bridge
        |
Python Gymnasium Environment
        |
Maskable PPO Agent
        |
Evaluation and Visualization

The Java simulator handles game rules, atom generation,
merging, scoring and terminal conditions.

The Python environment provides observations, rewards,
legal action masks and interaction with the simulator.

## Implemented Agents

1. Random Agent
2. Heuristic Agent
3. PPO 10K
4. PPO 500K
5. PPO 2M
6. Enhanced PPO

The random and heuristic agents serve as baselines.
The PPO agents learn policies through environment interaction.

## Enhanced PPO

The original PPO environment uses 21 observation features.

The enhanced environment uses 168 features, including:

- Neighboring atom values
- Adjacent matching atoms
- Current atom matching opportunities
- Special atom indicators
- Board occupancy
- Legal action information

The enhanced model also incorporates potential-based reward
shaping and a neural network with two 128-unit hidden layers.

The objective is to encourage useful atom arrangements
while reducing board congestion.

## Training Configuration

| Parameter | Enhanced PPO |
|---|---|
| Algorithm | Maskable PPO |
| Training timesteps | 1,000,448 |
| Learning rate | 0.0003 |
| Discount factor | 0.99 |
| Batch size | 128 |
| Rollout steps | 1024 |
| GAE lambda | 0.95 |
| Entropy coefficient | 0.01 |
| Hidden layers | 128, 128 |
| Observation features | 168 |
| Device | CPU |

## Final Experimental Results

Each agent was evaluated across 100 games using the same
set of initial seeds, ranging from 300000 to 300099.

A total of 600 evaluation games were completed.

| Agent | Mean Score | Highest Score | Mean Turns | Score 100+ |
|---|---:|---:|---:|---:|
| Random | 16.98 | 135 | 20.97 | 1% |
| Heuristic | 127.08 | 651 | 55.36 | 55% |
| PPO 10K | 23.00 | 101 | 24.63 | 1% |
| PPO 500K | 31.23 | 102 | 28.93 | 2% |
| PPO 2M | 43.92 | 143 | 33.43 | 5% |
| Enhanced PPO | 300.40 | 911 | 108.74 | 96% |

## Key Findings

The Enhanced PPO agent achieved:

- Average game score: 300.40
- Highest game score: 911
- Average survival duration: 108.74 turns
- Games scoring at least 100: 96 out of 100
- Approximately 17.69 times the random agent's mean score
- Approximately 2.36 times the heuristic agent's mean score
- Approximately 6.84 times the PPO 2M agent's mean score

No evaluation games were truncated.

The enhanced configuration substantially outperformed the
original PPO configurations in the final evaluation.

## Performance Visualizations

### Average Game Score

![Score Comparison](results/score_comparison.png)

### Average Survival Duration

![Survival Comparison](results/turns_comparison.png)

### Score Distribution

![Score Distribution](results/score_distribution.png)

### Games Scoring 100 or Higher

![Success Rate](results/success_rate.png)

### Enhanced PPO Training Reward

![Training Reward](results/training_reward.png)

### Enhanced PPO Training Survival

![Training Survival](results/training_survival.png)

### Enhanced PPO Training Score

![Training Score](results/training_score.png)

## Installation

Requirements:

- Python 3.11
- Java Development Kit
- Git

Install Python dependencies:

```powershell
python -m pip install -r requirements.txt
```

Compile the Java simulator:

```powershell
javac -d .\build (Get-ChildItem .\AtomasCORE\src -Recurse -Filter *.java | Select-Object -ExpandProperty FullName)
```

## Run the Interactive Demonstration

```powershell
python demo.py
```

The graphical interface supports all six agents, configurable
random seeds, playback speed, start, pause and restart.

## Reproduce the Final Evaluation

```powershell
python evaluate_final.py --games 100 --seed-start 300000
```

## Generate Performance Graphs

```powershell
python plot_results.py
```

## Train the Enhanced Agent

```powershell
python train_enhanced.py --steps 1000000
```

Training is optional when using the supplied trained models.

## Project Structure

- AtomasCORE/ - Existing Java simulator and training bridge
- atomas_env.py - Original Gymnasium environment
- enhanced_env.py - Enhanced Gymnasium environment
- train_ppo.py - Original PPO training
- train_extended.py - Extended PPO training
- train_enhanced.py - Enhanced PPO training
- evaluate.py - Initial evaluation
- evaluate_final.py - Final comparative evaluation
- demo.py - Interactive graphical demonstration
- plot_results.py - Experimental visualizations
- models/ - Selected trained model files
- results/ - Evaluation data and performance graphs
- requirements.txt - Python dependencies

## Limitations

- Individual game scores vary with random atom generation.
- The enhanced configuration changes observation features,
  reward shaping and network architecture simultaneously.
- Individual contributions of these modifications were not
  isolated through controlled ablation experiments.
- Multiple independent training seeds were not evaluated.
- Earlier training runs did not fully control Java randomness.
- Results are specific to the simulator and evaluation setup.

## Future Work

- Conduct controlled ablation experiments.
- Evaluate multiple independent training seeds.
- Investigate alternative neural network architectures.
- Explore rotationally invariant state representations.
- Improve training efficiency and policy generalization.

## Attribution and AI Assistance

The existing Java Atomas simulator originated from the earlier
collaborative Atomas project:

https://github.com/GemKoulakov/Atomas-Agent

The original simulator and collaborative contributions are
acknowledged and are not claimed as newly authored work.

This independent project extends the simulator with a training
bridge, reinforcement learning environments, PPO experiments,
evaluation tools and an interactive demonstration.

ChatGPT provided substantial assistance with code generation,
algorithm design, debugging, evaluation scripts, visualization
and documentation. Training and evaluation were executed locally
by the student, and the reported results are based on those runs.

## Conclusion

The experimental results demonstrate that the enhanced
reinforcement learning configuration can learn effective
Atomas gameplay strategies and substantially outperform
the tested random, heuristic and original PPO agents.

The Enhanced PPO agent exceeded the target average score
of 100, achieving a final mean score of 300.40.

