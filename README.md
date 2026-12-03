# Transfer-Aware Adaptive Deep Reinforcement Learning for Multi-Task Robotic Control

A multi-task deep reinforcement learning framework that investigates adaptive task scheduling using learning progress, task difficulty, and directional knowledge transfer for robotic control.

## Overview

Multi-Task Reinforcement Learning (MTRL) enables an agent to learn multiple tasks by sharing knowledge and experiences across different environments. However, training across multiple tasks can introduce negative transfer, learning interference, and catastrophic forgetting.

This project proposes a **Transfer-Aware Adaptive Task Scheduling Framework** built around Soft Actor-Critic (SAC). The framework investigates how task difficulty, learning progress, and directional knowledge transfer can be incorporated into task selection to improve multi-task learning efficiency.

The proposed approach is evaluated against multiple baseline scheduling strategies across simulated robotic manipulation environments.

## Objectives

- Develop a shared SAC-based multi-task reinforcement learning agent.
- Implement adaptive task scheduling based on learning progress and task difficulty.
- Estimate directional knowledge transfer between tasks.
- Investigate the influence of positive and negative transfer on multi-task learning.
- Evaluate performance against conventional task scheduling strategies.
- Analyse learning efficiency, task success, and catastrophic forgetting.

## Key Features

- **Multi-Task SAC:** Shared Soft Actor-Critic agent for learning multiple robotic tasks.
- **Adaptive Task Scheduling:** Dynamic selection of tasks based on learning signals.
- **Directional Transfer Estimation:** Analysis of knowledge transfer between source and target tasks.
- **Learning Progress Monitoring:** Tracks task performance and learning progression.
- **Experience Replay:** Replay-based learning, including Hindsight Experience Replay (HER) for applicable goal-conditioned tasks.
- **Baseline Comparison:** Evaluation against Random, Uniform, Hard-First, and Learning-Progress scheduling.
- **Statistical Evaluation:** Performance analysis using multiple random seeds and statistical measures.

## System Architecture

The framework follows the pipeline below:

1. **Environment Initialisation:** Initialise multiple robotic manipulation tasks.
2. **Shared SAC Agent:** Train a common task-conditioned reinforcement learning agent.
3. **Performance Monitoring:** Track task success, reward, and learning progress.
4. **Transfer Estimation:** Estimate the directional influence of training on one task on another.
5. **Adaptive Scheduling:** Calculate task priorities using scheduling signals.
6. **Multi-Task Training:** Select tasks and update the shared policy.
7. **Evaluation:** Compare scheduling strategies using consistent experimental settings.

## Algorithms and Scheduling Strategies

| Algorithm / Strategy | Purpose |
|---|---|
| Soft Actor-Critic (SAC) | Off-policy reinforcement learning agent |
| Random Scheduling | Random task selection |
| Uniform Scheduling | Equal task allocation |
| Hard-First Scheduling | Prioritisation of difficult tasks |
| Learning-Progress Scheduling | Prioritisation using learning progress |
| Transfer-Aware Scheduling | Scheduling using difficulty, learning progress, and directional transfer |

## Experimental Environments

The framework is evaluated using simulated robotic manipulation benchmarks.

### Gymnasium-Robotics – Fetch

- FetchReach
- FetchReach-Tight
- FetchPush
- FetchPush-Wide

### Meta-World

- Drawer-Close
- Door-Open
- Reach
- Button-Press-Topdown

The environments provide simulated robotic tasks for evaluating multi-task learning and knowledge transfer.

## Technology Stack

- **Programming Language:** Python
- **Deep Learning:** PyTorch
- **Reinforcement Learning:** Soft Actor-Critic (SAC)
- **Simulation:** MuJoCo
- **Environment Interfaces:** Gymnasium, Gymnasium-Robotics, Meta-World
- **Configuration Management:** Hydra
- **Data Processing:** NumPy, Pandas, SciPy
- **Evaluation:** rliable
- **Visualisation:** Matplotlib, Plotly
- **Testing:** Pytest
- **Version Control:** Git and GitHub

## Repository Structure

```text
transfer-aware-multi-task-rl/
│
├── configs/          # Experiment and algorithm configurations
├── dashboard/        # Results dashboard
├── demo/             # Demonstration scripts
├── scripts/          # Experiment execution scripts
├── src/              # Core implementation
├── tests/            # Automated tests
│
├── Makefile          # Common execution commands
├── pyproject.toml    # Project configuration
├── requirements.lock # Dependency versions
├── README.md         # Project documentation
└── .gitignore        # Git ignore rules
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Namitha070810/transfer-aware-multi-task-rl.git

cd transfer-aware-multi-task-rl
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv

source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.lock
```

If the lock file is not a pip-compatible requirements file, follow the installation configuration in `pyproject.toml` instead.

### 4. Run the tests

```bash
make test
```

### 5. Run the pipeline smoke test

```bash
make pipeline-smoke
```

Refer to the Makefile and configuration files for additional experiment execution commands.

## Evaluation Metrics

The framework considers the following evaluation measures:

- Task Success Rate
- Average Cumulative Reward
- Sample Efficiency
- Training Time
- Cross-Task Performance
- Catastrophic Forgetting
- Success Area Under the Curve (AUC)
- Bootstrap Confidence Intervals

## Experimental Analysis

The experiments investigate:

- The effectiveness of adaptive scheduling compared with conventional task-selection strategies.
- The influence of learning progress on task allocation.
- The existence of asymmetric directional knowledge transfer.
- The effects of shared experience replay on multi-task performance.
- The relationship between transfer estimation and overall learning efficiency.

The evaluation also includes ablation studies to investigate the contribution of individual scheduling components.

## Reproducibility

The project is organised into modular components for environment configuration, agent training, task scheduling, transfer estimation, and evaluation.

Experiment configurations, random seeds, and saved training results are used to support reproducibility and consistent comparisons between scheduling strategies.

## Future Scope

- Improve online estimation of directional knowledge transfer.
- Investigate more effective adaptive replay mechanisms.
- Extend evaluation to larger and more diverse robotic task suites.
- Explore alternative multi-task reinforcement learning architectures.
- Investigate methods for reducing negative transfer and catastrophic forgetting.

## Authors

**Namitha K Ram**  
**Geethika S**

