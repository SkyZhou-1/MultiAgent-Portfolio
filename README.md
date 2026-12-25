# Multi-agent Coordination with Tabular Q-Learning

An independent Q-learning experiment in a 5 × 5 grid world. Four agents learn to transport packages from a variable pickup location (A) to a fixed delivery location (B), while balancing collision avoidance and a limited step budget.

## What this project demonstrates

- **Environment modeling:** grid-world state transitions, delivery phases, collision detection, and reward signals.
- **Decentralized reinforcement learning:** each agent maintains its own Q-table and selects actions using an ε-greedy policy.
- **Training design:** a shared 1.5-million-agent-step training budget, linear learning-rate and exploration schedules, and separate training and fixed-policy evaluation loops.
- **Experiment analysis:** recorded success rates and collision counts, along with plots of training behavior.

## Environment and approach

| Parameter | Value |
| --- | ---: |
| Grid size | 5 × 5 |
| Agents | 4 |
| Maximum training agent steps | 1,500,000 |
| Maximum training episodes | 50,000 |
| Maximum rounds per episode | 180 |
| Delivery step limit | 25 |
| Initial random seed | 71 |

Each agent learns independently using the tabular Q-learning update:

$$
Q(s,a) \leftarrow Q(s,a) + \alpha [r + \gamma \max_{a'} Q(s',a') - Q(s,a)].
$$

The state incorporates position, package status, and delivery phase. The reward function encourages deliveries and penalizes collisions and exceeding the delivery step limit. The learning rate (α) decays from 0.44 to 0.02 and exploration (ε) from 1.0 to 0.01 over the first 78% of the training-step budget. The discount factor (γ) is 0.95.

## Recorded experiment results

| Metric | Training | Fixed-policy evaluation |
| --- | ---: | ---: |
| Episodes | 8,837 | 384 |
| Successful scenarios | 5,064 | 314 |
| Scenario success rate | 57.30% | **81.77%** |
| Collisions | 35,674 | 104 |

Training includes exploration and changing policies; the evaluation uses greedy action selection (ε = 0) without updating the Q-tables. These are results from the original experiment in the same grid-world setting, not a comparison against an external benchmark or evidence of generalization to arbitrary environments.

![Original training results](training_results.png)

## Getting started

Use Python 3 in a local virtual environment.

```bash
python -m pip install -r requirements.txt
python -m jupyter notebook
```

Open `multiagent_qlearning.ipynb` and run the cells in order. The full experiment uses up to 1.5 million training agent steps. The notebook is supplied without cached execution outputs; running it regenerates the results and plots. Exact reproducibility can depend on runtime and package versions. The portfolio code was verified using Python 3.12.16, NumPy 2.3.5, and Matplotlib 3.10.8; both recorded success rates and collision counts were reproduced.

## Repository structure

```text
multiagent_qlearning.ipynb   Main experiment and implementation
notebook_report.pdf         Original notebook export with identifying details removed
training_results.png        Original recorded training figure
requirements.txt            Python/Jupyter dependencies
.gitignore                  Local environments, caches, and serialized model files
README.md                   Project overview and results
```

This is a portfolio presentation of a coursework project. The original algorithm and numeric parameters are retained. The original supplementary notebook used equivalent executable code, so the portfolio keeps a single canonical notebook.
