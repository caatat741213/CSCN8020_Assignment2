# CSCN8020 - Assignment 2: Taxi Gymnasium Environment with Q-Learning

## 👤 Student Information
* **Name:** Chao-Chung,Liu
* **Student ID:** 9067679
* **Repository Link:** https://github.com/caatat741213/CSCN8020_Assignment2.git

## 📝 Project Summary
This reinforcement learning project implements a Tabular Q-Learning agent from scratch using Object-Oriented Programming (OOP) to solve the OpenAI Gym `Taxi-v4` grid environment. The project evaluates how changing hyperparameter constraints impacts learning efficiency, stable convergence, and agent behavior over 2000 episodes.

## 📁 Repository Structure

```text
.
├── .gitignore                   # Git ignore configuration
├── README.md                    # Project documentation and summary
├── CSCN8020_Assignment2.ipynb    # Main experimental Jupyter Notebook
├── qlearning_experiments.log    # Structured text log file tracking performance
├── img/                         # Supporting images
└── src/                         # Object-Oriented Python modules
    ├── __init__.py              # Package initialization
    ├── TaxiEnvironmentManager.py# Core Gym wrapper for simulation setup/teardown
    ├── QLearningAgent.py        # Core Q-Learning algorithmic decision logic
    ├── MetricsLogger.py         # Handles persistent textual logging
    ├── ExperimentRunner.py      # Orchestrates training episodes and trials
    └── PlotManager.py           # Generates standard evaluation plots

```

## 🧠 Q-Learning Implementation Description

Our implementation systematically solves the Taxi-v3 problem through four distinct experimental phases:

* **Task 1 & 2: OOP Framework & Baseline Training**

  We structured the algorithm using custom object-oriented modules (`QLearningAgent` and `ExperimentRunner`). The agent uses a tabular memory map ($Q$-table) over 500 states and 6 actions, guided by an $\epsilon$-greedy strategy. The baseline agent completed 2,000 episodes with parameters $\alpha = 0.1$, $\epsilon = 0.1$, and $\gamma = 0.9$, automatically exporting full execution logs to `qlearning_experiments.log` and generating three baseline training curves.

* **Task 3: Controlled Hyperparameter Sensitivity Testing**

  To evaluate learning efficiency, we isolated individual parameter impacts across two distinct chart groups. In Chart 1, we tested learning rates ($\alpha = 0.01, 0.001, 0.2, 0.5$) with a fixed Epsilon. In Chart 2, we tested exploration factors ($\epsilon = 0.2, 0.3, 0.7$) with a fixed Alpha. The results revealed that extreme exploration ($\epsilon = 0.7$) creates unstable random driving, while an aggressive update rate ($\alpha = 0.5$) maximizes reward propagation without breaking table stability.

* **Task 4: Optimal Combination Verification**

  Based on empirical data from Task 3, we engineered a customized "Best Combination" using the absolute champion parameters ($\alpha = 0.5$ and $\epsilon = 0.1$). We re-ran the full 2,000-episode training cycle and verified its convergence behavior. The final comparison proved that this specific pairing drastically outpaces the original baseline in learning velocity while maintaining identical, penalty-free convergence stability in the late game.


## 🛠️ Instructions to run the notebook

1. Clone the repository:

```bash
git clone https://github.com/caatat741213/CSCN8020_Assignment2.git
cd CSCN8020_Assignment2
```

2. Create and activate a virtual environment:

```bash
#Windows
python -m venv .venv
.venv\Scripts\activate

# macOS/Linux:
python3 -m venv .venv
source .venv/bin/activate
```

3. Install the required packages:

```bash
pip install -r requirements.txt
```

4. Open Jupyter:

```bash
jupyter notebook CSCN8020_Assignment2.ipynb
```

5. Run the notebook from top to bottom.

## References
* **Textbook:** Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press.
* **Development Library:** [Gymnasium Documentation](https://gymnasium.farama.org/) - Used as the standard API for environment creation.
* **Course Code References:**
* HelloGymMaze Example: [HelloGymMaze](https://github.com/ProfEspinosaAIML/HelloGymMaze.git)
* Temporal-Difference Learning: [lec5_TD](https://github.com/CSCN8020/playground/tree/main/lec5_TD)
* Exploration Strategies: [lec6_exploration_strategies](https://github.com/CSCN8020/playground/tree/main/lec6_exploration_strategies)