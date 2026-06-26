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
├── img/                         # Directory containing generated analysis charts
│   ├── chart1_learning_rate.png # Task 3: Alpha tuning analysis
│   ├── chart2_exploration.png   # Task 3: Epsilon tuning analysis
│   └── chart4_best_combo.png    # Task 4: Best combination vs Baseline comparison
└── src/                         # Object-Oriented Python modules
    ├── __init__.py              # Package initialization
    ├── TaxiEnvironmentManager.py# Core Gym wrapper for simulation setup/teardown
    ├── QLearningAgent.py        # Core Q-Learning algorithmic decision logic
    ├── MetricsLogger.py         # Handles persistent textual logging
    ├── ExperimentRunner.py      # Orchestrates training episodes and trials
    └── PlotManager.py           # Generates standard evaluation plots

```

## 🧠 Q-Learning Implementation Description

The agent utilizes a tabular Temporal-Difference (TD) learning method ($Q$-learning) to maximize long-term cumulative rewards based on the Bellman Equation:

* **State Space (S):** 500 discrete states representing taxi locations, passenger positions, and destination grids.
* **Action Space (A):** 6 discrete moves (South, North, East, West, Pick-up, Drop-off).
* **Policy:** An $\epsilon$-greedy policy explicitly balances exploration and exploitation via `QLearningAgent.choose_action()`.
* **Update Mechanism:** Values are updated immediately inside `QLearningAgent.update()` after observing the current reward ($R$) and subsequent state ($S'$) served dynamically by the live environment step loop.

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