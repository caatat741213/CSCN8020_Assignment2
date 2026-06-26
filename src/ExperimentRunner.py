import numpy as np
from src.TaxiEnvironmentManager import TaxiEnvironmentManager
from src.QLearningAgent import QLearningAgent
from src.MetricsLogger import MetricsLogger

class ExperimentRunner:

    # Core class responsible for controlling the full Q-Learning training loop and experiment workflows.

    def __init__(self, env_manager: TaxiEnvironmentManager, logger: MetricsLogger):
        self.env_manager = env_manager
        self.logger = logger

    def run_experiment(self, agent: QLearningAgent, exp_name: str, total_episodes: int = 2000, log_interval: int = 100):
        # Q-Learning （Off-policy TD control）for establishing π → π*
        
        # Log experiment start and hyperparameters
        hyperparams = {"alpha": agent.alpha, "epsilon": agent.epsilon, "gamma": agent.gamma}
        self.logger.log_experiment_start(exp_name, hyperparams)

        # Loop for each episode:
        for episode in range(1, total_episodes + 1):
            # Initialize S
            state, _ = self.env_manager.reset()
            terminated = False
            truncated = False
            
            episode_reward = 0
            episode_steps = 0

            # Loop for each step of episode:
            while not (terminated or truncated):

                # Choose A from S using policy derived from Q (e.g., e-greedy)
                action = agent.choose_action(state)
                
                # Take action A, observe R, S'
                next_state, reward, terminated, truncated, _ = self.env_manager.step(action)
                
                # Q(S, A) <- Q(S, A) + alpha * [ R + gamma * max_a Q(S', a) - Q(S, A) ]
                agent.update_q_table(state, action, reward, next_state)
                
                # S <- S'
                state = next_state
                
                # Accumulate training metrics
                episode_reward += reward
                episode_steps += 1

            # Record raw metrics for each episode into memory
            self.logger.record_metrics(exp_name, episode_reward, episode_steps)
            
            # Log progress at reasonable intervals to avoid oversized files
            self.logger.log_progress(episode, total_episodes, episode_reward, episode_steps, interval=log_interval)

        # Calculate final performance of the last 100 episodes
        last_100_rewards = self.logger.history[exp_name]["rewards"][-100:]
        last_100_steps = self.logger.history[exp_name]["steps"][-100:]
        
        avg_reward = np.mean(last_100_rewards)
        avg_steps = np.mean(last_100_steps)
        
        self.logger.log_experiment_end(exp_name, avg_reward, avg_steps)
        return avg_reward, avg_steps