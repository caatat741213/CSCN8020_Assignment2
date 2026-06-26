import matplotlib.pyplot as plt
import numpy as np

class PlotManager:

    # Class responsible for generating professional individual plots from training history data.

    def __init__(self, logger):
        self.logger = logger

    def _get_history_data(self, exp_name: str):
        # Internal helper to get history safely
        history = self.logger.history.get(exp_name)
        if not history:
            print(f"Experiment data for '{exp_name}' not found.")
            return None, None, None
        rewards = history["rewards"]
        steps = history["steps"]
        episodes = range(1, len(rewards) + 1)
        return episodes, rewards, steps

    def plot_total_reward(self, exp_name: str):
        # plot 1 Total reward or return per episode
        episodes, rewards, _ = self._get_history_data(exp_name)
        if episodes is None: return

        plt.figure(figsize=(10, 4))
        plt.plot(episodes, rewards, color='blue', alpha=0.5, label='Raw Return')
        plt.title("Total Reward or Return per Episode", fontsize=12, fontweight='bold')
        plt.xlabel("Episodes")
        plt.ylabel("Total Reward")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.show()

    def plot_steps_taken(self, exp_name: str):
        # plot 2: Steps taken per episode
        episodes, _, steps = self._get_history_data(exp_name)
        if episodes is None: return

        plt.figure(figsize=(10, 4))
        plt.plot(episodes, steps, color='orange', alpha=0.5, label='Raw Steps')
        plt.title("Steps Taken per Episode", fontsize=12, fontweight='bold')
        plt.xlabel("Episodes")
        plt.ylabel("Steps")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.show()

    def plot_average_return(self, exp_name: str, window_size: int = 50):
        # plot 3: Average return over time
        episodes, rewards, _ = self._get_history_data(exp_name)
        if episodes is None: return

        # Calculate moving average
        smoothed_rewards = np.convolve(rewards, np.ones(window_size)/window_size, mode='valid')
        padding = np.ones(window_size - 1) * smoothed_rewards[0]
        average_return_over_time = np.concatenate([padding, smoothed_rewards])

        plt.figure(figsize=(10, 4))
        plt.plot(episodes, average_return_over_time, color='darkblue', linewidth=2, label=f'MA ({window_size} eps)')
        plt.title("Average Return over Time", fontsize=12, fontweight='bold')
        plt.xlabel("Episodes")
        plt.ylabel("Moving Average Reward")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.show()