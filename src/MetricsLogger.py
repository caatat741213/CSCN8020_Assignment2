import logging
import os
from typing import Dict, List

class MetricsLogger:

    #Responsible for recording key events and experimental data during the training process, and outputting logs to a designated file.

    def __init__(self, log_filename: str = "qlearning_experiments.log"):
        self.log_filename = log_filename
        self._configure_logger()
        
        # used to store various experimental indicators
        self.history: Dict[str, Dict[str, List]] = {}

    def _configure_logger(self):
       # Configure log output format and processor.
        self.logger = logging.getLogger("CSCN8020_Assignment2_Logger")
        self.logger.setLevel(logging.INFO)
        
        # Avoid adding Handlers repeatedly
        if not self.logger.handlers:
            formatter = logging.Formatter('[%(asctime)s] %(levelname)s: %(message)s', '%Y-%m-%d %H:%M:%S')
            
            # output to file
            file_handler = logging.FileHandler(self.log_filename, mode='w', encoding='utf-8')
            file_handler.setFormatter(formatter)
            self.logger.addHandler(file_handler)
            
            # Stream handler (output to console)
            console_handler = logging.StreamHandler()
            console_handler.setFormatter(formatter)
            self.logger.addHandler(console_handler)

    def log_experiment_start(self, exp_name: str, hyperparameters: dict):
        # Record the start of the experiment and hyperparameters
        self.logger.info("="*50)
        self.logger.info(f"Starting experiment: {exp_name}") 
        self.logger.info(f"Hyperparameters: {hyperparameters}") 
        self.logger.info("="*50)
        
        # Initialize the data recording for this experiment
        self.history[exp_name] = {
            "rewards": [],
            "steps": []
        }

    def log_progress(self, episode: int, total_episodes: int, reward: float, steps: int, interval: int = 100):
        # Record training progress at reasonable intervals to avoid excessively large log files.
        
        if episode % interval == 0 or episode == total_episodes:
            self.logger.info(f"Episode {episode}/{total_episodes} -> Total Reward: {reward:.1f} | Total Steps: {steps}") 

    def log_experiment_end(self, exp_name: str, avg_reward: float, avg_steps: float):
        #Record the final metrics at the end of the experiment 

        self.logger.info(f"Experiment completed: {exp_name}")
        self.logger.info(f"Average reward over last 100 episodes: {avg_reward:.2f}") 
        self.logger.info(f"Average steps over last 100 episodes: {avg_steps:.2f}\n") 

    def record_metrics(self, exp_name: str, episode_reward: float, episode_steps: int):
        #The raw data from each round is stored in memory for subsequent plotting.

        if exp_name in self.history:
            self.history[exp_name]["rewards"].append(episode_reward) 
            self.history[exp_name]["steps"].append(episode_steps)