import gymnasium as gym

class TaxiEnvironmentManager:

    # Responsible for the initialization, reset, operation, and lifecycle management of the Taxi Gymnasium environment.

    def __init__(self, env_name: str = "Taxi-v4"):
        self.env_name = env_name
        self.env = None
        self.create_env()

    def create_env(self):
        # Setting up a Gymnasium environment
        self.env = gym.make(self.env_name)
        return self.env

    def reset(self, seed: int = None):
        # Reset the environment and return to its initial state
        state, info = self.env.reset(seed=seed)
        return state, info

    def step(self, action: int):
        # Execute the action and return the next state, reward, termination and truncation flags, and other information
        next_state, reward, terminated, truncated, info = self.env.step(action)
        return next_state, reward, terminated, truncated, info

    def close(self):
        # Close the environment
        if self.env:
            self.env.close()

    @property
    def action_space_size(self) -> int:
        # Get the action space size (down,up,right,left,pickup,dropoff) should be 6
        return self.env.action_space.n

    @property
    def state_space_size(self) -> int:
        # Get the state space size (25 taxi positions * 5 passenger locations * 4 destination locations = 500)
        return self.env.observation_space.n