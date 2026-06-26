import numpy as np

class QLearningAgent:
    
    # Responsible for the behavior of the Q-Learning agent, the maintenance of the Q-Table, and the execution of value update formulas.

    def __init__(self, state_size: int, action_size: int, 
                 alpha: float = 0.1, epsilon: float = 0.1, gamma: float = 0.9):
        self.state_size = state_size
        self.action_size = action_size
        self.alpha = alpha       # Learning Rate
        self.epsilon = epsilon   # Exploration Factor
        self.gamma = gamma       # Discount Factor
        
        # Initialize the Q-Table with zeros, where rows represent states and columns represent actions.
        self.q_table = np.zeros((self.state_size, self.action_size))

    def choose_action(self, state: int) -> int:

        # Choose an action using the Epsilon-Greedy policy.
        #If random < epsilon -> Explore randomly, 
            #Else -> A* = argmax Q(s,a)

        if np.random.uniform(0, 1) < self.epsilon:
            return np.random.choice(self.action_size) #Exploration
        else:
            max_actions = np.where(self.q_table[state] == np.max(self.q_table[state]))[0] # Exploitation

            # Break ties arbitrarily if multiple actions share the maximum Q-value
            return np.random.choice(max_actions) 

    def update_q_table(self, state: int, action: int, reward: int, next_state: int):

        # Q(s, a) = Q(s, a) + alpha * [R + gamma * max(Q(s', a')) - Q(s, a)]
        self.q_table[state, action] = self.q_table[state, action] + self.alpha * (
            reward + self.gamma * np.max(self.q_table[next_state]) - self.q_table[state, action])