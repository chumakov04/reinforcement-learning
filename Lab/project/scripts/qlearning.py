"""
Q-learning (off-policy TD control) with epsilon-greedy exploration.
"""
import sys
from collections import defaultdict
import numpy as np


def epsilon_greedy_action(Q, state, nA, epsilon):
    """
    Chooses an epsilon-greedy action based on the state action function, observation and current epsilon value.
    Args:
        Q: Dictionary mapping state -> action values.
        state: Current state the agent is in.
        nA: Number of possible actions in the given environment.
        epsilon: Current epsilon value.

    Returns:
        action: The chosen action.
    """
    # every action gets epsilon / nA, the greedy action gets the rest on top
    prob = np.ones(nA) * epsilon / nA
    greedy = np.argmax(Q[state])
    prob[greedy] += 1 - epsilon
    action = np.random.choice(np.arange(nA), p = prob)
    return action


def calculate_new_Q(Q, reward, discount_factor, state, next_state, current_action, alpha):
    """
    Calculates the new Q value based on the given parameters.

    Args:
        Q: Dictionary mapping state -> action values.
        reward: Current reward achieved from the last step.
        discount_factor: float representing the discount factor to be used in the Q-learning algorithm.
        state: Current state the agent is in.
        next_state: The state after the step taken.
        current_action: Action agent has taken.
        alpha: This is a float representing the learning rate to be used in the Q-learning algorithm.
    """
    # TD target = R + gamma * max_a Q(S', a)
    td_target = reward + discount_factor * np.max(Q[next_state])
    # TD error = TD target - current estimate
    td_error = td_target - Q[state][current_action]
    # Q(S, A) <- Q(S, A) + alpha * TD error
    Q[state][current_action] += alpha * td_error


def q_learning(env, num_episodes, discount_factor = 1.0, alpha = 0.7, epsilon = 0.3):
    """
    Implementation of the Q-learning algorithm.

    Args:
        env: OpenAI environment.
        num_episodes: This is an integer representing the number of episodes of interaction with the environment that the Q-learning algorithm should run for.
        discount_factor: This is a float representing the discount factor to be used in the Q-learning algorithm.
        alpha: This is a float representing the learning rate to be used in the Q-learning algorithm.
        epsilon: This is a float representing the exploration rate to be used in the Q-learning algorithm.

    Returns:
        A tuple (Q, stats).
        Q is a dictionary mapping state -> action values.
        episode_lengths is an array holding the lengths of each episode (how many steps have been taken)
        episode_rewards is an array holding the achieved reward of each episode
    """
    # a state seen for the first time starts with 0 for every action
    Q = defaultdict(lambda: np.zeros(env.nA))

    episode_lengths = np.zeros(num_episodes)
    episode_rewards = np.zeros(num_episodes)

    for i_episode in range(num_episodes):
        # progress, every 100 episodes
        if (i_episode + 1) % 100 == 0:
            print("\rEpisode {}/{}.".format(i_episode + 1, num_episodes), end = "")
            sys.stdout.flush()

        state = env.reset()

        while True:
            action = epsilon_greedy_action(Q, state, env.nA, epsilon)
            next_state, reward, done, _ = env.step(action)
            calculate_new_Q(Q, reward, discount_factor, state, next_state, action, alpha)
            episode_lengths[i_episode] += 1
            episode_rewards[i_episode] += reward

            if done:
                break
            state = next_state

    return Q, episode_lengths, episode_rewards
