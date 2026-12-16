"""Q-learning"""
import sys
import numpy as np
from collections import defaultdict
import pandas as pd
import matplotlib.pyplot as plt

def epsilon_greedy_action(Q, state, nA, epsilon):
    """epsilon-greedy action from Q."""
    prob = np.ones(nA) * epsilon / nA
    greedy = np.argmax(Q[state])
    prob[greedy] += 1 - epsilon
    action = np.random.choice(np.arange(nA), p = prob)

    return action

def calculate_new_Q(Q, reward, discount_factor, state, next_state, current_action, alpha):
    """Q(S,A) += alpha * (R + gamma * max_a Q(S',a) - Q(S,A))."""
    TD_t = reward + discount_factor * np.max(Q[next_state])
    TD_e = TD_t - Q[state][current_action]
    Q[state][current_action] += alpha * TD_e

def q_learning(env, num_episodes, discount_factor=1.0, alpha=0.5, epsilon=0.1):
    """Q-learning loop. Returns Q, episode_lengths, episode_rewards."""
    Q = defaultdict(lambda: np.zeros(env.nA))

    episode_lengths = np.zeros(num_episodes)
    episode_rewards = np.zeros(num_episodes)

    for i_episode in range(num_episodes):
        if (i_episode + 1) % 100 == 0:
            print("\rEpisode {}/{}.".format(i_episode + 1, num_episodes), end="")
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

def moving_av(values, window=1000):
    """window 20 -> 1000 for 100k episodes."""
    return pd.Series(values).rolling(window).mean()

def plot_stat(ax, values, ylabel, title):
    ax.plot(moving_av(values), color='red')
    ax.set_xlabel('episode')
    ax.set_ylabel(ylabel)
    ax.set_title(title)

def plot_episode_stats(episode_lengths, episode_rewards):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    plot_stat(ax1, episode_lengths, "steps", "steps over time")
    plot_stat(ax2, episode_rewards, "total reward", "reward over time")
    plt.show()
