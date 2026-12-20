"""
Helpers for the Varying parameters section
"""
import numpy as np
import matplotlib.pyplot as plt
from q_learning.q_learning import q_learning
from q_learning.evaluation import evaluate_seeds
from notebook_sections.drawing import moving_average


def train_per_value(env, n_episodes, name, values, seed = 0):
    """
    Trains one Q-table for every value of one q_learning parameter, all other settings stay the same.

    Args:
        env: CleaningEnv.
        n_episodes: Number of training episodes per value.
        name: Name of the q_learning argument to vary, "alpha" or "epsilon".
        values: List of values to try, e.g. [0.1, 0.3, 0.5].
        seed: Seed used for every value.

    Returns:
        A tuple (Qs, lengths_list).
        Qs is a list with one Q-table per value.
        lengths_list is a list with the episode lengths of every training run.
    """
    Qs = []
    lengths_list = []
    for value in values:
        # same seed for every value, so only the parameter changes
        np.random.seed(seed)
        # e.g. {"alpha": 0.3} is passed on as q_learning(env, n_episodes, alpha = 0.3)
        setting = {name: value}
        Q, episode_lengths, episode_rewards = q_learning(env, n_episodes, **setting)
        Qs.append(Q)
        lengths_list.append(episode_lengths)
        print(f"{name} {value}: {len(Q)} states visited")
    return Qs, lengths_list


def parameter_table(env, name, values, Qs):
    """
    Evaluates the greedy policy of every Q-table on all dirt situations, one row per parameter value.

    Args:
        env: CleaningEnv.
        name: Name of the varied parameter, used as the index name.
        values: List of the parameter values, in the same order as Qs.
        Qs: List of Q-tables from train_per_value().

    Returns:
        A tuple (results, table).
        results is a list with one results array from evaluate() per value.
        table is a DataFrame with one summary row per value.
    """
    results, table = evaluate_seeds(env, Qs)
    # rows are parameter values here, not seeds
    table.index = values
    table.index.name = name
    return results, table


def plot_parameter_curves(name, values, lengths_list):
    """
    Draws the training episode length (moving average) of every parameter value in one plot.

    Args:
        name: Name of the varied parameter, used in the legend and title, e.g. "α".
        values: List of the parameter values.
        lengths_list: List of episode lengths from train_per_value().
    """
    fig, ax = plt.subplots(figsize = (8, 4))
    for i in range(len(values)):
        ax.plot(moving_average(lengths_list[i]), label = f"{name} = {values[i]}")
    ax.set_xlabel("episode")
    ax.set_ylabel("steps")
    ax.set_title(f"training episode length for different {name}")
    ax.legend()
    plt.show()