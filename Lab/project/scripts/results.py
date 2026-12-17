"""
Helpers for the Results section
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from environment import evaluate, summarize, calculate_cost
from visualization import ACTION_NAMES, rollout, plot_paths, plot_joint_q


def make_greedy_policy(Q):
    """
    Turns a Q-table into a greedy policy (argmax, no exploration).

    Args:
        Q: Dictionary mapping state -> action values.

    Returns:
        policy: Function that maps state -> greedy joint action, it keeps its own Q-table.
    """
    def policy(state):
        # pi(s) = argmax_a Q(s, a)
        return int(np.argmax(Q[state]))
    return policy


def evaluate_seeds(env, Qs):
    """
    Evaluates the greedy policy of every Q-table on all dirt situations.

    Args:
        env: CleaningEnv.
        Qs: List of Q-tables, one per seed.

    Returns:
        A tuple (results, table).
        results is a list with one results array from evaluate() per seed.
        table is a DataFrame with one summary row per seed.
    """
    results = []
    rows = []
    for Q in Qs:
        res = evaluate(env, make_greedy_policy(Q))
        results.append(res)
        rows.append(summarize(res))
    table = pd.DataFrame(rows)
    table.index.name = "seed"
    return results, table


def summary_table(q_table, base_res):
    """
    Puts the mean and spread of Q-learning over the seeds next to the baseline.

    Args:
        q_table: DataFrame from evaluate_seeds(), one row per seed.
        base_res: Results array of the baseline from evaluate().

    Returns:
        summary: DataFrame with the columns Q-mean, Q-std and baseline.
    """
    summary = pd.DataFrame({
        "Q-mean": q_table.mean(),
        "Q-std": q_table.std(),
        "baseline": pd.Series(summarize(base_res)),
    })
    return summary


def compare_situations(q_results, base_res):
    """
    Counts for every seed in how many dirt situations Q-learning beats the baseline.

    Args:
        q_results: List of results arrays from evaluate_seeds().
        base_res: Results array of the baseline from evaluate().

    Returns:
        table: DataFrame with one row per seed.
    """
    rows = []
    for res in q_results:
        # columns of res: 0 success, 1 steps, 2 moves, 3 collisions
        # negative difference = Q-learning needs less than the baseline
        d_steps = res[:, 1] - base_res[:, 1]
        d_moves = res[:, 2] - base_res[:, 2]
        d_cost = calculate_cost(res) - calculate_cost(base_res)
        rows.append({
            "faster": (d_steps < 0).sum(),
            "same steps": (d_steps == 0).sum(),
            "slower": (d_steps > 0).sum(),
            "fewer moves": (d_moves < 0).sum(),
            "lower cost": (d_cost < 0).sum(),
        })
    table = pd.DataFrame(rows)
    table.index.name = "seed"
    return table


def make_q_dataframe(Q):
    """
    Writes the whole Q-table as a DataFrame: one row per visited state, one column per joint action.

    Args:
        Q: Dictionary mapping state -> action values.

    Returns:
        q_df: DataFrame with the rows sorted by (robot 1, robot 2, dirt).
    """
    states = list(Q.keys())
    values = []
    for state in states:
        values.append(Q[state])
    # column names in the order a = 5 * a1 + a2, e.g. "WAIT,UP" for a = 20
    columns = []
    for a1 in range(len(ACTION_NAMES)):
        for a2 in range(len(ACTION_NAMES)):
            columns.append(ACTION_NAMES[a1] + "," + ACTION_NAMES[a2])
    # the state (pos1, pos2, dirt) becomes a 3 level row index
    index = pd.MultiIndex.from_tuples(states, names = ["robot 1", "robot 2", "dirt"])
    q_df = pd.DataFrame(values, index = index, columns = columns)
    q_df = q_df.sort_index()
    return q_df


def plot_path_comparison(env, q_policy, base_policy, situations):
    """
    Draws the paths of Q-learning (left) and the baseline (right), one row per dirt situation.

    Args:
        env: CleaningEnv.
        q_policy: Greedy Q-learning policy, state -> joint action.
        base_policy: Baseline policy, state -> joint action.
        situations: List of dirt situations, e.g. [(0, 0, 0, 1, 0, 1), (1, 1, 1, 1, 1, 1)].
    """
    # squeeze = False keeps axes 2D, also for a single situation
    fig, axes = plt.subplots(len(situations), 2, figsize = (10, 5 * len(situations)), squeeze = False)
    for row in range(len(situations)):
        dirt = situations[row]
        states, moves, collisions = rollout(env, q_policy, dirt)
        plot_paths(axes[row, 0], env, states, moves, collisions, "Q-learning")
        states, moves, collisions = rollout(env, base_policy, dirt)
        plot_paths(axes[row, 1], env, states, moves, collisions, "baseline")
    plt.tight_layout()
    plt.show()


def plot_start_q(env, Q, situations):
    """
    Draws the 25 Q-values of the start state for every dirt situation.

    Args:
        env: CleaningEnv.
        Q: Dictionary mapping state -> action values.
        situations: List of dirt situations.
    """
    fig, axes = plt.subplots(1, len(situations), figsize = (5.5 * len(situations), 5), squeeze = False)
    for i in range(len(situations)):
        # start state: both robots at the dock
        state = env.reset(dirt = situations[i])
        plot_joint_q(axes[0, i], Q, state, f"start, dirt {situations[i]}")
    plt.tight_layout()
    plt.show()
