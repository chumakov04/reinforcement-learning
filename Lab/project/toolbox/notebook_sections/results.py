"""
Helpers for the Results section
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from tabular.environment_8 import MOVES, TIME_COST, MOVE_COST, COLLISION_COST
from tabular.evaluation import rollout, calculate_cost, summarize
from notebook_sections.drawing import ROBOT_COLORS, draw_dirt, plot_moving_average

# small sideways shift of each path, so the two paths stay visible where they overlap
PATH_SHIFTS = (-0.12, 0.12)
# names of the 5 actions of one robot, in the order of MOVES
ACTION_NAMES = ("UP", "RIGHT", "DOWN", "LEFT", "WAIT")


def plot_episode_stats(episode_lengths, episode_rewards):
    """
    Plotting the statistics of the training process.

    Args:
        episode_lengths is an array holding the lengths of each episode (how many steps have been taken)
        episode_rewards is an array holding the achieved reward of each episode
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize = (12, 4))
    plot_moving_average(ax1, episode_lengths, "steps", "steps over time")
    plot_moving_average(ax2, episode_rewards, "total reward", "reward over time")
    plt.show()


def summary_table(q_table, base_res):
    """
    Puts the mean and spread of Q-learning over the seeds next to the baseline.

    Args:
        q_table: DataFrame from tabular/evaluate_seeds(), one row per seed.
        base_res: Results array of the baseline from tabular/evaluate().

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
        q_results: List of results arrays from tabular/evaluate_seeds() or semi_gradient/evaluate_linear_seeds().
        base_res: Results array of the baseline from tabular/evaluate().

    Returns:
        table: DataFrame with one row per seed.
    """
    rows = []
    for res in q_results:
        # columns of results 0 success, 1 steps, 2 moves, 3 collisions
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


def get_robot_path(states, robot, shift):
    """
    Collects the cells of one robot over the whole episode.

    Args:
        states: List of states (pos1, pos2, dirt) from tabular/rollout().
        robot: 0 for robot 1, 1 for robot 2.
        shift: Small offset added to every cell, so overlapping paths stay visible.

    Returns:
        path: Array of shape (number of states, 2) with the shifted (row, col) of the robot.
    """
    path = []
    for state in states:
        # state[0] is pos1, state[1] is pos2
        path.append(state[robot])
    path = np.array(path) + shift
    return path


def draw_robot_path(ax, path, color, label):
    """
    Draws the path of one robot as a line with dots and marks its start cell with a big circle.

    Args:
        ax: Matplotlib axis to draw on.
        path: Array of (row, col) cells from notebook_sections/get_robot_path().
        color: Colour of this robot.
        label: Legend label, e.g. "robot 1".
    """
    # x = column, y = row
    ax.plot(path[:, 1], path[:, 0], "-o", color = color, ms = 3, label = label)
    # start cell at the dock
    ax.scatter(path[0, 1], path[0, 0], s = 120, color = color, edgecolor = "black")


def plot_paths(ax, env, states, moves, collisions, title):
    """
    Draws walls, dirt and both robots' paths of one episode.

    Args:
        ax: Matplotlib axis to draw on.
        env: CleaningEnv, gives walls and dirt_cells.
        states: List of states from tabular/rollout().
        moves: Total robot moves from tabular/rollout().
        collisions: Number of collisions from tabular/rollout().
        title: Name of the policy, e.g. "Q-learning" or "baseline".
    """
    # walls in grey, vmax = 1.5 keeps them mid grey instead of black
    ax.imshow(env.walls, cmap = "Greys", vmin = 0, vmax = 1.5)
    # states[0][2] is the dirt tuple of the start state
    draw_dirt(ax, env.dirt_cells, states[0][2])
    for robot in range(2):
        path = get_robot_path(states, robot, PATH_SHIFTS[robot])
        draw_robot_path(ax, path, ROBOT_COLORS[robot], f"robot {robot + 1}")
    # number of steps = number of states minus the start state
    steps = len(states) - 1
    # cost = what Q-learning minimises, G = 10 * k - cost
    cost = TIME_COST * steps + MOVE_COST * moves + COLLISION_COST * collisions
    ax.set_title(f"{title}: {steps} steps, {moves} moves, cost {cost}")
    ax.set_xticks(range(env.walls.shape[1]))
    ax.set_yticks(range(env.walls.shape[0]))
    ax.legend(loc = "upper left", fontsize = 7)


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
    # column names in the order a = 5 * a1 + a2
    # e.g. "WAIT,UP" for a = 20
    columns = []
    for a1 in range(len(ACTION_NAMES)):
        for a2 in range(len(ACTION_NAMES)):
            columns.append(ACTION_NAMES[a1] + "," + ACTION_NAMES[a2])
    # the state (pos1, pos2, dirt) becomes a 3 level row index
    index = pd.MultiIndex.from_tuples(states, names = ["robot 1", "robot 2", "dirt"])
    q_df = pd.DataFrame(values, index = index, columns = columns)
    q_df = q_df.sort_index()
    return q_df


def plot_joint_q(ax, Q, state, title):
    """
    Draws the 25 Q-values of one state as a 5 x 5 table, the greedy joint action framed in red.

    Args:
        ax: Matplotlib axis to draw on.
        Q: Dictionary mapping state -> action values.
        state: Tuple (pos1, pos2, dirt).
        title: Title of the plot.
    """
    # a = 5 * a1 + a2
    # 25 values fill a 5 by 5 table with row a1 and column a2
    table = Q[state].reshape(len(MOVES), len(MOVES))
    ax.imshow(table, cmap = "viridis")
    # write every Q-value into its cell
    # x = column = a2, y = row = a1
    for a1 in range(len(MOVES)):
        for a2 in range(len(MOVES)):
            ax.text(a2, a1, f"{table[a1, a2]:.1f}", ha = "center", va = "center", color = "white", fontsize = 8)
    # greedy joint action pi(s) = argmax_a Q(s, a)
    # (CHECK env.step())
    best = np.argmax(Q[state])
    best_a1 = best // len(MOVES)
    best_a2 = best % len(MOVES)
    # red frame around that cell
    ax.add_patch(Rectangle((best_a2 - 0.5, best_a1 - 0.5), 1, 1, fill = False, edgecolor = "red", linewidth = 2.5))
    ax.set_xticks(range(len(MOVES)), ACTION_NAMES)
    ax.set_yticks(range(len(MOVES)), ACTION_NAMES)
    ax.set_xlabel("robot 2 action")
    ax.set_ylabel("robot 1 action")
    ax.set_title(title)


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
        # start state -> both robots at the dock
        state = env.reset(dirt = situations[i])
        plot_joint_q(axes[0, i], Q, state, f"start, dirt {situations[i]}")
    plt.tight_layout()
    plt.show()
