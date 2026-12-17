"""
Drawing and recording episodes
A rollout plays one episode with a fixed policy, plot_paths draws both robots' paths on the grid.
record_episode and save_replay write the episodes for replay.html, plot_joint_q and plot_distance_map
draw one state's Q-values and one BFS distance map, plot_episode_stats draws the learning curves.
"""
import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from environment import SHAPE, MOVES, TIME_COST, MOVE_COST, COLLISION_COST

# colour of robot 1 and robot 2
ROBOT_COLORS = ("tab:blue", "tab:orange")
# small sideways shift of each path, so the two paths stay visible where they overlap
PATH_SHIFTS = (-0.12, 0.12)
# names of the 5 actions of one robot, in the order of MOVES
ACTION_NAMES = ("UP", "RIGHT", "DOWN", "LEFT", "WAIT")


def rollout(env, choose_action, dirt):
    """
    Plays one episode from a given dirt situation with a fixed policy (no learning).

    Args:
        env: CleaningEnv.
        choose_action: Function that maps state -> joint action (greedy Q or baseline).
        dirt: Dirt situation to start from, e.g. (1, 1, 1, 1, 1, 1).

    Returns:
        A tuple (states, moves, collisions).
        states is the list of all visited states, the start state included.
        moves is the total number of robot moves in the episode.
        collisions is the number of collisions in the episode.
    """
    state = env.reset(dirt = dirt)
    states = [state]
    moves = 0
    collisions = 0
    done = False
    while not done:
        action = choose_action(state)
        state, _, done, info = env.step(action)
        states.append(state)
        moves += info["moves"]
        collisions += int(info["collision"])
    return states, moves, collisions


def get_robot_path(states, robot, shift):
    """
    Collects the cells of one robot over the whole episode.

    Args:
        states: List of states (pos1, pos2, dirt) from rollout().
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


def draw_dirt(ax, dirt_cells, dirt):
    """
    Draws a brown square on every cell that is dirty at the start of the episode.

    Args:
        ax: Matplotlib axis to draw on.
        dirt_cells: Tuple of all dirt cells, e.g. env.dirt_cells.
        dirt: Tuple of 0/1 flags of the start state, dirt[i] == 1 if dirt cell i is dirty.
    """
    for i in range(len(dirt_cells)):
        if dirt[i] == 1:
            row, col = dirt_cells[i]
            # scatter takes (x, y) = (col, row)
            ax.scatter(col, row, s = 250, marker = "s", color = "saddlebrown", alpha = 0.5)


def draw_robot_path(ax, path, color, label):
    """
    Draws the path of one robot as a line with dots and marks its start cell with a big circle.

    Args:
        ax: Matplotlib axis to draw on.
        path: Array of (row, col) cells from get_robot_path().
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
        states: List of states from rollout().
        moves: Total robot moves from rollout().
        collisions: Number of collisions from rollout().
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


def record_episode(env, choose_action, dirt):
    """

    Developed with Claude Opus 5.5

    Plays one episode like rollout(), but also keeps the action of each robot in every step.

    Args:
        env: CleaningEnv.
        choose_action: Function that maps state -> joint action (greedy Q or baseline).
        dirt: Dirt situation to start from, e.g. (1, 1, 1, 1, 1, 1).

    Returns:
        episode: Dictionary with "states" (start state included), "actions" (one (a1, a2) pair per step),
            "collisions" (0 or 1 per step) and "success".
    """
    state = env.reset(dirt = dirt)
    states = [state]
    actions = []
    collisions = []
    done = False
    while not done:
        action = choose_action(state)
        state, _, done, info = env.step(action)
        states.append(state)
        # split the joint action like env.step(): a = 5 * a1 + a2
        a1 = int(action) // len(MOVES)
        a2 = int(action) % len(MOVES)
        actions.append((a1, a2))
        # 1 if the robots collided in this step, for the cost on the replay page
        collisions.append(int(info["collision"]))
    episode = {
        "states": states,
        "actions": actions,
        "collisions": collisions,
        "success": info["success"],
    }
    return episode


def save_replay(env, q_policy, base_policy, situations, folder):
    """

    Developed with Claude Opus 5.5

    Records Q-learning and baseline episodes and saves them for the replay page (replay.html).

    Args:
        env: CleaningEnv, gives walls and dirt_cells.
        q_policy: Greedy Q-learning policy, state -> joint action.
        base_policy: Baseline policy, state -> joint action.
        situations: List of dirt situations to record, e.g. env.dirt_situations.
        folder: Folder of replay.html, the data is saved there as replay_data.js.

    Returns:
        filename: Path of the saved file.
    """
    episodes = []
    for dirt in situations:
        episodes.append({
            "dirt": dirt,
            "q_learning": record_episode(env, q_policy, dirt),
            "baseline": record_episode(env, base_policy, dirt),
        })
    replay = {
        "walls": env.walls.tolist(),
        "dirt_cells": env.dirt_cells,
        "episodes": episodes,
    }
    # the folder is made on the first run, after that the file is overwritten on every run
    os.makedirs(folder, exist_ok = True)
    # a .js file and not a .json file: a page opened by double click may load a script,
    # but the browser blocks it from reading a .json file next to it
    filename = os.path.join(folder, "replay_data.js")
    with open(filename, "w") as f:
        f.write("const REPLAY = ")
        json.dump(replay, f)
        f.write(";\n")
    return filename


def plot_joint_q(ax, Q, state, title):
    """
    Draws the 25 Q-values of one state as a 5 x 5 table, the greedy joint action framed in red.

    Args:
        ax: Matplotlib axis to draw on.
        Q: Dictionary mapping state -> action values.
        state: Tuple (pos1, pos2, dirt).
        title: Title of the plot.
    """
    # a = 5 * a1 + a2, so the 25 values fill a 5 x 5 table with row a1 and column a2
    table = Q[state].reshape(len(MOVES), len(MOVES))
    ax.imshow(table, cmap = "viridis")
    # write every Q-value into its cell, x = column = a2, y = row = a1
    for a1 in range(len(MOVES)):
        for a2 in range(len(MOVES)):
            ax.text(a2, a1, f"{table[a1, a2]:.1f}", ha = "center", va = "center", color = "white", fontsize = 8)
    # greedy joint action pi(s) = argmax_a Q(s, a), split like env.step()
    best = np.argmax(Q[state])
    best_a1 = best // len(MOVES)
    best_a2 = best % len(MOVES)
    # red frame around that cell, a cell reaches from -0.5 to +0.5 around its centre
    ax.add_patch(Rectangle((best_a2 - 0.5, best_a1 - 0.5), 1, 1, fill = False, edgecolor = "red", linewidth = 2.5))
    ax.set_xticks(range(len(MOVES)), ACTION_NAMES)
    ax.set_yticks(range(len(MOVES)), ACTION_NAMES)
    ax.set_xlabel("robot 2 action")
    ax.set_ylabel("robot 1 action")
    ax.set_title(title)


def plot_distance_map(ax, env, distances, target, title):
    """
    Draws one BFS distance map: the number of moves from every cell to one dirt cell.

    Args:
        ax: Matplotlib axis to draw on.
        env: CleaningEnv, gives walls.
        distances: BFS distance map from make_distance_maps(), np.inf on walls.
        target: Dirt cell (row, col) the distances belong to.
        title: Title of the plot.
    """
    # walls are np.inf, hide them so the colours only cover reachable cells
    ax.imshow(np.ma.masked_where(env.walls, distances), cmap = "viridis_r")
    # walls in grey on top
    ax.imshow(np.ma.masked_where(~env.walls, env.walls), cmap = "Greys", vmin = 0, vmax = 1.5)
    max_distance = np.max(distances[~env.walls])
    for row in range(SHAPE[0]):
        for col in range(SHAPE[1]):
            if not env.walls[row, col]:
                # far cells are dark, so their number is white
                if distances[row, col] > max_distance / 2:
                    color = "white"
                else:
                    color = "black"
                # x = column, y = row
                ax.text(col, row, int(distances[row, col]), ha = "center", va = "center", color = color)
    # target dirt framed in red, a cell reaches from -0.5 to +0.5 around its centre
    row, col = target
    ax.add_patch(Rectangle((col - 0.5, row - 0.5), 1, 1, fill = False, edgecolor = "red", linewidth = 2.5))
    ax.set_title(title)
    ax.set_xticks(range(SHAPE[1]))
    ax.set_yticks(range(SHAPE[0]))


def moving_average(values, window = 1000):
    """window 20 -> 1000 for 100k episodes."""
    return pd.Series(values).rolling(window).mean()


def plot_moving_average(ax, values, ylabel, title):
    ax.plot(moving_average(values), color = "red")
    ax.set_xlabel("episode")
    ax.set_ylabel(ylabel)
    ax.set_title(title)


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
