"""
Drawing the robots' paths for one episode
A rollout plays one episode with a fixed policy, plot_paths draws both robots' paths on the grid.
"""
import numpy as np
import matplotlib.pyplot as plt
import json
from environment import MOVES

# colour of robot 1 and robot 2
ROBOT_COLORS = ("tab:blue", "tab:orange")
# small sideways shift of each path, so the two paths stay visible where they overlap
PATH_SHIFTS = (-0.12, 0.12)


def rollout(env, choose_action, dirt):
    """
    Plays one episode from a given dirt situation with a fixed policy (no learning).

    Args:
        env: CleaningEnv.
        choose_action: Function that maps state -> joint action (greedy Q or baseline).
        dirt: Dirt situation to start from, e.g. (1, 1, 1, 1, 1, 1).

    Returns:
        A tuple (states, moves).
        states is the list of all visited states, the start state included.
        moves is the total number of robot moves in the episode.
    """
    state = env.reset(dirt = dirt)
    states = [state]
    moves = 0
    done = False
    while not done:
        action = choose_action(state)
        state, _, done, info = env.step(action)
        states.append(state)
        moves += info["moves"]
    return states, moves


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


def plot_paths(ax, env, states, moves, title):
    """
    Draws walls, dirt and both robots' paths of one episode.

    Args:
        ax: Matplotlib axis to draw on.
        env: CleaningEnv, gives walls and dirt_cells.
        states: List of states from rollout().
        moves: Total robot moves from rollout().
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
    ax.set_title(f"{title}: {steps} steps, {moves} moves")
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
        episode: Dictionary with "states" (start state included),
            "actions" (one (a1, a2) pair per step) and "success".
    """
    state = env.reset(dirt = dirt)
    states = [state]
    actions = []
    done = False
    while not done:
        action = choose_action(state)
        state, _, done, info = env.step(action)
        states.append(state)
        # split the joint action like env.step(): a = 5 * a1 + a2
        a1 = int(action) // len(MOVES)
        a2 = int(action) % len(MOVES)
        actions.append((a1, a2))
    episode = {
        "states": states,
        "actions": actions,
        "success": info["success"],
    }
    return episode

def save_replay(env, q_policy, base_policy, situations, filename):
    """

    Developed with Claude Opus 5.5

    Records Q-learning and baseline episodes and saves them for the replay page (replay.html).

    Args:
        env: CleaningEnv, gives walls and dirt_cells.
        q_policy: Greedy Q-learning policy, state -> joint action.
        base_policy: Baseline policy, state -> joint action.
        situations: List of dirt situations to record, e.g. env.dirt_configs.
        filename: Output file, replay_data.js next to replay.html.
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
    # a .js file and not a .json file: a page opened by double click may load a script,
    # but the browser blocks it from reading a .json file next to it
    with open(filename, "w") as f:
        f.write("const REPLAY = ")
        json.dump(replay, f)
        f.write(";\n")