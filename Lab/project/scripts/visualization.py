"""
Drawing the robots' paths for one episode
A rollout plays one episode with a fixed policy, plot_paths draws both robots' paths on the grid.
"""
import numpy as np
import json
from matplotlib.patches import Rectangle
from environment import SHAPE, MOVES, WAIT, TIME_COST, MOVE_COST, COLLISION_COST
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
        A tuple (states, moves).
        states is the list of all visited states, the start state included.
        moves is the total number of robot moves in the episode.
    """
    state = env.reset(dirt=dirt)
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
        episode: Dictionary with "states" (start state included),
            "actions" (one (a1, a2) pair per step) and "success".
    """
    state = env.reset(dirt=dirt)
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

def get_value_map(Q, other_pos, dirt):
    """
    Places robot 1 on every cell while robot 2 and the dirt stay fixed,
    and reads V(s) = max_a Q(s, a) and robot 1's greedy action from the Q-table.

    Args:
        Q: Dictionary mapping state -> action values.
        other_pos: Fixed cell (row, col) of robot 2.
        dirt: Fixed tuple of 0/1 dirt flags.

    Returns:
        A tuple (values, actions).
        values is an array of SHAPE with V(s), np.nan where the state was never visited.
        actions is an array of SHAPE with robot 1's greedy action, -1 where the state was never visited.
    """
    values = np.full(SHAPE, np.nan)
    actions = np.full(SHAPE, -1)
    for row in range(SHAPE[0]):
        for col in range(SHAPE[1]):
            state = ((row, col), other_pos, dirt)
            # only visited states, Q[state] would add a new row of zeros to the defaultdict
            if state in Q:
                # v(s) = max_a q(s, a), like Lab03
                values[row, col] = np.max(Q[state])
                # robot 1's part of the greedy joint action a = 5 * a1 + a2
                actions[row, col] = np.argmax(Q[state]) // len(MOVES)
    return values, actions

def draw_arrows(ax, actions):
    """
    Draws robot 1's greedy action on every cell: an arrow for a move, a dot for WAIT.

    Args:
        ax: Matplotlib axis to draw on.
        actions: Array from get_value_map(), -1 where the state was never visited.
    """
    for row in range(SHAPE[0]):
        for col in range(SHAPE[1]):
            a = actions[row, col]
            if a == WAIT:
                ax.scatter(col, row, s = 15, color = "white", edgecolor = "black")
            elif a >= 0:
                row_change, col_change = MOVES[a]
                # short arrow through the cell centre, x = column, y = row
                ax.arrow(col - 0.25 * col_change, row - 0.25 * row_change, 0.4 * col_change, 0.4 * row_change,
                         head_width = 0.18, head_length = 0.12, length_includes_head = True, color = "white")

def plot_value_map(ax, env, Q, other_pos, dirt, title):
    """
    Draws V(s) as colours and robot 1's greedy action as arrows, robot 2 and the dirt fixed.

    Args:
        ax: Matplotlib axis to draw on.
        env: CleaningEnv, gives walls and dirt_cells.
        Q: Dictionary mapping state -> action values.
        other_pos: Fixed cell of robot 2.
        dirt: Fixed tuple of 0/1 dirt flags.
        title: Title of the plot.

    Returns:
        image: The value image, needed for the colour bar.
    """
    values, actions = get_value_map(Q, other_pos, dirt)
    # never visited cells are np.nan and stay white
    image = ax.imshow(values, cmap = "viridis")
    # walls in grey on top, masked_where hides every cell that is not a wall
    ax.imshow(np.ma.masked_where(~env.walls, env.walls), cmap = "Greys", vmin = 0, vmax = 1.5)
    draw_dirt(ax, env.dirt_cells, dirt)
    draw_arrows(ax, actions)
    # robot 2 as a big circle in its colour
    ax.scatter(other_pos[1], other_pos[0], s = 200, color = ROBOT_COLORS[1], edgecolor = "black")
    ax.set_title(title)
    ax.set_xticks(range(SHAPE[1]))
    ax.set_yticks(range(SHAPE[0]))
    return image