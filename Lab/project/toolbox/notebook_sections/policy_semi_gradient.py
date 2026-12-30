"""
Helpers for the learned greedy policy subsection of semi-gradient Q-learning
Follows SAME logic of value map as notebook_sections/policy.py.
Robot 2 and the dirt stay fixed and robot 1 is placed on EVERY cell.
The linear q-function gives a value to every state, so the values are calculated and not read from a Q-table.
"""
import numpy as np
import matplotlib.pyplot as plt
from tabular.environment_8 import MOVES
from semi_gradient.q_learning_semi_gradient import without_wait_wait
from notebook_sections.drawing import ROBOT_COLORS, draw_dirt
from notebook_sections.policy import draw_arrows


def is_possible_cell(env, cell, other_pos, dirt):
    """
    Checks if robot 1 can stand on a cell while robot 2 and the dirt are fixed.

    Args:
        env: GradCleaningEnv that gives walls and dirt_cells.
        cell: Cell (row, col) of robot 1.
        other_pos: Fixed cell (row, col) of robot 2.
        dirt: Fixed tuple of 0/1 dirt flags.

    Returns:
        possible: False on a wall, on robot 2 or on a dirty cell (robot 1 would have cleaned it), else True.
    """
    if env.walls[cell]:
        return False
    if cell == other_pos:
        return False
    for i in range(len(env.dirt_cells)):
        if dirt[i] == 1 and env.dirt_cells[i] == cell:
            return False
    return True


def get_linear_tables(env, q_function, other_pos, dirt):
    """
    Calculates V(s) and robot 1's greedy action for robot 1 on every cell, robot 2 and the dirt fixed.

    Args:
        env: GradCleaningEnv.
        q_function: Function that maps state to array of 25 q-values, from semi_gradient/make_q_function().
        other_pos: Fixed cell (row, col) of robot 2.
        dirt: Fixed tuple of 0/1 dirt flags.

    Returns:
        value_table: Array of the grid size with V(s), np.nan where robot 1 cannot stand.
        policy_table: Array of the grid size with robot 1's greedy action (0 to 4), -1 where robot 1 cannot stand.
    """
    n_rows, n_cols = env.walls.shape
    # np.nan and -1 where robot 1 cannot stand, so the cell stays white and gets no arrow
    value_table = np.full((n_rows, n_cols), np.nan)
    policy_table = np.full((n_rows, n_cols), -1)
    for row in range(n_rows):
        for col in range(n_cols):
            if is_possible_cell(env, (row, col), other_pos, dirt):
                # (WAIT, WAIT) left out, like in the greedy policy
                q_values = without_wait_wait(q_function(((row, col), other_pos, dirt)))
                # v(s) = max_a q(s, a)
                value_table[row, col] = np.max(q_values)
                # greedy joint action pi(s) = argmax_a q(s, a)
                # robot 1's part a1 = a // 5 (CHECK env.step())
                policy_table[row, col] = np.argmax(q_values) // len(MOVES)
    return value_table, policy_table


def plot_linear_policy(env, q_function, other_pos, situations):
    """
    Draws one value map per dirt situation side by side, SAME AS notebook_sections/plot_policy() for the Q-table.

    Args:
        env: GradCleaningEnv.
        q_function: Function that maps state to array of 25 q-values, from semi_gradient/make_q_function().
        other_pos: Fixed cell (row, col) of robot 2, e.g. env.start[1].
        situations: List of dirt situations, e.g. [(1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)].
    """
    n_rows, n_cols = env.walls.shape
    fig, axes = plt.subplots(1, len(situations), figsize = (7 * len(situations), 6), squeeze = False)
    for i in range(len(situations)):
        dirt = situations[i]
        ax = axes[0, i]
        value_table, policy_table = get_linear_tables(env, q_function, other_pos, dirt)
        image = ax.imshow(value_table, cmap = "viridis")
        # walls and furniture in grey on top, masked_where hides every cell that is not a wall
        ax.imshow(np.ma.masked_where(~env.walls, env.walls), cmap = "Greys", vmin = 0, vmax = 1.5)
        draw_dirt(ax, env.dirt_cells, dirt)
        draw_arrows(ax, policy_table)
        # robot 2 as a big circle in its colour, scatter takes (x, y) = (col, row)
        ax.scatter(other_pos[1], other_pos[0], s = 200, color = ROBOT_COLORS[1], edgecolor = "black")
        ax.set_title(f"robot 2 at {other_pos}, dirt {dirt}")
        ax.set_xticks(range(n_cols))
        ax.set_yticks(range(n_rows))
        # one colour bar per plot, because imshow scales the colours of each plot on its own
        fig.colorbar(image, ax = ax, shrink = 0.8, label = "V(s)")
    plt.tight_layout()
    plt.show()
