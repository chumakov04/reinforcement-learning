"""
Helpers for the Learned greedy policy section
Robot 2 and the dirt stay fixed and robot 1 is placed on every cell, like Lab03 fixes usable_ace.
The colour of a cell is V(s) = max_a Q(s, a), the arrow is robot 1's part of the greedy joint action.
"""
import numpy as np
import matplotlib.pyplot as plt
from q_learning.environment_8 import SHAPE, MOVES, WAIT
from notebook_sections.drawing import ROBOT_COLORS, draw_dirt


def get_value_table(Q, other_pos, dirt):
    """
    Reads V(s) = max_a Q(s, a) for robot 1 on every cell, robot 2 and the dirt fixed.

    Args:
        Q: Dictionary mapping state -> action values.
        other_pos: Fixed cell (row, col) of robot 2.
        dirt: Fixed tuple of 0/1 dirt flags.

    Returns:
        table: Array of SHAPE with V(s), np.nan where the state was never visited.
    """
    # np.nan instead of 0 (Lab03), so a never visited cell stays white
    table = np.full(SHAPE, np.nan)
    # go through every state s in Q, keep only the slice with this robot 2 and this dirt
    for (pos1, pos2, state_dirt), action_values in Q.items():
        if pos2 == other_pos and state_dirt == dirt:
            row, col = pos1
            # v(s) = max_a q(s, a)
            table[row, col] = np.max(action_values)
    return table


def get_policy_table(Q, other_pos, dirt):
    """
    Reads robot 1's part of the greedy joint action on every cell, robot 2 and the dirt fixed.

    Args:
        Q: Dictionary mapping state -> action values.
        other_pos: Fixed cell (row, col) of robot 2.
        dirt: Fixed tuple of 0/1 dirt flags.

    Returns:
        table: Array of SHAPE with robot 1's greedy action (0 to 4), -1 where the state was never visited.
    """
    table = np.full(SHAPE, -1)
    for (pos1, pos2, state_dirt), action_values in Q.items():
        if pos2 == other_pos and state_dirt == dirt:
            row, col = pos1
            # greedy joint action pi(s) = argmax_a Q(s, a), robot 1's part a1 = a // 5 like env.step()
            table[row, col] = np.argmax(action_values) // len(MOVES)
    return table


def draw_arrows(ax, policy_table):
    """
    Draws robot 1's greedy action on every cell: an arrow for a move, a dot for WAIT.

    Args:
        ax: Matplotlib axis to draw on.
        policy_table: Array from get_policy_table(), -1 where the state was never visited.
    """
    # grid size from the table, so the 16 by 16 value maps can use it too
    n_rows, n_cols = policy_table.shape
    for row in range(n_rows):
        for col in range(n_cols):
            a = policy_table[row, col]
            if a == WAIT:
                # x = column, y = row
                ax.scatter(col, row, s = 20, color = "white", edgecolor = "black")
            elif a >= 0:
                row_change, col_change = MOVES[a]
                # short arrow through the cell centre, from -0.2 to +0.2 of a cell
                ax.arrow(col - 0.2 * col_change, row - 0.2 * row_change, 0.4 * col_change, 0.4 * row_change,
                         head_width = 0.2, head_length = 0.15, length_includes_head = True,
                         facecolor = "white", edgecolor = "black", linewidth = 0.5)


def plot_value_map(ax, env, Q, other_pos, dirt, title):
    """
    Draws V(s) as colours and robot 1's greedy action as arrows, robot 2 and the dirt fixed.

    Args:
        ax: Matplotlib axis to draw on.
        env: CleaningEnv, gives walls and dirt_cells.
        Q: Dictionary mapping state -> action values.
        other_pos: Fixed cell (row, col) of robot 2.
        dirt: Fixed tuple of 0/1 dirt flags.
        title: Title of the plot.

    Returns:
        image: The value image, needed for the colour bar.
    """
    # never visited cells are np.nan and stay white
    image = ax.imshow(get_value_table(Q, other_pos, dirt), cmap = "viridis")
    # walls and furniture in grey on top, masked_where hides every cell that is not a wall
    ax.imshow(np.ma.masked_where(~env.walls, env.walls), cmap = "Greys", vmin = 0, vmax = 1.5)
    draw_dirt(ax, env.dirt_cells, dirt)
    draw_arrows(ax, get_policy_table(Q, other_pos, dirt))
    # robot 2 as a big circle in its colour, scatter takes (x, y) = (col, row)
    ax.scatter(other_pos[1], other_pos[0], s = 200, color = ROBOT_COLORS[1], edgecolor = "black")
    ax.set_title(title)
    ax.set_xticks(range(SHAPE[1]))
    ax.set_yticks(range(SHAPE[0]))
    return image


def plot_policy(env, Q, other_pos, situations):
    """
    Draws one value map per dirt situation side by side.

    Args:
        env: CleaningEnv.
        Q: Dictionary mapping state -> action values.
        other_pos: Fixed cell (row, col) of robot 2, e.g. START[1].
        situations: List of dirt situations, e.g. [(1, 0, 0, 0, 0, 0), (0, 0, 0, 1, 0, 0)].
    """
    fig, axes = plt.subplots(1, len(situations), figsize = (6 * len(situations), 5), squeeze = False)
    for i in range(len(situations)):
        dirt = situations[i]
        image = plot_value_map(axes[0, i], env, Q, other_pos, dirt, f"robot 2 at {other_pos}, dirt {dirt}")
        # one colour bar per plot, because imshow scales the colours of each plot on its own
        fig.colorbar(image, ax = axes[0, i], shrink = 0.8, label = "V(s)")
    plt.tight_layout()
    plt.show()