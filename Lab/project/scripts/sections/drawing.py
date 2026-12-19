"""
ROBOT_COLORS and draw_dirt are used by the paths (Results) and the value maps (Learned greedy policy).
moving_average and plot_moving_average are used by the learning curves (Results) and Varying parameters.
"""
import pandas as pd

# colour of robot 1 and robot 2
ROBOT_COLORS = ("tab:blue", "tab:orange")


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


def moving_average(values, window = 1000):
    """window 20 -> 1000 for 100k episodes."""
    return pd.Series(values).rolling(window).mean()


def plot_moving_average(ax, values, ylabel, title):
    ax.plot(moving_average(values), color = "red")
    ax.set_xlabel("episode")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
