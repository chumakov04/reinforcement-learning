"""
Helpers for the Baseline section
plot_distance_map draws one BFS distance map from tabular/make_distance_maps() in baseline.py.
"""
import numpy as np
from matplotlib.patches import Rectangle


def plot_distance_map(ax, env, distances, target, title):
    """
    Draws one BFS distance map, s.t. the number of moves from every cell to one dirt cell.

    Args:
        ax: Matplotlib axis to draw on.
        env: CleaningEnv, gives walls.
        distances: BFS distance map from tabular/make_distance_maps(), np.inf on walls.
        target: Dirt cell (row, col) the distances belong to.
        title: Title of the plot.
    """
    # grid size from the walls array, so any apartment size works
    n_rows, n_cols = env.walls.shape
    # walls are np.inf, hide them so the colours only cover reachable cells
    ax.imshow(np.ma.masked_where(env.walls, distances), cmap = "viridis_r")
    # walls in grey on top
    ax.imshow(np.ma.masked_where(~env.walls, env.walls), cmap = "Greys", vmin = 0, vmax = 1.5)
    max_distance = np.max(distances[~env.walls])
    for row in range(n_rows):
        for col in range(n_cols):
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
    ax.set_xticks(range(n_cols))
    ax.set_yticks(range(n_rows))
