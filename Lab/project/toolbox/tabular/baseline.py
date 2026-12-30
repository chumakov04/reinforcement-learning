"""
Nearest-dirt baseline rule
Each robot walks on its own to the closest remaining dirt, there is no coordination between the two robots.
Distances are real walking distances around the wall and through the door, found with breadth-first search (BFS).
"""
from collections import deque
import numpy as np
from tabular.environment_8 import MOVES, UP, RIGHT, DOWN, LEFT, WAIT, move_robot

# 4 moving actions
DIRECTIONS = (UP, RIGHT, DOWN, LEFT)


def bfs_distances(walls, target):
    """
    Calculates the walking distance from every free cell to the target cell with breadth-first search.

    Args:
        walls: Boolean array of SHAPE, True where a wall is.
        target: Cell (row, col) to measure the distances to, e.g. one dirt cell.

    Returns:
        distances: Array of SHAPE with the number of moves from each cell to the target.
            Wall cells are never reached and stay np.inf.
    """
    # every cell starts as not reached yet
    distances = np.full(walls.shape, np.inf)
    distances[target] = 0
    # cells whose neighbours still have to be checked
    # first IN first OUT
    queue = deque([target])
    while queue:
        cell = queue.popleft()
        for action in DIRECTIONS:
            # reuse move_robot from tabular/environment_8.py
            # bump = wall or outer border
            next_cell, bump = move_robot(walls, cell, action)
            # BFS reaches every cell first on a shortest path -> set its distance only ONCE
            if not bump and distances[next_cell] == np.inf:
                distances[next_cell] = distances[cell] + 1
                queue.append(next_cell)
    return distances


def make_distance_maps(walls, dirt_cells):
    """
    Calculates one BFS distance map per dirt cell, done ONCE before the episodes start.

    Args:
        walls: Boolean array of SHAPE, True where a wall is.
        dirt_cells: Tuple of the dirt cells (row, col), e.g. env.dirt_cells.

    Returns:
        distance_maps: List of distance maps, distance_maps[i] belongs to dirt_cells[i].
    """
    distance_maps = []
    for cell in dirt_cells:
        distance_maps.append(bfs_distances(walls, cell))
    return distance_maps


def find_nearest_dirt(pos, dirt, distance_maps):
    """
    Finds the remaining dirt that is closest to the robot.

    Args:
        pos: Robot position (row, col).
        dirt: Tuple of 0/1 flags, 1 = dirt is still there.
        distance_maps: List of BFS distance maps, one per dirt cell.

    Returns:
        nearest: Index of the closest remaining dirt.
    """
    nearest = None
    nearest_distance = np.inf
    for i in range(len(dirt)):
        # only remaining dirt counts
        # strict < keeps the smaller index on a TIE
        if dirt[i] == 1 and distance_maps[i][pos] < nearest_distance:
            nearest = i
            nearest_distance = distance_maps[i][pos]
    return nearest


def step_towards(walls, pos, distances):
    """
    Chooses the action that brings the robot one step closer to the target.

    Args:
        walls: Boolean array of SHAPE, True where a wall is.
        pos: Robot position (row, col).
        distances: BFS distance map of the target.

    Returns:
        action: First action (UP, RIGHT, DOWN, LEFT) that lowers the distance by 1,
            WAIT if no neighbour is closer.
    """
    for action in DIRECTIONS:
        next_cell, bump = move_robot(walls, pos, action)
        # one step closer: distance(next_cell) = distance(pos) - 1
        if not bump and distances[next_cell] == distances[pos] - 1:
            return action
    # only when the robot already stands on the target
    return WAIT


def nearest_dirt_action(walls, pos, dirt, distance_maps):
    """
    Nearest-dirt rule for one robot: pick the closest remaining dirt, then walk one step towards it.

    Args:
        walls: Boolean array of SHAPE, True where a wall is.
        pos: Robot position (row, col).
        dirt: Tuple of 0/1 flags, 1 = dirt is still there.
        distance_maps: List of BFS distance maps, one per dirt cell.

    Returns:
        action: Action of this robot (UP, RIGHT, DOWN, LEFT or WAIT).
    """
    nearest = find_nearest_dirt(pos, dirt, distance_maps)
    action = step_towards(walls, pos, distance_maps[nearest])
    return action


def baseline_action(walls, state, distance_maps):
    """
    Baseline policy for both robots, each robot follows the nearest-dirt rule on its own.

    Args:
        walls: Boolean array of SHAPE, True where a wall is.
        state: Tuple (pos1, pos2, dirt) as returned by env.reset() and env.step().
        distance_maps: List of BFS distance maps, one per dirt cell.

    Returns:
        action: Joint action of both robots.
    """
    pos1, pos2, dirt = state
    a1 = nearest_dirt_action(walls, pos1, dirt, distance_maps)
    a2 = nearest_dirt_action(walls, pos2, dirt, distance_maps)
    # joint action a = 5 * a1 + a2
    # env.step() splits it back with // and %
    action = len(MOVES) * a1 + a2
    return action


def make_baseline_policy(walls, distance_maps):
    """
    Turns the nearest-dirt rule into a policy function.

    Args:
        walls: Boolean array, True on walls and furniture.
        distance_maps: List of BFS distance maps from tabular/make_distance_maps().

    Returns:
        policy: Function that maps state -> joint action.
    """
    def policy(state):
        return baseline_action(walls, state, distance_maps)
    return policy