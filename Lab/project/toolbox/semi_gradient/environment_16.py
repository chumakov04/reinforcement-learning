"""
Larger apartment for the semi-gradient Q-learning section with 16 by 16 grid, 4 rooms, 12 dirt cells.
Only the layout is new, step(), reset() and render() are INHERITED from CleaningEnv in tabular/environment_8.py.
"""
import numpy as np
from tabular.environment_8 import MOVES, CleaningEnv, create_dirt_situations

# layout
# 16x16 grid, cell = (row, col), row 0 is the top
SHAPE = (16, 16)
# inner walls in column 7 and row 7 split the apartment into 4 rooms
# room A top left, room B top right, room C bottom left, room D bottom right
WALL_COLUMN = 7
WALL_ROW = 7
# one door between each pair of neighbouring rooms A - B, A - C, B - D, C - D
DOORS = ((3, 7), (7, 3), (7, 11), (11, 7))
# fixed dock of robot 1 and robot 2 in room C
START = ((15, 0), (15, 1))
# furniture inside the rooms
# room A with bed and wardrobe
# room B with sofa and table
# room C with shelf and table
# room D with kitchen island and counter
FURNITURE = (
    (1, 1), (1, 2), (2, 1), (2, 2), (5, 5), (5, 6),
    (1, 10), (1, 11), (1, 12), (4, 12), (4, 13),
    (9, 0), (10, 0), (12, 3), (12, 4),
    (12, 10), (12, 11), (12, 12), (15, 13), (15, 14), (15, 15),
)


def create_walls():
    """
    Creates the wall mask of the apartment.

    Returns:
        walls: Boolean array of shape SHAPE, True where a wall is.
    """
    walls = np.zeros(SHAPE, dtype = bool)
    walls[:, WALL_COLUMN] = True
    walls[WALL_ROW, :] = True
    # open the doors
    for door in DOORS:
        walls[door] = False
    return walls


def add_furniture(walls):
    """
    Adds the furniture to the wall mask, robots cannot enter it like a wall.

    Args:
        walls: Boolean array of SHAPE, True where a wall is.

    Returns:
        walls: The same array, True also on every furniture cell.
    """
    for cell in FURNITURE:
        walls[cell] = True
    return walls


def get_free_cells(walls):
    """
    Lists all cells where dirt may lie -> no wall, no furniture, no robot start, no door.

    Args:
        walls: Boolean array of SHAPE, True where a wall is.

    Returns:
        free_cells: List of (row, col) cells, from top left to bottom right.
    """
    free_cells = []
    for row in range(SHAPE[0]):
        for col in range(SHAPE[1]):
            cell = (row, col)
            is_free = not walls[cell] and cell not in START and cell not in DOORS
            if is_free:
                free_cells.append(cell)
    return free_cells


def split_rooms(free_cells):
    """
    Splits the free cells into the 4 rooms -> A top left, B top right, C bottom left, D bottom right.

    Args:
        free_cells: List of (row, col) cells from semi_gradient/get_free_cells().

    Returns:
        A tuple (room_a, room_b, room_c, room_d) of four cell lists.
    """
    room_a = []
    room_b = []
    room_c = []
    room_d = []
    for cell in free_cells:
        # the row decides top or bottom, the column decides left or right
        row, col = cell
        if row < WALL_ROW and col < WALL_COLUMN:
            room_a.append(cell)
        elif row < WALL_ROW and col > WALL_COLUMN:
            room_b.append(cell)
        elif row > WALL_ROW and col < WALL_COLUMN:
            room_c.append(cell)
        elif row > WALL_ROW and col > WALL_COLUMN:
            room_d.append(cell)
    return room_a, room_b, room_c, room_d


def draw_dirt_cells(walls, n_per_room = 3, seed = 42):
    """
    Draws the fixed dirt cells once, n_per_room cells in each room.

    Args:
        walls: Boolean array of SHAPE, True where a wall is.
        n_per_room: Number of dirt cells per room.
        seed: Seed of the random generator, fixed so the dirt cells never change.

    Returns:
        dirt_cells: Tuple of (row, col) cells, rooms in the order A, B, C, D.
    """
    room_a, room_b, room_c, room_d = split_rooms(get_free_cells(walls))
    # own generator, so drawing dirt does not change np.random used in training
    rng = np.random.default_rng(seed)
    dirt_cells = []
    for room in [room_a, room_b, room_c, room_d]:
        # n_per_room different positions in the list of room cells
        chosen = rng.choice(len(room), size = n_per_room, replace = False)
        # sorted, so that cells are listed from top to bottom
        for i in sorted(chosen):
            dirt_cells.append(room[i])
    return tuple(dirt_cells)



class GradCleaningEnv(CleaningEnv):
    """
    Two cleaning robots in an apartment with four rooms, coordinated by one central agent.
    The 16 by 16 grid with all 12 dirt cells:
    . . . * . . . # . . . . * . . .
    . F F . . . . # . . F F F . . .
    . F F . . . . # . . . . . . . .
    . . . . . . . . . . . . . . . .
    . . . . * . . # . . . . F F . .
    . * . . . F F # * . . . . . . *
    . . . . . . . # . . . . . . . .
    # # # . # # # # # # # . # # # #
    . . . . . . . # . . . . . . . *
    F . . . . . . # . . . . . . . .
    F . . . . . . # . . . . . . . .
    . . . . . . * . . . . . . * . .
    . . . F F . . # . . F F F . . .
    . . . . . * . # . . . . . . . *
    . . . . . . . # . . . . . . . .
    1 2 . . * . . # . . . . . F F F
    1 and 2 are the robots at the dock in room C, * is dirt (three per room), F is furniture,
    # are the inner walls in column 7 and row 7 with one door between neighbouring rooms.
    State: (pos1, pos2, dirt), dirt is a tuple of 0/1 flags for the 12 dirt cells.
    Action: joint action a = 5 * a1 + a2, so 25 actions (UP, RIGHT, DOWN, LEFT, WAIT per robot).
    An episode ends when all dirt is cleaned or after max_steps steps.
    Same robots, actions and reward as CleaningEnv, only the layout and max_steps change.
    """

    def __init__(self, max_steps = 200, n_per_room = 3, seed = 42):
        self.walls = create_walls()
        # furniture is added before the dirt is drawn, so no dirt lies under furniture
        self.walls = add_furniture(self.walls)
        self.dirt_cells = draw_dirt_cells(self.walls, n_per_room, seed)
        self.dirt_situations = create_dirt_situations(len(self.dirt_cells))
        # 5 actions per robot -> 5 * 5 = 25 joint actions
        self.nA = len(MOVES) * len(MOVES)
        self.max_steps = max_steps
        # dock and furniture of the large apartment, used by reset() and render() of CleaningEnv
        self.start = START
        self.furniture = FURNITURE
