"""
Cleaning robots environment: 2 robots, 1 central Q-learning agent.
"""
import itertools
import numpy as np

# layout
# 8x8 grid, cell = (row, col), row 0 is the top
SHAPE = (8, 8)
# inner wall in column 3: room A on the left, room B on the right
WALL_COLUMN = 3
# the only opening in the inner wall
DOOR = (3, 3)
# fixed dock of robot 1 and robot 2 in room A
START = ((7, 0), (7, 1))
# furniture inside the rooms: sofa in room A, table and bed in room B
FURNITURE = ((2, 0), (2, 1), (1, 4), (1, 5), (1, 6), (4, 5), (4, 6))

# actions of one robot
UP = 0
RIGHT = 1
DOWN = 2
LEFT = 3
WAIT = 4
# (row change, col change) for UP, RIGHT, DOWN, LEFT, WAIT
MOVES = ((-1, 0), (0, 1), (1, 0), (0, -1), (0, 0))

# reward
CLEAN_REWARD = 10
TIME_COST = 1
MOVE_COST = 1
COLLISION_COST = 5


def create_walls():
    """
    Creates the wall mask of the apartment.

    Returns:
        walls: Boolean array of shape SHAPE, True where a wall is.
    """
    walls = np.zeros(SHAPE, dtype = bool)
    walls[:, WALL_COLUMN] = True
    # open the door
    walls[DOOR] = False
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
    Lists all cells where dirt may lie, s.t. no wall, no furniture, no robot start, no door.

    Args:
        walls: Boolean array of SHAPE, True where a wall is.

    Returns:
        free_cells: List of (row, col) cells, from top left to bottom right.
    """
    free_cells = []
    for row in range(SHAPE[0]):
        for col in range(SHAPE[1]):
            cell = (row, col)
            is_free = not walls[cell] and cell not in START and cell != DOOR
            if is_free:
                free_cells.append(cell)
    return free_cells


def split_rooms(free_cells):
    """
    Splits the free cells into room A (left of the wall) and room B (right of the wall).

    Args:
        free_cells: List of (row, col) cells from tabular/get_free_cells().

    Returns:
        A tuple (room_a, room_b) of two cell lists.
    """
    room_a = []
    room_b = []
    for cell in free_cells:
        # cell = (row, col), only the column decides the room
        col = cell[1]
        if col < WALL_COLUMN:
            room_a.append(cell)
        elif col > WALL_COLUMN:
            room_b.append(cell)
    return room_a, room_b


def draw_dirt_cells(walls, n_per_room = 3, seed = 42):
    """
    Draws the fixed dirt cells once, n_per_room cells in each room.

    Args:
        walls: Boolean array of SHAPE, True where a wall is.
        n_per_room: Number of dirt cells per room.
        seed: Seed of the random generator, fixed so the dirt cells never change.

    Returns:
        dirt_cells: Tuple of (row, col) cells, room A first, then room B.
    """
    room_a, room_b = split_rooms(get_free_cells(walls))
    # own generator, so drawing dirt does not change np.random used in training
    rng = np.random.default_rng(seed)
    dirt_cells = []
    for room in [room_a, room_b]:
        # n_per_room different positions in the list of room cells
        chosen = rng.choice(len(room), size = n_per_room, replace = False)
        # sorted, so the cells are listed from top to bottom
        for i in sorted(chosen):
            dirt_cells.append(room[i])
    return tuple(dirt_cells)


def print_grid(walls, dirt_cells, state, furniture):
    """
    Prints the grid, s.t. '#' wall, 'F' furniture, '.' free cell, '*' dirt, '1' and '2' robots.

    Args:
        walls: Boolean array of SHAPE, True where a wall is.
        dirt_cells: Tuple of all dirt cells.
        state: Tuple (pos1, pos2, dirt).
        furniture: Tuple of furniture cells, printed as 'F'.
    """
    pos1, pos2, dirt = state
    # '#' where walls is True, '.' everywhere else
    grid = np.where(walls, "#", ".")
    for cell in furniture:
        grid[cell] = "F"
    for i in range(len(dirt_cells)):
        # dirt[i] == 1 means dirt cell i is still dirty
        if dirt[i] == 1:
            grid[dirt_cells[i]] = "*"
    grid[pos1] = "1"
    grid[pos2] = "2"
    for row in grid:
        print(" ".join(row))


def move_robot(walls, pos, a):
    """
    Moves one robot by one cell. A robot that hits a wall stays in place.

    Args:
        walls: Boolean array of SHAPE, True where a wall is.
        pos: Current cell (row, col) of the robot.
        a: Action of this robot (UP, RIGHT, DOWN, LEFT or WAIT).

    Returns:
        A tuple (new_pos, bump).
        new_pos is the cell after the move.
        bump is True if the robot hit a wall.
    """
    row, col = pos
    row_change, col_change = MOVES[a]
    new_row = row + row_change
    new_col = col + col_change
    # grid size from the walls array, so any apartment size works
    n_rows, n_cols = walls.shape
    # outer walls = grid border, checked first
    # negative index like walls[-1, col] would wrap around to the last row
    inside = 0 <= new_row < n_rows and 0 <= new_col < n_cols
    if not inside or walls[new_row, new_col]:
        # bump thus stay in place
        return pos, True
    return (new_row, new_col), False


def move_robots(walls, pos1, pos2, a1, a2):
    """
    Moves both robots at the same time. If they collide, both stay in place.

    Args:
        walls: Boolean array of SHAPE, True where a wall is.
        pos1, pos2: Current cells of robot 1 and robot 2.
        a1, a2: Actions of robot 1 and robot 2.

    Returns:
        A tuple (new1, new2, n_bumps, collision).
        new1, new2 are the cells after the move.
        n_bumps is the number of robots that hit a wall (0, 1 or 2).
        collision is True if the robots collided.
    """
    new1, bump1 = move_robot(walls, pos1, a1)
    new2, bump2 = move_robot(walls, pos2, a2)
    n_bumps = int(bump1) + int(bump2)

    # same target cell (also moving into a robot that stays)
    same_cell = new1 == new2
    # swap: robots would pass through each other
    swap = new1 == pos2 and new2 == pos1
    collision = same_cell or swap
    if collision:
        # both stay
        new1 = pos1
        new2 = pos2
    return new1, new2, n_bumps, collision


def clean_dirt(dirt_cells, dirt, positions):
    """
    Cleans every dirt cell a robot stands on.

    Args:
        dirt_cells: Tuple of all dirt cells.
        dirt: Tuple of 0/1 flags, dirt[i] == 1 if dirt cell i is still dirty.
        positions: Cells of both robots after the move.

    Returns:
        A tuple (new_dirt, n_cleaned).
        new_dirt is the dirt tuple after cleaning.
        n_cleaned is the number of cells cleaned in this step.
    """
    new_dirt = []
    for i in range(len(dirt_cells)):
        # a robot stands on dirt cell i -> clean it
        if dirt_cells[i] in positions:
            new_dirt.append(0)
        else:
            new_dirt.append(dirt[i])
    # tuple, so the state can be a key of the Q dictionary
    new_dirt = tuple(new_dirt)
    # a cell that was already clean is not counted again
    n_cleaned = sum(dirt) - sum(new_dirt)
    return new_dirt, n_cleaned


def calculate_reward(n_cleaned, n_moves, collision):
    """
    Reward of one time step.

    Args:
        n_cleaned: Number of dirt cells cleaned in this step.
        n_moves: Number of robots that did not WAIT (0, 1 or 2).
        collision: True if the robots collided.

    Returns:
        reward: +10 per cleaned cell, -1 per time step, -1 per move, -5 per collision.
    """
    # plus for every cleaned dirt cell
    reward = CLEAN_REWARD * n_cleaned
    # minus for every time step, so finishing fast pays off
    reward -= TIME_COST
    # minus for every robot move (economic measure)
    reward -= MOVE_COST * n_moves
    # extra minus if the robots collided
    reward -= COLLISION_COST * int(collision)
    return reward


def create_dirt_situations(n_cells):
    """
    Lists all dirt situations: every 0/1 combination of the dirt cells except "all clean".

    Args:
        n_cells: Number of dirt cells, 6 gives 2^6 - 1 = 63 situations.

    Returns:
        dirt_situations: List of 0/1 tuples.
    """
    dirt_situations = []
    # itertools.product([0, 1], repeat = 6) gives (0,0,0,0,0,0), (0,0,0,0,0,1), ...
    for dirt in itertools.product([0, 1], repeat = n_cells):
        # skip the situation without dirt, there is nothing to clean
        if sum(dirt) > 0:
            dirt_situations.append(dirt)
    return dirt_situations


class CleaningEnv:
    """
    Two cleaning robots in an apartment with two rooms, coordinated by one central agent.
    The 8 by 8 grid with all 6 dirt cells:
    . * . # . . * .
    . . . # F F F .
    F F . # . . . .
    . . . . . . . .
    . . . # . F F .
    * * . # . . . *
    . . . # . . * .
    1 2 . # . . . .
    1 and 2 are the robots at the dock, * is dirt, F is furniture, # is the wall with the door in row 3.
    State: (pos1, pos2, dirt), dirt is a tuple of 0/1 flags for the 6 dirt cells.
    Action: joint action a = 5 * a1 + a2, so 25 actions (UP, RIGHT, DOWN, LEFT, WAIT per robot).
    An episode ends when all dirt is cleaned or after max_steps steps.
    """

    def __init__(self, max_steps = 100, n_per_room = 3, seed = 42):
        self.walls = create_walls()
        # furniture is added before the dirt is drawn, so no dirt lies under furniture
        self.walls = add_furniture(self.walls)
        self.dirt_cells = draw_dirt_cells(self.walls, n_per_room, seed)
        self.dirt_situations = create_dirt_situations(len(self.dirt_cells))
        # 5 actions per robot -> 5 * 5 = 25 joint actions
        self.nA = len(MOVES) * len(MOVES)
        self.max_steps = max_steps
        # dock and furniture, kept in the env so a larger apartment can set its own
        self.start = START
        self.furniture = FURNITURE

    def reset(self, dirt = None):
        """
        Starts a new episode with both robots at the dock.

        Args:
            dirt: Dirt situation to start from. None picks a random one (training).

        Returns:
            state: Tuple (pos1, pos2, dirt).
        """
        if dirt is None:
            # training: random dirt situation
            i = np.random.randint(len(self.dirt_situations))
            dirt = self.dirt_situations[i]
        self.state = (self.start[0], self.start[1], tuple(dirt))
        # time step counter of the episode
        self.t = 0
        return self.state

    def step(self, action):
        """
        Takes one joint action for both robots.

        Args:
            action: Joint action a = 5 * a1 + a2, between 0 and 24.

        Returns:
            A tuple (state, reward, done, info) like the Lab environments.
            info holds moves, bumps, collision and success of this step.
        """
        pos1, pos2, dirt = self.state
        # split the joint action: a1 for robot 1, a2 for robot 2
        a1 = action // len(MOVES)
        a2 = action % len(MOVES)

        new1, new2, n_bumps, collision = move_robots(self.walls, pos1, pos2, a1, a2)
        new_dirt, n_cleaned = clean_dirt(self.dirt_cells, dirt, (new1, new2))

        # robot moves = actions that are not WAIT (bumps and collisions count too)
        n_moves = 0
        if a1 != WAIT:
            n_moves += 1
        if a2 != WAIT:
            n_moves += 1
        reward = calculate_reward(n_cleaned, n_moves, collision)

        self.state = (new1, new2, new_dirt)
        self.t += 1
        # success: no dirt left
        success = sum(new_dirt) == 0
        # the episode also ends when the step cap is reached
        done = success or self.t >= self.max_steps
        info = {
            "moves": n_moves,
            "bumps": n_bumps,
            "collision": collision,
            "success": success,
        }
        return self.state, reward, done, info

    def render(self):
        """
        Prints the current state, uses the tabular/print_grid() helper function.
        """
        print_grid(self.walls, self.dirt_cells, self.state, self.furniture)
