"""
Q-learning with linear function approximation (semi-gradient Q-learning).
The agent learns 4 weights instead of a Q-table.
q(s, a) = r(s, a) + gamma * w . x(s') with gamma = 1, where s' is the state right after action a.
look_ahead plays one joint action with the known rules of the environment (model => not model-free),
get_features describes the state after it with 4 numbers x(s') = [bias, dirt left, total route, longest route].
"""
import sys
import numpy as np
from tabular.environment_8 import MOVES, WAIT, move_robots, clean_dirt, calculate_reward

FEATURE_NAMES = ("bias", "dirt left", "total route", "longest route")

# route lengths are divided by 10, so one update alpha * x^T x stays below about 1 (CHECK eq 9.19 p.223 Sutton and Barto book)
# without it x^T x is in the thousands and the weights explode
ROUTE_SCALE = 10

# joint action a = 5 * a1 + a2, (WAIT, WAIT) = 24
WAIT_WAIT = WAIT * len(MOVES) + WAIT


def make_dirt_distances(dirt_cells, distance_maps):
    """
    Distances between all pairs of dirt cells, done once before training.

    Args:
        dirt_cells: Tuple of the dirt cells (row, col), e.g. env.dirt_cells.
        distance_maps: List of BFS distance maps from tabular/make_distance_maps().

    Returns:
        dirt_distances: dirt_distances[i][j] is the BFS distance from dirt cell i to dirt cell j.
    """
    dirt_distances = []
    for i in range(len(dirt_cells)):
        row = []
        for j in range(len(dirt_cells)):
            # map of dirt j, read at the cell of dirt i
            row.append(distance_maps[j][dirt_cells[i]])
        dirt_distances.append(row)
    return dirt_distances


def plan_team_routes(robot_distances, dirty, dirt_distances):
    """
    Plans the routes of both robots together, s.t. next dirt cell always goes to the robot that can be there first.

    Args:
        robot_distances: List of two dictionaries (robot 1, robot 2), dirt index -> BFS distance from the robot.
        dirty: List of the dirt indices that are still dirty.
        dirt_distances: Distances between dirt cells from semi_gradient/make_dirt_distances().

    Returns:
        routes: List [route1, route2] with the route length (in cells) of robot 1 and robot 2.
    """
    routes = [0, 0]
    # last dirt cell on each route, None while the route is still empty
    last = [None, None]
    todo = list(dirty)
    while len(todo) > 0:
        best_arrival = None
        for robot in range(2):
            for i in todo:
                # walk from the robot itself or from the last dirt cell on its route
                if last[robot] is None:
                    distance = robot_distances[robot][i]
                else:
                    distance = dirt_distances[last[robot]][i]
                arrival = routes[robot] + distance
                if best_arrival is None or arrival < best_arrival:
                    best_arrival = arrival
                    best_robot = robot
                    best_dirt = i
        # the earliest arrival gets the dirt cell
        routes[best_robot] = best_arrival
        last[best_robot] = best_dirt
        todo.remove(best_dirt)
    return routes


def get_features(state, distance_maps, dirt_distances):
    """
    Feature vector x(s) of one state.

    Args:
        state: Tuple (pos1, pos2, dirt).
        distance_maps: List of BFS distance maps from tabular/make_distance_maps().
        dirt_distances: Distances between dirt cells from semi_gradient/make_dirt_distances().

    Returns:
        features: Array [1, dirt left / 12, (route1 + route2) / 10, max(route1, route2) / 10].
        All zeros when no dirt is left, so the terminal state has the value 0.
    """
    pos1, pos2, dirt = state
    dirty = []
    distances1 = {}
    distances2 = {}
    for i in range(len(dirt)):
        if dirt[i] == 1:
            dirty.append(i)
            distances1[i] = distance_maps[i][pos1]
            distances2[i] = distance_maps[i][pos2]

    # terminal state is NOTHING left to clean
    if len(dirty) == 0:
        return np.zeros(len(FEATURE_NAMES))

    route1, route2 = plan_team_routes([distances1, distances2], dirty, dirt_distances)
    features = np.array([
        1.0,
        len(dirty) / len(dirt),
        (route1 + route2) / ROUTE_SCALE,
        max(route1, route2) / ROUTE_SCALE,
    ])
    return features


def look_ahead(env, state, action):
    """
    Plays one joint action with the known rules of the environment (one-step model), env itself does not change.

    Args:
        env: CleaningEnv.
        state: Tuple (pos1, pos2, dirt).
        action: Joint action a = 5 * a1 + a2.

    Returns:
        A tuple (reward, next_state), the same as env.step() would give (environment is DETERMINISTIC).
    """
    pos1, pos2, dirt = state
    a1 = action // len(MOVES)
    a2 = action % len(MOVES)
    new1, new2, _, collision = move_robots(env.walls, pos1, pos2, a1, a2)
    new_dirt, n_cleaned = clean_dirt(env.dirt_cells, dirt, (new1, new2))

    # same move count as in env.step()
    n_moves = 0
    if a1 != WAIT:
        n_moves += 1
    if a2 != WAIT:
        n_moves += 1
    reward = calculate_reward(n_cleaned, n_moves, collision)
    return reward, (new1, new2, new_dirt)


def get_action_features(env, state, distance_maps, dirt_distances):
    """
    Looks one step ahead for all 25 joint actions.

    Args:
        env: CleaningEnv.
        state: Tuple (pos1, pos2, dirt).
        distance_maps: List of BFS distance maps from tabular/make_distance_maps().
        dirt_distances: Distances between dirt cells from semi_gradient/make_dirt_distances().

    Returns:
        A tuple (rewards, features).
        rewards[a] is the reward of action a.
        features[a] is x(s') of the state after action a.
    """
    rewards = np.zeros(env.nA)
    features = np.zeros((env.nA, len(FEATURE_NAMES)))
    # many actions end in the same next state (bumps, collisions), so its features are computed once
    known = {}
    for action in range(env.nA):
        reward, next_state = look_ahead(env, state, action)
        rewards[action] = reward
        if next_state not in known:
            known[next_state] = get_features(next_state, distance_maps, dirt_distances)
        features[action] = known[next_state]
    return rewards, features


def without_wait_wait(q_values):
    """
    Copy of the q-values in which (WAIT, WAIT) can never be the best action.

    Args:
        q_values: Array with one q-value per joint action.

    Returns:
        allowed: Copy of q_values with -inf for (WAIT, WAIT).
    """
    # (WAIT, WAIT) costs a time step and keeps the state, q*(s, WAIT_WAIT) = -1 + v*(s) < v*(s)
    # NEVER optimal while dirt is left
    allowed = q_values.copy()
    allowed[WAIT_WAIT] = -np.inf
    return allowed


def epsilon_greedy_choice(q_values, epsilon):
    """
    Chooses an epsilon-greedy action from the q-values of one state, the greedy part never picks (WAIT, WAIT).

    Args:
        q_values: Array with one q-value per joint action.
        epsilon: Current epsilon value.

    Returns:
        action: The chosen action.
    """
    nA = len(q_values)
    # every action gets epsilon / nA, the greedy action gets the rest on top
    prob = np.ones(nA) * epsilon / nA
    greedy = np.argmax(without_wait_wait(q_values))
    prob[greedy] += 1 - epsilon
    action = np.random.choice(np.arange(nA), p = prob)
    return action


def linear_q_learning(env, distance_maps, num_episodes, alpha = 0.01, epsilon = 0.3):
    """
    Semi-gradient Q-learning with a linear function instead of a Q-table, gamma = 1 (no discounting).

    Args:
        env: CleaningEnv.
        distance_maps: List of BFS distance maps from tabular/make_distance_maps().
        num_episodes: Number of training episodes.
        alpha: Step size of the weight update.
        epsilon: Exploration rate.

    Returns:
        A tuple (w, episode_lengths, episode_rewards).
        w is the array of learned weights, one per feature in FEATURE_NAMES.
        episode_lengths is an array holding the lengths of each episode (how many steps have been taken)
        episode_rewards is an array holding the achieved reward of each episode
    """
    dirt_distances = make_dirt_distances(env.dirt_cells, distance_maps)
    # all weights start at 0
    w = np.zeros(len(FEATURE_NAMES))

    episode_lengths = np.zeros(num_episodes)
    episode_rewards = np.zeros(num_episodes)

    for i_episode in range(num_episodes):
        # progress, every 100 episodes
        if (i_episode + 1) % 100 == 0:
            print("\rEpisode {}/{}.".format(i_episode + 1, num_episodes), end = "")
            sys.stdout.flush()

        state = env.reset()
        rewards, features = get_action_features(env, state, distance_maps, dirt_distances)

        while True:
            # q(s, a) = r(s, a) + gamma * w^T x(s') for all 25 actions, gamma = 1
            q_values = rewards + features.dot(w)
            action = epsilon_greedy_choice(q_values, epsilon)
            next_state, reward, done, info = env.step(action)

            if info["success"]:
                # terminal state has the value 0
                td_target = reward
            else:
                # also at the step cap: the cap only cuts the episode, time is not in the state
                next_rewards, next_features = get_action_features(env, next_state, distance_maps, dirt_distances)
                next_q_values = next_rewards + next_features.dot(w)
                # TD target = R + gamma * max_a q(S', a) over all a except (WAIT, WAIT), gamma = 1
                td_target = reward + np.max(without_wait_wait(next_q_values))
            # TD error = TD target - current estimate
            td_error = td_target - q_values[action]
            # w <- w + alpha * TD error * gradient, the gradient of q(s, a) with respect to w is x(s')
            w += alpha * td_error * features[action]

            episode_lengths[i_episode] += 1
            episode_rewards[i_episode] += reward

            if done:
                break
            state = next_state
            rewards = next_rewards
            features = next_features

    return w, episode_lengths, episode_rewards


def make_q_function(env, w, distance_maps):
    """
    Turns learned weights into a function that gives the 25 q-values of a state.

    Args:
        env: CleaningEnv.
        w: Weights from semi_gradient/linear_q_learning().
        distance_maps: List of BFS distance maps from tabular/make_distance_maps().

    Returns:
        q_function: Function that maps state -> array of 25 q-values.
    """
    dirt_distances = make_dirt_distances(env.dirt_cells, distance_maps)

    def q_function(state):
        rewards, features = get_action_features(env, state, distance_maps, dirt_distances)
        # q(s, a) = r(s, a) + gamma * w^T x(s') for all 25 actions, gamma = 1
        return rewards + features.dot(w)
    return q_function