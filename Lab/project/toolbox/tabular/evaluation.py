"""
Evaluation of a fixed policy (no learning)
make_greedy_policy turns a Q-table into a policy, rollout plays one episode, evaluate plays every dirt situation once.
calculate_cost, summarize and evaluate_seeds turn the results into costs and summary rows.
"""
import numpy as np
import pandas as pd
from tabular.environment_8 import TIME_COST, MOVE_COST, COLLISION_COST


def make_greedy_policy(Q):
    """
    Turns a Q-table into a greedy policy (argmax, no exploration).

    Args:
        Q: Dictionary mapping state -> action values.

    Returns:
        policy: Function that maps state -> greedy joint action, it keeps its own Q-table.
    """
    def policy(state):
        # pi(s) = argmax_a Q(s, a)
        return int(np.argmax(Q[state]))
    return policy


def rollout(env, choose_action, dirt):
    """
    Plays one episode from a given dirt situation with a fixed policy (no learning).

    Args:
        env: CleaningEnv.
        choose_action: Function that maps state -> joint action (greedy Q or baseline).
        dirt: Dirt situation to start from, e.g. (1, 1, 1, 1, 1, 1).

    Returns:
        A tuple (states, moves, collisions).
        states is the list of all visited states, the start state included.
        moves is the total number of robot moves in the episode.
        collisions is the number of collisions in the episode.
    """
    state = env.reset(dirt = dirt)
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


def evaluate(env, choose_action):
    """
    Runs one episode for every dirt situation with a fixed policy (no learning).

    Args:
        env: CleaningEnv.
        choose_action: Function that maps state -> joint action (greedy Q or baseline).

    Returns:
        results: Array with one row per dirt situation: (success, steps, moves, collisions).
    """
    results = []
    for dirt in env.dirt_situations:
        state = env.reset(dirt = dirt)
        moves = 0
        collisions = 0
        done = False
        while not done:
            action = choose_action(state)
            state, _, done, info = env.step(action)
            moves += info["moves"]
            collisions += int(info["collision"])
        results.append((info["success"], env.t, moves, collisions))
    return np.array(results)


def calculate_cost(res):
    """
    Cost of every episode, the part of the return that Q-learning minimises.

    Args:
        res: Results array from tabular/evaluate().

    Returns:
        cost: Array with one cost per dirt situation.
    """
    # columns of res: 0 success, 1 steps, 2 moves, 3 collisions
    # G = 10*k - cost, and 10*k is fixed by the start situation
    cost = TIME_COST * res[:, 1] + MOVE_COST * res[:, 2] + COLLISION_COST * res[:, 3]
    return cost


def summarize(res):
    """
    Totals and means over all dirt situations.

    Args:
        res: Results array from tabular/evaluate().

    Returns:
        summary: Dictionary with successes, mean steps, mean moves and collisions.
    """
    # columns of res: 0 success, 1 steps, 2 moves, 3 collisions
    summary = {
        "success": res[:, 0].sum(),
        "steps": res[:, 1].mean(),
        "moves": res[:, 2].mean(),
        "collisions": res[:, 3].sum(),
        "cost": calculate_cost(res).mean(),
    }
    return summary


def evaluate_seeds(env, Qs):
    """
    Evaluates the greedy policy of every Q-table on all dirt situations.

    Args:
        env: CleaningEnv.
        Qs: List of Q-tables, one per seed.

    Returns:
        A tuple (results, table).
        results is a list with one results array from tabular/evaluate() per seed.
        table is a DataFrame with one summary row per seed.
    """
    results = []
    rows = []
    for Q in Qs:
        res = evaluate(env, make_greedy_policy(Q))
        results.append(res)
        rows.append(summarize(res))
    table = pd.DataFrame(rows)
    table.index.name = "seed"
    return results, table
