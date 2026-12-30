"""
Evaluation of semi-gradient Q-learning (no learning)
make_linear_policy turns learned weights into a greedy policy, evaluate_linear_seeds evaluates every seed.
rollout, evaluate and summarize are reused from tabular/evaluation.py.
"""
import numpy as np
import pandas as pd
from tabular.evaluation import evaluate, summarize
from semi_gradient.q_learning_semi_gradient import without_wait_wait, make_q_function


def make_linear_policy(env, w, distance_maps):
    """
    Turns learned weights into a greedy policy (argmax, no exploration).

    Args:
        env: GradCleaningEnv.
        w: Weights from semi_gradient/linear_q_learning().
        distance_maps: List of BFS distance maps from tabular/make_distance_maps().

    Returns:
        policy: Function that maps state -> greedy joint action.
    """
    q_function = make_q_function(env, w, distance_maps)

    def policy(state):
        # pi(s) = argmax_a q(s, a), (WAIT, WAIT) left out like in training
        return int(np.argmax(without_wait_wait(q_function(state))))
    return policy


def evaluate_linear_seeds(env, ws, distance_maps):
    """
    Evaluates the greedy policy of every learned weight vector on all dirt situations.

    Args:
        env: GradCleaningEnv.
        ws: List of learned weights, one per seed.
        distance_maps: List of BFS distance maps from tabular/make_distance_maps().

    Returns:
        A tuple (results, table).
        results is a list with one results array from tabular/evaluate() per seed.
        table is a DataFrame with one summary row per seed.
    """
    results = []
    rows = []
    for w in ws:
        res = evaluate(env, make_linear_policy(env, w, distance_maps))
        results.append(res)
        rows.append(summarize(res))
    table = pd.DataFrame(rows)
    table.index.name = "seed"
    return results, table