"""
Helpers for the Interactive greedy episode (Results section)
record_episode and save_replay write the episodes of both policies to replay_data_tabular.js or replay_data_gradient.js for replay.html.
"""
import os
import json
from q_learning.environment_8 import MOVES


def record_episode(env, choose_action, dirt):
    """

    Developed with Claude Opus 5.5

    Plays one episode like rollout(), but also keeps the action of each robot in every step.

    Args:
        env: CleaningEnv.
        choose_action: Function that maps state -> joint action (greedy Q or baseline).
        dirt: Dirt situation to start from, e.g. (1, 1, 1, 1, 1, 1).

    Returns:
        episode: Dictionary with "states" (start state included), "actions" (one (a1, a2) pair per step),
            "collisions" (0 or 1 per step) and "success".
    """
    state = env.reset(dirt = dirt)
    states = [state]
    actions = []
    collisions = []
    done = False
    while not done:
        action = choose_action(state)
        state, _, done, info = env.step(action)
        states.append(state)
        # split the joint action like env.step(): a = 5 * a1 + a2
        a1 = int(action) // len(MOVES)
        a2 = int(action) % len(MOVES)
        actions.append((a1, a2))
        # 1 if the robots collided in this step, for the cost on the replay page
        collisions.append(int(info["collision"]))
    episode = {
        "states": states,
        "actions": actions,
        "collisions": collisions,
        "success": info["success"],
    }
    return episode


def save_replay(env, q_policy, base_policy, situations, folder, name):
    """

    Developed with Claude Opus 5.5

    Records Q-learning and baseline episodes and saves them for the replay page (replay.html).

    Args:
        env: CleaningEnv, gives walls and dirt_cells.
        q_policy: Greedy Q-learning policy, state -> joint action.
        base_policy: Baseline policy, state -> joint action.
        situations: List of dirt situations to record, e.g. env.dirt_situations.
        folder: Folder of replay.html, the data is saved there.
        name: "tabular" or "gradient", gives the file replay_data_<name>.js and the variable REPLAY_<NAME> in it.

    Returns:
        filename: Path of the saved file.
    """
    episodes = []
    for dirt in situations:
        episodes.append({
            "dirt": dirt,
            "q_learning": record_episode(env, q_policy, dirt),
            "baseline": record_episode(env, base_policy, dirt),
        })
    replay = {
        "walls": env.walls.tolist(),
        "dirt_cells": env.dirt_cells,
        "episodes": episodes,
    }
    # the folder is made on the first run, after that the file is overwritten on every run
    os.makedirs(folder, exist_ok = True)
    # a .js file and not a .json file: a page opened by double click may load a script,
    # but the browser blocks it from reading a .json file next to it
    filename = os.path.join(folder, "replay_data_" + name + ".js")
    with open(filename, "w") as f:
        # e.g. const REPLAY_TABULAR = {...};, one variable per apartment, so replay.html can load both files
        f.write("const REPLAY_" + name.upper() + " = ")
        json.dump(replay, f)
        f.write(";\n")
    return filename
