from __future__ import annotations

import heapq
import random
import time
from dataclasses import dataclass, field
from typing import Any

import torch

import xmimir


@dataclass(order=True)
class PrioritizedItem:
    priority: float
    item: Any = field(compare=False)


@dataclass
class Node:
    state: xmimir.XState
    a: xmimir.XAction
    g: float
    p: xmimir.XState
    f: float
    h: float
    next: xmimir.XState
    successors: list[Node]
    selected: bool = False
    dead_end: bool = False


def next_real(s, gen):
    if "pushworld" not in gen.problem.domain.name:
        return s
    actions = list(gen.action_generator.generate_actions(s))
    if len(actions) >= 1 and (
        actions[0].name == "ppush" or actions[0].name == "ppush-done"
    ):
        return next_real(actions[0].apply(s), gen)
    return s

def filter_action(state, action):
    return False


# batch weighted q* search -> https://prl-theworkshop.github.io/prl2024-icaps/papers/9.pdf
def bwqs2(
    generator,
    initial_state,
    state_embedder,
    max_expansion=2048,
    batch_size=64,
    time_limit_s=300,
    gather_training=True,
    action_cost=0.5,
):
    random_exploration = 0.0

    start_time = time.time()

    closed = {}
    done = []

    # state, action, distance, pre, f, h, selected, children
    init = Node(initial_state, None, 0, None, 0, 0, None, [])

    open = []
    heapq.heappush(open, PrioritizedItem(0, init))

    goal = None

    while (
        len(open) > 0
        and len(closed) < max_expansion
        and (time.time() - start_time < time_limit_s or time_limit_s <= 0)
    ):
        generated = []
        s = []

        while len(open) > 0 and len(s) < batch_size:
            node = heapq.heappop(open).item
            done.append(node)

            next_state = node.state
            if node.a is not None:
                next_state = next_real(node.a.apply(node.state), generator)
                # test if action is possible under constraints
                if filter_action(node.state, node.a):
                    node.dead_end = True
                    continue

            node.next = next_state

            # found a goal -> exit condition
            if next_state.is_goal():
                goal = node
                break

            g = node.g + 1

            if next_state not in closed:
                closed[next_state] = g

                actions = list(generator.action_generator.generate_actions(next_state))
                actions.sort(key=lambda key: str(key))

                for a in actions:
                    generated.append((next_state, a, g, node))
                    if next_state not in s:
                        s.append(next_state)

                if len(actions) == 0:
                    node.dead_end = True

        if goal is not None:
            break
        if len(s) == 0:
            continue

        values, batch = state_embedder.get_q_values(s)
        c = 0
        for next, h in zip(generated, values):
            s, a, g, p = next

            f = action_cost * g - h
            n = Node(s, a, g, p, f, h, None, [])
            # f += (0.5 - random.random()) * 0.5  # move it up or down by 0.25
            if random.random() < random_exploration:
                f = 0
            p.successors.append(n)
            heapq.heappush(open, PrioritizedItem(f, n))

    # rebuild goal path
    next = goal
    c = 0.0
    while next is not None:
        c -= 1
        next.goal_path = True
        next = next.p

    if c == 0.0:
        # we can skip building the training set
        return [], [], [], [], 0.0, len(closed), goal
    elif gather_training:
        states, targets, target_map, bound = build_training(init, goal, generator)
    else:
        targets = closed
        states = []
        target_map = []
        bound = []
    # difficulty ratio
    if -c <= 1:
        difficulty = 0
    else:
        difficulty = len(targets) / (-c - 1)

    return states, targets, target_map, bound, difficulty, len(closed), goal


def is_dead_end(state: xmi.XState, gen: xmi.XSuccessorGenerator):
    actions = list(gen.action_generator.generate_actions(state))
    if len(actions) == 0:
        return True
    return False


def build_training(init, goal, gen):
    open_states = set()
    bound = []
    target_map = []
    targets = []
    target_ids = {None: 0}
    bound_targets = {}
    states = []

    # rebuild goal path
    open2 = []
    next = goal
    c = 0.0
    while next is not None:
        # reorder next so that we can use it
        open2 += next.successors
        bound_targets[next.next] = c
        c -= 1
        next = next.p

    # all selected states
    open = [*init.successors]
    while len(open) > 0:
        f = open.pop(0)
        open_states.add(f.state)
        open += f.successors

        if len(f.successors) > 0 and f.successors[0] not in open2:
            open2 += f.successors
    open = open2

    # target_ids match
    counter = 0
    while len(open) > 0:
        counter += 1
        f = open.pop(0)
        if f.state not in states:
            states.append(f.state)
        if f.dead_end:
            target_map.append(1)
            bound.append(torch.nan)
            continue
        if f.next not in target_ids:
            # we need to explicitly test if this is an unopened node that might be a dead end
            # in that case we need to make sure to set it as a dead end
            if is_dead_end(f.next, gen):
                target_map.append(1)
                bound.append(torch.nan)
                continue
            if f.next not in open_states and f.next not in bound_targets:
                # bound_targets[f.next] = -1 + f.h
                pass
            target_ids[f.next] = len(targets) + 2
            targets.append(f.next)
        if f.next in bound_targets:
            bound.append(bound_targets[f.next])
        else:
            bound.append(torch.nan)
        target_map.append(target_ids[f.next])
    return states, targets, target_map, bound


def find_deep_node(init):
    # all selected states
    deep = None
    open = [*init.successors]
    while len(open) > 0:
        f = open.pop(0)
        if deep is None or (
            f.next is not None
            and (f.g > deep.g or (f.g == deep.g and random.random() < 0.5))
        ):
            deep = f
        open += f.successors
    return deep


def a_star(
    generator,
    initial_state,
    state_embedder,
    max_expansion=40,
    batch_size=64,
    time_limit_s=300,
):
    _, targets, _, _, difficulty, states_expanded, goal = bwqs2(
        generator,
        initial_state,
        state_embedder,
        max_expansion=max_expansion,
        batch_size=batch_size,
        time_limit_s=time_limit_s,
    )
    goal_path_length = int(round(len(targets) / difficulty)) if goal is not None else 0
    return states_expanded, goal_path_length, goal is not None


def gbfs(generator, initial_state, state_embedder, max_expansion=40):
    closed = set({})
    open = []

    heapq.heappush(open, PrioritizedItem(0, (initial_state, None, 0)))

    counter = 0
    goal = None
    goal_path_length = 0
    while len(open) > 0 and counter < max_expansion:
        counter += 1

        l = heapq.heappop(open)

        node, action, distance = l.item
        if action is not None:
            node = action.apply(node)
            if node not in closed:
                closed.add(node)
            else:
                continue
            if node.is_goal():
                goal_path_length = distance
                goal = node
                break

        actions = list(generator.action_generator.generate_actions(node))
        actions.sort(key=lambda key: str(key))

        values, batch = state_embedder.get_policy_values([node])

        for a, v in zip(actions, values):
            heapq.heappush(open, PrioritizedItem(-v, (node, a, distance + 1)))
    return counter, goal_path_length, goal is not None


def gbfs_value(
    generator,
    initial_state,
    state_embedder,
    max_expansion=40,
    time_limit_s=0,
    weight=0.0,
    weight2=1.0,
    beam_size=0,
):
    closed = set({})
    open = []
    start_time = time.time()

    heapq.heappush(open, PrioritizedItem(0, (initial_state, None, 0)))

    counter = 0
    goal = None
    goal_path_length = 0
    while (
        len(open) > 0
        and counter < max_expansion
        and (time.time() - start_time < time_limit_s or time_limit_s <= 0)
    ):
        l = heapq.heappop(open)

        # print(l.priority)
        node, action, distance = l.item
        if action is not None:
            node = next_real(action.apply(node), generator)
            if node not in closed:
                closed.add(node)
            else:
                continue
            if node.is_goal():
                goal_path_length = distance
                goal = node
                break

        actions = list(generator.action_generator.generate_actions(node))
        actions.sort(key=lambda key: str(key))

        values, batch = state_embedder.get_q_values([node])
        counter += 1

        for a, v in zip(actions, values):
            heapq.heappush(
                open,
                PrioritizedItem(
                    -weight2 * v + weight * (distance + 1), (node, a, distance + 1)
                ),
            )

        # --------------------
        # Beam search pruning
        # --------------------
        if beam_size > 0 and len(open) > beam_size:
            open = heapq.nsmallest(beam_size, open)
            heapq.heapify(open)

    return counter, goal_path_length, goal is not None

def gbfs_value_heuristic(
    generator,
    initial_state,
    heuristic_function,
    max_expansion=40,
    time_limit_s=0,
    weight=0.0,
    weight2=1.0,
    beam_size=0,
):
    closed = set({})
    open = []
    start_time = time.time()

    heapq.heappush(open, PrioritizedItem(0, (initial_state, None, 0)))

    goal_cond = generator.problem.goal().base._advanced_condition
    hh = heuristic_function(generator.problem.base)._advanced_heuristic

    counter = 0
    goal = None
    goal_path_length = 0
    while (
        len(open) > 0
        and counter < max_expansion
        and (time.time() - start_time < time_limit_s or time_limit_s <= 0)
    ):
        l = heapq.heappop(open)

        # print(l.priority)
        node, action, distance = l.item
        if action is not None:
            node = next_real(action.apply(node), generator)
            if node not in closed:
                closed.add(node)
            else:
                continue
            if node.is_goal():
                goal_path_length = distance
                goal = node
                break

        actions = list(generator.action_generator.generate_actions(node))
        actions.sort(key=lambda key: str(key))


        values = [hh.compute_heuristic(a.apply(node).base, goal_cond) for a in actions]
        counter += 1

        for a, v in zip(actions, values):
            heapq.heappush(
                open,
                PrioritizedItem(
                    weight2 * v + weight * (distance + 1), (node, a, distance + 1)
                ),
            )

        # --------------------
        # Beam search pruning
        # --------------------
        if beam_size > 0 and len(open) > beam_size:
            open = heapq.nsmallest(beam_size, open)
            heapq.heapify(open)

    return counter, goal_path_length, goal is not None


def gbfs_value_batch(
    generator,
    initial_state,
    state_embedder,
    max_expansion=40,
    time_limit_s=0,
    batch_size=32,
    weight=0.0,
    weight2=1.0,
    beam_size=0,
):
    closed = set()
    open = []
    start_time = time.time()

    heapq.heappush(open, PrioritizedItem(0, (initial_state, None, 0)))

    counter = 0
    goal = None
    goal_path_length = 0

    while (
        len(open) > 0
        and counter < max_expansion
        and (time.time() - start_time < time_limit_s or time_limit_s <= 0)
    ):
        # ── Phase 1: pop up to batch_size nodes and expand them ──
        generated = []   # (parent_node, action, successor_state, distance)
        s = []           # unique states for batched evaluation

        while len(open) > 0 and len(s) < batch_size:
            l = heapq.heappop(open)
            node, action, distance = l.item

            if action is not None:
                node = next_real(action.apply(node), generator)
                if node in closed:
                    continue
                closed.add(node)
                if node.is_goal():
                    goal_path_length = distance
                    goal = node
                    break

            counter += 1
            if counter >= max_expansion:
                break

            actions = list(generator.action_generator.generate_actions(node))
            actions.sort(key=lambda key: str(key))

            for a in actions:
                generated.append((node, a, distance + 1))
                if node not in s:
                    s.append(node)

        if goal is not None:
            break
        if len(s) == 0:
            continue

        # ── Phase 2: batch evaluate all unique parent states ──
        values, batch = state_embedder.get_q_values(s)

        # ── Phase 3: push successors with computed priorities ──
        for (node, a, dist), v in zip(generated, values):
            heapq.heappush(
                open,
                PrioritizedItem(
                    -weight2 * v + weight * dist, (node, a, dist)
                ),
            )

        # ── Beam search pruning ──
        if beam_size > 0 and len(open) > beam_size:
            open = heapq.nsmallest(beam_size, open)
            heapq.heapify(open)

    return counter, goal_path_length, goal is not None

def levinTS(generator, initial_state, state_embedder, max_expansion=40):
    V = set({})
    F = []
    heapq.heappush(F, PrioritizedItem(0, (initial_state, None, 1, 0)))

    counter = 0
    goal = None
    goal_path_length = 0
    while len(F) > 0 and counter < max_expansion:
        counter += 1
        l = heapq.heappop(F)
        node, action, prob, distance = l.item

        if action is not None:
            node = action.apply(node)
            if node not in V:
                V.add(node)
            else:
                continue
            if node.is_goal():
                goal_path_length = distance
                goal = node

                break

        actions = list(generator.action_generator.generate_actions(node))
        actions.sort(key=lambda key: str(key))

        values, batch = state_embedder.get_policy_values([node])

        for a, v in zip(actions, values):
            heapq.heappush(
                F,
                PrioritizedItem(
                    (distance + 1) / (v * prob), (node, a, v * prob, distance + 1)
                ),
            )

    return counter, goal_path_length, goal is not None


def rollout(
    generator,
    initial_state,
    state_embedder,
    max_expansion=40,
    closed=False,
    stochastic=False,
    time_limit_s=0,
    log_level=0,
    compute_loss=False,
    save_plan=False,
):
    epsilon = 0.5
    history = []
    plan_actions = []  # track chosen actions for save_plan
    action_values = []
    possible_actions = []

    current = initial_state
    counter = 0
    visited = set()
    start_time = time.time()
    while (
        not current.is_goal()
        and counter < max_expansion
        and (time.time() - start_time < time_limit_s or time_limit_s <= 0)
    ):
        visited.add(current)
        counter += 1

        actions = list(generator.action_generator.generate_actions(current))
        actions.sort(key=lambda key: str(key))
        target = [next_real(t.apply(current), generator) for t in actions]

        output = state_embedder.get_q_values([current])
        og_output = output[0].clone()

        if len(output[0]) == 0:
            if compute_loss:
                return counter, current.is_goal(), 0
            return counter, current.is_goal()

        if closed:
            visited_maks = torch.tensor([t not in visited for t in target])
            output[0][~visited_maks] = -torch.inf

        if stochastic:
            q_vals = output[0].detach().cpu()
            best_q = torch.max(q_vals)
            near_optimal_idxs = torch.where((best_q - q_vals) <= epsilon)[0]
            i = near_optimal_idxs[torch.randint(len(near_optimal_idxs), (1,))]
        else:
            i = torch.argmax(output[0])

        if log_level > 0:
            print(i, output[0], str(actions[i]))

        if filter_action(current, actions[i]):
            if compute_loss:
                return counter, current.is_goal(), 0
            return counter, current.is_goal()

        plan_actions.append(actions[i])
        action_values.append(og_output[i].item())
        possible_actions.append(len(output[0]))
        history.append((len(output[0]), og_output[i]))
        current = target[i]

    if save_plan:
        _write_plan(generator, state_embedder, plan_actions, action_values, possible_actions)

    if log_level > 1:
        return counter, current.is_goal(), history

    if compute_loss:
        loss = 0
        if len(history) <= 1:
            return counter, current.is_goal(), 0
        for x in range(len(history))[1:]:
            loss += (history[-x][1] + x - 1) ** 2
        return counter, current.is_goal(), ((loss / len(history)) ** 0.5).item()

    return counter, current.is_goal()


def _write_plan(generator, state_embedder, plan_actions, action_values, possible_actions):
    """Write the collected plan actions to a .plan file."""
    problem_path = generator.problem.filepath
    plan_path = problem_path + ".plan"
    model_name = str(state_embedder.model.name).replace("slurm/out/model/", "")

    with open(plan_path, "w") as f:
        for action, value, num_actions in zip(plan_actions, action_values, possible_actions):
            f.write(f"{action} ; {round(value, 2)} - {num_actions}\n")
        f.write(f"; Total actions: {len(plan_actions)}\n")
        f.write(f'; model = "{model_name}"\n')

def policy_rollout(
    generator,
    initial_state,
    state_embedder,
    max_expansion=40,
    closed=False,
    stochastic=False,
):
    current = initial_state
    counter = 0
    visited = set()

    while not current.is_goal() and counter < max_expansion:
        visited.add(current)
        counter += 1

        # --- successor extraction ---
        actions = list(generator.successors(current))
        actions.sort(key=lambda key: str(key.action))
        target = [t.target for t in actions]

        # --- policy output (probabilities) ---
        output = state_embedder.get_policy_values([current])  # shape [1, N]

        if len(output[0]) == 0:
            return counter + 1, current.is_goal()

        if closed:
            visited_mask = torch.tensor([t not in visited for t in target])
            # mask visited: set prob to 0, then renormalize
            masked = output[0] * visited_mask
            if masked.sum() == 0:
                # fallback: if all masked, choose greedy to avoid NaN sampling
                i = torch.argmax(output[0])
                current = target[i]
                # print(i, output[0], "no other option")
                continue
            masked = masked / masked.sum()
            policy = masked
        else:
            policy = output[0]

        # --- choose action ---
        if stochastic:
            # Sample from categorical distribution
            i = torch.multinomial(policy, 1).item()
        else:
            i = torch.argmax(policy).item()

        current = target[i]
        # print(i, output[0])
    return counter + 1, current.is_goal()


import pandas as pd

import xmimir as xmi

from .utils import StateEmbedder


def rollouts(
    problems,
    agent,
    max_expansion=40,
    policy=False,
    closed=False,
    stochastic=False,
    func=None,
    time_limit_s=0,
    compute_rmse=False,
    save_plan=False,
):
    gen_class = xmi.XSuccessorGenerator
    se = StateEmbedder(agent, low_memory=True)

    generators = [gen_class(p) for p in problems]

    out = []
    for g in generators:
        o = []
        o.append(g.problem.filepath[-40:])
        o.append(1)
        start_time = time.time()
        expanded = 0
        if func is not None:
            expanded, steps, solved = func(
                g, g.initial_state, se, max_expansion, time_limit_s
            )
        elif policy:
            steps, solved = policy_rollout(
                g, g.initial_state, se, max_expansion, closed, stochastic
            )
        else:
            if compute_rmse:
                steps, solved, rmse = rollout(
                    g,
                    g.initial_state,
                    se,
                    max_expansion,
                    closed,
                    stochastic,
                    time_limit_s,
                    compute_loss=compute_rmse,
                    save_plan=save_plan,
                )
            else:
                steps, solved = rollout(
                    g,
                    g.initial_state,
                    se,
                    max_expansion,
                    closed,
                    stochastic,
                    time_limit_s,
                    save_plan=save_plan,
                )
        end_time = time.time()
        elapsed_time = end_time - start_time
        o.append(1 if solved else 0)
        o.append(expanded)
        o.append(steps)
        o.append(elapsed_time)
        if compute_rmse:
            o.append(rmse)

        out.append(o)

    if compute_rmse:
        return pd.DataFrame(
            out,
            columns=[
                "problem",
                "total",
                "solved",
                "expanded",
                "steps",
                "wall_time",
                "rmse",
            ],
        )

    return pd.DataFrame(
        out, columns=["problem", "total", "solved", "expanded", "steps", "wall_time"]
    )


def phs_star(generator, initial_state, state_embedder, max_expansion=40):
    closed = set({})
    open = []

    heapq.heappush(open, PrioritizedItem(0, (initial_state, None, 1, -1)))

    counter = 0
    goal = None
    goal_path_length = 0
    while len(open) > 0 and counter < max_expansion:
        counter += 1

        l = heapq.heappop(open)

        node, action, prob, d = l.item
        if action is not None:
            node = action.apply(node)
            if node not in closed:
                closed.add(node)
            else:
                continue
            if node.is_goal():
                goal_path_length = d + 1
                goal = node
                break

        actions = list(generator.action_generator.generate_actions(node))
        actions.sort(key=lambda key: str(key))

        probs, batch = state_embedder.get_policy_values([node])
        values, batch = state_embedder.get_q_values([node])

        for a, v, p in zip(actions, values, probs):
            new_prob = prob * p
            heuristic = (d + 1 - v) / (new_prob ** (1 - v / (d + 1)))
            heapq.heappush(open, PrioritizedItem(heuristic, (node, a, new_prob, d + 1)))

    return counter, goal_path_length, goal is not None
