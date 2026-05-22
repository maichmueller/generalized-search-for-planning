import copy
import gc
import io
import itertools
import random
import time
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import wandb
from torch_geometric.data import HeteroData
from torch_geometric.nn import global_add_pool, global_max_pool, global_mean_pool

import xmimir
from plangolin.rl.gsp.agent import Model
from plangolin.rl.gsp.search import bwqs2, rollouts
from plangolin.rl.gsp.utils import (
    ProblemSampler,
    StateEmbedder2,
)
from plangolin.rl.data_layout import InputData


@dataclass(order=True)
class Chunk:
    """
    batched target states may hold similar states to batched states

    """

    batched_states: HeteroData  # SS -> AS when run
    batched_targets: HeteroData  # AS -> AS when run and max pooled
    target_map: torch.tensor  # AS [maps for the batched states to the target space]
    bounds: torch.tensor  # AS

    @staticmethod
    def copy(c: "Chunk") -> "Chunk":
        # FIX: Use .clone() to force new memory allocation
        # For HeteroData, we need to ensure we clone the underlying storage.

        # 1. Clone the HeteroData (Graph)
        # Note: PyG's .clone() is usually shallow-ish depending on version,
        # but .to('cpu', non_blocking=False) isn't enough.
        # The safest way for PyG data in this context is explicit cloning or detaching.
        batched_states = c.batched_states.clone()
        batched_targets = c.batched_targets.clone()

        # 2. Clone the Tensors
        target_map = c.target_map.clone()
        bounds = c.bounds.clone()

        return Chunk(batched_states, batched_targets, target_map, bounds)


def worker_process(rank, save_path, data_path, wandb_queue, chunk_queue, ablation):
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    # file that contains all problems we looked at and when we looked at them
    stats_df = pd.DataFrame(
        columns=[
            "start_time",
            "end_time",
            "model_time",
            "worker_id",
            "problem",
            "nodes_expanded",
            "goal_path_length",
            "ratio",
            "difficulty",
        ]
    )

    print(rank, "hello")

    # local_model
    local_model = Model.load_from_folder(save_path)
    local_model.to(device)

    # problem set
    data_loader = InputData(data_path)
    problem_sampler = ProblemSampler(
        data_loader.train_problems,
        search_budget=20024,
        search_batching=64,
        sampling=False if ablation == "sampling" else True,
    )

    total = 0
    signal = 0

    # run queue forever
    for i in range(100_000):
        if i % 10 == 0 or i < 10:
            model_time = datetime.now()
            # reload model weight periodically, and quick start in crucial beginning phase
            local_model = Model.load_from_folder(save_path)
            local_model.to(device)

        # collect batch
        batch_states = []
        batch_targets = []
        batch_target_map = torch.tensor([], dtype=torch.long)
        batch_bound = []

        se = StateEmbedder2(local_model)
        while len(batch_states) < 128:
            se.clean()
            total += 1
            problem, idx = problem_sampler.sample()

            start_time = datetime.now()

            gen = xmimir.XSuccessorGenerator(problem["problem"])

            states, targets, target_map, bound, dif_ratio, states_expanded, goal = (
                bwqs2(
                    gen,
                    gen.initial_state,
                    se,
                    max_expansion=problem["budget"],
                    batch_size=problem["batch"],
                    time_limit_s=60,
                    gather_training=False,
                    action_cost=0.5,
                )
            )
            if goal is not None:
                # we rerun the model in order to collect the tree as if it was run with batch_size = 1
                # since most states are now cached this should be fast and gives us a basically on-policy
                # execution tree, this avoids updating states which would not naturally have been expanded
                states, targets, target_map, bound, dif_ratio, states_expanded, goal = (
                    bwqs2(
                        gen,
                        gen.initial_state,
                        se,
                        max_expansion=problem["budget"],
                        batch_size=1,
                        time_limit_s=60,
                        action_cost=0.5,
                    )
                )

            # get goal length and add meta information
            path_length = 0
            g = goal
            while g is not None:
                g = g.p
                path_length += 1
            new_entry = {
                "start_time": start_time,
                "end_time": datetime.now(),
                "model_time": model_time,
                "worker_id": rank,
                "problem": problem["problem"].filepath,
                "nodes_expanded": states_expanded,
                "goal_path_length": path_length,
                "ratio": dif_ratio,
                "difficulty": problem["status"],
            }
            stats_df.loc[len(stats_df)] = new_entry

            if goal is None:
                problem_sampler.update(idx, True)
                continue

            problem_sampler.update(idx, False, dif_ratio <= 1.0)
            signal += 1

            target_map = torch.tensor(target_map, dtype=torch.long)

            batch_states += states
            target_map[target_map > 1] += len(batch_targets)
            batch_target_map = torch.cat([batch_target_map, target_map])
            batch_targets += targets
            batch_bound += bound

        batch_states = batch_states[:256]  # limit the states to prevent to much memory
        max_length = len(se.get_q_values(batch_states)[0])
        batch_target_map = batch_target_map[:max_length]
        batch_targets = batch_targets[:max_length]
        batch_bound = batch_bound[:max_length]

        batched_states = se.get_batch(batch_states, device="cpu")
        batched_targets = se.get_batch(batch_targets, device="cpu")

        c = Chunk(
            batched_states.cpu().detach(),
            batched_targets.cpu().detach(),
            batch_target_map.cpu().detach(),
            torch.tensor(batch_bound).cpu().detach(),
        )

        buffer_io = io.BytesIO()
        torch.save(c, buffer_io)
        chunk_queue.put(buffer_io.getvalue(), block=True)
        # chunk_queue.put(c, block=True)
        if i % 10 == 0:
            del se
            stats_df.to_csv(save_path / f"training.{rank}.csv", index=False)
            gc.collect()
            torch.cuda.empty_cache()

            wandb_queue.put(
                {"signal": signal, "total": total, **problem_sampler.stats()}
            )

            total = 0
            signal = 0


def validation_process(save_path, data_path, wandb_queue):
    # During training we track the progress on the validation set
    # We evaluate each trained model on this set along the following cirteria:
    # 1. Solve Rate -> How many problems from the validation set did you solve with greedy rollout
    # 2. Steps Taken -> How many steps did it take you in total to solve these problems
    # 3. For the last problem not solved how many states are you expanding during search (less is better)
    # 4. solve rate in a non-closed setting

    # If the current model beats all previous models we save it

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print("Starting Validation")

    # local_model

    # problem set
    data_loader = InputData(data_path, val_dir="validation", val_instances="all")

    max_solved = 0
    min_steps = 10**100
    min_rmse = 10**100  # default very high

    # loop over validation problems and keep track of the best model so far
    for checkpoint in range(100_000):
        local_model = Model.load_from_folder(save_path)
        local_model.to(device)

        df_output = rollouts(
            data_loader.val_problems,
            local_model,
            1_000,
            time_limit_s=60 * 5,
            policy=False,
            closed=True,
            stochastic=False,
            compute_rmse=True,
        )
        solved_df = df_output[df_output["solved"] == 1].copy()
        rmse = solved_df["rmse"].mean()

        gc.collect()
        torch.cuda.empty_cache()

        wandb_queue.put(
            {
                "val/solve_rate": len(solved_df),
                "val/steps": solved_df["steps"].sum(),
                "val/rmse": rmse,
            }
        )

        if len(solved_df) < max_solved:
            continue

        if len(solved_df) == max_solved:
            if min_steps < solved_df["steps"].sum():
                continue
            if min_steps == solved_df["steps"].sum():
                if rmse >= min_rmse:
                    continue

        max_solved = len(solved_df)
        min_steps = solved_df["steps"].sum()
        min_rmse = rmse

        local_model.save_to_folder(save_path / f"checkpoint/checkpoint_{checkpoint}")
        print("saving best model")
        time.sleep(5 * 60)  # 5 minutes = 300 seconds


def trainer(shared_model, old_model, save_path, chunk_queue, wandb_queue, ablation):
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if ablation is not None:
        print("Running with ablation: {}".format(ablation))
    MAX_GRAD_NORM = 1.0
    MAX_UPDATES_PER_ITER = 10
    DEAD_END_REWARD = -200.

    shared_model = shared_model.to(device)
    old_model = old_model.to(device)

    se = StateEmbedder2(shared_model)

    loss_fn = torch.nn.MSELoss()
    value_optimizer = torch.optim.Adam(
        itertools.chain(
            shared_model.q_readout.parameters(), shared_model.q_pooling.parameters()
        ),
        lr=1e-3,
    )
    gnn_optimizer = torch.optim.Adam(shared_model.q_gnn.parameters(), lr=1e-4)
    buffer = []
    total_data = 0
    enter = 0

    for i in range(100_000):
        old_model.load_state_dict(shared_model.state_dict())
        se_old = StateEmbedder2(old_model)

        maxi = 0
        enter += 1
        while (
            enter >= MAX_UPDATES_PER_ITER or chunk_queue.qsize() > 0 or len(buffer) < 5
        ) and not maxi > 40:
            enter = 0
            maxi += 1

            chunk_bytes = chunk_queue.get()
            buffer_io = io.BytesIO(chunk_bytes)
            c = torch.load(
                buffer_io, weights_only=False
            )  # Loads directly into RAM, no mmap overhead

            buffer.insert(0, c)
            buffer = buffer[:40]
            total_data += 1

        while wandb_queue.qsize() > 0:
            wandb.log(wandb_queue.get())

        # --- stats accumulators ---
        stats = {
            "q_pred_mean": 0.0,
            "q_pred_max": 0.0,
            "q_pred_min": 0.0,
            "q_target_mean": 0.0,
            "q_target_max": 0.0,
            "q_target_min": 0.0,
            "grad_norm": 0.0,
            "num_bounds": 0,
            "q_loss": 0,
            "policy_loss": 0,
        }
        num_updates = 0

        for chunk in buffer:
            batched_states = chunk.batched_states.to(device)
            batch_targets = chunk.batched_targets.to(device)
            target_map = chunk.target_map.to(device)
            bounds = chunk.bounds.to(device)
            model_output = se.run_model_no_cache(batched_states, q_only=True)

            q_pred = model_output[1]

            with torch.no_grad():
                target_output = se_old.run_model_no_cache(batch_targets, q_only=True)
                q_target = -1 + global_max_pool(target_output[1], target_output[2])


                if ablation == "deadend":
                    q_target = torch.cat(
                        [
                            torch.tensor([torch.nan, torch.nan], device=device),
                            q_target,
                        ]
                    )
                else:
                    q_target = torch.cat(
                        [
                            torch.tensor([torch.nan, DEAD_END_REWARD], device=device),
                            q_target,
                        ]
                    )

                t = q_target[target_map]
                mask = ~torch.isnan(bounds)

                if ablation == "pathbounds":
                    mask = bounds >= 0

                t[mask] = torch.max(bounds[mask], t[mask])

                q_target = torch.min(
                    torch.max(t, torch.tensor(DEAD_END_REWARD, device=device)),
                    torch.tensor(0.0, device=device),
                )

            max_len = q_pred.shape[0]
            q_target = q_target[:max_len]

            mask = ~torch.isnan(q_target)
            q_loss = loss_fn(q_pred[mask], q_target[mask])
            loss = q_loss

            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                shared_model.parameters(), MAX_GRAD_NORM
            )

            # ---- stats accumulation ----
            with torch.no_grad():
                if mask.any():
                    qp = q_pred[mask]
                    qt = q_target[mask]

                    stats["q_pred_mean"] += qp.mean().item()
                    stats["q_pred_max"] += qp.max().item()
                    stats["q_pred_min"] += qp.min().item()

                    stats["q_target_mean"] += qt.mean().item()
                    stats["q_target_max"] += qt.max().item()
                    stats["q_target_min"] += qt.min().item()
                stats["q_loss"] += q_loss.item()
                stats["grad_norm"] += (
                    grad_norm.item() if torch.is_tensor(grad_norm) else grad_norm
                )
                num_updates += 1

            value_optimizer.step()
            gnn_optimizer.step()
            value_optimizer.zero_grad()
            gnn_optimizer.zero_grad()

        if num_updates > 0:
            for k in [
                "q_pred_mean",
                "q_pred_max",
                "q_pred_min",
                "q_target_mean",
                "q_target_max",
                "q_target_min",
                "grad_norm",
                "q_loss",
                "policy_loss",
            ]:
                stats[k] /= num_updates
        wandb.log(
            {
                "q_loss": stats["q_loss"],
                "policy_loss": stats["policy_loss"],
                "q_pred/mean": stats["q_pred_mean"],
                "q_pred/max": stats["q_pred_max"],
                "q_pred/min": stats["q_pred_min"],
                "q_target/mean": stats["q_target_mean"],
                "q_target/max": stats["q_target_max"],
                "q_target/min": stats["q_target_min"],
                "grad_norm": stats["grad_norm"],
                "q_gap": stats["q_pred_mean"] - stats["q_target_mean"],
                "q_range": stats["q_pred_max"] - stats["q_pred_min"],
            }
        )
        print(
            i,
            total_data,
            f"q_loss: {stats['q_loss']}, policy_loss: {stats['policy_loss']}",
        )
        if i % 10 == 0:
            gc.collect()
            torch.cuda.empty_cache()
            shared_model.save_to_folder(save_path)
            print("saving model")
