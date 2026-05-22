
from itertools import chain
from multimethod import multimethod
from torch_geometric.data import Batch, HeteroData
from torch_geometric.utils import softmax

import xmimir
import xmimir as xmi


def squeeze_last_dim_if_one(tensor):
    if tensor.ndim > 1 and tensor.shape[-1] == 1:
        return tensor.squeeze(-1)
    return tensor


# State Manager (cachable state manager that provides a state embedding and a cached output of values)
# Handles the input of [states] -> [embedding]
# [states] -> [[values]]
# [embedding] -> [[values]]
# if [states] is to big it also handles batching
class StateEmbedder:
    batch_size = 512
    max_size = 10_000  # prevent memory overflow / to many indexed states

    def __init__(self, model, low_memory=False):
        """
        low_memory does not store the state encodings, only all the computed values per state,
        this reduces memory footprints in eval runs where we do not need the state encodings afterwords.
        """
        self.model = model
        self.successor_generators = {}
        self.states_encoding = {}
        self.states_policy = {}
        self.states_q = {}
        self.device = model.q_gnn.device
        self.low_memory = low_memory

    def get_batch(self, states, device=None, goals=None):
        if states and isinstance(states[0], tuple):
            st, gt = zip(*states)
            enc = self.get_encoding(list(st), list(gt))
        else:
            enc = self.get_encoding(states, goals)

        if device is None:
            device = self.device

        batch = Batch.from_data_list(enc).to(device)
        return batch

    def get_encoding(self, states, goals=None):
        # all that are cached we do not need to reconsider
        if goals is None:
            goals = [None for _ in states]

        output = [None for _ in states]

        to_encode = []
        to_encode_i = []

        for i, (s, g) in enumerate(zip(states, goals)):
            if (s, g) in self.states_encoding:
                output[i] = self.states_encoding[(s, g)]
            else:
                to_encode.append((s, g))
                to_encode_i.append(i)

        if len(to_encode) > 0:
            for i, (s, g) in zip(to_encode_i, to_encode):
                encoder = self.model.encoder

                if s.problem not in self.successor_generators:
                    self.successor_generators[s.problem] = xmi.XSuccessorGenerator(
                        s.problem
                    )
                succ = self.successor_generators[s.problem]

                actions = list(succ.action_generator.generate_actions(s))
                actions.sort(key=lambda key: str(key))

                pyg_data = encoder.encode_pyg(s, actions=actions, goals=g)

                if not self.low_memory:
                    self.states_encoding[(s, g)] = pyg_data
                output[i] = pyg_data

        return output

    def _run_policy(self, data_batch):
        embedding, batch = self.model.q_gnn.forward(
            data_batch.x_dict,
            data_batch.edge_index_dict,
            data_batch.batch_dict,
        )
        action_tensor = torch.tensor(
            list(chain.from_iterable(data_batch.action)),
            device=self.device,
            dtype=torch.bool,
        )
        paired_embeddings, action_batch = self.model.policy_pooling.pool(
            embedding, batch, action_tensor
        )
        scalar = squeeze_last_dim_if_one(self.model.policy_readout(paired_embeddings))
        return softmax(scalar, action_batch), action_batch

    def _run_q(self, data_batch):
        embedding, batch = self.model.q_gnn.forward(
            data_batch.x_dict, data_batch.edge_index_dict, data_batch.batch_dict
        )

        action_tensor = torch.tensor(
            list(chain.from_iterable(data_batch.action)),
            device=self.device,
            dtype=torch.bool,
        )
        paired_embeddings, action_batch = self.model.q_pooling.pool(
            embedding, batch, action_tensor
        )
        scalar = squeeze_last_dim_if_one(self.model.q_readout(paired_embeddings))
        return scalar, action_batch

    def _run_model(self, batch, q_only=False):
        policy_values = None
        if not q_only:
            policy_values, action_batch = self._run_policy(batch)
        q_values, action_batch = self._run_q(batch)

        return policy_values, q_values, action_batch

    @multimethod
    def run_model_no_cache(self, states: list, q_only=False):
        if states and isinstance(states[0], tuple):
            st, gt = zip(*states)
            batch = self.get_batch(states=list(st), goals=list(gt))
        else:
            batch = self.get_batch(states)

        return self._run_model(batch, q_only)

    @multimethod
    def run_model_no_cache(self, batch: HeteroData, q_only=False):
        return self._run_model(batch, q_only)

    def _run_model_on(self, states, q_only=False, goal=None):
        if len(states) == 0:
            return

        with torch.no_grad():
            if states and isinstance(states[0], tuple):
                st, gt = zip(*states)
                batch = self.get_batch(states=list(st), goals=list(gt))
            else:
                batch = self.get_batch(states, goals=[goal for _ in states])
            policy_values, q_values, action_batch = self._run_model(batch, q_only)
            if q_only:
                for i, s in enumerate(states):
                    self.states_q[s] = q_values[action_batch == i].to("cpu")
            else:
                for i, s in enumerate(states):
                    self.states_q[s] = q_values[action_batch == i].to("cpu")
                    self.states_policy[s] = policy_values[action_batch == i].to("cpu")

    def get_q_values(self, states, goal=None):
        output = []
        to_encode = []

        for i, s in enumerate(states):
            if s not in self.states_q:
                to_encode.append(s)

        batches = (len(to_encode) + self.batch_size) // self.batch_size

        for b in range(batches):
            n = to_encode[b * self.batch_size : (b + 1) * self.batch_size]
            self._run_model_on(n, q_only=True, goal=goal)

        for i, s in enumerate(states):
            if s not in self.states_q:
                assert "something went wrong in the model run"

            output.append(self.states_q[s])

        # Concatenate all tensors into one
        big_tensor = torch.cat(output)

        # Create the index tensor
        index_tensor = torch.cat(
            [
                torch.full((t.size(0),), i, dtype=torch.long)
                for i, t in enumerate(output)
            ]
        )

        return big_tensor, index_tensor

    def get_policy_values(self, states):
        output = []

        to_encode = []

        for i, s in enumerate(states):
            if s not in self.states_policy:
                to_encode.append(s)

        batches = (len(to_encode) + self.batch_size) // self.batch_size

        for b in range(batches):
            n = to_encode[b * self.batch_size : (b + 1) * self.batch_size]
            self._run_model_on(n)

        for i, s in enumerate(states):
            if s not in self.states_policy:
                assert "something went wrong in the model run"

            output.append(self.states_policy[s])

        # Concatenate all tensors into one
        big_tensor = torch.cat(output)

        # Create the index tensor
        index_tensor = torch.cat(
            [
                torch.full((t.size(0),), i, dtype=torch.long)
                for i, t in enumerate(output)
            ]
        )

        return big_tensor, index_tensor

    def clean(self):
        if len(self.states_encoding) > self.max_size:
            self.states_encoding = {}
            self.states_policy = {}
            self.states_q = {}
            self.successor_generators = {}


import random

import numpy as np


class ProblemSampler:
    def __init__(self, problems, search_budget=2048, search_batching=64, sampling=True):
        self.k = len(problems)
        self.sampling = sampling
        self.problems = [
            {
                "problem": p,
                "batch": search_batching,
                "init_budget": search_budget,
                "budget": search_budget,
                "scramble": 1,
                "status": "unsolved",  # "medium", "solved", "unsolved"
            }
            for p in problems
        ]
        self.iteration = np.zeros(self.k, dtype=int)
        self.fail_streak = np.zeros(self.k, dtype=int)  # Tracks consecutive failures

    def sample(self, include_solved=True, include_unsolved=True):
        """
        Sample a problem with weights based on status and iteration.

        Parameters:
        - include_solved: include already solved problems in sampling
        - include_unsolved: include very hard problems in sampling
        """
        if not self.sampling:
            idx = random.randint(0,len(self.problems)-1)
            return self.problems[idx], idx

        min_iter_medium = min(
            (
                self.iteration[i]
                for i, p in enumerate(self.problems)
                if p["status"] == "medium"
            ),
            default=0,
        )

        candidates = []
        weights = []

        for i, p in enumerate(self.problems):
            # Skip categories if not included
            if p["status"] == "solved" and not include_solved:
                continue
            if p["status"] == "unsolved" and not include_unsolved:
                continue

            # Base weight
            weight = 0.1 # 0.1

            if p["status"] in ["solved", "unsolved"]:
                weight = 0.01 # 0.01
            elif p["status"] == "medium" and self.iteration[i] == min_iter_medium:
                weight = 1.0 # 1.0

            candidates.append(i)
            weights.append(weight)

        # Fallback in case no candidates
        if not candidates:
            candidates = list(range(self.k))
            weights = [1.0] * self.k

        idx = random.choices(candidates, weights=weights, k=1)[0]
        self.iteration[idx] = max(min_iter_medium, self.iteration[idx]) + 1
        return self.problems[idx], idx

    def update(self, idx, mark_unsolved=False, mark_solved=False):
        """
        Update problem status and fail streak.

        Parameters:
        - solved: mark problem as successfully solved (training converged)
        - mark_unsolved: mark problem as too hard
        - mark_solved: mark problem as trivially solved
        """
        problem = self.problems[idx]

        if mark_solved:
            problem["status"] = "solved"
            self.fail_streak[idx] = 0
            problem["scramble"] += 1
        elif mark_unsolved:
            problem["status"] = "unsolved"
            self.fail_streak[idx] += 1
            problem["scramble"] -= 10
            if problem["scramble"] < 1:
                problem["scramble"] = 1
        else:
            # Medium problem not solved this iteration
            problem["status"] = "medium"
            self.fail_streak[idx] = 0
            problem["scramble"] += 1

    def stats(self):
        status_counts = {"solved": 0, "unsolved": 0, "medium": 0}
        for p in self.problems:
            status_counts[p["status"]] += 1

        return {
            "solved_problems": status_counts["solved"],
            "unsolved_problems": status_counts["unsolved"],
            "medium_problems": status_counts["medium"],
            "scramble_times": self.problems[0]["scramble"],
            "average_fail_streak": float(np.mean(self.fail_streak)),
        }


import torch


def prob_mask_with_nan_check(
    batch_id: torch.LongTensor, target_mask: torch.BoolTensor, advantage: torch.Tensor
):
    """
    batch_id: LongTensor of integer IDs
    target_mask: BoolTensor selecting a subset of IDs
    advantage: FloatTensor, may contain NaNs

    Returns:
        BoolTensor mask (same shape as batch_id)
    """
    # IDs selected by target_mask
    selected_ids = batch_id[target_mask].unique()

    # IDs to exclude due to NaNs in advantage
    nan_ids = batch_id[torch.isnan(advantage)].unique()

    # Valid IDs = selected minus IDs with NaNs
    valid_ids = selected_ids[~torch.isin(selected_ids, nan_ids)]

    # Final mask
    return torch.isin(batch_id, valid_ids)
