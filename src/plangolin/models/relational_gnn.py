from __future__ import annotations

import difflib
import math
from typing import Any, Callable, Dict, Iterable, Optional, Sequence, Union

import torch
import torch_geometric as pyg
from torch import Tensor
from torch_geometric import nn
from torch_geometric.nn.resolver import aggregation_resolver
from torch_geometric.typing import Adj

from plangolin.encoding.hetero_encoder import PredicateEdgeType
from plangolin.encoding.relation_dict import RelationDict
from plangolin.logging_setup import get_logger
from plangolin.utils.compile import optional_compile
from plangolin.utils.object_embeddings import SetEmbedding, SetPooling

from .aggr import LogSumExpAggregation
from .hetero_message_passing import ConditionalFanOutMP, FanInMP, FanOutMP
from .mlp import ArityMLPFactory, SimpleMLP
from .pyg_module import PyGHeteroModule


class BoundedValueHead(torch.nn.Module):
    def __init__(
        self,
        value_net,
        lower_bound: float | None = None,
        upper_bound: float | None = None,
    ):
        super().__init__()
        self.value_net = value_net  # last layer outputs any real z
        self.lower_bound, self.upper_bound = lower_bound, upper_bound
        if (
            lower_bound is None
            or lower_bound == -float("inf")
            or upper_bound is None
            or upper_bound == float("inf")
        ):
            get_logger(__name__).warning(
                f"At most one of lower_bound and upper_bound is finite, got {lower_bound=}, {upper_bound=}). Ignoring bounds."
            )
            self._forward = self._forward_unbounded
        else:
            self._forward = self._forward_bounded

    def forward(self, x):
        return self._forward(x)

    def _forward_bounded(self, x):
        z = self.value_net(x)
        s = torch.sigmoid(z)  # modulate to [0,1]
        return (
            self.lower_bound + (self.upper_bound - self.lower_bound) * s
        )  # in [lower_bound, upper_bound]

    def _forward_unbounded(self, x):
        return self.value_net(x)


class RelationalGNN(PyGHeteroModule):
    """
    RelationalGNN is a Graph Neural Network designed for learning over relational (heterogeneous) graphs,
    where nodes represent objects and atoms (predicates with arguments), and edges encode relationships
    between them. It performs iterative message passing between objects and atoms, using predicate-specific
    MLPs to aggregate and propagate information. The primary use case is to compute object embeddings in
    planning instances through their atom-relationships.

    Core Functionality:
      - Initializes object and atom embeddings.
      - For each layer, passes messages from objects to atoms (using predicate-specific message modules),
        then from atoms back to objects (using aggregation), and updates object embeddings.
      - Supports customizable aggregation functions, activation functions, and predicate module construction.
      - Handles variable arity predicates and flexible initialization, including random initialization.

    Usage:
      - Instantiate with embedding size, number of layers, object type id, arity dictionary, and optional customizations.
      - Call forward() with x_dict (node features), edge_index_dict (edges), and optional batch or info dicts.
      - Returns object embeddings and their batch indices for downstream tasks.
    """

    def __init__(
        self,
        embedding_size: int,
        num_layer: int,
        aggr: Optional[str | pyg.nn.aggr.Aggregation],
        symbol_type_ids: Iterable[str] | str,
        relation_dict: RelationDict,
        relation_module_factory: Callable[[str, int], torch.nn.Module] | None = None,
        activation: Union[str, Callable, None] = None,
        skip_zero_arity_predicates: bool = True,
        random_init: bool = False,
        random_init_dims: int | None = None,
        random_init_percent: float | None = None,
        strict_ntype_filter: bool = True,
        compile_forward: bool = False,
        layer_norm: bool = False,
    ):
        """
        :param embedding_size: The size of object embeddings.
        :param num_layer: Total number of message exchange iterations.
        :param aggr: Aggregation-function to be used for message passing.
        :param symbol_type_ids: The type identifier(s) of objects in the x_dict.
        :param relation_dict: A dictionary mapping predicates names to their arity.
        :param activation: The activation function for all MLPs
            (Default: "mish", other options: "relu", "gelu", "silu", or a callable).
        :param relation_module_factory: A factory function that takes a predicate name and its arity
            as input and returns a torch.nn.Module to be used for message passing for that predicate.
            If None, a default factory creating one-layer MLPs is used.
        :param skip_zero_arity_predicates: If True, predicates with zero arity are skipped
            when creating predicate-specific modules. This is useful if zero-arity predicates
            (propositions) do not carry meaningful information. (Default: True)
        :param random_init: If True, object and atom embeddings are initialized with random values
            in addition to zeros. (Default: False)
        :param random_init_dims: If set, this number of dimensions in the embeddings are randomly
            initialized. If None, random_init_percent is used instead. (Default: None)
        :param random_init_percent: If set, this percentage of dimensions in the embeddings are
            randomly initialized. If None, random_init_dims is used instead. (Default: None)
        :param strict_ntype_filter: If True, only edges where the source node type matches
            the expected object type are considered during message passing.
            Otherwise, containment of the object type is enough. (Default: False)

        Note that predicates refer to any relations provided.
        """
        super().__init__()
        self._compile_forward = compile_forward
        self.embedding_size: int = embedding_size
        self.random_initialization: bool = random_init
        self.random_initialization_dims: int
        if random_init_dims is not None:
            self.random_initialization_dims = random_init_dims
        elif random_init_percent is not None:
            self.random_initialization_dims = int(random_init_percent * embedding_size)
        else:
            self.random_initialization_dims = embedding_size
        self.random_initialization_dims = max(
            min(self.random_initialization_dims, embedding_size), 0
        )
        if self.random_initialization_dims == 0:
            get_logger(__name__).warning(
                "Random initialization dimensions are set to 0, random initialization will not be applied."
            )
            self.random_initialization = False

        self.num_layer: int = num_layer
        self.symbol_type_ids: tuple[str, ...] = (
            (symbol_type_ids,)
            if isinstance(symbol_type_ids, str)
            else tuple(symbol_type_ids)
        )
        self.relation_dict: RelationDict = relation_dict

        self.strict_ntype_filter = strict_ntype_filter
        # the module to pass node-features from symbols (objects, action, ...) to relations (atoms, action-schemas, ...)
        self.symbols_to_relations_mp: torch.nn.Module
        # the module to pass created messages from relations back to symbols
        self.relations_to_symbols_mp: torch.nn.Module
        # the module to update object embeddings based on the final object messages
        self.embedding_updater: torch.nn.Module
        # resolve activation
        self.activation = activation or "mish"
        # nn.LayerNorm
        self.layer_norm = nn.LayerNorm(embedding_size) if layer_norm else None

        # resolve aggregation
        if isinstance(aggr, str) or aggr is None:
            if aggr is None or aggr.lower() == "logsumexp":
                aggr = LogSumExpAggregation()
            else:
                aggr = aggregation_resolver(aggr)
        else:
            raise ValueError(f"Invalid aggregation type: {aggr}")
        self._init_modules(
            embedding_size,
            num_layer,
            aggr,
            relation_module_factory,
            skip_zero_arity_predicates,
        )

    def _init_modules(
        self,
        embedding_size: int,
        num_layer: int,
        aggr: Optional[str | pyg.nn.aggr.Aggregation],
        relation_module_factory: Callable[[str, int], torch.nn.Module],
        skip_zero_arity_predicates: bool = True,
    ):
        """
        Initializes the modules for the RelationalGNN.
        """
        if relation_module_factory is None:
            # One MLP per relation
            # For a relation p(o1,...,ok) the corresponding MLP gets k symbol
            # embeddings as input and generates k outputs, one for each object.
            relation_module_factory = ArityMLPFactory(
                feature_size=embedding_size,
                added_arity=0,  # no additional arity
                residual=True,
                padding=None,  # no padding
                layers=1,  # one layer per predicate
                activation=self.activation,
            )
        relation_module_dict = {
            pred: relation_module_factory(arity)
            for pred, arity in self.relation_dict.items()
            if arity > 0 or not skip_zero_arity_predicates
        }

        self.symbols_to_relations_mp = FanOutMP(
            relation_module_dict,
            src_types=self.symbol_type_ids,
            strict_filter_mode=self.strict_ntype_filter,
        )
        self.relations_to_symbols_mp = FanInMP(
            embedding_size=embedding_size,
            dst_types=self.symbol_type_ids,
            aggr=aggr,
            strict_filter_mode=self.strict_ntype_filter,
        )
        # Updates object embedding from embedding of last iteration and current iteration:
        # `X_o = comb([X_o, m_o])` where `m_o` is the final object message
        self.embedding_updater = SimpleMLP(
            in_size=2 * embedding_size,
            embedding_size=2 * embedding_size,
            out_size=embedding_size,
            activation=self.activation,
        )

    def initialize_embeddings(
        self, x_dict: Dict[str, Tensor]
    ) -> tuple[Dict[str, Tensor], Any]:
        # Initialize embeddings for objects and atoms with 0s.
        # embedding-dims of objects = embedding_size
        # embedding-dims of atoms = (arity of predicate) * embedding_size
        for key, x in x_dict.items():
            assert x.dim() == 2
            init_embed = torch.zeros(
                x.shape[0], x.shape[1] * self.embedding_size, device=x.device
            )
            if self.random_initialization:
                # Random initialization of embeddings
                if self.random_initialization_dims is not None:
                    init_embed = torch.nn.init.xavier_normal_(
                        init_embed[:, -self.random_initialization_dims :]
                    )
            x_dict[key] = init_embed
        return x_dict, None

    def symbol_ntype_filter(self, key: str) -> bool:
        if self.strict_ntype_filter:
            return key in self.symbol_type_ids
        return any(symbol_type_id in key for symbol_type_id in self.symbol_type_ids)

    def contained_symbol_ntypes(self, keys: Iterable[str]) -> list[str]:
        return sorted(key for key in keys if self.symbol_ntype_filter(key))

    def layer(
        self, x_dict, edge_index_dict, *, extra=None, symbol_ntype_ids: Sequence[str]
    ):
        """
        Groups object embeddings that are part of an atom and applies predicate-specific Module (e.g. MLP) based on the edge type.
        """
        # Spread the object embeddings to the atoms via message passing.
        # Note: unlike object embeddings, atom embeddings are always simply replaced, instead of updated.
        atom_msgs = self.symbols_to_relations_mp(x_dict, edge_index_dict)
        x_dict.update(atom_msgs)

        for symbol_ntype_id in symbol_ntype_ids:

            # Distribute the atom embeddings back to the corresponding objects via message passing.
            symbol_msgs = self.relations_to_symbols_mp(x_dict, edge_index_dict)[
                symbol_ntype_id
            ]

            if self.layer_norm is not None:
                symbol_msgs = self.layer_norm(symbol_msgs)
            # perform update step of message passing, but for object-nodes only.
            # The object embeddings are updated based on the previous embedding `X_o` and final object message `m_o`.
            # In formula: `X_o = comb([X_o, m_o])`
            updated_obj_emb = self.embedding_updater(
                torch.cat([x_dict[symbol_ntype_id], symbol_msgs], dim=1)
            )
            # residual update (current + updates)
            x_dict[symbol_ntype_id] = x_dict[symbol_ntype_id] + updated_obj_emb

    @optional_compile(
        enable_attr="_compile_forward",
        backend="inductor",
        dynamic=True,
    )
    def forward(
        self,
        x_dict: Dict[str, Tensor],
        edge_index_dict: Dict[PredicateEdgeType, Adj],
        batch_dict: Optional[Dict[str, Tensor]] = None,
        info_dict: Optional[Dict[str, Tensor]] = None,
    ) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
        """
        Compute object embeddings for each state.
        The states represent graphs and their objects represent nodes.
        The graphs also contain atoms as nodes, but only the object embeddings are returned.
        :param x_dict: The node features for each node type.
            The keys should contain self.symbol_type_id.
        :param edge_index_dict: The edges between heterogeneous nodes.
        :param batch_dict: Optional information which node is associated to which state.
            If you pass more than one state (graph) to this function, you should pass the batch_dict too.
        :param info_dict: Optional information about the states.
        :return: A tuple containing:
        - The first tensor contains object embeddings with shape [N, embedding_size], where N is the total number of objects across all states in the batch.
        - The second tensor contains batch indices with shape [N], mapping each object (node) to its corresponding state (graph).
        Note that the number of objects is not necessarily equal for each state. This tuple can be used to instantiate a `SetEmbedding`.
        We do not return this object directly since pytorch would refuse to accept hooks with this return type.
        """
        batch_dict = batch_dict or {}
        x_dict, edge_index_dict = self._filter_out_dummies(x_dict, edge_index_dict)
        symbol_ntype_ids = self.contained_symbol_ntypes(x_dict.keys())

        # Initialize embeddings for objects and atoms.
        x_dict, extra = self.initialize_embeddings(x_dict)

        for _ in range(self.num_layer):
            self.layer(
                x_dict, edge_index_dict, extra=extra, symbol_ntype_ids=symbol_ntype_ids
            )

        x_dict_out = {
            symbol_ntype_id: x_dict[symbol_ntype_id]
            for symbol_ntype_id in symbol_ntype_ids
        }
        batch_dict_out = {
            symbol_ntype_id: batch_dict[symbol_ntype_id]
            if symbol_ntype_id in batch_dict
            else torch.zeros(
                x_dict_out[symbol_ntype_id].shape[0],
                dtype=torch.long,
                device=x_dict_out[symbol_ntype_id].device,
            )
            for symbol_ntype_id in symbol_ntype_ids
        }
        return x_dict_out, batch_dict_out

    @staticmethod
    def _filter_out_dummies(x_dict, edge_index_dict):
        x_dict = {k: v for k, v in x_dict.items() if v.numel() != 0}
        edge_index_dict = {k: v for k, v in edge_index_dict.items() if v.numel() != 0}
        return x_dict, edge_index_dict


class TransitionRelationalGNN(RelationalGNN):
    def __init__(
        self,
        *args,
        symbol_type_id_order: list[str] | None = None,
        symbol_type_id_out: str | None = None,
        transition_head: torch.nn.Module | None = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        assert len(self.symbol_type_ids) == 2, (
            f"{self.__class__.__name__} only supports 2 object types. The source objects and the target objects."
        )
        if symbol_type_id_order is None:
            matcher = difflib.SequenceMatcher(None, *self.symbol_type_ids)
            match = matcher.find_longest_match(
                0, len(self.symbol_type_ids[0]), 0, len(self.symbol_type_ids[1])
            )
            symbol_type_id_out = self.symbol_type_ids[0][match.a : match.a + match.size]
        self.symbol_type_id_out = symbol_type_id_out
        self.symbol_type_id_order = symbol_type_id_order
        if transition_head is None:
            self.transition_head = SimpleMLP(
                self.embedding_size * 2,
                [self.embedding_size] * 2,
                self.embedding_size,
                activation=self.activation,
            )
        else:
            self.transition_head = transition_head

    def forward(self, *args, **kwargs):
        x_dict, batch_dict = super().forward(*args, **kwargs)
        assert len(x_dict) == 2, f"Expected 2 symbol types, got {x_dict.keys()}"
        symbol_type_id_order = self.symbol_type_id_order or dict(
            zip(range(2), sorted(x_dict.keys()))
        )
        batch_1, batch_2 = batch_dict.values()
        assert (batch_1 == batch_2).all(), (
            f"Batch indices do not match: {batch_1} vs {batch_2}"
        )
        # [num_objects, embedding_size]
        reduced_embs = self.transition_head(
            torch.cat(
                [x_dict[symbol_type_id_order[0]], x_dict[symbol_type_id_order[1]]],
                dim=1,
            )
        )
        return {self.symbol_type_id_out: reduced_embs}, {
            self.symbol_type_id_out: batch_1
        }


class ValueRelationalGNN(torch.nn.Module):
    """
    ValueRelationalGNN extends RelationalGNN to provide a value prediction mechanism over graphs.
    After computing object embeddings via relational message passing, it applies a readout MLP and
    a pooling operation to produce a scalar value for each input graph/state.

    Purpose:
      - Useful for tasks such as value estimation in reinforcement learning or evaluating graph-level properties.
      - Aggregates object embeddings into a single value per graph using a configurable pooling strategy.

    Usage:
      - Instantiate like RelationalGNN with additional control over the pooling method.
      - Call forward() to get a tensor of predicted values for each graph in the batch.
    """

    def __init__(
        self,
        rgnn: RelationalGNN,
        value_head: Optional[torch.nn.Module] = None,
        pooling: Union[str, Callable[[Tensor], Tensor]] = "add",
    ):
        super().__init__()
        self.rgnn = rgnn
        self.embedding_size = rgnn.embedding_size
        if value_head is None:
            self.readout = SimpleMLP(
                self.embedding_size,
                [self.embedding_size] * 2,
                1,
                activation=rgnn.activation,
            )
        else:
            self.readout = value_head
        self.pooling = SetPooling(pooling)

    def forward(
        self,
        *args,
        **kwargs,
    ) -> torch.Tensor:
        symbol_embeddings = SetEmbedding.from_sparse(*self.rgnn(*args, **kwargs))
        return self.readout(self.pooling(symbol_embeddings)).view(-1)
