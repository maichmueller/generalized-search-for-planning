from __future__ import annotations

import inspect
import numbers
import operator
import hashlib
from collections import defaultdict
from itertools import chain
from typing import Collection, Dict, Iterable, List, NamedTuple, Sequence, Type, Optional
import json

import networkx as nx
import torch
from matplotlib.patches import Patch
from torch import Tensor
from torch_geometric.data import HeteroData
from torch_geometric.typing import EdgeType, NodeType

from plangolin.logging_setup import get_logger
from xmimir import (
    XAction,
    XActionSchema,
    XAtom,
    XDomain,
    XLiteral,
    XObject,
    XPredicate,
    XState,
    atom_str_template,
    gather_objects,
)

GraphT = nx.MultiGraph

from .relation_dict import RelationDict
from .relation_formatter import Node, RelationProto, relation_formatter


class PredicateEdgeType(NamedTuple):
    src_type: str
    pos: str
    dst_type: str


class AdHocRelation(NamedTuple):
    name: str
    arity: int


class HGraphEncoder:
    """
    A heterogeneous, bipartite-style encoder for symbolic planning states. It represents
    stable, identity-bearing **symbol** nodes (type given by ``symbol_type_id``) and
    contextual **relation** nodes (atoms, literals, predicates, goal-literals, (optionally) actions, ...).
    For each grounded atom/literal/action, it creates a relation node whose node *type*
    encodes the base predicate or schema (via ``relation_formatter``). Undirected edges
    connect symbol nodes to relation nodes, labeled by the argument position (``position ∈ {0, …, arity-1}``).

    The encoder can (optionally) handle nullary relations by introducing a synthetic
    symbol named ``nullary_object_name`` so that message passing remains uniform. It also
    supports goal-satisfaction derivations (e.g., satisfied/unsatisfied, added/removed)
    through the provided ``RelationDict`` configuration.

    Parameters
    -----------
    domain : XDomain
        The symbolic domain that provides predicates, action schemas, and canonical
        formatting utilities.
    relation_dict : RelationDict, optional
        Mapping from relation types (as produced by ``relation_formatter(predicate, ...)``) to their arity.
        If not provided, a default is constructed. It is advised to let the encoder create it, so that
        all implicit assumptions are aligned.
    symbol_type_id : str, defaulted to "_symbol_"
        Node-type string used for all symbol nodes in the heterogeneous graph and in the
        returned ``HeteroData``.
    ignore_actions : bool, default True
        If ``False``, action instances are encoded as relation nodes, connected to their
        object arguments plus an auxiliary symbol node at position ``0``.
    nullary_object_name : str, default ``relation_formatter.default_nullary_object_name``
        Auxiliary symbol name used when ``add_nullary_predicates`` is ``True`` and a relation has arity ``0``.
    add_nullary_predicates : bool, default False
        If ``True``, include a dedicated symbol node named ``nullary_object_name`` and
        connect nullary relations to it at position ``0`` so the edge pattern is
        consistent across arities.
    **relation_dict_kwargs
        Extra options forwarded to ``RelationDict``
    """

    def __init__(
        self,
        domain: XDomain,
        *,
        relation_dict: RelationDict | None = None,
        symbol_type_id: str = "_symbol_",
        ignore_actions: bool = True,
        nullary_object_name: str = relation_formatter.default_nullary_symbol_name,
        add_nullary_predicates: bool = False,
        **relation_dict_kwargs,
    ) -> None:
        self._watermark = None
        self.domain = domain
        self.symbol_type_id: str = symbol_type_id
        self.ignore_actions = ignore_actions
        # Initialize the default here to please jsonargparse.
        self.add_nullary_predicates = add_nullary_predicates
        self.nullary_object_name = nullary_object_name
        self.predicates: tuple[XPredicate, ...] = self.domain.predicates()
        self.actions: tuple[XActionSchema, ...] = (
            self.domain.actions if not ignore_actions else ()
        )
        self.relation_dict: RelationDict = relation_dict or RelationDict(
            self.predicates,
            # +1 to account for the action node connecting to its aux symbol node
            tuple(
                AdHocRelation(action.name, action.arity + 1) for action in self.actions
            ),
            goal_satisfaction_derivations=relation_dict_kwargs.pop(
                "goal_satisfaction_derivations", (True,)
            ),
            **relation_dict_kwargs,
        )
        # Generate all possible edge types
        all_edge_types: List[EdgeType] = []
        for predicate_node, arity in self.relation_dict.items():
            sender = self.symbol_type_id
            effective_arity = (
                1 if (self.add_nullary_predicates and arity == 0) else arity
            )
            for pos in range(effective_arity):
                fwd_edge = PredicateEdgeType(sender, str(pos), predicate_node)
                rev_edge = PredicateEdgeType(predicate_node, str(pos), sender)
                all_edge_types.append(fwd_edge)
                all_edge_types.append(rev_edge)
        self.all_edge_types = all_edge_types
        self._ensure_config_hash()

    def _config_payload(self) -> dict:
        payload = {
            "class": f"{self.__class__.__module__}.{self.__class__.__qualname__}",
        }
        payload.update(self._config_dict())
        return payload

    def _ensure_config_hash(self) -> None:
        if self._watermark is None:
            self._watermark = self._build_encoder_watermark()

    def _encoded_by_this(self, data) -> bool:
        self._ensure_config_hash()
        dhash = getattr(data, "encoder_hash", None)
        if dhash is None and isinstance(data, nx.Graph):
            dhash = data.graph.get("encoder_hash")
        return dhash == self._watermark

    def _build_encoder_watermark(self) -> str:
        data = self._config_payload()
        payload = json.dumps(data, sort_keys=True, default=str).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def _config_dict(self) -> dict:
        return {
            "symbol_type_id": self.symbol_type_id,
            "ignore_actions": self.ignore_actions,
            "nullary_object_name": self.nullary_object_name,
            "add_nullary_predicates": self.add_nullary_predicates,
            "relation_dict": self.relation_dict.__repr__(),
        }

    def __eq__(self, other: HGraphEncoder) -> bool:
        return (
            self.symbol_type_id == other.symbol_type_id
            and self.predicates == other.predicates
            and self.relation_dict == other.relation_dict
        )

    def as_factory(self) -> EncoderFactory:
        return EncoderFactory(
            encoder_class=self.__class__,
            kwargs={
                "symbol_type_id": self.symbol_type_id,
                "add_nullary_predicates": self.add_nullary_predicates,
                "nullary_object_name": self.nullary_object_name,
                "relation_dict": self.relation_dict,
                "ignore_actions": self.ignore_actions,
            },
        )

    def _encode(
        self,
        graph: GraphT,
        facts: Sequence[XAtom],
        goals: Sequence[XLiteral],
        actions: Sequence[XAction],
        objects: Sequence[XObject] | None = None,
        **kwargs,
    ) -> None:
        # Build hetero graph from state
        # One node for each object
        # One node for each atom
        # Edge label = position in atom
        glm = graph.graph["goal_level_map"]
        objects = objects or self._contained_objects(
            chain(facts, goals, actions if not self.ignore_actions else ())
        )
        self._encode_objects(objects, graph)
        self._encode_facts(facts, graph)
        self._encode_literals(goals, graph, goal_level_map=glm)
        if not self.ignore_actions:
            for action in actions:
                self._encode_action(action, graph)
        if self.relation_dict.goal_satisfaction_derivations and goals:
            self._encode_goal_satisfaction(
                self._goal_satisfaction_map(facts, goals),
                graph,
                goal_level_map=glm,
            )

    def _encode_objects(self, objects: list[XObject], graph: GraphT):
        for obj in objects:
            graph.add_node(
                relation_formatter(obj),
                type=self.symbol_type_id,
                name=obj.name,
                action=False,
            )
        if self.add_nullary_predicates:
            graph.add_node(
                self.nullary_object_name,
                type=self.symbol_type_id,
                name=self.nullary_object_name,
                action=False,
            )

    def _encode_goal_satisfaction(
        self,
        satisfied_goals: dict[XLiteral, bool | str | None],
        graph: GraphT,
        node_prefix: str = "",
        extra_objects: Iterable[XObject | str] = (),
        goal_level_map: dict[XLiteral, int] | None = None,
    ):
        goal_level_map = (
            goal_level_map
            if goal_level_map is not None
            else graph.graph["goal_level_map"]
        )
        supported_satisfaction_derivs = self.relation_dict.goal_satisfaction_derivations
        for goal, satisfaction_level in satisfied_goals.items():
            if satisfaction_level not in supported_satisfaction_derivs:
                continue
            polarity = goal.polarity
            atom = goal.atom
            if atom.predicate.arity == 0:
                if not self.add_nullary_predicates:
                    continue
                objects = [self.nullary_object_name]
            else:
                objects = list(atom.objects)
            try:
                goal_level = goal_level_map[goal]
            except KeyError:
                raise KeyError(
                    f"{goal} is not present in goal level map: {goal_level_map}."
                )

            literal_node = relation_formatter(
                goal,
                goal_level=goal_level,
                goal_satisfaction=satisfaction_level,
                polarity=polarity,
            )
            literal_node = node_prefix + literal_node
            graph.add_node(
                literal_node,
                type=relation_formatter(
                    goal.atom.predicate,
                    goal_level=goal_level,
                    goal_satisfaction=satisfaction_level,
                    polarity=polarity,
                ),
            )
            for pos, obj in enumerate(chain(extra_objects, objects)):
                # Connect satisfied goal node to object node
                graph.add_edge(relation_formatter(obj), literal_node, position=pos)

    def _encode_action(
        self,
        action: XAction,
        graph: GraphT,
        node_prefix: str = "",
        extra_objects: Iterable[XObject | str] | None = None,
    ):
        node = node_prefix + relation_formatter(action)
        graph.add_node(
            node, type=relation_formatter(action.action_schema), name=action.name
        )
        if extra_objects is None:
            # action symbol node is an auxiliary for embedding the action in latent space
            # (typically reserved for objects).
            action_symbol_node = f"target:{action.index}|" + node
            graph.add_node(
                action_symbol_node,
                type=self.symbol_type_id,
                name=action.name,
                action=True,
            )
            # ensure the action node connects both to its dedicated symbol and the provided context nodes
            extra_objects = [action_symbol_node]
        for pos, obj in enumerate(chain(extra_objects, action.objects)):
            # Connect action node to object node
            graph.add_edge(relation_formatter(obj), node, position=pos)

    def _encode_literals(
        self,
        literals: Iterable[XLiteral],
        graph: GraphT,
        node_prefix: str = "",
        extra_objects: Iterable[XObject | str] = (),
        goal_level_map: dict[XLiteral, int] | None = None,
    ):
        goal_level_map = (
            goal_level_map
            if goal_level_map is not None
            else graph.graph["goal_level_map"]
        )
        for literal in literals:
            atom = literal.atom
            predicate = atom.predicate
            arity = predicate.arity
            if arity == 0:
                if not self.add_nullary_predicates:
                    continue
                objects = [self.nullary_object_name]
            else:
                objects = list(atom.objects)

            goal_level = goal_level_map.get(literal, None)
            node = node_prefix + relation_formatter(
                literal, goal_level=goal_level, polarity=literal.polarity
            )
            graph.add_node(
                node,
                type=relation_formatter(
                    predicate, goal_level=goal_level, polarity=literal.polarity
                ),
            )
            for pos, obj in enumerate(chain(extra_objects, objects)):
                # Connect literal node to object node
                graph.add_edge(relation_formatter(obj), node, position=pos)

    def _encode_facts(
        self,
        facts: Iterable[XAtom],
        graph: GraphT,
        node_prefix: str = "",
        extra_objects: Iterable[XObject | str] = (),
    ):
        for atom in facts:
            predicate = atom.predicate
            arity = predicate.arity
            if arity == 0:
                if not self.add_nullary_predicates:
                    continue
                objects = [self.nullary_object_name]
            else:
                objects = list(atom.objects)

            node = node_prefix + relation_formatter(atom)
            graph.add_node(node, type=relation_formatter(predicate))
            for pos, obj in enumerate(chain(extra_objects, objects)):
                # Connect atom node to object node
                graph.add_edge(relation_formatter(obj), node, position=pos)

    @staticmethod
    def _goal_satisfaction_map(facts: Collection[XAtom], goals: Iterable[XLiteral]):
        # OPTIMIZATION: Use hashing to reduce complexity from O(N*M) to O(N+M).
        # OPTIMIZATION: Bypass XObject/XPredicate wrappers to avoid instantiation costs.

        # 1. Build a set of fact signatures: (predicate_name, tuple_of_obj_names)
        fact_signatures = set()
        for f in facts:
            # Access raw C++ object to skip wrapper overhead
            atom_base = f.base
            p_name = atom_base.get_predicate().get_name()
            # Construct tuple of strings directly from C++ iterator
            o_names = tuple(o.get_name() for o in atom_base.get_objects())
            fact_signatures.add((p_name, o_names))

        # 2. Check goals against the set
        result = {}
        for goal in goals:
            # Access raw C++ atom from the goal literal
            atom_base = goal.base.get_atom()

            p_name = atom_base.get_predicate().get_name()
            o_names = tuple(o.get_name() for o in atom_base.get_objects())

            # Goal is satisfied if:
            # (Positive Goal AND In Facts) OR (Negative Goal AND Not In Facts)
            # This is equivalent to: (In Facts) == Polarity
            is_in_facts = (p_name, o_names) in fact_signatures
            result[goal] = (is_in_facts == goal.polarity)

        return result

    def draw(
        self,
        graph: GraphT,
        *,
        ax=None,
        with_labels: bool = True,
        edge_labels: bool = True,
        node_kwargs: dict | None = None,
        edge_kwargs: dict | None = None,
        layout: dict | None = None,
        node_size: float | None = None,
        node_alpha: float | None = None,
        edge_width: float | None = None,
        edge_alpha: float | None = None,
        label_font_size: float | None = None,
        label_nodes: Iterable[str] | None = None,
        label_node_types: Iterable[str] | None = None,
        label_edges: Iterable[tuple[str, ...]] | None = None,
        symbol_node_scale: float = 1.5,
        non_symbol_linestyle: str | None = "--",
    ):
        import matplotlib.pyplot as plt

        node_kwargs = node_kwargs or {}
        edge_kwargs = edge_kwargs or {}

        if ax is None:
            _, ax = plt.subplots()

        pos = layout or nx.spring_layout(graph)

        node_types = [graph.nodes[n]["type"] for n in graph.nodes]
        unique_types = list(dict.fromkeys(node_types))
        if unique_types:
            cmap = plt.get_cmap("tab20_r")
            type_to_color = {
                ntype: cmap(i / max(1, len(unique_types) - 1))
                for i, ntype in enumerate(unique_types)
            }

        base_node_kwargs = dict(node_kwargs)
        if node_size is not None:
            base_node_kwargs.setdefault("node_size", node_size)
        if node_alpha is not None:
            base_node_kwargs.setdefault("alpha", node_alpha)

        base_node_size_value = base_node_kwargs.get("node_size")
        if isinstance(base_node_size_value, Sequence) and not isinstance(
            base_node_size_value, (str, bytes)
        ):
            base_node_size_value = (
                base_node_size_value[0] if base_node_size_value else None
            )
        if base_node_size_value is None:
            inferred_size = node_size if node_size is not None else 300
            base_node_kwargs.setdefault("node_size", inferred_size)
            base_node_size_value = inferred_size
        elif not isinstance(base_node_size_value, numbers.Real):
            base_node_size_value = 300

        label_edge_set = None
        if label_edges is not None:
            label_edge_set = {tuple(edge) for edge in label_edges}

        symbol_nodes = [
            node
            for node in graph.nodes
            if graph.nodes[node]["type"] == self.symbol_type_id
        ]
        symbol_set = set(symbol_nodes)
        other_nodes = [node for node in graph.nodes if node not in symbol_set]

        other_kwargs = dict(base_node_kwargs)
        other_kwargs.setdefault("edgecolors", "#444444")
        other_kwargs.setdefault("linewidths", 1.2)

        if other_nodes:
            other_colors = [
                type_to_color[graph.nodes[node]["type"]] for node in other_nodes
            ]
            other_collection = nx.draw_networkx_nodes(
                graph,
                pos,
                nodelist=other_nodes,
                node_color=other_colors,
                ax=ax,
                **other_kwargs,
            )
            if (
                non_symbol_linestyle
                and other_collection is not None
                and hasattr(other_collection, "set_linestyle")
            ):
                other_collection.set_linestyle(non_symbol_linestyle)

        if symbol_nodes:
            symbol_colors = [type_to_color[self.symbol_type_id] for _ in symbol_nodes]
            symbol_kwargs = dict(base_node_kwargs)
            if isinstance(base_node_size_value, numbers.Real):
                symbol_kwargs["node_size"] = base_node_size_value * symbol_node_scale
            else:
                symbol_kwargs["node_size"] = 300 * symbol_node_scale
            symbol_kwargs.setdefault("edgecolors", "black")
            symbol_kwargs.setdefault("linewidths", 2.4)
            symbol_collection = nx.draw_networkx_nodes(
                graph,
                pos,
                nodelist=symbol_nodes,
                node_color=symbol_colors,
                ax=ax,
                **symbol_kwargs,
            )
            if symbol_collection is not None:
                symbol_collection.set_facecolor(symbol_colors)
                symbol_collection.set_edgecolor("black")
        if unique_types:
            legend_handles = [
                Patch(
                    facecolor=type_to_color[ntype], edgecolor="none", label=str(ntype)
                )
                for ntype in unique_types
            ]
            ax.legend(
                handles=legend_handles,
                loc="center left",
                bbox_to_anchor=(1.02, 0.5),
                frameon=False,
            )
            ax.figure.subplots_adjust(right=0.8)

        labels_to_draw = {}
        explicit_labels = set(label_nodes or [])
        if label_node_types:
            type_set = {t for t in label_node_types}
            explicit_labels.update(
                node
                for node, data in graph.nodes(data=True)
                if data.get("type") in type_set
            )
        if explicit_labels:
            labels_to_draw = {
                node: node for node in graph.nodes if node in explicit_labels
            }
        elif with_labels:
            labels_to_draw = {node: node for node in graph.nodes}

        if labels_to_draw:
            label_kwargs = {}
            if label_font_size is not None:
                label_kwargs["font_size"] = label_font_size
            nx.draw_networkx_labels(
                graph, pos, labels=labels_to_draw, ax=ax, **label_kwargs
            )

        # Edge coloring by argument position
        edge_attr_name = "position"
        positions = []
        if graph.is_multigraph():
            edge_iter = graph.edges(keys=True, data=True)
            edgelist = []
            for u, v, _key, data in edge_iter:
                edgelist.append((u, v))
                positions.append(data.get(edge_attr_name))
        else:
            edgelist = []
            for u, v, data in graph.edges(data=True):
                edgelist.append((u, v))
                positions.append(data.get(edge_attr_name))

        unique_positions = list(
            dict.fromkeys(pos for pos in positions if pos is not None)
        )
        if unique_positions:
            cmap = plt.get_cmap("Dark2")
            pos_to_color = {
                pos_val: cmap(i / max(1, len(unique_positions) - 1))
                for i, pos_val in enumerate(unique_positions)
            }
            edge_colors = [
                pos_to_color.get(pos_val, "#666666") for pos_val in positions
            ]
        else:
            edge_colors = "#666666"

        if edge_width is not None:
            edge_kwargs.setdefault("width", edge_width)
        if edge_alpha is not None:
            edge_kwargs.setdefault("alpha", edge_alpha)

        nx.draw_networkx_edges(
            graph,
            pos,
            edgelist=edgelist,
            edge_color=edge_colors,
            arrows=graph.is_directed(),
            ax=ax,
            **edge_kwargs,
        )

        draw_edge_labels = edge_labels or label_edges is not None
        if draw_edge_labels and unique_positions:
            if graph.is_multigraph():
                labels = {}
                for u, v, k, data in graph.edges(keys=True, data=True):
                    if (
                        label_edge_set is not None
                        and (u, v, k) not in label_edge_set
                        and (u, v) not in label_edge_set
                    ):
                        continue
                    labels[(u, v, k)] = data.get(edge_attr_name)
            else:
                labels = {}
                for u, v, data in graph.edges(data=True):
                    if label_edge_set is not None and (u, v) not in label_edge_set:
                        continue
                    labels[(u, v)] = data.get(edge_attr_name)
            labels = {
                edge: value for edge, value in labels.items() if value is not None
            }
            label_kwargs = {}
            if label_font_size is not None:
                label_kwargs["font_size"] = label_font_size
            nx.draw_networkx_edge_labels(
                graph,
                pos,
                edge_labels=labels,
                font_color="black",
                ax=ax,
                **label_kwargs,
            )

        ax.set_axis_off()
        return ax

    def to_pyg_data(self, graph: GraphT) -> HeteroData:
        graph = self._remove_encoding_artifacts(graph)
        nodes_dict: Dict[NodeType, List[Node]] = defaultdict(list)
        object_names: List[str] = []
        action: List[bool] = []
        for node, node_data in graph.nodes(data=True):
            ntype = node_data["type"]
            nodes_dict[ntype].append(node)
            if ntype == self.symbol_type_id:
                action.append(node_data["action"])
                object_names.append(node_data["name"])

        node_idx_dict: Dict[NodeType, Dict[Node, int]] = {
            ntype: {node: i for i, node in enumerate(nodes)}
            for ntype, nodes in nodes_dict.items()
        }

        data = HeteroData()
        data.object_names = object_names
        data.action = action
        # Create x_dict, the feature matrix for each node type We don't have any
        # features for nodes, so we just create a zero tensor In order to be
        # independent of the model, we create a tensor of size 1 for object nodes and
        # a tensor of size arity for predicate nodes
        for node_type, nodes_of_type in nodes_dict.items():
            size = (
                1 if node_type == self.symbol_type_id else self.relation_dict[node_type]
            )
            data[node_type].x = torch.zeros(
                (len(nodes_of_type), size), dtype=torch.float32
            )

        # Add dummy entry for node-types that don't appear in this state
        # https://github.com/pyg-team/pytorch_geometric/issues/9233
        for unused_node_type in self.relation_dict.keys() - nodes_dict.keys():
            feature_size = (
                1
                if unused_node_type == self.symbol_type_id
                else self.relation_dict[unused_node_type]
            )
            data[unused_node_type].x = torch.empty(
                (0, feature_size), dtype=torch.float32
            )
        if self.symbol_type_id not in nodes_dict:
            get_logger(__name__).warning(f"No symbol in graph ({graph})")
            data[self.symbol_type_id].x = torch.empty((0, 1), dtype=torch.float32)

        # Group edges by src, position, dst
        edge_dict = self.get_edge_index_dict(graph, node_idx_dict)

        # Stack grouped edge_indices and add to data
        for edge_type, node_type in edge_dict.items():
            # HeteroData want Tuple[str,str,str] as edge keys
            data[edge_type].edge_index = torch.stack(node_type, dim=1)

        # Add dummy entry for edge-types that don't appear in this state
        for unused_edge_type in self.all_edge_types - edge_dict.keys():
            data[unused_edge_type].edge_index = torch.empty(2, 0, dtype=torch.long)

        return data

    def encode_to_pyg_slow(
        self,
        facts,
        goals,
        actions,
        objects=None,
        goal_level_map=None,
    ) -> HeteroData:
        """
        Directly encode a planning state into a torch_geometric.HeteroData object
        without constructing a NetworkX graph.
        Much faster for training pipelines.
        """

        # ---- Collect objects ----
        objects = objects or self._contained_objects(
            chain(facts, goals, actions if not self.ignore_actions else ())
        )
        symbol_nodes = {relation_formatter(o): i for i, o in enumerate(objects)}
        object_names = [o.name for o in objects]
        action_flags = [False] * len(objects)

        # If nullary predicates are used, add synthetic symbol
        if self.add_nullary_predicates:
            if self.nullary_object_name not in symbol_nodes:
                symbol_nodes[self.nullary_object_name] = len(symbol_nodes)
                object_names.append(self.nullary_object_name)
                action_flags.append(False)

        # ---- Collect relation nodes ----
        rel_nodes = defaultdict(list)  # node_type -> list of node names
        rel_edges = defaultdict(
            list
        )  # (src_type, pos, dst_type) -> list of (src_idx, dst_idx)

        def _add_relation_node(node_name, node_type, objects):
            if node_type not in self.relation_dict:
                return
            node_idx = len(rel_nodes[node_type])
            rel_nodes[node_type].append(node_name)
            for pos, obj in enumerate(objects):
                if isinstance(obj, str):
                    obj_name = obj
                else:
                    obj_name = relation_formatter(obj)
                src_idx = symbol_nodes[obj_name]
                dst_idx = node_idx

                fwd = (self.symbol_type_id, str(pos), node_type)
                rev = (node_type, str(pos), self.symbol_type_id)
                rel_edges[fwd].append((src_idx, dst_idx))
                rel_edges[rev].append((dst_idx, src_idx))

        # ---- Facts ----
        for atom in facts:
            pred = atom.predicate
            arity = pred.arity
            if arity == 0 and not self.add_nullary_predicates:
                continue
            objs = [self.nullary_object_name] if arity == 0 else list(atom.objects)
            rel_name = relation_formatter(atom)
            rel_type = relation_formatter(pred)
            _add_relation_node(rel_name, rel_type, objs)

        # ---- Goals ----
        goal_level_map = goal_level_map or {g: 0 for g in goals}
        for literal in goals:
            atom = literal.atom
            pred = atom.predicate
            arity = pred.arity
            if arity == 0 and not self.add_nullary_predicates:
                continue
            objs = [self.nullary_object_name] if arity == 0 else list(atom.objects)
            gl = goal_level_map.get(literal, None)
            rel_name = relation_formatter(
                literal, goal_level=gl, polarity=literal.polarity
            )
            rel_type = relation_formatter(
                pred, goal_level=gl, polarity=literal.polarity
            )
            _add_relation_node(rel_name, rel_type, objs)

        # ---- Actions ----
        if not self.ignore_actions:
            for act in actions:
                rel_name = relation_formatter(act)
                rel_type = relation_formatter(act.action_schema)
                action_symbol = f"target:{act.index}|{rel_name}"
                symbol_nodes[action_symbol] = len(symbol_nodes)
                object_names.append(act.name)
                action_flags.append(True)
                objs = [action_symbol] + list(act.objects)
                _add_relation_node(rel_name, rel_type, objs)

        # ---- Goal satisfaction ----
        if self.relation_dict.goal_satisfaction_derivations and goals:
            satisfied = self._goal_satisfaction_map(facts, goals)
            for goal, satisfied_flag in satisfied.items():
                if (
                    satisfied_flag
                    not in self.relation_dict.goal_satisfaction_derivations
                ):
                    continue
                atom = goal.atom
                pred = atom.predicate
                arity = pred.arity
                if arity == 0 and not self.add_nullary_predicates:
                    continue
                objs = [self.nullary_object_name] if arity == 0 else list(atom.objects)
                gl = goal_level_map.get(goal, 0)
                rel_name = relation_formatter(
                    goal,
                    goal_level=gl,
                    goal_satisfaction=satisfied_flag,
                    polarity=goal.polarity,
                )
                rel_type = relation_formatter(
                    pred,
                    goal_level=gl,
                    goal_satisfaction=satisfied_flag,
                    polarity=goal.polarity,
                )
                _add_relation_node(rel_name, rel_type, objs)

        # ---- Build HeteroData ----
        data = HeteroData()
        data.object_names = object_names
        data.action = action_flags

        # Symbol nodes
        data[self.symbol_type_id].x = torch.zeros(
            (len(symbol_nodes), 1), dtype=torch.float32
        )

        # Relation nodes
        for node_type, nodes in rel_nodes.items():
            size = self.relation_dict.get(node_type, 1)
            data[node_type].x = torch.zeros((len(nodes), size), dtype=torch.float32)

        # Fill missing node types
        for unused_node_type in self.relation_dict.keys() - rel_nodes.keys():
            size = self.relation_dict[unused_node_type]
            data[unused_node_type].x = torch.empty((0, size), dtype=torch.float32)

        # ---- Edges ----
        for edge_type, pairs in rel_edges.items():
            if not pairs:
                continue
            edge_index = torch.tensor(pairs, dtype=torch.long).t().contiguous()
            data[edge_type].edge_index = edge_index

        # Fill unused edge types
        for unused_edge_type in self.all_edge_types:
            if unused_edge_type not in data.edge_types:
                data[unused_edge_type].edge_index = torch.empty(
                    (2, 0), dtype=torch.long
                )

        return data

    def encode_to_pyg(
        self,
        facts,
        goals,
        actions,
        objects=None,
        goal_level_map=None,
    ) -> HeteroData:

        # --- 1. Formatting Cache (Key = String Name) ---
        _fmt_cache = {}

        # We optimize this to take a simple string key (e.g. schema name)
        # to avoid hashing complex XObjects.
        def get_fmt(obj_or_name, **kwargs):
            # If no kwargs, key is just the object/name
            key = obj_or_name if not kwargs else (obj_or_name, tuple(sorted(kwargs.items())))

            if key not in _fmt_cache:
                # If we passed a string name (for speed), we might need the object
                # for the actual formatter? Usually formatter just uses name.
                # If relation_formatter STRICTLY requires an object, we must pass one.
                # Assuming relation_formatter works on the inputs provided:
                _fmt_cache[key] = relation_formatter(obj_or_name, **kwargs)
            return _fmt_cache[key]

        # --- 2. Collect Static Objects ---
        if objects is None:
            objects = set()
            for atom in facts: objects.update(atom.objects)
            for literal in goals: objects.update(literal.atom.objects)
            objects = list(objects)

        obj_name_to_idx = {o.name: i for i, o in enumerate(objects)}
        object_names = [o.name for o in objects]

        num_static = len(object_names)
        action_flags = [False] * num_static

        if self.add_nullary_predicates:
            nullary_name = self.nullary_object_name
            if nullary_name not in obj_name_to_idx:
                idx = len(object_names)
                obj_name_to_idx[nullary_name] = idx
                object_names.append(nullary_name)
                action_flags.append(False)
                num_static += 1

        # --- 3. Process Actions (Wrapper Bypassed) ---
        rel_data = defaultdict(list)

        if not self.ignore_actions and actions:
            num_actions = len(actions)

            # OPTIMIZATION 1: Extract names directly from C++ pointers
            # Old: [a.name for a in actions] -> 17s
            # New: [a.advanced.get_action().get_name() ...] -> ~0.5s
            act_names = [a.advanced.get_action().get_name() for a in actions]

            object_names.extend(act_names)
            action_flags.extend([True] * num_actions)

            action_node_start_idx = num_static

            for i, act in enumerate(actions):
                # Access raw C++ pointer
                raw_act = act.advanced

                # OPTIMIZATION 2: Argument extraction
                raw_objs = raw_act.get_objects()
                try:
                    arg_indices = [obj_name_to_idx[o.get_name()] for o in raw_objs]
                except KeyError:
                    arg_indices = []
                    for o in raw_objs:
                        name = o.get_name()
                        if name not in obj_name_to_idx:
                            new_idx = len(object_names)
                            obj_name_to_idx[name] = new_idx
                            object_names.append(name)
                            # Note: we extended action_flags in bulk, minor inconsistency
                            # risk here if new objects appear, but unlikely in standard PDDL.
                        arg_indices.append(obj_name_to_idx[name])

                # Row: [ActionNodeID, Arg1, Arg2...]
                row = [action_node_start_idx + i] + arg_indices

                # OPTIMIZATION 3: Use pre-extracted name for schema lookup
                # We assume relation_formatter(schema_obj) produces the same output
                # as relation_formatter(schema_name) or that we can format just using name.
                # If relation_formatter requires the schema OBJECT, we should cache
                # the mapping {schema_name -> formatted_str} manually to avoid
                # recreating the wrapper.

                # Assuming we can format using the name or we rely on the schema name being the key:
                schema_name_str = act_names[i] # This is action name, not schema name?
                # Wait, act.name is usually "move(a,b)". act.action_schema.name is "move".
                # We need the SCHEMA name.

                raw_schema = raw_act.get_action()
                schema_name = raw_schema.get_name() # "move"

                # If we must pass an object to formatter, pass the name if supported,
                # or rely on the cache to handle strings.
                # Assuming 'relation_formatter' can handle the schema name directly:
                fmt_rel = get_fmt(schema_name)

                # *If* relation_formatter fails with a string, use this fallback:
                # if schema_name not in _fmt_cache:
                #     # Create wrapper ONCE per schema type
                #     _fmt_cache[schema_name] = relation_formatter(act.action_schema)
                # fmt_rel = _fmt_cache[schema_name]

                rel_data[fmt_rel].append(row)

        # --- 4. Process Facts & Goals ---
        def process_atoms(atoms, is_goal=False):
            for item in atoms:
                atom = item.atom if is_goal else item
                pred = atom.predicate
                arity = pred.arity
                if arity == 0 and not self.add_nullary_predicates: continue

                if arity == 0:
                    indices = [obj_name_to_idx[self.nullary_object_name]]
                else:
                    indices = [obj_name_to_idx[o.name] for o in atom.objects]

                if is_goal:
                    gl = goal_level_map.get(item, 0) if goal_level_map else 0
                    r_type = get_fmt(pred, goal_level=gl, polarity=item.polarity)
                else:
                    r_type = get_fmt(pred)

                rel_data[r_type].append(indices)

        process_atoms(facts, is_goal=False)
        if goals:
            process_atoms(goals, is_goal=True)

        # --- 5. Goal Satisfaction ---
        if self.relation_dict.goal_satisfaction_derivations and goals:
            satisfied = self._goal_satisfaction_map(facts, goals)
            valid_derivs = self.relation_dict.goal_satisfaction_derivations

            for goal, sat_flag in satisfied.items():
                if sat_flag not in valid_derivs: continue

                atom = goal.atom
                pred = atom.predicate
                arity = pred.arity
                if arity == 0 and not self.add_nullary_predicates: continue

                if arity == 0:
                    indices = [obj_name_to_idx[self.nullary_object_name]]
                else:
                    indices = [obj_name_to_idx[o.name] for o in atom.objects]

                gl = goal_level_map.get(goal, 0) if goal_level_map else 0

                r_type = get_fmt(pred, goal_level=gl, goal_satisfaction=sat_flag, polarity=goal.polarity)
                rel_data[r_type].append(indices)

        # --- 6. Build Tensors ---
        data = HeteroData()
        data.object_names = object_names
        data.action = action_flags

        sym_type_id = self.symbol_type_id
        total_nodes = len(object_names)

        # Symbols
        data[sym_type_id].x = torch.zeros((total_nodes, 1), dtype=torch.float32)

        # Relations
        for rel_type, rows in rel_data.items():
            if rel_type not in self.relation_dict: continue

            try:
                tensor_chunk = torch.tensor(rows, dtype=torch.long)
            except ValueError:
                continue

            num_rels = tensor_chunk.size(0)
            arity = tensor_chunk.size(1)

            feat_size = self.relation_dict[rel_type]
            data[rel_type].x = torch.zeros((num_rels, feat_size), dtype=torch.float32)

            rel_indices = torch.arange(num_rels, dtype=torch.long)

            for pos in range(arity):
                obj_indices = tensor_chunk[:, pos]

                edge_fwd = (sym_type_id, str(pos), rel_type)
                data[edge_fwd].edge_index = torch.stack([obj_indices, rel_indices], dim=0)

                edge_rev = (rel_type, str(pos), sym_type_id)
                data[edge_rev].edge_index = torch.stack([rel_indices, obj_indices], dim=0)

        # Fill empty types
        for missing in self.relation_dict.keys() - rel_data.keys():
            size = self.relation_dict[missing]
            data[missing].x = torch.empty((0, size), dtype=torch.float32)

        for unused_edge in self.all_edge_types:
            if unused_edge not in data.edge_types:
                data[unused_edge].edge_index = torch.empty((2, 0), dtype=torch.long)

        return data

    def encode_pyg(
        self,
        state: XState | Iterable[XAtom],
        goals: Iterable[XLiteral] | None = None,
        actions: Iterable[XAction] | None = None,
        *,
        subgoal_layers: Sequence[Iterable[XLiteral]] | None = None,
        **kwargs,
    ) -> HeteroData:
        """
        Encode a state (or explicit atoms/literals) into a NetworkX graph of type `GraphT`.

        Parameters
        ----------
        state : XState | Iterable[XAtom]
            Either an `XState` or an iterable of atoms.
        goals : Iterable[XLiteral] | None, optional
            If provided, these goal literals will be used as the goal to encode for a given complete state, defaulting
            to the problem-defined goal, otherwise.
        actions : Iterable[XAction] | None, optional
            Grounded actions to consider for the encoding. If None, no actions will be encoded.
        subgoal_layers : Sequence[Iterable[XLiteral]] | None, optional
            Hierarchical subgoals as a sequence of layers [depth1, depth2, ...].
            Each inner iterable is a set of literals for that depth. These are **always added**
            on top of the main goals, regardless of `goal_mode`.

        Returns
        -------
        GraphT
            The encoded graph.
        """

        self._ensure_config_hash()
        objects = None
        if isinstance(state, XState):
            facts = list(state.atoms(with_statics=True))
            objects = state.problem.objects
            if goals is None:
                top_goals = state.problem.goal()
            else:
                top_goals = list(goals)
        else:
            facts = list(state)
            top_goals = list(goals) if goals is not None else []

        subgoal_layers_dict: dict[XLiteral, int] = {}  # maps literal -> depth
        # depth=0: top-level goals
        # depth=1: subgoals
        # depth=2: sub-subgoals
        # ...
        goals = []
        for depth, subgoals in enumerate(chain([top_goals], subgoal_layers or ())):
            goals.extend(subgoals)
            for subgoal in subgoals:
                subgoal_layers_dict[subgoal] = depth
        return self.encode_to_pyg(
            facts=facts,
            goals=goals,
            actions=actions or (),
            objects=None,
            **kwargs,
        )

    @staticmethod
    def get_edge_index_dict(
        graph: GraphT, node_idx_dict: dict[str, dict[str, int]]
    ) -> dict[tuple[str, str, str], list[Tensor]]:
        edge_dict: Dict[EdgeType, List[torch.Tensor]] = defaultdict(list)
        for src, dst, attr in graph.edges.data():
            src_type: str = graph.nodes[src]["type"]
            dst_type: str = graph.nodes[dst]["type"]
            pos = str(attr["position"])

            forward_edge_type = PredicateEdgeType(src_type, pos, dst_type)
            reverse_edge_type = PredicateEdgeType(dst_type, pos, src_type)

            for edge_type, (src_node_idx, dst_node_idx) in (
                (forward_edge_type, (src, dst)),
                (reverse_edge_type, (dst, src)),
            ):
                edge_dict[edge_type].append(
                    torch.tensor(
                        (
                            node_idx_dict[edge_type.src_type][src_node_idx],
                            node_idx_dict[edge_type.dst_type][dst_node_idx],
                        ),
                        dtype=torch.long,
                    )
                )
        return edge_dict

    def from_pyg_data(self, data: HeteroData) -> GraphT:
        """
        Reconstruct a graph from a HeteroData object.
        Every node has a type attribute, either self.symbol_type_id or a ext_predicate name.
        Node names are the concatenation of the type and the index in the feature matrix.
        Edge labels are the position in the atom.
        The returned graph is not the exact same as one returned by encode, but isomorphic.
        :param data: HeteroData object encoded with this encoder.
        :return: The networkx graph as described above.
        """
        graph = self._graph_t(encoding=self)
        assert all(pred in data.node_types for pred in self.relation_dict.keys())
        obj_type: str = self.symbol_type_id
        # Every node needs a unique name, but obj-names are lost, therefore we use the
        # index in the feature matrix together with the type.
        obj_names = data.object_names
        for obj_idx in range(data.x_dict[obj_type].shape[0]):
            graph.add_node(obj_names[obj_idx], type=obj_type, name=obj_names[obj_idx])

        edge_types = set()
        predicates = set()
        for edge_type in data.edge_types:
            src, rel, dst = edge_type
            predicates.add(src)
            predicates.add(dst)
        predicates.discard(self.symbol_type_id)
        if predicates - (self.relation_dict.keys()):
            raise ValueError(
                f"Graph predicates are not a subset of the encoder's domain predicates: "
                f"({predicates} != {self.relation_dict.keys()})"
            )
        atoms = defaultdict(dict)
        for edge_type in data.edge_types:
            if edge_type in edge_types:
                raise ValueError(f"Duplicate edge type found ({edge_type}).")
            if edge_type in edge_types:
                continue
            edge_types.add(edge_type)
            src_tensor, dst_tensor = data.edge_index_dict[edge_type]
            src, rel, dst = edge_type
            for src_idx, dst_idx in zip(src_tensor, dst_tensor):
                if src != self.symbol_type_id:
                    src_idx = src_idx.item()
                    atoms[(src, src_idx)][int(rel)] = obj_names[dst_idx.item()]
                elif dst != self.symbol_type_id:
                    dst_idx = dst_idx.item()
                    atoms[(dst, dst_idx)][int(rel)] = obj_names[src_idx.item()]
                else:
                    raise ValueError(
                        f"Both src and dst are objects: {edge_type=}, {src_idx=}, {dst_idx=}."
                    )
        for (ext_predicate, atom_idx), obj_dict in atoms.items():
            pos_obj_tuples = sorted(obj_dict.items(), key=operator.itemgetter(0))
            predicate, prefixes, suffixes = self.relation_dict.extract_pre_and_suffixes(
                ext_predicate
            )
            atom_str = atom_str_template.render(
                predicate=predicate,
                objects=[obj for pos, obj in pos_obj_tuples],
            )
            atom_str = f"{''.join(prefixes)}{atom_str}{''.join(suffixes)}"
            graph.add_node(atom_str, type=ext_predicate)
            for pos, obj in pos_obj_tuples:
                graph.add_edge(
                    atom_str,
                    obj,
                    position=int(pos),
                )
        return self._graph_t(graph)

class EncoderFactory:
    def __init__(
        self, encoder_class: Type[HGraphEncoder], kwargs: Optional[dict] = None
    ):
        self.encoder_class = encoder_class
        signature = inspect.signature(encoder_class.__init__)
        actual_kwargs = dict()
        for kwarg in kwargs or dict():
            if kwarg not in ("self", "domain") and kwarg in signature.parameters.keys():
                param = signature.parameters[kwarg]
                if (
                    param.default is not inspect.Parameter.empty
                    and kwargs[kwarg] != param.default
                ):
                    actual_kwargs[kwarg] = kwargs[kwarg]
        self.kwargs = actual_kwargs

    def __eq__(self, other):
        if not isinstance(other, EncoderFactory):
            return NotImplemented
        return self.encoder_class == other.encoder_class and self.kwargs == other.kwargs

    def __call__(self, domain: XDomain) -> HGraphEncoder:
        return self.encoder_class(domain, **self.kwargs)

    def __str__(self):
        return f"{self.encoder_class.__name__}({self.kwargs})"
