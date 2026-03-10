import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing

# ---------------------------------------------------------------------------
# Original DDE (kept for ablation / backwards compatibility)
# ---------------------------------------------------------------------------

class PEConv(MessagePassing):
    """Uniform mean aggregation over neighbors — the original DDE propagation."""
    def __init__(self):
        super().__init__(aggr='mean')

    def forward(self, edge_index, x):
        return self.propagate(edge_index, x=x)

    def message(self, x_j):
        return x_j


class DDE(nn.Module):
    """
    Original Distance-based Directed Encoding.
    Relation-blind: every neighbor contributes equally regardless of relation
    type or query content.
    """
    def __init__(self, num_rounds, num_reverse_rounds):
        super().__init__()

        self.layers = nn.ModuleList()
        for _ in range(num_rounds):
            self.layers.append(PEConv())

        self.reverse_layers = nn.ModuleList()
        for _ in range(num_reverse_rounds):
            self.reverse_layers.append(PEConv())

    def forward(self, topic_entity_one_hot, edge_index, reverse_edge_index):
        result_list = []

        h_pe = topic_entity_one_hot
        for layer in self.layers:
            h_pe = layer(edge_index, h_pe)
            result_list.append(h_pe)

        h_pe_rev = topic_entity_one_hot
        for layer in self.reverse_layers:
            h_pe_rev = layer(reverse_edge_index, h_pe_rev)
            result_list.append(h_pe_rev)

        return result_list


# ---------------------------------------------------------------------------
# [Suggestion 1] Relation-aware DDE (RDDE)
#
# Motivation: DDE treats all neighbor edges equally. For a question like
# "Where was Obama born?", edges of type 'place_of_birth' should contribute
# much more than edges of type 'genre' or 'spouse'. RDDE makes aggregation
# weights a learned function of both the relation type and the query:
#
#     w_r(q) = sigmoid(v_r · q)
#
# where v_r ∈ R^{q_dim} is a learned per-relation vector. This strictly
# subsumes DDE: setting all v_r = 0 recovers uniform mean aggregation.
# ---------------------------------------------------------------------------

class RelationAwarePEConv(nn.Module):
    """
    Single round of relation-aware propagation.

    For each edge (src -[r]-> dst), the message contribution is:
        w_r(q) * x[src]    where w_r(q) = sigmoid(v_r · q)

    The per-destination aggregation is a weighted mean (sum / sum-of-weights).
    """
    def __init__(self, num_relations, q_dim):
        super().__init__()
        # One learned projection vector per relation type.
        # v_r ∈ R^{q_dim}; initialized near zero so training starts close to
        # the uniform-mean baseline (warm-start stability).
        self.relation_proj = nn.Embedding(num_relations, q_dim)
        nn.init.normal_(self.relation_proj.weight, mean=0.0, std=0.01)

    def forward(self, edge_index, x, r_id_tensor, q_emb):
        """
        Args:
            edge_index  : [2, E] int64 — (src, dst) pairs
            x           : [N, F] float — current node features
            r_id_tensor : [E] int64   — relation ID for each edge
            q_emb       : [q_dim]     — query embedding (scalar broadcast)
        Returns:
            [N, F] — relation-weighted aggregated features
        """
        num_nodes = x.size(0)
        src, dst = edge_index[0], edge_index[1]

        # Per-edge scalar weight: w_r(q) = sigmoid(v_r · q)
        v_r = self.relation_proj(r_id_tensor)                        # [E, q_dim]
        edge_weights = torch.sigmoid(
            (v_r * q_emb.unsqueeze(0)).sum(dim=-1)                   # [E]
        )

        # Weighted messages
        messages = x[src] * edge_weights.unsqueeze(-1)               # [E, F]

        # Scatter-add for numerator and denominator separately
        # (manual weighted mean, since PyG's aggr='mean' is unweighted)
        agg = torch.zeros_like(x).scatter_add_(
            0, dst.unsqueeze(-1).expand_as(messages), messages)      # [N, F]
        weight_sum = torch.zeros(num_nodes, device=x.device).scatter_add_(
            0, dst, edge_weights).unsqueeze(-1).clamp(min=1e-8)      # [N, 1]

        return agg / weight_sum                                       # weighted mean


class RDDE(nn.Module):
    """
    Relation-aware DDE: drop-in replacement for DDE with query-conditioned
    per-relation aggregation weights.

    Additional constructor args vs. DDE:
        num_relations : int  — total number of distinct relation types in the KG
        q_dim         : int  — dimension of the query embedding
    """
    def __init__(self, num_rounds, num_reverse_rounds, num_relations, q_dim):
        super().__init__()

        self.layers = nn.ModuleList([
            RelationAwarePEConv(num_relations, q_dim) for _ in range(num_rounds)
        ])
        self.reverse_layers = nn.ModuleList([
            RelationAwarePEConv(num_relations, q_dim)
            for _ in range(num_reverse_rounds)
        ])

    def forward(self, topic_entity_one_hot, edge_index, reverse_edge_index,
                r_id_tensor, q_emb):
        """
        Same interface as DDE.forward with two additional arguments.

        r_id_tensor : [E] — relation IDs (same for forward and reverse passes;
                            direction is captured by edge_index/reverse_edge_index)
        q_emb       : [q_dim] — query embedding
        """
        result_list = []

        h_pe = topic_entity_one_hot
        for layer in self.layers:
            h_pe = layer(edge_index, h_pe, r_id_tensor, q_emb)
            result_list.append(h_pe)

        h_pe_rev = topic_entity_one_hot
        for layer in self.reverse_layers:
            # Reverse traversal re-uses the same relation IDs; only the edge
            # direction is flipped (reverse_edge_index).
            h_pe_rev = layer(reverse_edge_index, h_pe_rev, r_id_tensor, q_emb)
            result_list.append(h_pe_rev)

        return result_list


# ---------------------------------------------------------------------------
# [Suggestion 5] Richer structural features: entity degree
#
# DDE captures hop-distance from topic entities but is blind to graph
# topology. We add log-scaled in/out degree for each entity as cheap
# structural features. Intuition:
#   - High out-degree entities are hub nodes (e.g., generic 'United_States'
#     in Freebase) — they should contribute less signal.
#   - Low in-degree leaf nodes are often specific answer entities.
#
# Path diversity (number of distinct paths through a node) is a richer
# proxy but is expensive to compute at training time; degree is a fast
# approximation that a downstream MLP can learn to use.
# ---------------------------------------------------------------------------

def compute_structural_features(h_id_tensor, t_id_tensor, num_entities, device):
    """
    Returns [num_entities, 2] tensor with columns [log(1+out_degree), log(1+in_degree)].
    Log-scale prevents hub nodes from dominating the feature space.
    """
    out_degree = torch.zeros(num_entities, device=device)
    in_degree  = torch.zeros(num_entities, device=device)

    # Count edges leaving / entering each node
    ones = torch.ones(len(h_id_tensor), device=device)
    out_degree.scatter_add_(0, h_id_tensor, ones)
    in_degree.scatter_add_(0, t_id_tensor, ones)

    # Log-scale: log(1 + degree) maps 0→0, 1→0.69, 100→4.6, ...
    return torch.stack([
        torch.log1p(out_degree),
        torch.log1p(in_degree)
    ], dim=-1)                                                        # [N, 2]


# ---------------------------------------------------------------------------
# Retriever
# ---------------------------------------------------------------------------

class Retriever(nn.Module):
    def __init__(
        self,
        emb_size,
        topic_pe,
        DDE_kwargs,
        # [Suggestion 1] Set use_rdde=True to swap DDE → RDDE.
        # Requires rdde_kwargs = {'num_relations': <int>, 'q_dim': <int>}.
        use_rdde=False,
        rdde_kwargs=None,
        # [Suggestion 5] Set use_struct_feats=True to append degree features.
        use_struct_feats=False,
    ):
        super().__init__()

        self.non_text_entity_emb = nn.Embedding(1, emb_size)
        self.topic_pe = topic_pe
        self.use_rdde = use_rdde
        self.use_struct_feats = use_struct_feats

        # [Suggestion 1] Choose DDE or RDDE
        if use_rdde:
            assert rdde_kwargs is not None, \
                "rdde_kwargs={'num_relations': <int>, 'q_dim': <int>} required when use_rdde=True"
            self.dde = RDDE(**DDE_kwargs, **rdde_kwargs)
        else:
            self.dde = DDE(**DDE_kwargs)

        # Build MLP input dimension
        pred_in_size = 4 * emb_size
        if topic_pe:
            pred_in_size += 2 * 2
        pred_in_size += 2 * 2 * (
            DDE_kwargs['num_rounds'] + DDE_kwargs['num_reverse_rounds'])

        # [Suggestion 5] 2 structural features (out_deg, in_deg) per entity ×
        #                 2 entities per triple (head, tail) = +4 total
        if use_struct_feats:
            pred_in_size += 2 * 2

        self.pred = nn.Sequential(
            nn.Linear(pred_in_size, emb_size),
            nn.ReLU(),
            nn.Linear(emb_size, 1)
        )

    def forward(
        self,
        h_id_tensor,
        r_id_tensor,
        t_id_tensor,
        q_emb,
        entity_embs,
        num_non_text_entities,
        relation_embs,
        topic_entity_one_hot
    ):
        device = entity_embs.device

        h_e = torch.cat(
            [
                entity_embs,
                self.non_text_entity_emb(
                    torch.LongTensor([0]).to(device)).expand(num_non_text_entities, -1)
            ]
        , dim=0)

        h_e_list = [h_e]
        if self.topic_pe:
            h_e_list.append(topic_entity_one_hot)

        edge_index = torch.stack([h_id_tensor, t_id_tensor], dim=0)
        reverse_edge_index = torch.stack([t_id_tensor, h_id_tensor], dim=0)

        # [Suggestion 1] RDDE additionally receives relation IDs and query emb
        if self.use_rdde:
            dde_list = self.dde(
                topic_entity_one_hot, edge_index, reverse_edge_index,
                r_id_tensor, q_emb
            )
        else:
            dde_list = self.dde(topic_entity_one_hot, edge_index, reverse_edge_index)

        h_e_list.extend(dde_list)
        h_e = torch.cat(h_e_list, dim=1)

        h_q = q_emb
        h_r = relation_embs[r_id_tensor]

        triple_parts = [
            h_q.expand(len(h_r), -1),
            h_e[h_id_tensor],
            h_r,
            h_e[t_id_tensor],
        ]

        # [Suggestion 5] Append structural degree features for head and tail
        if self.use_struct_feats:
            num_entities = h_e.size(0)
            struct = compute_structural_features(
                h_id_tensor, t_id_tensor, num_entities, device)  # [N, 2]
            triple_parts.append(struct[h_id_tensor])              # head features
            triple_parts.append(struct[t_id_tensor])              # tail features

        h_triple = torch.cat(triple_parts, dim=1)
        return self.pred(h_triple)
