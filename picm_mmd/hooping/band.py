from __future__ import annotations

import torch
from torch import nn


class RelationalAttentionLayer(nn.Module):
    def __init__(self, in_dim: int, hidden: int, heads: int, n_relations: int) -> None:
        super().__init__()
        if hidden % heads != 0:
            raise ValueError("hidden must be divisible by heads")
        self.heads = heads
        self.head_dim = hidden // heads
        self.n_relations = n_relations
        self.transform = nn.Parameter(torch.empty(n_relations, heads, in_dim, self.head_dim))
        self.attend_src = nn.Parameter(torch.empty(n_relations, heads, self.head_dim))
        self.attend_dst = nn.Parameter(torch.empty(n_relations, heads, self.head_dim))
        nn.init.xavier_uniform_(self.transform)
        nn.init.xavier_uniform_(self.attend_src)
        nn.init.xavier_uniform_(self.attend_dst)
        self.activation = nn.ELU()

    def forward(
        self,
        node_feat: torch.Tensor,
        relations: torch.Tensor,
        edge_mask: torch.Tensor,
    ) -> torch.Tensor:
        n_nodes = node_feat.shape[1]
        identity = torch.eye(n_nodes, device=node_feat.device)
        message = torch.zeros(
            node_feat.shape[0],
            self.heads,
            n_nodes,
            self.head_dim,
            device=node_feat.device,
        )
        for r in range(self.n_relations):
            projected = torch.einsum("bni,hid->bhnd", node_feat, self.transform[r])
            src = torch.einsum("bhnd,hd->bhn", projected, self.attend_src[r])
            dst = torch.einsum("bhnd,hd->bhn", projected, self.attend_dst[r])
            scores = torch.nn.functional.leaky_relu(
                src.unsqueeze(-1) + dst.unsqueeze(-2), negative_slope=0.2
            )
            adjacency = (relations[r] + identity > 0).to(scores.dtype)
            scores = scores.masked_fill(adjacency == 0, float("-inf"))
            weights = torch.softmax(scores, dim=-1)
            weights = weights * edge_mask.unsqueeze(0).unsqueeze(0)
            message = message + torch.einsum("bhnm,bhmd->bhnd", weights, projected)
        merged = message.transpose(1, 2).reshape(node_feat.shape[0], n_nodes, -1)
        return self.activation(merged)
