import dgl
import torch
import torch.nn as nn
from dgl.nn import GraphConv


def get_graph_node_features(graph):
    candidate_keys = ["feat", "x", "h", "features", "node_feat", "ndata"]
    for key in candidate_keys:
        if key in graph.ndata:
            return graph.ndata[key].float()

    tensor_keys = [key for key, value in graph.ndata.items() if torch.is_tensor(value) and value.ndim == 2]
    if len(tensor_keys) == 1:
        return graph.ndata[tensor_keys[0]].float()

    raise KeyError(
        "Không tìm thấy node feature trong graph.ndata. "
        f"Các key hiện có: {list(graph.ndata.keys())}. "
        "Hãy đổi candidate_keys trong get_graph_node_features cho đúng key feature của graph."
    )


class GraphEmotionPrior(nn.Module):
    def __init__(self, in_dim: int = 100, hidden_dim: int = 128, num_layers: int = 2, dropout: float = 0.2, num_labels: int = 26):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.layers = nn.ModuleList()
        if num_layers <= 1:
            self.layers.append(GraphConv(in_dim, hidden_dim, allow_zero_in_degree=True))
        else:
            self.layers.append(GraphConv(in_dim, hidden_dim, allow_zero_in_degree=True))
            for _ in range(num_layers - 1):
                self.layers.append(GraphConv(hidden_dim, hidden_dim, allow_zero_in_degree=True))
        self.output = nn.Linear(hidden_dim, num_labels)

    def forward(self, graph):
        features = get_graph_node_features(graph).to(next(self.parameters()).device)
        graph = graph.to(features.device)
        edge_weight = None
        if "weight" in graph.edata:
            edge_weight = graph.edata["weight"].to(features.device).float().reshape(-1)

        hidden = features
        for layer in self.layers:
            hidden = layer(graph, hidden, edge_weight=edge_weight)
            hidden = torch.relu(hidden)
            hidden = self.dropout(hidden)

        with graph.local_scope():
            graph.ndata["graph_hidden"] = hidden
            if edge_weight is not None:
                graph.edata["edge_weight"] = edge_weight.unsqueeze(-1)
                graph.update_all(
                    dgl.function.copy_e("edge_weight", "message_weight"),
                    dgl.function.sum("message_weight", "weight"),
                )
                graph_repr = dgl.sum_nodes(graph, "graph_hidden", "weight")
            else:
                graph_repr = dgl.sum_nodes(graph, "graph_hidden")
        return self.output(graph_repr)
