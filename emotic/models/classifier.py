import clip
import torch
import torch.nn as nn

from .graph import GraphEmotionPrior


class FrozenClipGraphEmotionClassifier(nn.Module):
    def __init__(
        self,
        clip_model: nn.Module,
        embed_dim: int,
        graph_in_dim: int = 100,
        graph_hidden_dim: int = 128,
        graph_num_layers: int = 2,
        graph_dropout: float = 0.2,
        fusion_case: str = "image_graph",
        num_labels: int = 26,
    ):
        super().__init__()
        valid_cases = {"image_graph", "image_text", "image_text_graph"}
        if fusion_case not in valid_cases:
            raise ValueError(f"fusion_case must be one of {valid_cases}, got {fusion_case}.")

        self.clip_model = clip_model
        self.fusion_case = fusion_case
        for param in self.clip_model.parameters():
            param.requires_grad = False

        self.image_head = nn.Linear(embed_dim * 2, num_labels)
        self.text_head = nn.Linear(embed_dim, num_labels)
        self.graph_prior = GraphEmotionPrior(
            in_dim=graph_in_dim,
            hidden_dim=graph_hidden_dim,
            num_layers=graph_num_layers,
            dropout=graph_dropout,
            num_labels=num_labels,
        )
        self.gamma_text_logit = nn.Parameter(torch.zeros(num_labels))
        self.gamma_graph_logit = nn.Parameter(torch.zeros(num_labels))

    def forward(self, context_images: torch.Tensor, body_images: torch.Tensor, text_tokens: torch.Tensor, graphs):
        with torch.no_grad():
            context_features = self.clip_model.encode_image(context_images)
            body_features = self.clip_model.encode_image(body_images)
            text_features = self.clip_model.encode_text(text_tokens)

        context_features = context_features.float()
        body_features = body_features.float()
        text_features = text_features.float()

        context_features = context_features / context_features.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        body_features = body_features / body_features.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True).clamp_min(1e-6)

        image_features = torch.cat([context_features, body_features], dim=1)
        z_image = self.image_head(image_features)
        z_text = self.text_head(text_features)
        z_graph = self.graph_prior(graphs)

        g_text = torch.sigmoid(self.gamma_text_logit).unsqueeze(0)
        g_graph = torch.sigmoid(self.gamma_graph_logit).unsqueeze(0)

        if self.fusion_case == "image_graph":
            z = z_image + g_graph * z_graph
            active_gate = g_graph
        elif self.fusion_case == "image_text":
            z = z_image + g_text * z_text
            active_gate = g_text
        else:
            z = z_image + g_text * z_text + g_graph * z_graph
            active_gate = torch.cat([g_text, g_graph], dim=0)

        outputs = {
            "z": z,
            "z_image": z_image,
            "z_text": z_text,
            "z_graph": z_graph,
            "g_text": g_text,
            "g_graph": g_graph,
            "active_gate": active_gate,
        }
        return torch.sigmoid(z), outputs

    def trainable_state_dict(self):
        return {key: value for key, value in self.state_dict().items() if not key.startswith("clip_model.")}


def infer_clip_embed_dim(clip_model: nn.Module, device: torch.device) -> int:
    input_resolution = clip_model.visual.input_resolution
    dummy_image = torch.zeros(1, 3, input_resolution, input_resolution, device=device)
    dummy_text = clip.tokenize([""], truncate=True).to(device)
    with torch.no_grad():
        image_dim = clip_model.encode_image(dummy_image).shape[-1]
        text_dim = clip_model.encode_text(dummy_text).shape[-1]
    if image_dim != text_dim:
        raise ValueError(f"Image embedding dim ({image_dim}) and text embedding dim ({text_dim}) differ.")
    return int(image_dim)
