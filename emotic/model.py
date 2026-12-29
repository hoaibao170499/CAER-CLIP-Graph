"""Mô hình EMOTIC: CLIP đóng băng + fusion ảnh (body, context, mặt) + nhánh text có gate.

image_fusion:
- "concat"        (A): Linear trên [context; body], như baseline cũ.
- "body_context"  (B): [t_b, t_c] → 2 lớp transformer → mean → Linear.
- "face_residual" (C): [t_b, t_c] → 1 lớp → [h_b, h_c] → z_bc. Chỉ mẫu có mặt rõ:
  [t_f, h_b, h_c] → 1 lớp → mean → Linear (khởi tạo 0) → Δ, cộng vào đúng dòng đó.
  Mẫu không có mặt rõ không đi vào nhánh mặt: z = z_bc.
B có 2 lớp, C có 1 + 1 lớp nên số tham số của B và C gần bằng nhau.
"""
from typing import Optional

import torch
import torch.nn as nn

FUSION_CASES = ("image", "image_text")
IMAGE_FUSIONS = ("concat", "body_context", "face_residual")


def _l2(x: torch.Tensor) -> torch.Tensor:
    x = x.float()
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-6)


def _encoder_layer(dim: int, heads: int, dropout: float) -> nn.TransformerEncoderLayer:
    return nn.TransformerEncoderLayer(
        d_model=dim, nhead=heads, dim_feedforward=4 * dim, dropout=dropout,
        activation="gelu", batch_first=True, norm_first=True,
    )


class ConcatFusion(nn.Module):
    """(A) Linear trên [context; body]."""

    def __init__(self, embed_dim: int, num_labels: int = 26):
        super().__init__()
        self.head = nn.Linear(embed_dim * 2, num_labels)

    def forward(self, f_context, f_body, f_face=None, face_rows=None):
        return self.head(torch.cat([f_context, f_body], dim=1)), {}


class BodyContextFusion(nn.Module):
    """(B) body ↔ context, 2 lớp transformer."""

    def __init__(self, embed_dim: int, dim: int, heads: int, dropout: float, num_labels: int = 26, num_layers: int = 2):
        super().__init__()
        self.proj_body = nn.Linear(embed_dim, dim)
        self.proj_context = nn.Linear(embed_dim, dim)
        self.type_embed = nn.Parameter(torch.zeros(2, dim))
        self.layers = nn.ModuleList(_encoder_layer(dim, heads, dropout) for _ in range(num_layers))
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_labels)
        nn.init.normal_(self.type_embed, std=0.02)

    def forward(self, f_context, f_body, f_face=None, face_rows=None):
        tokens = torch.stack([self.proj_body(f_body), self.proj_context(f_context)], dim=1) + self.type_embed
        for layer in self.layers:
            tokens = layer(tokens)
        return self.head(self.norm(tokens.mean(dim=1))), {}


class FaceResidualFusion(nn.Module):
    """(C) residual có cổng cứng: z = z_bc, cộng thêm Δ chỉ ở các dòng có mặt rõ."""

    def __init__(self, embed_dim: int, face_dim: int, dim: int, heads: int, dropout: float, num_labels: int = 26):
        super().__init__()
        self.proj_body = nn.Linear(embed_dim, dim)
        self.proj_context = nn.Linear(embed_dim, dim)
        self.proj_face = nn.Linear(face_dim, dim)
        self.type_embed = nn.Parameter(torch.zeros(3, dim))  # body, context, face
        self.bc_layer = _encoder_layer(dim, heads, dropout)
        self.face_layer = _encoder_layer(dim, heads, dropout)
        self.bc_norm = nn.LayerNorm(dim)
        self.face_norm = nn.LayerNorm(dim)
        self.bc_head = nn.Linear(dim, num_labels)
        self.delta_head = nn.Linear(dim, num_labels)
        nn.init.normal_(self.type_embed, std=0.02)
        nn.init.zeros_(self.delta_head.weight)
        nn.init.zeros_(self.delta_head.bias)

    def forward(self, f_context, f_body, f_face: Optional[torch.Tensor] = None, face_rows: Optional[torch.Tensor] = None):
        tokens = torch.stack([self.proj_body(f_body), self.proj_context(f_context)], dim=1) + self.type_embed[:2]
        hidden = self.bc_layer(tokens)                       # [B, 2, d] = [h_b, h_c]
        z_bc = self.bc_head(self.bc_norm(hidden.mean(dim=1)))
        if f_face is None or face_rows is None or face_rows.numel() == 0:
            return z_bc, {"z_bc": z_bc}

        t_face = (self.proj_face(f_face) + self.type_embed[2]).unsqueeze(1)          # [F, 1, d]
        joint = self.face_layer(torch.cat([t_face, hidden.index_select(0, face_rows)], dim=1))
        delta = self.delta_head(self.face_norm(joint.mean(dim=1)))                    # [F, 26]
        z = z_bc.index_add(0, face_rows, delta)
        return z, {"z_bc": z_bc, "delta": delta}


class HFFaceEncoder(nn.Module):
    """Encoder mặt lấy từ Hugging Face (ví dụ một model FER), đóng băng. Cần thư viện `transformers`."""

    def __init__(self, name: str):
        super().__init__()
        from transformers import AutoImageProcessor, AutoModel

        self.model = AutoModel.from_pretrained(name)
        self.processor = AutoImageProcessor.from_pretrained(name)
        for parameter in self.model.parameters():
            parameter.requires_grad = False
        self.model.eval()
        self.output_dim = int(getattr(self.model.config, "hidden_size", 0) or getattr(self.model.config, "hidden_sizes", [0])[-1])

    def preprocess_fn(self):
        from torchvision import transforms as T

        size = self.processor.size
        side = size.get("shortest_edge") or size.get("height") if isinstance(size, dict) else size
        return T.Compose([
            T.Resize((side, side), interpolation=T.InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(self.processor.image_mean, self.processor.image_std),
        ])

    @torch.no_grad()
    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        out = self.model(pixel_values=pixels)
        pooled = getattr(out, "pooler_output", None)
        if pooled is None:
            pooled = out.last_hidden_state[:, 0]
        return pooled.reshape(pooled.shape[0], -1)


class FrozenClipEmotionClassifier(nn.Module):
    def __init__(
        self,
        clip_model: nn.Module,
        embed_dim: int,
        fusion_case: str = "image",
        image_fusion: str = "concat",
        fusion_dim: int = 512,
        fusion_heads: int = 8,
        fusion_dropout: float = 0.1,
        face_encoder: Optional[nn.Module] = None,
        num_labels: int = 26,
    ):
        super().__init__()
        if fusion_case not in FUSION_CASES:
            raise ValueError(f"fusion_case must be one of {FUSION_CASES}, got {fusion_case}.")
        if image_fusion not in IMAGE_FUSIONS:
            raise ValueError(f"image_fusion must be one of {IMAGE_FUSIONS}, got {image_fusion}.")

        self.clip_model = clip_model
        self.face_encoder = face_encoder          # None → dùng chung CLIP cho mặt
        self.fusion_case = fusion_case
        self.image_fusion = image_fusion
        for param in self.clip_model.parameters():
            param.requires_grad = False
        if self.face_encoder is not None:
            for param in self.face_encoder.parameters():
                param.requires_grad = False

        face_dim = getattr(face_encoder, "output_dim", embed_dim) if face_encoder is not None else embed_dim
        if image_fusion == "concat":
            self.image_fusion_module = ConcatFusion(embed_dim, num_labels)
        elif image_fusion == "body_context":
            self.image_fusion_module = BodyContextFusion(embed_dim, fusion_dim, fusion_heads, fusion_dropout, num_labels)
        else:
            self.image_fusion_module = FaceResidualFusion(embed_dim, face_dim, fusion_dim, fusion_heads, fusion_dropout, num_labels)

        self.text_head = nn.Linear(embed_dim, num_labels) if fusion_case == "image_text" else None
        self.gamma_text_logit = nn.Parameter(torch.zeros(num_labels)) if fusion_case == "image_text" else None

    @property
    def uses_faces(self) -> bool:
        return self.image_fusion == "face_residual"

    def set_mode(self, is_train: bool):
        self.train(is_train)
        self.clip_model.eval()
        if self.face_encoder is not None:
            self.face_encoder.eval()

    @torch.no_grad()
    def encode_faces(self, faces: torch.Tensor) -> torch.Tensor:
        if self.face_encoder is None:
            return _l2(self.clip_model.encode_image(faces))
        return _l2(self.face_encoder(faces))

    def forward(self, context_images, body_images, text_tokens, faces=None, face_rows=None):
        with torch.no_grad():
            f_context = _l2(self.clip_model.encode_image(context_images))
            f_body = _l2(self.clip_model.encode_image(body_images))
            f_text = _l2(self.clip_model.encode_text(text_tokens)) if self.text_head is not None else None
            use_faces = self.uses_faces and faces is not None and face_rows is not None and face_rows.numel() > 0
            f_face = self.encode_faces(faces) if use_faces else None

        z_image, extra = self.image_fusion_module(f_context, f_body, f_face, face_rows if use_faces else None)
        outputs = {"z_image": z_image, **extra}
        if self.text_head is not None:
            z_text = self.text_head(f_text)
            g_text = torch.sigmoid(self.gamma_text_logit).unsqueeze(0)
            z = z_image + g_text * z_text
            outputs.update(z_text=z_text, g_text=g_text, active_gate=g_text)
        else:
            z = z_image
            outputs["active_gate"] = torch.zeros(1, device=z.device)
        outputs["z"] = z
        return torch.sigmoid(z), outputs

    def trainable_state_dict(self):
        return {
            key: value for key, value in self.state_dict().items()
            if not key.startswith("clip_model.") and not key.startswith("face_encoder.")
        }


def count_trainable(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)
