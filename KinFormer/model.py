# model.py  — Project 4
# Single architecture: METRO + Topology-Aware Kinematic Attention
# No arch switching. Import this file as:  from model import HandModel

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


# =============================================================================
# 1.  ViT-L/16 Backbone
# =============================================================================

class ViTBackbone(nn.Module):
    """
    ViT-L/16 pretrained backbone.
    Returns all 197 patch tokens  (B, 197, 1024).
    First 2 blocks frozen for GPU safety on 4-8 GB cards.
    """
    def __init__(self):
        super().__init__()
        self.net = timm.create_model(
            "vit_large_patch16_224",
            pretrained=True,
            num_classes=0,
        )
        self.embed_dim = 1024

        # Freeze first 2 transformer blocks
        for name, param in self.net.named_parameters():
            if "blocks.0." in name or "blocks.1." in name:
                param.requires_grad = False

    def forward(self, x):
        # x: (B, 3, 224, 224)  →  tokens: (B, 197, 1024)
        return self.net.forward_features(x)


# =============================================================================
# 2.  MANO Kinematic Graph  (K = 16 nodes)
# =============================================================================
#
#  Node layout:
#    0         = wrist
#    1, 2, 3   = thumb   MCP → PIP → TIP
#    4, 5, 6   = index   MCP → PIP → TIP
#    7, 8, 9   = middle  MCP → PIP → TIP
#   10,11,12   = ring    MCP → PIP → TIP
#   13,14,15   = pinky   MCP → PIP → TIP

def _make_adjacency(K: int = 16) -> torch.Tensor:
    A = torch.zeros(K, K)
    # wrist → each finger root
    for mcp in [1, 4, 7, 10, 13]:
        A[0, mcp] = A[mcp, 0] = 1.0
    # finger chains MCP → PIP → TIP
    for a, b, c in [(1,2,3),(4,5,6),(7,8,9),(10,11,12),(13,14,15)]:
        A[a,b] = A[b,a] = 1.0
        A[b,c] = A[c,b] = 1.0
    return A   # (K, K)


# =============================================================================
# 3.  Topology-Aware Bias  (Novel contribution)
# =============================================================================
#
#  Inspired by:
#   • HandGCNFormer (Yu et al. 2024) — SemGConv: learnable adjacency weights
#     M ⊙ (A + I) applied to joint tokens
#   • MeMaHand (Wang et al. CVPR 2023) — graph residual block over MANO tokens
#
#  Here adapted as an ADDITIVE BIAS on self-attention logits among the K MANO
#  template tokens, so kinematically connected joints share stronger attention.

class TopologyAwareBias(nn.Module):
    """
    Produces an additive attention bias  (n_heads, K, K)  from a learnable
    weight matrix M gated by the fixed MANO kinematic adjacency (A + I).

    bias = softmax(M)  ⊙  (A + I)
    """
    def __init__(self, K: int = 16, n_heads: int = 8):
        super().__init__()
        self.K       = K
        self.n_heads = n_heads

        A_plus_I = _make_adjacency(K) + torch.eye(K)
        self.register_buffer("A_plus_I", A_plus_I)   # fixed, (K, K)

        # Learnable per-head weight — small init so bias starts ~0
        self.M = nn.Parameter(torch.randn(n_heads, K, K) * 0.01)

    def forward(self) -> torch.Tensor:
        # Returns (K, K) mean-over-heads bias for nn.MultiheadAttention attn_mask
        M_norm = F.softmax(self.M, dim=-1)            # (H, K, K)
        bias   = M_norm * self.A_plus_I.unsqueeze(0)  # (H, K, K)
        return bias.mean(dim=0)                        # (K, K)


# =============================================================================
# 4.  Single METRO Decoder Layer
# =============================================================================

class METROLayer(nn.Module):
    """
    One decoder block:
      ① Self-attention among K template tokens  (+topology bias)
      ② Cross-attention  template tokens → ViT image tokens
      ③ FFN

    Anti-collapse: Q is L2-normalised before attention (METRO trick).
    """
    def __init__(self, embed_dim: int = 1024, n_heads: int = 8,
                 ffn_dim: int = 2048, K: int = 16):
        super().__init__()

        self.self_attn  = nn.MultiheadAttention(embed_dim, n_heads, batch_first=True)
        self.norm1      = nn.LayerNorm(embed_dim)

        self.cross_attn = nn.MultiheadAttention(embed_dim, n_heads, batch_first=True)
        self.norm2      = nn.LayerNorm(embed_dim)

        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, ffn_dim),
            nn.GELU(),
            nn.Linear(ffn_dim, embed_dim),
        )
        self.norm3 = nn.LayerNorm(embed_dim)

        # Topology bias — always on in this architecture
        self.topo_bias = TopologyAwareBias(K=K, n_heads=n_heads)

    @staticmethod
    def _norm_q(q):
        return F.normalize(q, p=2, dim=-1)

    def forward(self, tgt: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        """
        tgt:    (B, K, C)  — MANO template tokens
        memory: (B, N, C)  — ViT patch tokens
        """
        # ① Self-attention + topology bias
        t   = self.norm1(tgt)
        Q   = self._norm_q(t)
        bias = self.topo_bias()                        # (K, K)
        sa, _ = self.self_attn(Q, t, t, attn_mask=bias)
        tgt   = tgt + sa

        # ② Cross-attention  template → image
        t   = self.norm2(tgt)
        ca, _ = self.cross_attn(self._norm_q(t), memory, memory)
        tgt   = tgt + ca

        # ③ FFN
        tgt = tgt + self.ffn(self.norm3(tgt))
        return tgt


# =============================================================================
# 5.  Full Model:  HandModel
# =============================================================================

class HandModel(nn.Module):
    """
    METRO + Topology-Aware single-hand MANO regressor.

    Input : (B, 3, 224, 224)
    Output: (B, 61)   →  48D pose  +  10D shape  +  3D translation

    Args:
        K : number of MANO template tokens  (default 16, try 8 or 32)
        N : number of decoder layers        (default 4,  try 2 or 6)
    """
    def __init__(self, K: int = 16, N: int = 4):
        super().__init__()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Backbone
        self.backbone  = ViTBackbone()
        C              = self.backbone.embed_dim   # 1024

        # K learnable MANO template tokens
        self.templates = nn.Parameter(torch.randn(1, K, C) * 0.02)

        # N decoder layers
        self.decoder = nn.ModuleList([
            METROLayer(embed_dim=C, n_heads=8, ffn_dim=2048, K=K)
            for _ in range(N)
        ])
        self.out_norm = nn.LayerNorm(C)

        # Regression head  C → 61
        self.head = nn.Sequential(
            nn.Linear(C, 512),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(512, 61),
        )

        self.to(self.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.device)
        B = x.shape[0]

        with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
            img_tokens = self.backbone(x)                    # (B, 197, C)
            tgt        = self.templates.expand(B, -1, -1)    # (B, K, C)

            for layer in self.decoder:
                tgt = layer(tgt, img_tokens)

            feat  = self.out_norm(tgt).mean(dim=1)           # (B, C)
            theta = self.head(feat)                          # (B, 61)

        return theta


# =============================================================================
# Quick smoke-test
# =============================================================================
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = HandModel(K=16, N=4).to(device)
    x      = torch.randn(2, 3, 224, 224).to(device)
    model.eval()
    with torch.no_grad():
        out = model(x)
    print(f"Output shape: {out.shape}")   # expect torch.Size([2, 61])
    total = sum(p.numel() for p in model.parameters())
    print(f"Parameters  : {total/1e6:.1f} M")