# hamer_model.py  — Project 4
# Changes vs Project 3:
#   - Kept old head as BaselineMANORegressor (unchanged)
#   - Added METROHandRegressor: K learnable MANO template tokens +
#     multi-layer transformer decoder with self-attention + cross-attention
#   - Added TopologyAwareBias: learnable graph-guided additive bias on
#     template-token self-attention (novel contribution, inspired by
#     HandGCNFormer/NoffGConv+SemGConv and MeMaHand graph residual block)
#   - build_model() factory selects arch: baseline | metro | metro_topology

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


# ===========================================================================
# 0.  Shared ViT Backbone (used by all architectures)
# ===========================================================================

class ViTBackbone(nn.Module):
    """ViT-L/16 feature extractor. Returns all patch tokens (B, 197, 1024)."""

    def __init__(self, freeze_blocks: int = 2):
        super().__init__()
        self.backbone = timm.create_model(
            "vit_large_patch16_224",
            pretrained=True,
            num_classes=0,
        )
        self.embed_dim = 1024

        # Freeze early blocks (GPU-safety for 4–8 GB cards)
        for name, param in self.backbone.named_parameters():
            for i in range(freeze_blocks):
                if f"blocks.{i}." in name:
                    param.requires_grad = False

    def forward(self, x):
        """x: (B,3,224,224) → tokens: (B,197,1024)"""
        return self.backbone.forward_features(x)   # (B, 197, 1024)


# ===========================================================================
# 1.  Baseline (Project 3 head — unchanged, kept for ablation)
# ===========================================================================

class BaselineMANORegressor(nn.Module):
    """
    Original Project 3 design:
      ViT-L/16 → single learned query token → 2-layer TransformerDecoder → MLP → 61D
    """

    def __init__(self):
        super().__init__()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.backbone = ViTBackbone(freeze_blocks=2)
        embed_dim = self.backbone.embed_dim

        self.query_token = nn.Parameter(torch.randn(1, 1, embed_dim))

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=embed_dim, nhead=8, dim_feedforward=2048, batch_first=True
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=2)

        self.mlp_head = nn.Sequential(
            nn.Linear(embed_dim, 512),
            nn.GELU(),
            nn.Linear(512, 61),
        )
        self.to(self.device)

    def forward(self, x):
        x = x.to(self.device)
        B = x.shape[0]
        with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
            tokens = self.backbone(x)                         # (B, 197, 1024)
            query  = self.query_token.expand(B, -1, -1)      # (B, 1, 1024)
            dec    = self.decoder(tgt=query, memory=tokens)   # (B, 1, 1024)
            theta  = self.mlp_head(dec[:, 0, :])              # (B, 61)
        return theta


# ===========================================================================
# 2.  Topology-Aware Bias  (Novel Contribution)
#     Inspired by:
#       • HandGCNFormer (Yu et al., 2024) — SemGConv topology-aware head
#         with learnable adjacency weighting (M ⊙ (A + I))
#       • MeMaHand (Wang et al., CVPR 2023) — graph residual block for
#         local information aggregation between MANO/mesh token nodes
#     Adapted here as a lightweight additive attention bias over K MANO
#     template tokens, for single-hand MANO parameter regression.
# ===========================================================================

# MANO kinematic graph for K=16 template tokens
# Node assignment (16 nodes):
#   0  = wrist
#   1-3  = thumb  MCP/PIP/TIP
#   4-6  = index  MCP/PIP/TIP
#   7-9  = middle MCP/PIP/TIP
#   10-12 = ring   MCP/PIP/TIP
#   13-15 = pinky  MCP/PIP/TIP

def _build_mano_adjacency(K: int = 16) -> torch.Tensor:
    """
    Returns a binary adjacency matrix A ∈ {0,1}^(K×K) encoding the MANO
    kinematic bone connections for K=16 template tokens.
    For K != 16 we fall back to a fully-connected graph.
    """
    A = torch.zeros(K, K)
    if K == 16:
        # wrist → each finger MCP
        for mcp in [1, 4, 7, 10, 13]:
            A[0, mcp] = A[mcp, 0] = 1
        # finger chains: MCP→PIP→TIP
        chains = [(1,2,3), (4,5,6), (7,8,9), (10,11,12), (13,14,15)]
        for (a, b, c) in chains:
            A[a, b] = A[b, a] = 1
            A[b, c] = A[c, b] = 1
    else:
        # fallback: fully connected (no topology prior)
        A = torch.ones(K, K) - torch.eye(K)
    return A


class TopologyAwareBias(nn.Module):
    """
    Lightweight topology-aware additive bias for the self-attention logits
    among K MANO template tokens.

    Computes:
        bias_{ij} = M_{ij}  ⊙  (A_{ij} + I_{ij})   (SemGConv-style)
    where M is a learnable (K,K) weight matrix and A is the fixed kinematic
    adjacency.  The bias is added to attention logits *before* softmax,
    sharpening attention along kinematic bone connections.

    Novel contribution: adapts SemGConv (HandGCNFormer) and graph residual
    block (MeMaHand) ideas into an attention-bias form suitable for METRO-
    style template-token self-attention in single-hand MANO regression.
    """

    def __init__(self, K: int = 16, n_heads: int = 8):
        super().__init__()
        self.K = K
        self.n_heads = n_heads

        # Fixed kinematic adjacency (A + I)
        A = _build_mano_adjacency(K)
        self.register_buffer("A_plus_I", A + torch.eye(K))   # (K, K)

        # Learnable per-head weight matrix  M ∈ R^{n_heads × K × K}
        # Initialised small so bias starts near zero
        self.M = nn.Parameter(torch.randn(n_heads, K, K) * 0.01)

    def forward(self):
        """
        Returns additive attention bias  (n_heads, K, K)
        to be broadcast-added to attention logits of shape (B*n_heads, K, K).
        """
        # Softmax-normalise M along the neighbor dimension (SemGConv eq. 5)
        M_norm = F.softmax(self.M, dim=-1)                    # (H, K, K)
        # Element-wise mask by (A + I)
        bias = M_norm * self.A_plus_I.unsqueeze(0)            # (H, K, K)
        return bias   # (H, K, K)


# ===========================================================================
# 3.  METRO-style Decoder Layer
#     Each layer: [NoffGConv-style pre-processing] → self-attn → cross-attn
#     The topology bias is injected into the self-attention logits.
# ===========================================================================

class METRODecoderLayer(nn.Module):
    """
    Single METRO decoder block for MANO template tokens.
      1. Self-attention among template tokens  (+topology bias if enabled)
      2. Cross-attention from template tokens to ViT image tokens
      3. FFN

    Inspired by HandGCNFormer Graphformer decoder (NoffGConv → self-attn →
    cross-attn order) but simplified for MANO token regression.
    """

    def __init__(
        self,
        embed_dim: int = 1024,
        n_heads: int = 8,
        ffn_dim: int = 2048,
        K: int = 16,
        use_topology_bias: bool = False,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.n_heads   = n_heads
        self.head_dim  = embed_dim // n_heads
        self.K = K
        self.use_topology_bias = use_topology_bias

        # --- Self-attention (template ↔ template) ---
        self.self_attn  = nn.MultiheadAttention(embed_dim, n_heads, batch_first=True)
        self.norm1      = nn.LayerNorm(embed_dim)

        # --- Cross-attention (template → image tokens) ---
        self.cross_attn = nn.MultiheadAttention(embed_dim, n_heads, batch_first=True)
        self.norm2      = nn.LayerNorm(embed_dim)

        # --- FFN ---
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, ffn_dim),
            nn.GELU(),
            nn.Linear(ffn_dim, embed_dim),
        )
        self.norm3 = nn.LayerNorm(embed_dim)

        # --- Topology bias (optional) ---
        if use_topology_bias:
            self.topo_bias = TopologyAwareBias(K=K, n_heads=n_heads)

    # ------------------------------------------------------------------
    # METRO anti-collapse: normalise Q before computing attention scores
    # ------------------------------------------------------------------
    @staticmethod
    def _normalise_q(q: torch.Tensor) -> torch.Tensor:
        """L2-normalise query along the feature dimension (METRO trick)."""
        return F.normalize(q, p=2, dim=-1)

    def forward(self, tgt: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        """
        tgt:    (B, K, C) — MANO template tokens
        memory: (B, N, C) — ViT patch tokens
        returns: (B, K, C)
        """
        B, K, C = tgt.shape

        # ---- 1. Self-attention with optional topology bias ----
        tgt_norm = self.norm1(tgt)
        Q = self._normalise_q(tgt_norm)   # anti-collapse normalisation

        if self.use_topology_bias:
            # Build additive bias  (H, K, K) → (B*H, K, K) for MHA
            bias = self.topo_bias()                         # (H, K, K)
            # PyTorch MHA attn_mask: (B*H, Tgt, Src) or (Tgt, Src)
            # We use (K, K) broadcast form (same across batch)
            # Convert to (K, K) by averaging over heads for the mask argument
            # (PyTorch nn.MHA accepts (K,K) float mask added to logits)
            attn_bias = bias.mean(0)                        # (K, K)
        else:
            attn_bias = None

        sa_out, _ = self.self_attn(
            query=Q, key=tgt_norm, value=tgt_norm,
            attn_mask=attn_bias,
        )
        tgt = tgt + sa_out

        # ---- 2. Cross-attention: template → image tokens ----
        tgt_norm = self.norm2(tgt)
        ca_out, _ = self.cross_attn(
            query=self._normalise_q(tgt_norm),
            key=memory,
            value=memory,
        )
        tgt = tgt + ca_out

        # ---- 3. FFN ----
        tgt = tgt + self.ffn(self.norm3(tgt))

        return tgt


# ===========================================================================
# 4.  METROHandRegressor  (Project 4 main model)
# ===========================================================================

class METROHandRegressor(nn.Module):
    """
    METRO-style single-hand MANO regressor.

    Architecture:
        ViT-L/16 → patch tokens (B, 197, C)
            ↓
        K learnable MANO template tokens (B, K, C)
            ↓  (×N METRODecoderLayer)
        template tokens (B, K, C)
            ↓  mean pool
        (B, C)  → MLP → 61D θ (48 pose + 10 shape + 3 trans)

    Args:
        num_template_tokens: K, number of MANO prototype tokens (8/16/32)
        num_decoder_layers:  N, number of decoder blocks
        use_topology_bias:   if True, adds kinematic graph bias to self-attn
                             (Novel contribution — see TopologyAwareBias)
    """

    def __init__(
        self,
        num_template_tokens: int = 16,
        num_decoder_layers:  int = 4,
        use_topology_bias:   bool = False,
    ):
        super().__init__()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # ---- Backbone ----
        self.backbone  = ViTBackbone(freeze_blocks=2)
        embed_dim      = self.backbone.embed_dim              # 1024
        self.embed_dim = embed_dim
        self.K         = num_template_tokens

        # ---- Learnable MANO template tokens ----
        self.template_tokens = nn.Parameter(
            torch.randn(1, num_template_tokens, embed_dim) * 0.02
        )

        # ---- METRO decoder layers ----
        self.decoder_layers = nn.ModuleList([
            METRODecoderLayer(
                embed_dim=embed_dim,
                n_heads=8,
                ffn_dim=2048,
                K=num_template_tokens,
                use_topology_bias=use_topology_bias,
            )
            for _ in range(num_decoder_layers)
        ])
        self.final_norm = nn.LayerNorm(embed_dim)

        # ---- MLP regression head → 61D ----
        self.mlp_head = nn.Sequential(
            nn.Linear(embed_dim, 512),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(512, 61),
        )

        self.to(self.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, 3, 224, 224)
        returns: (B, 61)  — 48D pose + 10D shape + 3D trans
        """
        x = x.to(self.device)
        B = x.shape[0]

        with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
            # 1. ViT features
            img_tokens = self.backbone(x)                         # (B, 197, C)

            # 2. Expand template tokens
            tgt = self.template_tokens.expand(B, -1, -1)         # (B, K, C)

            # 3. METRO decoder
            for layer in self.decoder_layers:
                tgt = layer(tgt, img_tokens)                      # (B, K, C)

            tgt = self.final_norm(tgt)

            # 4. Mean-pool over template tokens → (B, C)
            hand_feat = tgt.mean(dim=1)

            # 5. Regress 61D MANO params
            theta = self.mlp_head(hand_feat)                      # (B, 61)

        return theta


# ===========================================================================
# 5.  Factory — build_model()
# ===========================================================================

def build_model(
    arch: str = "metro_topology",
    num_template_tokens: int = 16,
    num_decoder_layers:  int = 4,
) -> nn.Module:
    """
    arch options:
        "baseline"        → original Project 3 head (single query token)
        "metro"           → METRO decoder, no topology bias
        "metro_topology"  → METRO decoder + kinematic graph attention bias
    """
    arch = arch.lower()
    if arch == "baseline":
        return BaselineMANORegressor()
    elif arch == "metro":
        return METROHandRegressor(
            num_template_tokens=num_template_tokens,
            num_decoder_layers=num_decoder_layers,
            use_topology_bias=False,
        )
    elif arch == "metro_topology":
        return METROHandRegressor(
            num_template_tokens=num_template_tokens,
            num_decoder_layers=num_decoder_layers,
            use_topology_bias=True,
        )
    else:
        raise ValueError(f"Unknown arch '{arch}'. Choose: baseline | metro | metro_topology")


# ===========================================================================
# Quick smoke-test
# ===========================================================================
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x = torch.randn(2, 3, 224, 224).to(device)

    for arch in ["baseline", "metro", "metro_topology"]:
        model = build_model(arch).to(device)
        model.eval()
        with torch.no_grad():
            out = model(x)
        print(f"[{arch:20s}]  output: {out.shape}  (expected [2, 61])")