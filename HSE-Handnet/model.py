# model.py  — Project 4  (HSE-GCN upgrade)
#
# Architecture: HSE-style Multi-Scale Skeleton GCN + METRO + Topology-Aware Attention
#
# What changed vs previous version:
#   OLD block ①: single NoffGConv on one adjacency A_fine
#   NEW block ①: three parallel NoffGConvs on A_fine / A_mid / A_coarse
#                outputs fused by a learned 3-scale softmax weighting (VNET-style)
#
# Everything else (ViT backbone, TopologyAwareBias, self-attn, cross-attn,
# FFN, MLP head, HandModel forward pass, training loop) is UNCHANGED.
#
# Inspired by:
#   HSE-GNN (multi-scale skeleton GCN, Pattern Recognition Letters 2025)
#   HandGCNFormer-Mesh (NoffGConv + topology-aware attention, Frontiers 2024)
#
# Import as:  from model import HandModel

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


# =============================================================================
# 1.  ViT-L/16 Backbone  — UNCHANGED
# =============================================================================

class ViTBackbone(nn.Module):
    """
    ViT-L/16 pretrained backbone.
    Returns all 197 patch tokens  (B, 197, 1024).
    First 2 blocks frozen for 4-8 GB GPU safety.
    """
    def __init__(self):
        super().__init__()
        self.net = timm.create_model(
            "vit_large_patch16_224",
            pretrained=True,
            num_classes=0,
        )
        self.embed_dim = 1024
        for name, param in self.net.named_parameters():
            if "blocks.0." in name or "blocks.1." in name:
                param.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 3, 224, 224)  →  (B, 197, 1024)
        return self.net.forward_features(x)


# =============================================================================
# 2.  Multi-Scale MANO Adjacency Matrices  [NEW — HSE-GNN inspired]
# =============================================================================
#
#  Three graph scales over K=16 template tokens, mirroring HSE-GNN's
#  fine/middle/coarse skeleton hierarchy (their 17→11→7 joints adapted
#  to the MANO hand for single-hand estimation):
#
#  FINE  (K=16 nodes) — full phalange-level connections:
#    0         = wrist
#    1, 2, 3   = thumb   MCP → PIP → TIP
#    4, 5, 6   = index   MCP → PIP → TIP
#    7, 8, 9   = middle  MCP → PIP → TIP
#   10, 11, 12 = ring    MCP → PIP → TIP
#   13, 14, 15 = pinky   MCP → PIP → TIP
#
#  MIDDLE (K=16 nodes, grouped edges) — finger-level connections:
#    Each finger is treated as a unit; nodes within the same finger
#    are fully connected, plus wrist connects to all MCPs.
#    This allows mid-range dependencies (e.g. index MCP ↔ index TIP)
#    that the fine graph misses (it only connects adjacent phalanges).
#
#  COARSE (K=16 nodes, palm vs. fingers) — palm-level connections:
#    Two groups: {0} = wrist/palm, {1-15} = all finger nodes.
#    All palm nodes connect to all finger nodes and vice versa.
#    This gives a "global" hand signal — every token sees the palm context.

def _normalise_adj(A: torch.Tensor) -> torch.Tensor:
    """D^{-1/2} (A + I) D^{-1/2} — standard symmetric GCN normalisation."""
    A_hat = A + torch.eye(A.size(0))
    D     = A_hat.sum(dim=1)
    D_inv = torch.diag(D.pow(-0.5))
    return D_inv @ A_hat @ D_inv


def build_multiscale_adjacency(K: int = 16):
    """
    Returns (A_fine, A_mid, A_coarse) as normalised torch tensors.
    All are (K, K). Precomputed once and registered as buffers.

    Scale semantics (HSE-GNN spirit, adapted to MANO hand):
      A_fine   : adjacent-phalange connections only  (bone-level)
      A_mid    : intra-finger full connections        (finger-level)
      A_coarse : wrist↔all-fingers                   (palm-level)
    """
    # ── FINE: adjacent phalanges only ────────────────────────────────────────
    A_f = torch.zeros(K, K)
    if K == 16:
        for mcp in [1, 4, 7, 10, 13]:              # wrist → finger MCP
            A_f[0, mcp] = A_f[mcp, 0] = 1.0
        for a, b, c in [                            # MCP → PIP → TIP
            (1,2,3),(4,5,6),(7,8,9),(10,11,12),(13,14,15)
        ]:
            A_f[a,b] = A_f[b,a] = 1.0
            A_f[b,c] = A_f[c,b] = 1.0
    else:
        A_f = torch.ones(K, K) - torch.eye(K)      # fallback

    # ── MIDDLE: full intra-finger connectivity ────────────────────────────────
    # Each finger's 3 nodes (MCP/PIP/TIP) are fully connected to each other,
    # plus wrist connects to all MCPs (same as fine).
    # This lets PIP directly see TIP without going through MCP — mid-range.
    A_m = torch.zeros(K, K)
    if K == 16:
        for mcp in [1, 4, 7, 10, 13]:
            A_m[0, mcp] = A_m[mcp, 0] = 1.0
        for a, b, c in [
            (1,2,3),(4,5,6),(7,8,9),(10,11,12),(13,14,15)
        ]:
            # Fully connect the three phalanges of each finger
            A_m[a,b] = A_m[b,a] = 1.0
            A_m[b,c] = A_m[c,b] = 1.0
            A_m[a,c] = A_m[c,a] = 1.0   # ← extra: MCP directly sees TIP
    else:
        A_m = torch.ones(K, K) - torch.eye(K)

    # ── COARSE: palm (wrist node 0) ↔ all finger nodes ───────────────────────
    # Global signal: every finger token attends to wrist and vice versa.
    # Captures the palm-level context — hand shape, global orientation.
    A_c = torch.zeros(K, K)
    if K == 16:
        for i in range(1, K):               # wrist ↔ every finger node
            A_c[0, i] = A_c[i, 0] = 1.0
    else:
        A_c = torch.ones(K, K) - torch.eye(K)

    return (
        _normalise_adj(A_f),   # (K, K)
        _normalise_adj(A_m),   # (K, K)
        _normalise_adj(A_c),   # (K, K)
    )


# =============================================================================
# 3.  NoffGConv  — Node-Offset GCN  (reusable single-scale layer)
# =============================================================================
#
#  HandGCNFormer Eq. 4:
#      X^{l+1} = σ( W1·X  +  W2·(Ã·X) )
#
#  W1 = node path (self-mapping, no mixing)
#  W2 = offset path (topology-guided neighbour aggregation)
#  Fixed normalised adjacency passed in at runtime (supports multi-scale).

class NoffGConv(nn.Module):
    """
    Node-Offset Graph Convolutional Layer.
    Adjacency Ã is passed as a buffer from the parent module (multi-scale).

    Input : X  (B, K, in_dim)
    Output: X' (B, K, out_dim)
    """
    def __init__(self, in_dim: int, out_dim: int, K: int):
        super().__init__()
        self.W1  = nn.Linear(in_dim, out_dim, bias=False)   # node path
        self.W2  = nn.Linear(in_dim, out_dim, bias=False)   # offset path
        self.bn  = nn.BatchNorm1d(K)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor, A_hat: torch.Tensor) -> torch.Tensor:
        """
        x     : (B, K, in_dim)
        A_hat : (K, K)  normalised adjacency for this scale
        """
        node   = self.W1(x)                                         # (B, K, C)
        nbr    = torch.bmm(A_hat.unsqueeze(0).expand(x.size(0),-1,-1), x)
        offset = self.W2(nbr)                                        # (B, K, C)
        return self.act(self.bn(node + offset))                      # (B, K, C)


# =============================================================================
# 4.  HSE-Style Multi-Scale Skeleton GCN  [NEW — replaces single NoffGConv]
# =============================================================================
#
#  Mirrors HSE-GNN's three-scale skeleton hierarchy (fine/middle/coarse),
#  adapted to MANO template tokens instead of body-pose joints.
#
#  Three parallel NoffGConvs process the same input tokens T:
#      H_f = GCN_fine  (T, A_fine)    ← bone-level local connections
#      H_m = GCN_mid   (T, A_mid)     ← finger-level mid-range connections
#      H_c = GCN_coarse(T, A_coarse)  ← palm-level global connections
#
#  Fusion (HSE-GNN VNET-style, lightweight):
#      α = softmax( MLP([H_f, H_m, H_c]) )   per-token learned weights
#      H = α_f·H_f + α_m·H_m + α_c·H_c
#
#  This is cheap: three small GCNs + one 3-node softmax per token.
#  GPU cost on RTX 3050 4 GB is negligible vs. ViT attention.

class MultiScaleSkeletonGCN(nn.Module):
    """
    HSE-GNN inspired multi-scale skeleton GCN over MANO template tokens.

    Replaces the single NoffGConv in the old GCNMETROLayer block ①.
    Same input/output shape: (B, K, C) → (B, K, C).

    Three adjacency scales are precomputed and registered as buffers
    (computed once at init, never rebuilt during forward).
    """

    def __init__(self, embed_dim: int, K: int):
        super().__init__()
        self.K = K
        C = embed_dim

        # ── Three scale-specific NoffGConv layers ─────────────────────────────
        # Each has independent W1/W2 weights → learns scale-specific patterns
        self.gcn_fine   = NoffGConv(C, C, K)   # bone-level
        self.gcn_mid    = NoffGConv(C, C, K)   # finger-level
        self.gcn_coarse = NoffGConv(C, C, K)   # palm-level

        # ── Precompute and register three adjacency matrices as buffers ───────
        # Buffers: not trained, move to device automatically with .to(device)
        A_f, A_m, A_c = build_multiscale_adjacency(K)
        self.register_buffer("A_fine",   A_f)   # (K, K)
        self.register_buffer("A_mid",    A_m)   # (K, K)
        self.register_buffer("A_coarse", A_c)   # (K, K)

        # ── Scale fusion MLP (VNET-style) ─────────────────────────────────────
        # Input: concatenated [H_f, H_m, H_c] → (B, K, 3C)
        # Output: 3 scalar logits per token → softmax → (B, K, 3) weights
        # Lightweight: one Linear(3C → 3), no hidden layer
        self.scale_gate = nn.Linear(3 * C, 3, bias=True)

        # Final projection after fusion (keeps dim stable)
        self.out_proj = nn.Linear(C, C, bias=False)
        self.bn_out   = nn.BatchNorm1d(K)
        self.act_out  = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, K, C)
        returns: (B, K, C)
        """
        # ── Three parallel GCN passes ─────────────────────────────────────────
        H_f = self.gcn_fine  (x, self.A_fine)    # (B, K, C)  bone-level
        H_m = self.gcn_mid   (x, self.A_mid)     # (B, K, C)  finger-level
        H_c = self.gcn_coarse(x, self.A_coarse)  # (B, K, C)  palm-level

        # ── Learned scale fusion (HSE-GNN VNET spirit) ───────────────────────
        # Concatenate all three along feature dim and produce 3 logits per token
        gate_in  = torch.cat([H_f, H_m, H_c], dim=-1)  # (B, K, 3C)
        alpha    = F.softmax(self.scale_gate(gate_in), dim=-1)  # (B, K, 3)

        # Weighted sum: each token learns how much to trust each scale
        H = (alpha[..., 0:1] * H_f +
             alpha[..., 1:2] * H_m +
             alpha[..., 2:3] * H_c)              # (B, K, C)

        # Final projection + BN + ReLU
        out = self.act_out(self.bn_out(self.out_proj(H)))  # (B, K, C)
        return out


# =============================================================================
# 5.  Topology-Aware Bias  — UNCHANGED
# =============================================================================

class TopologyAwareBias(nn.Module):
    """
    Additive self-attention bias  (K, K).
    bias = mean_heads( softmax(M) ⊙ (A_fine + I) )
    Uses fine-scale adjacency — most structurally precise for attention.
    """
    def __init__(self, K: int = 16, n_heads: int = 8):
        super().__init__()
        # Use fine-scale adjacency (adjacent phalanges) for attention bias
        A_f, _, _ = build_multiscale_adjacency(K)
        A_plus_I  = A_f + torch.eye(K)
        self.register_buffer("A_plus_I", A_plus_I)
        self.M = nn.Parameter(torch.randn(n_heads, K, K) * 0.01)

    def forward(self) -> torch.Tensor:
        M_norm = F.softmax(self.M, dim=-1)
        bias   = M_norm * self.A_plus_I.unsqueeze(0)
        return bias.mean(dim=0)   # (K, K)


# =============================================================================
# 6.  HSEGCNMETROLayer  — drop-in replacement for old GCNMETROLayer  [CHANGED]
# =============================================================================
#
#  Block structure (order N-S-C, best per HandGCNFormer Table 3):
#    ① MultiScaleSkeletonGCN  ← was single NoffGConv, now 3-scale HSE-GNN
#    ② Self-Attention + TopologyAwareBias
#    ③ Cross-Attention (templates query ViT tokens)
#    ④ FFN
#
#  Interface identical to old GCNMETROLayer:
#    forward(tgt, memory) → tgt   where tgt=(B,K,C), memory=(B,N,C)

class HSEGCNMETROLayer(nn.Module):
    """
    Decoder block: Multi-Scale Skeleton GCN → Self-Attn → Cross-Attn → FFN.

    Drop-in replacement for GCNMETROLayer.
    Inspired by HSE-GNN (multi-scale skeleton) + HandGCNFormer (topology-aware).
    """

    def __init__(self, embed_dim: int = 1024, n_heads: int = 8,
                 ffn_dim: int = 2048, K: int = 16):
        super().__init__()
        self.K = K

        # ① Multi-Scale Skeleton GCN  [CHANGED from single NoffGConv]
        self.gcn      = MultiScaleSkeletonGCN(embed_dim, K=K)
        self.norm_gcn = nn.LayerNorm(embed_dim)

        # ② Self-attention + topology bias  [UNCHANGED]
        self.self_attn = nn.MultiheadAttention(embed_dim, n_heads, batch_first=True)
        self.norm_sa   = nn.LayerNorm(embed_dim)
        self.topo_bias = TopologyAwareBias(K=K, n_heads=n_heads)

        # ③ Cross-attention  [UNCHANGED]
        self.cross_attn = nn.MultiheadAttention(embed_dim, n_heads, batch_first=True)
        self.norm_ca    = nn.LayerNorm(embed_dim)

        # ④ FFN  [UNCHANGED]
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, ffn_dim),
            nn.GELU(),
            nn.Linear(ffn_dim, embed_dim),
        )
        self.norm_ffn = nn.LayerNorm(embed_dim)

    @staticmethod
    def _norm_q(q: torch.Tensor) -> torch.Tensor:
        """L2-normalise query — METRO anti-collapse trick."""
        return F.normalize(q, p=2, dim=-1)

    def forward(self, tgt: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        """
        tgt    : (B, K, C)   MANO template tokens
        memory : (B, N, C)   ViT patch tokens
        returns: (B, K, C)
        """
        # ── ① Multi-Scale Skeleton GCN ───────────────────────────────────────
        # Three scales (fine/mid/coarse) run in parallel, fused by learned α
        gcn_out = self.gcn(tgt)                          # (B, K, C)
        tgt     = self.norm_gcn(tgt + gcn_out)           # residual + LN

        # ── ② Self-attention + topology bias ─────────────────────────────────
        t      = self.norm_sa(tgt)
        Q      = self._norm_q(t)
        bias   = self.topo_bias()                        # (K, K)
        sa, _  = self.self_attn(Q, t, t, attn_mask=bias)
        tgt    = tgt + sa

        # ── ③ Cross-attention  template → image tokens ───────────────────────
        t      = self.norm_ca(tgt)
        ca, _  = self.cross_attn(self._norm_q(t), memory, memory)
        tgt    = tgt + ca

        # ── ④ FFN ─────────────────────────────────────────────────────────────
        tgt = tgt + self.ffn(self.norm_ffn(tgt))

        return tgt


# =============================================================================
# 7.  HandModel  — UNCHANGED except decoder uses HSEGCNMETROLayer
# =============================================================================

class HandModel(nn.Module):
    """
    Full single-hand MANO regressor.

    Pipeline:
        RGB (B,3,224,224)
          → ViT-L/16 backbone              (B, 197, 1024)
          → K learnable templates          (B,  K,  1024)
          → N × HSEGCNMETROLayer           (B,  K,  1024)
              ① Multi-Scale Skeleton GCN   fine / mid / coarse
              ② Self-Attn + TopoAwareBias
              ③ Cross-Attn (→ ViT tokens)
              ④ FFN
          → mean pool                      (B,       1024)
          → MLP head                       (B,         61)
          → MANO layer (external)          → 3D mesh + joints

    Output 61D θ:
        [:48]   = 48D MANO pose   (axis-angle rotations)
        [48:58] = 10D MANO shape  (beta coefficients)
        [58:]   =  3D translation

    Args:
        K : MANO template tokens  (default 16, try 8 / 32)
        N : decoder layers        (default 4,  try 2 / 6)
    """

    def __init__(self, K: int = 16, N: int = 4):
        super().__init__()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Backbone
        self.backbone = ViTBackbone()
        C             = self.backbone.embed_dim   # 1024

        # Learnable MANO template tokens
        self.templates = nn.Parameter(torch.randn(1, K, C) * 0.02)

        # N decoder layers — now HSEGCNMETROLayer instead of GCNMETROLayer
        self.decoder = nn.ModuleList([
            HSEGCNMETROLayer(embed_dim=C, n_heads=8, ffn_dim=2048, K=K)
            for _ in range(N)
        ])
        self.out_norm = nn.LayerNorm(C)

        # Regression head C → 61
        self.head = nn.Sequential(
            nn.Linear(C, 512),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(512, 61),
        )

        self.to(self.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B,3,224,224) → θ: (B,61)"""
        x = x.to(self.device)
        B = x.shape[0]

        with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
            img_tokens = self.backbone(x)                  # (B, 197, C)
            tgt        = self.templates.expand(B, -1, -1)  # (B, K, C)

            for layer in self.decoder:
                tgt = layer(tgt, img_tokens)               # (B, K, C)

            feat  = self.out_norm(tgt).mean(dim=1)         # (B, C)
            theta = self.head(feat)                        # (B, 61)

        return theta


# =============================================================================
# Smoke-test
# =============================================================================
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = HandModel(K=16, N=4).to(device)
    x      = torch.randn(2, 3, 224, 224).to(device)
    model.eval()
    with torch.no_grad():
        out = model(x)
    print(f"Output : {out.shape}")   # expect (2, 61)
    print(f"Params : {sum(p.numel() for p in model.parameters())/1e6:.1f} M")

    print("\nGCN scale fusion gate (alpha) — shows per-token scale weights:")
    with torch.no_grad():
        tokens = torch.randn(1, 16, 1024).to(device)
        layer  = model.decoder[0]
        H_f = layer.gcn.gcn_fine  (tokens, layer.gcn.A_fine)
        H_m = layer.gcn.gcn_mid   (tokens, layer.gcn.A_mid)
        H_c = layer.gcn.gcn_coarse(tokens, layer.gcn.A_coarse)
        gate = F.softmax(layer.gcn.scale_gate(
            torch.cat([H_f, H_m, H_c], dim=-1)), dim=-1)
        print(f"  mean α per scale: fine={gate[...,0].mean():.3f}  "
              f"mid={gate[...,1].mean():.3f}  "
              f"coarse={gate[...,2].mean():.3f}")
