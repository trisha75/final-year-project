from pathlib import Path
from typing import List, Optional, Sequence, Tuple
import numpy as np
import torch
import torch.nn as nn
from grammar_refiner import GlossToken

NUM_JOINTS = 75
POSE_COUNT = 33
HAND_COUNT = 21
LH_OFFSET = POSE_COUNT          # 33..53
RH_OFFSET = POSE_COUNT + 21     # 54..74

DEFAULT_VOCAB: List[str] = ["HELLO", "WATER", "PLEASE", "TOMORROW", "GO"]

# Core MediaPipe Pose edges (0..32)
POSE_EDGES: List[Tuple[int, int]] = [
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10),
    (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (27, 31), (29, 31),
    (24, 26), (26, 28), (28, 30), (28, 32), (30, 32),
]

# Standard 21-node hand skeleton tree
HAND_EDGES: List[Tuple[int, int]] = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index
    (5, 9), (9, 10), (10, 11), (11, 12),   # Middle
    (9, 13), (13, 14), (14, 15), (15, 16), # Ring
    (13, 17), (17, 18), (18, 19), (19, 20),# Pinky
    (0, 17),
]


def build_adjacency_matrix(num_joints: int = NUM_JOINTS) -> torch.Tensor:
    """Builds a normalized (V, V) adjacency matrix with self-loops for 75 holistic joints."""
    adj = np.zeros((num_joints, num_joints), dtype=np.float32)

    for u, v in POSE_EDGES:
        if u < num_joints and v < num_joints:
            adj[u, v] = 1.0
            adj[v, u] = 1.0

    for offset in (LH_OFFSET, RH_OFFSET):
        for u, v in HAND_EDGES:
            ju, jv = offset + u, offset + v
            if ju < num_joints and jv < num_joints:
                adj[ju, jv] = 1.0
                adj[jv, ju] = 1.0

    # Connect wrists (pose 15=left wrist, 16=right wrist) to hand roots (offset + 0)
    if num_joints > RH_OFFSET:
        adj[15, LH_OFFSET] = 1.0
        adj[LH_OFFSET, 15] = 1.0
        adj[16, RH_OFFSET] = 1.0
        adj[RH_OFFSET, 16] = 1.0

    # Add self-loops
    adj = adj + np.eye(num_joints, dtype=np.float32)

    # Symmetric normalization: D^(-1/2) A D^(-1/2)
    deg = np.sum(adj, axis=1)
    deg_inv_sqrt = np.power(deg, -0.5, where=deg > 0)
    deg_inv_sqrt[deg == 0] = 0.0
    d_mat = np.diag(deg_inv_sqrt)
    norm_adj = d_mat @ adj @ d_mat
    return torch.from_numpy(norm_adj.astype(np.float32))


def keypoints_to_graph_tensor(keypoints: np.ndarray) -> torch.Tensor:
    """
    Converts (T, V, C) or (B, T, V, C) numpy array into (B, C, T, V) float32 tensor.
    """
    arr = np.asarray(keypoints, dtype=np.float32)
    if arr.ndim == 3:
        # (T, V, C) -> (1, C, T, V)
        tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    elif arr.ndim == 4:
        # (B, T, V, C) -> (B, C, T, V)
        tensor = torch.from_numpy(arr).permute(0, 3, 1, 2)
    else:
        raise ValueError(f"Expected 3D or 4D keypoints array, got shape {arr.shape}")
    return tensor.contiguous()


class SpatialTemporalGraphBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        adj: torch.Tensor,
        stride: int = 1,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.register_buffer("adj", adj)
        self.gcn_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.gcn_bn = nn.BatchNorm2d(out_channels)

        self.tcn = nn.Sequential(
            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=(9, 1),
                padding=(4, 0),
                stride=(stride, 1),
            ),
            nn.BatchNorm2d(out_channels),
            nn.Dropout(dropout),
        )

        if in_channels == out_channels and stride == 1:
            self.residual = nn.Identity()
        else:
            self.residual = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=(stride, 1)),
                nn.BatchNorm2d(out_channels),
            )

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (B, C, T, V)
        res = self.residual(x)

        # Spatial graph propagation: (B, C, T, V) x (V, V) -> (B, C, T, V)
        g = torch.einsum("nctv,vw->nctw", x, self.adj)
        g = self.gcn_bn(self.gcn_conv(g))

        # Temporal convolution
        out = self.tcn(g)
        return self.relu(out + res)


class STGCNClassifier(nn.Module):
    def __init__(
        self,
        num_classes: int,
        in_channels: int = 3,
        num_joints: int = NUM_JOINTS,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        adj = build_adjacency_matrix(num_joints=num_joints)
        self.data_bn = nn.BatchNorm1d(in_channels * num_joints)

        self.block1 = SpatialTemporalGraphBlock(in_channels, 64, adj, stride=1, dropout=dropout)
        self.block2 = SpatialTemporalGraphBlock(64, 128, adj, stride=2, dropout=dropout)
        self.block3 = SpatialTemporalGraphBlock(128, 256, adj, stride=2, dropout=dropout)

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (B, C, T, V)
        b, c, t, v = x.shape
        bn_in = x.permute(0, 3, 1, 2).contiguous().view(b, v * c, t)
        bn_out = self.data_bn(bn_in).view(b, v, c, t).permute(0, 2, 3, 1).contiguous()

        h = self.block1(bn_out)
        h = self.block2(h)
        h = self.block3(h)

        feat = self.pool(h).flatten(1)
        return self.fc(feat)


def load_stgcn_model(
    vocab: Sequence[str] = DEFAULT_VOCAB,
    checkpoint_path: Optional[str] = None,
    device: Optional[str] = None,
) -> Tuple[STGCNClassifier, torch.device]:
    target_device = torch.device(
        device
        or ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    model = STGCNClassifier(num_classes=len(vocab)).to(target_device)
    if checkpoint_path and Path(checkpoint_path).is_file():
        state = torch.load(checkpoint_path, map_location=target_device)
        model.load_state_dict(state)
    model.eval()
    return model, target_device


def predict_gloss_tokens(
    keypoints: np.ndarray,
    model: Optional[STGCNClassifier] = None,
    vocab: Sequence[str] = DEFAULT_VOCAB,
    top_k: int = 1,
    device: Optional[torch.device] = None,
) -> List[GlossToken]:
    """
    Runs ST-GCN inference on `(T, 75, 3)` keypoints and returns top-k GlossTokens.
    """
    arr = np.asarray(keypoints, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[0] == 0:
        return [GlossToken(gloss="<OOV>", confidence=0.0)]

    if model is None:
        model, resolved_device = load_stgcn_model(vocab=vocab, device=str(device) if device else None)
    else:
        resolved_device = device or next(model.parameters()).device
        model.eval()

    x = keypoints_to_graph_tensor(arr).to(resolved_device)
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=-1).squeeze(0).detach().cpu()

    k = min(max(1, top_k), len(vocab))
    top_probs, top_indices = torch.topk(probs, k=k)

    tokens: List[GlossToken] = []
    for p, idx in zip(top_probs.tolist(), top_indices.tolist()):
        label = vocab[idx] if 0 <= idx < len(vocab) else "<OOV>"
        tokens.append(GlossToken(gloss=label, confidence=round(float(p), 4)))
    return tokens


if __name__ == "__main__":
    model, dev = load_stgcn_model(vocab=DEFAULT_VOCAB)
    dummy_kp = np.random.randn(30, 75, 3).astype(np.float32)
    preds = predict_gloss_tokens(dummy_kp, model=model, vocab=DEFAULT_VOCAB, top_k=2, device=dev)
    print("Device         :", dev)
    print("Top-2 tokens   :", preds)
