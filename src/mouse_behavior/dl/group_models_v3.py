"""Self-contained Group v3.1 neural backbones, monotonic physics GBDT & fusion models.

Imported lazily only when ``group_backend == "dl_group_v3_1"`` is executed so
environments without working PyTorch DLLs never hit ``torch`` at package import.
"""
from __future__ import annotations

from pathlib import Path
import pickle
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .group_data_v3 import DATASET_BEHAVIOR_NAMES
from .group_features_v3 import EDGE_V3_DIM, HYPER_V3_DIM, NODE_V3_DIM


def _masked_mean(values: Tensor, mask: Tensor, dim: int, keepdim: bool = False) -> Tensor:
    w = mask.to(values.dtype).unsqueeze(-1)
    num = (values * w).sum(dim=dim, keepdim=keepdim)
    den = w.sum(dim=dim, keepdim=keepdim).clamp_min(1.0)
    return num / den


def _masked_max(values: Tensor, mask: Tensor, dim: int) -> Tensor:
    has_any = mask.any(dim=dim)
    filled = values.masked_fill(~mask.unsqueeze(-1), -1e4)
    out = filled.amax(dim=dim)
    return torch.where(has_any.unsqueeze(-1), out, torch.zeros_like(out))


class _MaskedPartialConv1dBlock(nn.Module):
    """Masked depthwise-separable dilated temporal residual block."""

    def __init__(self, dim: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.dilation = dilation
        self.norm = nn.LayerNorm(dim)
        self.dw_conv = nn.Conv1d(
            dim, dim, kernel_size=3, padding=dilation, dilation=dilation, groups=dim, bias=False
        )
        self.pw_in = nn.Linear(dim, dim * 2)
        self.pw_out = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        h = self.norm(x) * mask.unsqueeze(-1)
        h_c = h.transpose(1, 2)
        m_c = mask.unsqueeze(1).to(x.dtype)
        ones_k = torch.ones(1, 1, 3, device=x.device, dtype=x.dtype)
        counts = F.conv1d(m_c, ones_k, padding=self.dilation, dilation=self.dilation)
        conv_out = self.dw_conv(h_c) * (3.0 / counts.clamp_min(1.0))
        conv_out = conv_out.transpose(1, 2)
        a, b = self.pw_in(conv_out).chunk(2, dim=-1)
        gated = a * torch.sigmoid(b)
        out = self.pw_out(self.dropout(gated))
        return (x + out) * mask.unsqueeze(-1)


class _DualDilatedMSTCNStage(nn.Module):
    """MS-TCN++ style multi-dilation temporal stage with masked convolutions."""

    def __init__(
        self,
        in_dim: int,
        hid_dim: int,
        num_classes: int,
        dilations: tuple[int, ...],
        dropout: float,
    ) -> None:
        super().__init__()
        self.proj = nn.Linear(in_dim, hid_dim)
        self.layers = nn.ModuleList([_MaskedPartialConv1dBlock(hid_dim, d, dropout) for d in dilations])
        self.head = nn.Linear(hid_dim, num_classes)

    def forward(self, x: Tensor, time_mask: Tensor) -> tuple[Tensor, Tensor]:
        h = self.proj(x) * time_mask.unsqueeze(-1)
        for layer in self.layers:
            h = layer(h, time_mask)
        logits = self.head(h) * time_mask.unsqueeze(-1)
        return logits, h


class _EdgeBiasedGraphBlock(nn.Module):
    """Permutation-equivariant Graph Transformer block across mice per timestep."""

    def __init__(self, dim: int, edge_dim: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.norm1 = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.edge_bias = nn.Sequential(
            nn.Linear(edge_dim, dim // 2),
            nn.GELU(),
            nn.Linear(dim // 2, num_heads),
        )
        self.edge_gate = nn.Linear(edge_dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, nodes: Tensor, edges: Tensor, valid: Tensor) -> Tensor:
        bsz, k_cnt, t_len, dim = nodes.shape
        x = nodes.permute(0, 2, 1, 3).reshape(bsz * t_len, k_cnt, dim)
        m = valid.permute(0, 2, 1).reshape(bsz * t_len, k_cnt)
        e = edges.permute(0, 3, 1, 2, 4).reshape(bsz * t_len, k_cnt, k_cnt, -1)

        xn = self.norm1(x) * m.unsqueeze(-1)
        q = self.q_proj(xn).reshape(bsz * t_len, k_cnt, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(xn).reshape(bsz * t_len, k_cnt, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(xn).reshape(bsz * t_len, k_cnt, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) * (self.head_dim ** -0.5)
        scores = scores + self.edge_bias(e).permute(0, 3, 1, 2).float()

        allowed = m[:, None, None, :]
        scores = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min)
        attn = torch.softmax(scores, dim=-1) * allowed
        attn = attn / attn.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        attn = self.dropout(attn)

        agg = torch.matmul(attn, v.float()).to(x.dtype)
        agg = agg.transpose(1, 2).reshape(bsz * t_len, k_cnt, dim)

        mean_attn = attn.mean(dim=1)
        edge_msg = (mean_attn.unsqueeze(-1) * torch.tanh(self.edge_gate(e))).sum(dim=2)
        upd = self.out_proj(agg + edge_msg)
        x = (x + self.dropout(upd)) * m.unsqueeze(-1)
        x = (x + self.dropout(self.ffn(self.norm2(x)))) * m.unsqueeze(-1)
        return x.reshape(bsz, t_len, k_cnt, dim).permute(0, 2, 1, 3)


class _ClipAndMemberHeadsV3(nn.Module):
    """Clip-level OvR logits (4 behaviors) with saturated duration bounds + member head."""

    def __init__(self, dim: int, num_behaviors: int = 4, dropout: float = 0.2) -> None:
        super().__init__()
        self.attn_score = nn.Sequential(nn.Linear(dim, dim // 2), nn.GELU(), nn.Linear(dim // 2, 1))
        self.dur_proj = nn.Linear(3, dim // 4)
        clip_in = dim * 5 + dim // 4
        self.clip_mlp = nn.Sequential(
            nn.LayerNorm(clip_in),
            nn.Linear(clip_in, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, num_behaviors),
        )
        self.member_mlp = nn.Sequential(
            nn.LayerNorm(dim * 3),
            nn.Linear(dim * 3, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, 1),
        )

    def forward(
        self,
        h_seq: Tensor,
        node_seq: Tensor,
        time_mask: Tensor,
        node_mask: Tensor,
        mouse_mask: Tensor,
        duration_s: Tensor,
    ) -> tuple[Tensor, Tensor]:
        _, t_len, _ = h_seq.shape
        raw_a = self.attn_score(h_seq).squeeze(-1).float()
        raw_a = raw_a.masked_fill(~time_mask, -1e4)
        a_w = torch.softmax(raw_a, dim=-1) * time_mask
        a_w = (a_w / a_w.sum(dim=-1, keepdim=True).clamp_min(1e-12)).to(h_seq.dtype)
        h_attn = (h_seq * a_w.unsqueeze(-1)).sum(dim=1)
        h_mean = _masked_mean(h_seq, time_mask, dim=1)
        h_max = _masked_max(h_seq, time_mask, dim=1)

        lengths = time_mask.sum(dim=1).clamp_min(1)
        q_lens = (lengths // 4).clamp_min(1)
        t_idx = torch.arange(t_len, device=h_seq.device).unsqueeze(0)
        start_mask = time_mask & (t_idx < q_lens.unsqueeze(1))
        end_mask = time_mask & (t_idx >= (lengths - q_lens).unsqueeze(1))
        h_start = _masked_mean(h_seq, start_mask, dim=1)
        h_end = _masked_mean(h_seq, end_mask, dim=1)
        h_delta = h_end - h_start

        d = duration_s.clamp_min(0.0)
        sat_3 = torch.sigmoid((d - 3.0) / 0.35)
        sat_5 = torch.sigmoid((d - 5.0) / 0.45)
        clip_8 = torch.clamp(d, max=8.0) / 8.0
        dur_feats = torch.stack([sat_3, sat_5, clip_8], dim=-1)
        dur_emb = F.gelu(self.dur_proj(dur_feats))

        clip_feat = torch.cat([h_attn, h_max, h_start, h_end, h_delta, dur_emb], dim=-1)
        clip_ovr_logits = self.clip_mlp(clip_feat)

        node_pool = _masked_mean(node_seq, node_mask, dim=2)
        grp_exp = h_mean.unsqueeze(1).expand_as(node_pool)
        mem_feat = torch.cat([node_pool, grp_exp, node_pool * grp_exp], dim=-1)
        member_logits = self.member_mlp(mem_feat).squeeze(-1) * mouse_mask
        return clip_ovr_logits, member_logits


class SaturatedSTHyperGraphV3(nn.Module):
    """v3 Primary Spatio-Temporal Graph Transformer with OvR behavior heads."""

    def __init__(
        self,
        node_dim: int = NODE_V3_DIM,
        edge_dim: int = EDGE_V3_DIM,
        hyper_dim: int = HYPER_V3_DIM,
        dim: int = 64,
        num_heads: int = 4,
        num_graph_layers: int = 2,
        num_behaviors: int = 4,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.node_dim = node_dim
        self.edge_dim = edge_dim
        self.hyper_dim = hyper_dim
        self.dim = dim
        self.num_behaviors = num_behaviors

        self.node_in = nn.Sequential(nn.Linear(node_dim, dim), nn.LayerNorm(dim), nn.GELU())
        self.node_temporal = nn.ModuleList([_MaskedPartialConv1dBlock(dim, d, dropout) for d in (1, 2, 4)])
        self.graph_layers = nn.ModuleList(
            [_EdgeBiasedGraphBlock(dim, edge_dim, num_heads, dropout) for _ in range(num_graph_layers)]
        )
        self.pool_attn = nn.Linear(dim, 1)
        self.hyper_in = nn.Sequential(nn.Linear(hyper_dim, dim), nn.LayerNorm(dim), nn.GELU())
        self.fuse = nn.Sequential(nn.Linear(dim * 3, dim), nn.LayerNorm(dim), nn.GELU())
        self.stage1 = _DualDilatedMSTCNStage(dim, dim, num_behaviors, (1, 2, 4, 8, 16), dropout)
        self.stage2 = _DualDilatedMSTCNStage(dim + num_behaviors, dim, num_behaviors, (1, 2, 4, 8), dropout)
        self.heads = _ClipAndMemberHeadsV3(dim, num_behaviors=num_behaviors, dropout=dropout)
        self.ssl_head = nn.Linear(dim, hyper_dim)

    def forward(
        self,
        node_feats: Tensor,
        edge_feats: Tensor,
        hyper_feats: Tensor,
        node_mask: Tensor,
        time_mask: Tensor,
        mouse_mask: Tensor,
        duration_s: Tensor,
    ) -> dict[str, Tensor]:
        bsz, k_cnt, t_len, _ = node_feats.shape
        x = self.node_in(node_feats) * node_mask.unsqueeze(-1)
        x_flat = x.reshape(bsz * k_cnt, t_len, self.dim)
        m_flat = node_mask.reshape(bsz * k_cnt, t_len)
        for blk in self.node_temporal:
            x_flat = blk(x_flat, m_flat)
        x = x_flat.reshape(bsz, k_cnt, t_len, self.dim)

        for gl in self.graph_layers:
            x = gl(x, edge_feats, node_mask)

        raw_w = self.pool_attn(x).squeeze(-1).float()
        raw_w = raw_w.masked_fill(~node_mask, -1e4)
        w = torch.softmax(raw_w, dim=1) * node_mask
        w = (w / w.sum(dim=1, keepdim=True).clamp_min(1e-12)).to(x.dtype)
        g_attn = (x * w.unsqueeze(-1)).sum(dim=1)
        g_mean = _masked_mean(x, node_mask, dim=1)
        h_emb = self.hyper_in(hyper_feats) * time_mask.unsqueeze(-1)

        z = self.fuse(torch.cat([g_attn, g_mean, h_emb], dim=-1)) * time_mask.unsqueeze(-1)
        s1_logits, s1_h = self.stage1(z, time_mask)
        s2_in = torch.cat([s1_h, torch.sigmoid(s1_logits)], dim=-1) * time_mask.unsqueeze(-1)
        frame_ovr_logits, s2_h = self.stage2(s2_in, time_mask)

        clip_ovr_logits, member_logits = self.heads(
            s2_h, x, time_mask, node_mask, mouse_mask, duration_s
        )
        ssl_pred = self.ssl_head(s2_h) * time_mask.unsqueeze(-1)
        return {
            "clip_ovr_logits": clip_ovr_logits,
            "frame_ovr_logits": frame_ovr_logits,
            "stage1_frame_ovr_logits": s1_logits,
            "member_logits": member_logits,
            "ssl_pred": ssl_pred,
        }


class SaturatedMSTCNHyperPoolV3(nn.Module):
    """v3 MS-TCN++ Hypergraph Pool backbone with OvR behavior heads."""

    def __init__(
        self,
        node_dim: int = NODE_V3_DIM,
        edge_dim: int = EDGE_V3_DIM,
        hyper_dim: int = HYPER_V3_DIM,
        dim: int = 64,
        num_behaviors: int = 4,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.node_dim = node_dim
        self.edge_dim = edge_dim
        self.hyper_dim = hyper_dim
        self.dim = dim
        self.num_behaviors = num_behaviors

        self.node_mlp = nn.Sequential(nn.Linear(node_dim, dim), nn.LayerNorm(dim), nn.GELU())
        self.edge_mlp = nn.Sequential(nn.Linear(edge_dim, dim // 2), nn.LayerNorm(dim // 2), nn.GELU())
        self.hyper_mlp = nn.Sequential(nn.Linear(hyper_dim, dim), nn.LayerNorm(dim), nn.GELU())
        self.in_proj = nn.Sequential(nn.Linear(dim * 3 + dim // 2, dim), nn.LayerNorm(dim), nn.GELU())
        self.stage1 = _DualDilatedMSTCNStage(dim, dim, num_behaviors, (1, 2, 4, 8, 16), dropout)
        self.stage2 = _DualDilatedMSTCNStage(dim + num_behaviors, dim, num_behaviors, (1, 2, 4, 8, 16), dropout)
        self.heads = _ClipAndMemberHeadsV3(dim, num_behaviors=num_behaviors, dropout=dropout)
        self.ssl_head = nn.Linear(dim, hyper_dim)

    def forward(
        self,
        node_feats: Tensor,
        edge_feats: Tensor,
        hyper_feats: Tensor,
        node_mask: Tensor,
        time_mask: Tensor,
        mouse_mask: Tensor,
        duration_s: Tensor,
    ) -> dict[str, Tensor]:
        n_emb = self.node_mlp(node_feats) * node_mask.unsqueeze(-1)
        n_mean = _masked_mean(n_emb, node_mask, dim=1)
        n_max = _masked_max(n_emb, node_mask, dim=1)

        pair_mask = (node_mask.unsqueeze(2) & node_mask.unsqueeze(1)).flatten(1, 2)
        e_emb = self.edge_mlp(edge_feats).flatten(1, 2)
        e_mean = _masked_mean(e_emb, pair_mask, dim=1)
        h_emb = self.hyper_mlp(hyper_feats) * time_mask.unsqueeze(-1)

        z = self.in_proj(torch.cat([n_mean, n_max, e_mean, h_emb], dim=-1)) * time_mask.unsqueeze(-1)
        s1_logits, s1_h = self.stage1(z, time_mask)
        s2_in = torch.cat([s1_h, torch.sigmoid(s1_logits)], dim=-1) * time_mask.unsqueeze(-1)
        frame_ovr_logits, s2_h = self.stage2(s2_in, time_mask)

        clip_ovr_logits, member_logits = self.heads(
            s2_h, n_emb, time_mask, node_mask, mouse_mask, duration_s
        )
        ssl_pred = self.ssl_head(s2_h) * time_mask.unsqueeze(-1)
        return {
            "clip_ovr_logits": clip_ovr_logits,
            "frame_ovr_logits": frame_ovr_logits,
            "stage1_frame_ovr_logits": s1_logits,
            "member_logits": member_logits,
            "ssl_pred": ssl_pred,
        }


def build_group_v3_model(name: str, **kwargs: Any) -> nn.Module:
    key = str(name).strip().lower()
    if key in ("st_hypergraph_v3", "saturated_st_hypergraph_v3"):
        return SaturatedSTHyperGraphV3(**kwargs)
    if key in ("mstcn_hyperpool_v3", "saturated_mstcn_hyperpool_v3"):
        return SaturatedMSTCNHyperPoolV3(**kwargs)
    raise ValueError(f"Unknown Group v3 model: {name}")


class MonotonicPhysicsGBDTEnsemble:
    """Four OvR HistGradientBoosting experts with per-behavior physical monotonic constraints."""

    def __init__(
        self,
        *,
        max_iter: int = 200,
        learning_rate: float = 0.04,
        max_leaf_nodes: int = 12,
        min_samples_leaf: int = 4,
        l2_regularization: float = 2.5,
        seed: int = 42,
    ) -> None:
        self.max_iter = max_iter
        self.learning_rate = learning_rate
        self.max_leaf_nodes = max_leaf_nodes
        self.min_samples_leaf = min_samples_leaf
        self.l2_regularization = l2_regularization
        self.seed = seed
        self.classifiers: dict[int, Any] = {}

    def predict_ovr_probs(self, x_tab: np.ndarray) -> np.ndarray:
        """Predict independent OvR probabilities [N, 4] for behaviors 1..4."""
        out = np.zeros((x_tab.shape[0], 4), dtype=np.float32)
        bags = getattr(self, "_bag_classifiers", None)
        for idx, cls in enumerate((1, 2, 3, 4)):
            if bags and cls in bags:
                probs = np.mean([c.predict_proba(x_tab)[:, 1] for c in bags[cls]], axis=0)
            else:
                probs = self.classifiers[cls].predict_proba(x_tab)[:, 1]
            out[:, idx] = probs.astype(np.float32)
        return out


class PerBehaviorFusionModel:
    """Combines (STHyperGraphV3, MSTCNHyperPoolV3, MonotonicPhysicsGBDT) per behavior."""

    def __init__(self, fusion_config: dict[str, Any] | None = None) -> None:
        cfg = fusion_config or {}
        per_cls = cfg.get("per_class", {})
        self.weights = np.zeros((4, 3), dtype=np.float32)
        self.temperatures = np.ones(4, dtype=np.float32)
        self.thresholds = np.full(4, 0.50, dtype=np.float32)
        for i, name in enumerate(DATASET_BEHAVIOR_NAMES[1:]):
            entry = per_cls.get(name, {})
            w = entry.get("weights", [0.34, 0.33, 0.33])
            w_arr = np.asarray(w, dtype=np.float32)
            w_arr = w_arr / max(float(w_arr.sum()), 1e-6)
            self.weights[i] = w_arr
            self.temperatures[i] = max(0.2, float(entry.get("temperature", 1.0)))
            self.thresholds[i] = float(entry.get("threshold", 0.50))

    @classmethod
    def from_dict(cls, fusion_config: dict[str, Any]) -> "PerBehaviorFusionModel":
        return cls(fusion_config)

    @staticmethod
    def _apply_binary_temp(probs: np.ndarray, temp: np.ndarray | float) -> np.ndarray:
        p = np.clip(probs.astype(np.float64), 1e-6, 1.0 - 1e-6)
        logits = np.log(p / (1.0 - p)) / temp
        return (1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))).astype(np.float32)

    def fuse_ovr_probs(
        self,
        p_hg: np.ndarray,
        p_mstcn: np.ndarray,
        p_gbdt: np.ndarray,
    ) -> np.ndarray:
        n = p_hg.shape[0]
        fused = np.zeros((n, 4), dtype=np.float32)
        for i in range(4):
            w_hg, w_ms, w_gb = self.weights[i]
            raw = w_hg * p_hg[:, i] + w_ms * p_mstcn[:, i] + w_gb * p_gbdt[:, i]
            fused[:, i] = self._apply_binary_temp(raw, float(self.temperatures[i]))
        return fused

    def decode_5class(self, ovr_probs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        thr = self.thresholds[None, :]
        eligible = ovr_probs >= thr
        eligible_scores = np.where(eligible, ovr_probs, -1.0)
        best_idx = np.argmax(eligible_scores, axis=1)
        preds = np.where(eligible.any(axis=1), best_idx + 1, 0)
        p_none = np.clip(1.0 - np.max(ovr_probs, axis=1), 0.0, 1.0)[:, None]
        probs_5 = np.concatenate([p_none, ovr_probs], axis=1)
        return preds.astype(np.int64), probs_5.astype(np.float32)


class _GroupV3Unpickler(pickle.Unpickler):
    """Redirect legacy ``mouse_behavior.group_models_v3`` pickle references locally."""

    def find_class(self, module: str, name: str) -> Any:
        if module == "mouse_behavior.group_models_v3":
            module = __name__
        return super().find_class(module, name)


def load_gbdt_v3_pickle(path: str | Path) -> MonotonicPhysicsGBDTEnsemble:
    """Load pickled ``MonotonicPhysicsGBDTEnsemble`` with namespace redirection."""
    gpath = Path(path)
    if not gpath.is_file():
        raise FileNotFoundError(f"Group v3.1 GBDT pickle not found: {gpath}")
    with gpath.open("rb") as handle:
        return _GroupV3Unpickler(handle).load()
