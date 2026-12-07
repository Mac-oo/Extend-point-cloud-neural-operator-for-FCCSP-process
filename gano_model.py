import math
from typing import Any, Dict, Sequence
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _get_act(name: str):
    name = str(name).lower()
    acts = {"gelu": F.gelu, "tanh": torch.tanh, "relu": F.relu,
            "elu": F.elu, "leaky_relu": F.leaky_relu, "none": None}
    if name not in acts:
        raise ValueError(f"unsupported activation: {name}")
    return acts[name]


def scaled_sigmoid(x: torch.Tensor, min_val: float, max_val: float) -> torch.Tensor:
    return min_val + (max_val - min_val) * torch.sigmoid(x)


def scaled_logit(y: float, min_val: float, max_val: float) -> float:
    if not min_val < y < max_val:
        raise ValueError("initial scale must lie strictly inside [min_val, max_val]")
    return math.log((y - min_val) / (max_val - y))


def compute_low_frequency_modes_3d(n_modes: int, lengths=(2.0, 2.0, 2.0)) -> np.ndarray:
    """Return exactly n_modes nonzero half-spectrum modes, ordered by |k|."""
    n_modes = int(n_modes)
    if n_modes <= 0:
        raise ValueError("n_modes must be positive")
    L = np.asarray(lengths, dtype=np.float64)
    if L.shape != (3,) or np.any(~np.isfinite(L)) or np.any(L <= 0):
        raise ValueError("lengths must contain three finite positive values")

    radius = 1
    candidates = []
    while len(candidates) < n_modes:
        candidates = []
        for kx in range(-radius, radius + 1):
            for ky in range(-radius, radius + 1):
                for kz in range(0, radius + 1):
                    if kz == 0 and (ky < 0 or (ky == 0 and kx <= 0)):
                        continue
                    if kx == ky == kz == 0:
                        continue
                    integer_k = np.array([kx, ky, kz], dtype=np.float64)
                    wave = 2.0 * np.pi * integer_k / L
                    candidates.append((float(np.dot(wave, wave)), kx, ky, kz, wave))
        radius += 1
    candidates.sort(key=lambda t: (t[0], t[3], t[2], t[1]))
    return np.stack([t[-1] for t in candidates[:n_modes]], axis=0).astype(np.float32)


def compute_fourier_bases(nodes: torch.Tensor, modes: torch.Tensor):
    """nodes [B,N,3], modes [M,3,1] -> cos/sin/constant bases."""
    if nodes.ndim != 3 or nodes.shape[-1] != 3:
        raise ValueError("nodes must be [B,N,3]")
    if modes.ndim != 3 or modes.shape[1] != 3:
        raise ValueError("modes must be [M,3,nmeasures]")
    phase = torch.einsum("bxd,kdw->bxkw", nodes, modes)
    bases_c = torch.cos(phase)
    bases_s = torch.sin(phase)
    bases_0 = torch.ones((*phase.shape[:2], 1, phase.shape[-1]),
                         dtype=phase.dtype, device=phase.device)
    return bases_c, bases_s, bases_0


class SpectralConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, modes: torch.Tensor):
        super().__init__()
        nmodes, _, nmeasures = modes.shape
        scale = 1.0 / max(in_channels * out_channels, 1)
        self.weights_c = nn.Parameter(scale * torch.rand(in_channels, out_channels, nmodes, nmeasures))
        self.weights_s = nn.Parameter(scale * torch.rand(in_channels, out_channels, nmodes, nmeasures))
        self.weights_0 = nn.Parameter(scale * torch.rand(in_channels, out_channels, 1, nmeasures))

    def forward(self, x, bases_c, bases_s, bases_0, wbases_c, wbases_s, wbases_0):
        x_c_hat = torch.einsum("bix,bxkw->bikw", x, wbases_c)
        x_s_hat = -torch.einsum("bix,bxkw->bikw", x, wbases_s)
        x_0_hat = torch.einsum("bix,bxkw->bikw", x, wbases_0)
        f_c_hat = (torch.einsum("bikw,iokw->bokw", x_c_hat, self.weights_c)
                   - torch.einsum("bikw,iokw->bokw", x_s_hat, self.weights_s))
        f_s_hat = (torch.einsum("bikw,iokw->bokw", x_s_hat, self.weights_c)
                   + torch.einsum("bikw,iokw->bokw", x_c_hat, self.weights_s))
        f_0_hat = torch.einsum("bikw,iokw->bokw", x_0_hat, self.weights_0)
        return (torch.einsum("bokw,bxkw->box", f_0_hat, bases_0)
                + 2.0 * torch.einsum("bokw,bxkw->box", f_c_hat, bases_c)
                - 2.0 * torch.einsum("bokw,bxkw->box", f_s_hat, bases_s))


class _FixedGMLSGradient(torch.autograd.Function):
    """固定 GMLS 系数的分块前/反向，避免为每层保存 [E,C,3] 消息。"""
    @staticmethod
    def forward(ctx, f, edge_index, weights, edge_chunk):
        B, C, N = f.shape
        ctx.save_for_backward(edge_index, weights)
        ctx.shape = (B, C, N)
        ctx.edge_chunk = edge_chunk
        fn = f.permute(0, 2, 1).reshape(B * N, C)
        out = f.new_zeros((B * N, C, 3))
        for e0 in range(0, edge_index.shape[1], edge_chunk):
            t, s = edge_index[:, e0:e0 + edge_chunk]
            msg = (fn[s] - fn[t]).unsqueeze(-1) * weights[e0:e0 + edge_chunk, None, :]
            out.index_add_(0, t, msg)
        return out.view(B, N, C * 3).permute(0, 2, 1).contiguous()

    @staticmethod
    def backward(ctx, grad_output):
        edge_index, weights = ctx.saved_tensors
        B, C, N = ctx.shape
        go = grad_output.permute(0, 2, 1).contiguous().view(B * N, C, 3)
        gf = go.new_zeros((B * N, C))
        for e0 in range(0, edge_index.shape[1], ctx.edge_chunk):
            t, s = edge_index[:, e0:e0 + ctx.edge_chunk]
            msg = (go[t] * weights[e0:e0 + ctx.edge_chunk, None, :]).sum(-1)
            gf.index_add_(0, s, msg)
            gf.index_add_(0, t, -msg)
        return gf.view(B, N, C).permute(0, 2, 1).contiguous(), None, None, None


def compute_gradient_flat(f,edge_index,edge_gradient_weights,edge_chunk= 65536,) -> torch.Tensor:
    """
    GMLS gradient accumulation for one scale.

    f                   [B, C, N]
    edge_index          [2, E]   (flattened B*N indices)
    edge_gradient_weights [E, 3]
    returns             [B, 3*C, N]
    """
    B, C, N = f.shape
    E = int(edge_index.shape[1])
    if E == 0:
        return f.new_zeros((B, 3 * C, N))

    return _FixedGMLSGradient.apply(f, edge_index, edge_gradient_weights.to(f.dtype), edge_chunk)


class FCCSPOperator(nn.Module):
    """
    Multiscale PCNO: Fourier K + pointwise W + multiscale GMLS D.

    The D branch operates at ``n_scales`` neighbourhood sizes simultaneously.
    Each scale contributes a ``[B, 3*C, N]`` gradient tensor; all scales are
    concatenated to ``[B, n_scales*3*C, N]`` and projected by ``gws`` back to
    ``[B, C, N]``.  This gives the model both fine-scale (bump/BEOL) and
    coarse-scale (package) gradient information in every layer.

    The Fourier K branch is bit-for-bit identical to the original PCNO.
    """
    def __init__(
        self,
        modes: torch.Tensor,
        in_dim: int = 9,
        hidden_dim: int = 48,
        n_layers: int = 4,
        fc_dim: int = 48,
        n_steps: int = 3,
        out_channels: int = 4,
        n_scales: int = 2,
        inv_L_scale_hyper=(False, 0.5, 2.0),
        act: str = "gelu",
        edge_chunk: int = 65536,
    ):
        super().__init__()
        if modes.ndim != 3 or modes.shape[1] != 3 or modes.shape[2] != 1:
            raise ValueError("modes must be [M,3,1]")
        if in_dim <= 0 or hidden_dim <= 0 or n_layers <= 0 or n_steps <= 0 or out_channels <= 0:
            raise ValueError("invalid model dimensions")
        if n_scales < 1:
            raise ValueError("n_scales must be >= 1")
        if not torch.isfinite(modes).all():
            raise ValueError("modes contains NaN or Inf")

        self.register_buffer("modes", modes.float())
        self.n_steps = int(n_steps)
        self.out_channels = int(out_channels)
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.n_layers = int(n_layers)
        self.fc_dim = int(fc_dim)
        self.n_scales = int(n_scales)
        self.edge_chunk = int(edge_chunk)
        if self.edge_chunk <= 0:
            raise ValueError("edge_chunk must be positive")

        C = self.hidden_dim
        self.fc0 = nn.Linear(self.in_dim, C)
        self.sp_convs = nn.ModuleList([SpectralConv(C, C, modes) for _ in range(n_layers)])
        self.ws = nn.ModuleList([nn.Conv1d(C, C, 1) for _ in range(n_layers)])
        # Project n_scales * 3 * C -> C for the multiscale gradient aggregation.
        self.gws = nn.ModuleList(
            [nn.Conv1d(self.n_scales * 3 * C, C, 1) for _ in range(n_layers)]
        )
        self.fc1 = nn.Linear(C, self.fc_dim) if self.fc_dim > 0 else None
        self.fc2 = nn.Linear(self.fc_dim if self.fc_dim > 0 else C,
                              self.n_steps * self.out_channels)
        self.act = _get_act(act)

        mode_scale_kind, scale_min, scale_max = inv_L_scale_hyper
        if scale_min <= 0 or scale_max <= scale_min:
            raise ValueError("invalid inverse length-scale range")
        if mode_scale_kind is True:
            mode_scale_kind = "independent"
        if mode_scale_kind in (False, None, "false", "none"):
            mode_scale_kind = "fixed"
        if mode_scale_kind not in {"fixed", "together", "independent"}:
            raise ValueError("mode-scale mode must be fixed, together, or independent")
        self.train_inv_L_scale = mode_scale_kind
        self.inv_L_scale_min = float(scale_min)
        self.inv_L_scale_max = float(scale_max)
        init_latent = scaled_logit(1.0, self.inv_L_scale_min, self.inv_L_scale_max)
        shape = (1, 1) if mode_scale_kind == "together" else (3, 1)
        self.inv_L_scale_latent = nn.Parameter(
            torch.full(shape, init_latent),
            requires_grad=(mode_scale_kind != "fixed"),
        )

    def effective_mode_scale(self):
        scale = scaled_sigmoid(self.inv_L_scale_latent,
                               self.inv_L_scale_min, self.inv_L_scale_max)
        return scale.expand(3, 1) if scale.shape[0] == 1 else scale

    def forward(self, batch: Dict[str, Any]) -> torch.Tensor:
        required = {"feat", "mask", "nodes", "quad_weights",
                    "edge_index_list", "edge_weight_list"}
        missing = required - set(batch)
        if missing:
            raise KeyError(f"batch is missing {sorted(missing)}")

        feat = batch["feat"]
        mask = batch["mask"].bool()
        nodes = batch["nodes"]
        q = batch["quad_weights"]
        edge_index_list: list = batch["edge_index_list"]
        edge_weight_list: list = batch["edge_weight_list"]

        if len(edge_index_list) != self.n_scales:
            raise ValueError(
                f"expected {self.n_scales} edge_index tensors, "
                f"got {len(edge_index_list)}"
            )

        if feat.ndim != 3 or feat.shape[-1] != self.in_dim:
            raise ValueError(f"feat must be [B,N,{self.in_dim}]")
        if q.shape != mask.shape:
            raise ValueError("quad_weights must be [B,N]")

        qsum = (q * mask.to(q.dtype)).sum(dim=1)
        if bool((qsum <= 0).any()):
            raise ValueError("each sample must have positive quadrature mass")

        modes = self.modes * self.effective_mode_scale().to(self.modes.dtype)
        bases_c, bases_s, bases_0 = compute_fourier_bases(nodes, modes)
        node_weights = q.unsqueeze(-1).to(dtype=nodes.dtype)
        wbases_c = bases_c * node_weights.unsqueeze(2)
        wbases_s = bases_s * node_weights.unsqueeze(2)
        wbases_0 = bases_0 * node_weights.unsqueeze(2)

        x = self.fc0(feat).permute(0, 2, 1)        # [B, C, N]
        mask_c = mask.unsqueeze(1).to(dtype=x.dtype)
        x = x * mask_c

        for i, (speconv, w, gw) in enumerate(zip(self.sp_convs, self.ws, self.gws)):
            x1 = speconv(x, bases_c, bases_s, bases_0, wbases_c, wbases_s, wbases_0)
            x2 = w(x)
            # Multiscale D branch: one gradient per scale, then concatenate.
            grads = [
                compute_gradient_flat(x, edge_index_list[s], edge_weight_list[s],
                                      self.edge_chunk)
                for s in range(self.n_scales)
            ]
            x3 = gw(torch.cat(grads, dim=1))       # [B, n_scales*3*C, N] -> [B, C, N]
            x = (x1 + x2 + x3) * mask_c
            if self.act is not None and i != self.n_layers - 1:
                x = self.act(x) * mask_c

        x = x.permute(0, 2, 1)                     # [B, N, C]
        if self.fc1 is not None:
            x = self.fc1(x)
            if self.act is not None:
                x = self.act(x)
        x = self.fc2(x).view(x.shape[0], x.shape[1], self.n_steps, self.out_channels)
        return x * mask.unsqueeze(-1).unsqueeze(-1).to(dtype=x.dtype)


class FCCSPComparisonLoss(nn.Module):
    """
    Weighted smooth-L1 loss for FCCSP multi-step, multi-channel output.

    Displacement (channels 0-2) and stress (channel 3) carry independent
    weights ``lambda_disp`` and ``lambda_stress``.  Per-step weights allow
    heavier emphasis on later (more thermally loaded) process steps.

    Loss is computed **per active node per step** using ``step_mask``, so
    zero-fill of inactive nodes does not contribute.

    An optional smoothness regulariser on the finest-scale edges penalises
    large displacement gradients between neighbouring nodes.
    """

    def __init__(
        self,
        lambda_disp: float = 1.2,
        lambda_stress: float = 1.0,
        lambda_grad: float = 0.2,
        step_weights: Sequence[float] = (1.0, 1.2, 1.5),
        beta: float = 1.0,
        loss_weighting: str = "node",
        edge_loss_chunk: int = 262144,
    ):
        super().__init__()
        lambdas = (float(lambda_disp), float(lambda_stress), float(lambda_grad))
        if any((not math.isfinite(x) or x < 0) for x in lambdas) or all(x == 0 for x in lambdas):
            raise ValueError("loss coefficients must be finite, non-negative, and not all zero")
        if beta <= 0 or not math.isfinite(float(beta)):
            raise ValueError("beta must be finite and positive")
        if any((not math.isfinite(float(x)) or float(x) < 0) for x in step_weights):
            raise ValueError("step_weights must be finite and non-negative")
        if loss_weighting not in {"node", "volume"}:
            raise ValueError("loss_weighting must be 'node' or 'volume'")
        if int(edge_loss_chunk) <= 0:
            raise ValueError("edge_loss_chunk must be positive")

        self.lambda_disp = float(lambda_disp)
        self.lambda_stress = float(lambda_stress)
        self.lambda_grad = float(lambda_grad)
        self.step_weights = tuple(float(x) for x in step_weights)
        self.beta = float(beta)
        self.loss_weighting = loss_weighting
        self.edge_loss_chunk = int(edge_loss_chunk)

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
        step_mask: torch.Tensor,
        loss_edge_index: torch.Tensor = None,
        loss_edge_distance: torch.Tensor = None,
        quad_weights: torch.Tensor = None,
    ):
        if pred.shape != target.shape or pred.ndim != 4 or pred.shape[-1] != 4:
            raise ValueError("pred/target must be identical [B,N,S,4]")
        if mask.shape != pred.shape[:2] or step_mask.shape != pred.shape[:3]:
            raise ValueError("mask/step_mask shape mismatch")
        if not torch.isfinite(pred).all() or not torch.isfinite(target).all():
            raise FloatingPointError("pred/target contains NaN or Inf")

        active = mask.bool().unsqueeze(-1) & step_mask.bool()  # [B,N,S]
        S = pred.shape[2]
        if len(self.step_weights) < S:
            raise ValueError("insufficient step weights")

        sw = pred.new_tensor(self.step_weights[:S]).view(1, 1, S, 1)
        if self.loss_weighting == "volume":
            if quad_weights is None or quad_weights.shape != mask.shape:
                raise ValueError("quad_weights required for volume loss")
            nw = quad_weights.float().unsqueeze(-1).unsqueeze(-1)
        else:
            nw = pred.new_ones((*mask.shape, 1, 1))
        weight = active.float().unsqueeze(-1) * sw * nw        # [B,N,S,1]

        disp_raw = F.smooth_l1_loss(pred[..., :3].float(), target[..., :3].float(),
                                    reduction="none", beta=self.beta)
        stress_raw = F.smooth_l1_loss(pred[..., 3:4].float(), target[..., 3:4].float(),
                                      reduction="none", beta=self.beta)

        disp_num = (disp_raw * weight).sum()
        disp_den = weight.sum() * 3.0
        stress_num = (stress_raw * weight).sum()
        stress_den = weight.sum()
        disp = disp_num / disp_den.clamp_min(1e-12)
        stress = stress_num / stress_den.clamp_min(1e-12)

        # Gradient smoothness loss on the finest-scale (loss) edges.
        grad_num = pred.new_zeros(())
        grad_den = pred.new_zeros(())
        if self.lambda_grad > 0 and loss_edge_index is not None and loss_edge_index.numel() > 0:
            if loss_edge_index.ndim != 2 or loss_edge_index.shape[0] != 2:
                raise ValueError("loss_edge_index must be [2,E]")
            E = int(loss_edge_index.shape[1])
            if loss_edge_distance is None or loss_edge_distance.shape != (E,):
                raise ValueError("loss_edge_distance must be [E]")
            B, N, _, _ = pred.shape
            ti, si = loss_edge_index.long()
            pf = pred[..., :3].reshape(B * N, S, 3).float()
            tf = target[..., :3].reshape(B * N, S, 3).float()
            mf = mask.reshape(B * N).bool()
            sf = step_mask.reshape(B * N, S).bool()
            step_w = pred.new_tensor(self.step_weights[:S]).view(1, S, 1)
            for e0 in range(0, E, self.edge_loss_chunk):
                e1 = min(e0 + self.edge_loss_chunk, E)
                ti0, si0 = ti[e0:e1], si[e0:e1]
                valid = mf[ti0] & mf[si0]
                if not bool(valid.any()):
                    continue
                loc = valid.nonzero(as_tuple=False).flatten()
                ti1, si1 = ti0[loc], si0[loc]
                dp = (pf[si1] - pf[ti1]) / loss_edge_distance[e0:e1][loc].clamp_min(1e-6).view(-1, 1, 1)
                dt = (tf[si1] - tf[ti1]) / loss_edge_distance[e0:e1][loc].clamp_min(1e-6).view(-1, 1, 1)
                ea = sf[ti1] & sf[si1]
                ew = ea.float().unsqueeze(-1) * step_w
                raw = F.smooth_l1_loss(dp, dt, reduction="none", beta=self.beta)
                grad_num = grad_num + (raw * ew).sum()
                grad_den = grad_den + ew.sum() * 3.0

        grad = grad_num / grad_den.clamp_min(1e-12)

        total = self.lambda_disp * disp + self.lambda_stress * stress + self.lambda_grad * grad
        return total, {
            "loss": total.detach(),
            "disp_loss": disp.detach(),
            "stress_loss": stress.detach(),
            "grad_loss": grad.detach(),
            "disp_num": disp_num.detach(),
            "disp_den": disp_den.detach(),
            "stress_num": stress_num.detach(),
            "stress_den": stress_den.detach(),
            "grad_num": grad_num.detach(),
            "grad_den": grad_den.detach(),
        }
