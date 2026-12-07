import argparse
import json
import os
import random
import sys
import time
from functools import partial
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from data.fccsp_shared_dataset import FCCSPDataset, compute_dataset_stats
from model.gano_graph import GraphConfig, collate_fn
from model.gano_model import FCCSPOperator, FCCSPComparisonLoss, compute_low_frequency_modes_3d


# ---------------------------------------------------------------------------
# DDP helpers
# ---------------------------------------------------------------------------
def is_main() -> bool:
    return (not dist.is_available()) or (not dist.is_initialized()) or (dist.get_rank() == 0)


def setup_ddp(seed: int) -> torch.device:
    """Initialise DDP when launched with torchrun; fall back to single-GPU/CPU."""
    if "LOCAL_RANK" in os.environ:
        local_rank = int(os.environ["LOCAL_RANK"])
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    elif torch.cuda.is_available():
        device = torch.device("cuda:0")
    else:
        device = torch.device("cpu")
    return device


def teardown_ddp():
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def maybe_broadcast(tensor: torch.Tensor, src: int = 0) -> torch.Tensor:
    if dist.is_available() and dist.is_initialized():
        # NCCL 不支持 CPU 张量广播
        backend_device = torch.device("cuda",
                                      torch.cuda.current_device()) if dist.get_backend() == "nccl" else tensor.device
        tensor = tensor.to(backend_device)
        dist.broadcast(tensor, src=src)
        tensor = tensor.cpu()
    return tensor


def reduce_dict(d: dict, device: torch.device) -> dict:
    """All-reduce a dict of scalar floats across ranks."""
    if not (dist.is_available() and dist.is_initialized()) or dist.get_world_size() == 1:
        return d
    keys = sorted(d)
    t = torch.tensor([d[k] for k in keys], dtype=torch.float64, device=device)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    # 分子和分母均求和, 不能各 rank 算比值后平均
    return {k: float(t[i]) for i, k in enumerate(keys)}


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------
def seed_everything(seed: int):
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def move_batch(batch: dict, device: torch.device) -> dict:
    non_blocking = device.type == "cuda"
    out = {}
    for k, v in batch.items():
        if torch.is_tensor(v):
            out[k] = v.to(device, non_blocking=non_blocking)
        elif isinstance(v, list) and v and torch.is_tensor(v[0]):
            out[k] = [t.to(device, non_blocking=non_blocking) for t in v]
        else:
            out[k] = v
    return out


def output_stat_view(x: torch.Tensor, stat: torch.Tensor) -> torch.Tensor:
    stat = torch.as_tensor(stat, device=x.device, dtype=x.dtype)
    if stat.ndim == 1:
        return stat.view(1, 1, 1, -1)
    if stat.ndim == 2:
        return stat.view(1, 1, stat.shape[0], stat.shape[1])
    raise ValueError("output statistics must be 1-D [C] or 2-D [S,C]")


def denormalize_output(pred, out_mean, out_std, mask, step_mask, stress_log1p) -> torch.Tensor:
    y = pred * output_stat_view(pred, out_std) + output_stat_view(pred, out_mean)
    if stress_log1p:
        y = y.clone()
        y[..., 3] = torch.expm1(y[..., 3]).clamp_min(0.0)
    active = mask.bool().unsqueeze(-1) & step_mask.bool()
    return torch.where(active.unsqueeze(-1), y, torch.zeros_like(y))


def new_acc() -> dict:
    return {k: 0.0 for k in (
        "disp_num", "disp_den", "stress_num", "stress_den", "grad_num", "grad_den"
    )}


def add_acc(acc: dict, stats: dict):
    for k in acc:
        acc[k] += float(stats[k])


def finish_acc(acc: dict, crit: FCCSPComparisonLoss) -> dict:
    disp = acc["disp_num"] / max(acc["disp_den"], 1e-12)
    stress = acc["stress_num"] / max(acc["stress_den"], 1e-12)
    grad = acc["grad_num"] / max(acc["grad_den"], 1e-12) if acc["grad_den"] > 0 else 0.0
    return {
        "loss": crit.lambda_disp * disp + crit.lambda_stress * stress + crit.lambda_grad * grad,
        "disp_loss": disp,
        "stress_loss": stress,
        "grad_loss": grad,
    }


# ---------------------------------------------------------------------------
# DataLoader factory
# ---------------------------------------------------------------------------
def make_loader(ds: FCCSPDataset, batch_size, shuffle, graph_cfg, num_workers,
                seed, split="train", ) -> DataLoader:
    """Build a DataLoader.  Uses DistributedSampler when DDP is active."""
    use_ddp = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1

    if use_ddp:
        sampler = DistributedSampler(ds, shuffle=shuffle, drop_last=False)
        gen = None
        do_shuffle = False
    else:
        sampler = None
        gen = torch.Generator().manual_seed(int(seed))
        do_shuffle = bool(shuffle)

    kwargs = dict(
        dataset=ds,
        batch_size=int(batch_size),
        shuffle=do_shuffle,
        sampler=sampler,
        num_workers=int(num_workers),
        collate_fn=partial(collate_fn, graph_cfg=graph_cfg, split=split,
                           allow_online_build=(graph_cfg.cache_dir is None), ),
        pin_memory=(torch.cuda.is_available()),
        # multiview 时每轮重建 worker，让 set_epoch 进入 worker 副本。
        persistent_workers=(num_workers > 0 and not ds.resample_each_access),
        generator=gen, )
    if num_workers > 0:
        kwargs["prefetch_factor"] = 2
    return DataLoader(**kwargs)


# ---------------------------------------------------------------------------
# Training and evaluation
# ---------------------------------------------------------------------------
def train_epoch(model, loader, opt, crit, device, grad_clip, expected_in_dim) -> dict:
    """
    One training epoch.  The returned loss is a diagnostic (mid-epoch).
    """
    if len(loader) == 0:
        raise ValueError("empty training loader")
    model.train()
    acc = new_acc()
    for batch in loader:
        actual_shape = tuple(batch["feat"].shape)
        if len(actual_shape) != 3 or actual_shape[-1] != expected_in_dim:
            raise ValueError(
                f"collate_fn produced feat shape {actual_shape}; "
                f"model expects [B,N,{expected_in_dim}]. "
                "Check the feature dimensions in gano_graph.py and train_gano.py."
            )
        batch = move_batch(batch, device)
        opt.zero_grad(set_to_none=True)
        pred = model(batch)
        loss, loss_stats = crit(
            pred,
            batch["target"],
            batch["mask"],
            batch["step_mask"],
            batch.get("loss_edge_index"),
            batch.get("loss_edge_distance"),
            batch.get("quad_weights"),
        )
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite training loss")
        loss.backward()
        # FP32 的平方和可能溢出，即使各参数的梯度都是有限数。
        # 以 FP64 求全局范数；若确有 NaN/Inf，则报告参数名并停止更新。
        core_model = model.module if isinstance(model, DDP) else model
        named_grads = [(name, p.grad) for name, p in core_model.named_parameters()
                       if p.grad is not None]
        norm_sq = torch.stack([
            g.detach().to(torch.float64).square().sum() for _, g in named_grads
        ]).sum() if named_grads else loss.new_zeros((), dtype=torch.float64)
        gnorm = torch.sqrt(norm_sq)
        if not bool(torch.isfinite(gnorm)):
            bad = [name for name, g in named_grads
                   if not bool(torch.isfinite(g).all())]
            components = {k: float(loss_stats[k])
                          for k in ("disp_loss", "stress_loss", "grad_loss")}
            raise FloatingPointError(
                f"non-finite gradient: sample_idx={batch['sample_idx'].tolist()}, "
                f"parameters={bad[:12] or '[finite entries; norm overflow]'}, "
                f"loss_components={components}"
            )
        if grad_clip > 0 and named_grads:
            clip_scale = (float(grad_clip) / (gnorm + 1e-6)).clamp(max=1.0)
            for _, g in named_grads:
                g.mul_(clip_scale.to(dtype=g.dtype))
        opt.step()
        add_acc(acc, loss_stats)
    return finish_acc(acc, crit)


@torch.no_grad()
def evaluate(model, loader, crit, device, out_mean, out_std, stress_log1p) -> tuple:
    """Loss and R² in model.eval(), after DDP all-reduce."""
    model.eval()
    acc = new_acc()
    r2_count = r2_sum = r2_sum2 = r2_res = None

    for batch in loader:
        batch = move_batch(batch, device)
        pred = model(batch)
        _, loss_stats = crit(
            pred,
            batch["target"],
            batch["mask"],
            batch["step_mask"],
            batch.get("loss_edge_index"),
            batch.get("loss_edge_distance"),
            batch.get("quad_weights"),
        )
        add_acc(acc, loss_stats)

        pp = denormalize_output(pred, out_mean.to(device), out_std.to(device),
                                batch["mask"], batch["step_mask"], stress_log1p)
        tt = denormalize_output(batch["target"], out_mean.to(device), out_std.to(device),
                                batch["mask"], batch["step_mask"], stress_log1p)
        full = batch["mask"].bool().unsqueeze(-1) & batch["step_mask"].bool()
        mf = full.float().unsqueeze(-1)

        count_sc = mf.sum(dim=(0, 1)).squeeze(-1).double()
        sum_sc = (tt * mf).sum(dim=(0, 1)).double()
        sum2_sc = ((tt ** 2) * mf).sum(dim=(0, 1)).double()
        res_sc = (((pp - tt) ** 2) * mf).sum(dim=(0, 1)).double()

        if r2_count is None:
            r2_count, r2_sum, r2_sum2, r2_res = count_sc, sum_sc, sum2_sc, res_sc
        else:
            r2_count += count_sc
            r2_sum += sum_sc
            r2_sum2 += sum2_sc
            r2_res += res_sc

    # All-reduce numerators across DDP ranks
    acc = reduce_dict(acc, device)
    if r2_count is not None:
        for tensor in (r2_count, r2_sum, r2_sum2, r2_res):
            if dist.is_available() and dist.is_initialized():
                dist.all_reduce(tensor, op=dist.ReduceOp.SUM)

    loss = finish_acc(acc, crit)
    nan_row = {f"r2_c{c}": float("nan") for c in ("ux", "uy", "uz", "svM")}
    if r2_count is None:
        return loss, nan_row

    mean_term = r2_sum ** 2 / r2_count.clamp_min(1.0).unsqueeze(-1)
    ss_tot = r2_sum2 - mean_term
    r2 = 1.0 - r2_res / ss_tot.clamp_min(1e-12)
    valid = (r2_count.unsqueeze(-1) > 0) & (ss_tot > 1e-12)
    r2 = torch.where(valid, r2, torch.full_like(r2, float("nan")))
    return loss, {
        "r2_ux": float(torch.nanmean(r2[:, 0])),
        "r2_uy": float(torch.nanmean(r2[:, 1])),
        "r2_uz": float(torch.nanmean(r2[:, 2])),
        "r2_svM": float(torch.nanmean(r2[:, 3])),
    }


# ---------------------------------------------------------------------------
# Checkpoint
# ---------------------------------------------------------------------------
def save_checkpoint(path: str, payload: dict):
    if not is_main():
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    torch.save(payload, tmp)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description="Multiscale PCNO-GMLS — DDP training for FCCSP")

    # data
    p.add_argument("--train_data", default="F:/PCNO/data/train")
    p.add_argument("--val_data", default="F:/PCNO/data/test")

    # training loop
    p.add_argument("--epochs", type=int, default=500)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num_workers", type=int, default=4)

    # downsampling
    p.add_argument("--n_subsample", type=int, default=500000)
    p.add_argument("--sampling_method", choices=["voxel", "random"], default="voxel")
    p.add_argument("--train_sampling", choices=["fixed", "multiview"], default="fixed")
    p.add_argument("--sampling_views", type=int, default=1)

    # model
    p.add_argument("--hidden_dim", type=int, default=64)
    p.add_argument("--n_layers", type=int, default=4)
    p.add_argument("--n_modes", type=int, default=12)
    p.add_argument("--fc_dim", type=int, default=64)
    p.add_argument("--mode_scale", choices=["fixed", "together", "independent"], default="fixed")
    p.add_argument("--no_geom_features", action="store_true")

    # GMLS graph
    p.add_argument("--scales", type=int, nargs="+", default=[12, 24])
    p.add_argument("--gmls_order", type=int, choices=[1, 2], default=1)
    p.add_argument("--measure_k", type=int, default=12)
    p.add_argument("--diff_density_k", type=int, default=8)
    p.add_argument("--edge_chunk", type=int, default=65536)
    p.add_argument("--edge_loss_chunk", type=int, default=262144)
    p.add_argument("--stencil_chunk", type=int, default=4096)
    p.add_argument("--gmls_regularization", type=float, default=1e-8)
    p.add_argument("--gmls_condition_max", type=float, default=1e10)
    p.add_argument("--gmls_eigenvalue_floor", type=float, default=1e-14)
    p.add_argument("--gmls_repro_atol", type=float, default=1e-6)
    p.add_argument("--neighbor_axis_scale", type=float, nargs=3,
                   default=[1.0, 1.0, 1.0])
    p.add_argument("--rank_policy", choices=["strict", "tangent"], default="tangent")
    p.add_argument("--rank_rtol", type=float, default=1e-8)
    p.add_argument("--aniso_floor", type=float, default=1e-3)
    p.add_argument("--support_inflation", type=float, default=1.5)
    p.add_argument("--store_influence_fp16", action="store_true")
    p.add_argument("--cache_dir", default="./cache")
    p.add_argument("--equal_quadrature", action="store_true")

    # loss
    p.add_argument("--lambda_disp", type=float, default=1.2)
    p.add_argument("--lambda_stress", type=float, default=1.0)
    p.add_argument("--lambda_grad", type=float, default=0.2)
    p.add_argument("--step_weights", type=float, nargs=3, default=[1.2, 1.1, 1.0])
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--loss_weighting", choices=["node", "volume"], default="node")
    p.add_argument("--stress_log1p", action="store_true")

    # output
    p.add_argument("--ckpt_dir", default="./checkpoints")
    p.add_argument("--log_json", default="./training_log.json")

    args = p.parse_args()
    if args.sampling_views < 1 or args.n_subsample < 1:
        p.error("sampling_views and n_subsample must be positive")

    # ---- DDP setup --------------------------------------------------------
    device = setup_ddp(args.seed)
    local_seed = args.seed + (dist.get_rank() if dist.is_available() and dist.is_initialized() else 0)
    seed_everything(local_seed)

    # ---- datasets ---------------------------------------------------------
    common_ds = dict(
        stress_log1p=args.stress_log1p,
        include_geometry_features=not args.no_geom_features,
        sampling_method=args.sampling_method,
        sampling_cache_dir=os.path.join(args.cache_dir, "selections") if args.cache_dir else None,
    )
    multiview = args.train_sampling == "multiview"
    train_set = FCCSPDataset(
        args.train_data, n_subsample=args.n_subsample, training=True,
        deterministic_seed=args.seed,
        resample_each_access=multiview,
        sampling_views=args.sampling_views if multiview else None,
        **common_ds,
    )
    # 训练评估与本轮优化使用同一采样视图；缓存按选点指纹校验。
    train_eval = FCCSPDataset(
        args.train_data, n_subsample=args.n_subsample, training=False,
        deterministic_seed=args.seed,
        resample_each_access=multiview,
        sampling_views=args.sampling_views if multiview else None,
        **common_ds,
    )
    val_set = FCCSPDataset(
        args.val_data, n_subsample=args.n_subsample, training=False,
        deterministic_seed=args.seed, **common_ds,
    )

    # ---- normalizer (computed only on rank 0, then broadcast) -------------
    if is_main():
        stats = compute_dataset_stats(train_set)
        # Flatten to a 1-D tensor for broadcast
        flat = torch.cat([s.reshape(-1).float() for s in stats])
    else:
        # Placeholder: shapes must match rank-0 result
        flat = torch.zeros(6 + 6 + 2 * train_set.n_steps * 4 + 3 + 3, dtype=torch.float32)
    flat = maybe_broadcast(flat, src=0)

    # Unpack
    in_mean = flat[:6]
    in_std = flat[6:12]
    step_ch = train_set.n_steps * 4
    out_mean = flat[12:12 + step_ch].reshape(train_set.n_steps, 4)
    out_std = flat[12 + step_ch:12 + 2 * step_ch].reshape(train_set.n_steps, 4)
    geo_mean = flat[12 + 2 * step_ch:12 + 2 * step_ch + 3]
    geo_std = flat[12 + 2 * step_ch + 3:12 + 2 * step_ch + 6]
    stats = (in_mean, in_std, out_mean, out_std, geo_mean, geo_std)

    for ds in (train_set, train_eval, val_set):
        ds.set_normalizer(*stats)

    # ---- graph config ------------------------------------------------------
    graph_kwargs = dict(
        scales=tuple(args.scales),
        gmls_order=args.gmls_order,
        measure_k=args.measure_k,
        diff_density_k=args.diff_density_k,
        neighbor_axis_scale=tuple(args.neighbor_axis_scale),
        rank_policy=args.rank_policy,
        rank_rtol=args.rank_rtol,
        stencil_chunk=args.stencil_chunk,
        tree_workers=4,
        cache_dir=args.cache_dir,
        equal_quadrature=args.equal_quadrature,
        gmls_regularization=args.gmls_regularization,
        gmls_condition_max=args.gmls_condition_max,
        gmls_eigenvalue_floor=args.gmls_eigenvalue_floor,
        gmls_repro_atol=args.gmls_repro_atol,
        aniso_floor=args.aniso_floor,
        support_inflation=args.support_inflation,
        store_influence_fp16=args.store_influence_fp16,
    )
    train_graph = GraphConfig(**graph_kwargs)
    eval_graph = GraphConfig(**graph_kwargs)

    # ---- data loaders ------------------------------------------------------
    train_loader = make_loader(
        train_set, args.batch_size, True, train_graph, args.num_workers, args.seed, "train"
    )
    train_eval_loader = make_loader(
        train_eval, args.batch_size, False, eval_graph, args.num_workers, args.seed + 1, "train"
    )
    val_loader = make_loader(
        val_set, args.batch_size, False, eval_graph, args.num_workers, args.seed + 2, "test"
    )

    # ---- model -------------------------------------------------------------
    n_scales = len(args.scales)
    modes = torch.from_numpy(
        compute_low_frequency_modes_3d(args.n_modes, lengths=(2.0, 2.0, 2.0))
    ).unsqueeze(-1)
    base_in_dim = 6 if args.no_geom_features else 9
    # collate_fn 逐尺度追加对称投影矩阵的 6 个独立分量 (xx, yy, zz, xy, xz, yz)。
    in_dim = base_in_dim + 6 * n_scales
    raw_model = FCCSPOperator(
        modes=modes,
        in_dim=in_dim,
        hidden_dim=args.hidden_dim,
        n_layers=args.n_layers,
        fc_dim=args.fc_dim,
        n_steps=train_set.n_steps,
        out_channels=4,
        n_scales=n_scales,
        inv_L_scale_hyper=(
            False if args.mode_scale == "fixed" else args.mode_scale, 0.5, 2.0
        ),
        act="gelu",
        edge_chunk=args.edge_chunk,
    ).to(device)

    use_ddp = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
    model = DDP(raw_model, device_ids=[device.index]) if use_ddp else raw_model
    core = raw_model  # unwrapped for checkpoint saving

    crit = FCCSPComparisonLoss(
        args.lambda_disp, args.lambda_stress, args.lambda_grad,
        tuple(args.step_weights), args.beta,
        args.loss_weighting, edge_loss_chunk=args.edge_loss_chunk,
    )
    opt = torch.optim.AdamW(core.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs, 1))

    n_params = sum(p.numel() for p in core.parameters())
    if is_main():
        world = dist.get_world_size() if (dist.is_available() and dist.is_initialized()) else 1
        print(f"Project:PCNO-GMLS | device={device} | world={world} | params={n_params:,}")
        print(f"Scales={args.scales} | gmls_order={args.gmls_order} | n_modes={args.n_modes}")
        print(f"Data: train={len(train_set)} val={len(val_set)} "
              f"n_subsample={args.n_subsample} sampling={args.sampling_method}")
        print(f"in_dim={in_dim} n_steps={train_set.n_steps} n_scales={n_scales}")

    logs, best = [], float("inf")

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()

        # Update epoch for multiview sampling and distributed sampler
        train_set.set_epoch(epoch - 1)
        train_eval.set_epoch(epoch - 1)
        if isinstance(train_loader.sampler, DistributedSampler):
            train_loader.sampler.set_epoch(epoch - 1)

        train_opt = train_epoch(model, train_loader, opt, crit, device, args.grad_clip, in_dim)
        train_loss, _ = evaluate(model, train_eval_loader, crit, device,
                                 out_mean, out_std, args.stress_log1p)
        val_loss, metrics = evaluate(model, val_loader, crit, device,
                                     out_mean, out_std, args.stress_log1p)

        lr = float(opt.param_groups[0]["lr"])
        sched.step()
        sec = time.perf_counter() - t0

        if is_main():
            rec = {
                "epoch": epoch, "lr": lr, "seconds": sec,
                "train_sampling_view": (epoch - 1) % args.sampling_views if multiview else 0,
                "train_opt_diagnostic": train_opt,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "metrics": metrics,
            }
            logs.append(rec)
            os.makedirs(os.path.dirname(os.path.abspath(args.log_json)), exist_ok=True)
            with open(args.log_json, "w", encoding="utf-8") as f:
                json.dump(logs, f, indent=2, allow_nan=True)

            print(
                f"epoch {epoch:04d} | "
                f"train={train_loss['loss']:.6g} | val={val_loss['loss']:.6g} | "
                f"R2 ux={metrics['r2_ux']:.4f} uy={metrics['r2_uy']:.4f} "
                f"uz={metrics['r2_uz']:.4f} svM={metrics['r2_svM']:.4f} | "
                f"time={sec:.1f}s"
            )

            payload = {
                "epoch": epoch,
                "best_val": min(best, val_loss["loss"]),
                "model": core.state_dict(),
                "optimizer": opt.state_dict(),
                "scheduler": sched.state_dict(),
                "normalizer": {
                    "in_mean": in_mean, "in_std": in_std,
                    "out_mean": out_mean, "out_std": out_std,
                    "geo_mean": geo_mean, "geo_std": geo_std,
                },
                "args": vars(args),
            }
            save_checkpoint(os.path.join(args.ckpt_dir, "last.pt"), payload)
            if val_loss["loss"] < best:
                best = val_loss["loss"]
                payload["best_val"] = best
                save_checkpoint(os.path.join(args.ckpt_dir, "best.pt"), payload)

    teardown_ddp()


if __name__ == "__main__":
    main()
