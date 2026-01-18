# -*- coding: utf-8 -*-
"""
train_with_cac_adapter_minimal.py

One-file nnU-Net v2 adapter with PATCH-LEVEL CAC supervision.

Computes Agatston score on-the-fly for each training patch instead of using
whole-scan scores from CSV. This solves the fundamental mismatch between
patch-based training and scan-level supervision.

Changes from original:
  - Computes patch-level Agatston during training/validation
  - Loads normalization parameters to reverse z-scoring for HU values
  - Uses GT mask + CT patch to compute ground truth CAC score
  - CSV no longer needed for supervision (but kept for reference)
"""

import os
import csv
import math
import time
import pickle
from typing import Dict, Any, Optional, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import autocast
from scipy import ndimage as ndi

from nnunetv2.run.run_training import get_trainer_from_args
from nnunetv2.utilities.helpers import dummy_context


# -------------------------
# 0) Patch-level Agatston computation
# -------------------------
def compute_patch_agatston(
    ct_patch: torch.Tensor,
    mask_patch: torch.Tensor,
    spacing: tuple,
    hu_threshold: float = 130.0,
    min_area_mm2: float = 1.0,
    bins=((130, 199, 1), (200, 299, 2), (300, 399, 3), (400, 1e9, 4)),
    normalization_params: dict = None,
) -> float:
    """
    Compute Agatston score for a single 3D patch.
    
    Args:
        ct_patch: (D, H, W) tensor with CT values (may be normalized)
        mask_patch: (D, H, W) tensor with binary mask
        spacing: (sx, sy, sz) in mm
        normalization_params: dict with 'mean' and 'std' to reverse z-score normalization
    
    Returns:
        Agatston score (float)
    """
    # Move to numpy and reverse normalization
    ct = ct_patch.detach().cpu().numpy().astype(np.float32)
    mask = mask_patch.detach().cpu().numpy().astype(np.float32)
    
    # Reverse nnU-Net normalization to get HU values
    if normalization_params is not None:
        ct = ct * normalization_params['std'] + normalization_params['mean']
    
    sx, sy, sz = spacing
    pixel_area_mm2 = sx * sy
    
    # Connectivity structure (8-connected in 2D)
    structure = np.ones((3, 3), dtype=np.int8)
    
    total_score = 0.0
    
    # Process each slice
    for z in range(ct.shape[0]):
        ct_slice = ct[z, :, :]
        mask_slice = mask[z, :, :]
        
        # Find candidate voxels: in mask AND above HU threshold
        hot = (mask_slice > 0) & (ct_slice >= hu_threshold)
        
        if not np.any(hot):
            continue
        
        # Label connected components
        labeled, n_components = ndi.label(hot, structure=structure)
        
        if n_components == 0:
            continue
        
        # Score each component
        for comp_id in range(1, n_components + 1):
            comp = (labeled == comp_id)
            n_pixels = int(comp.sum())
            
            if n_pixels == 0:
                continue
            
            area_mm2 = n_pixels * pixel_area_mm2
            if area_mm2 < min_area_mm2:
                continue
            
            # Get max HU in this component
            max_hu = float(ct_slice[comp].max())
            
            # Density factor
            density_factor = 0
            for lo, hi, factor in bins:
                if lo <= max_hu <= hi:
                    density_factor = factor
                    break
            
            total_score += area_mm2 * density_factor
    
    return float(total_score)


# -------------------------
# 1) ID mapping helpers (kept for compatibility)
# -------------------------
def to_nnunet_id(x: str) -> str:
    """
    Convert CSV ids like "123" or "000123" or "COCA_000123" -> "COCA_000123".
    """
    x = str(x).strip()
    x = x.replace("COCA_", "")
    num = int(x)  # handles "000123" and "123"
    return f"COCA_{num:06d}"


# -------------------------
# 2) CAC CSV loader (kept for reference/validation)
# -------------------------
def load_cac_csv(
    csv_path: str,
    id_col: str = "filename",
    cac_col: str = "total",
) -> Dict[str, float]:
    """
    Reads a CSV with (id_col, cac_col) and returns mapping (log1p applied).
    NOTE: This is now only used for reference/validation, not for training supervision.
    """
    if not os.path.isfile(csv_path):
        print(f"[WARNING] CAC CSV not found: {csv_path}. Continuing with patch-based supervision only.")
        return {}

    mapping: Dict[str, float] = {}
    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or id_col not in reader.fieldnames or cac_col not in reader.fieldnames:
            print(f"[WARNING] CSV missing required columns. Expected: {id_col}, {cac_col}")
            return {}

        for row in reader:
            k_raw = row.get(id_col, None)
            v_raw = row.get(cac_col, None)
            if k_raw is None or v_raw is None or str(k_raw).strip() == "":
                continue
            try:
                k = to_nnunet_id(k_raw)
                v = float(v_raw)
                mapping[k] = math.log1p(v)
            except Exception:
                continue

    print(f"[CAC] Loaded {len(mapping)} reference CAC entries from CSV (not used for supervision)")
    return mapping


# -------------------------
# 3) Hard Negative Mining CE Loss
# -------------------------
class HardNegativeMiningCE(nn.Module):
    """
    Top-k voxel CE loss for hard negative mining.
    Only backprops through hardest top_k_percent of voxels.
    Focuses training on difficult regions (e.g., vertebra/ribs that look like CAC).
    """
    
    def __init__(self, top_k_percent: float = 0.3, ignore_label: Optional[int] = None):
        super().__init__()
        self.top_k_percent = top_k_percent
        self.ignore_label = ignore_label if ignore_label is not None else -100
        print(f"[HNM-CE] Using top-{top_k_percent*100:.0f}% hardest voxels for CE, ignore_label={self.ignore_label}")
    
    def forward(self, logits, target):
        """
        logits: (B, C, D, H, W) or list (deep supervision)
        target: (B, 1, D, H, W) or list
        """
        if isinstance(logits, (list, tuple)):
            # Deep supervision
            losses = []
            for i, (lg, tg) in enumerate(zip(logits, target)):
                loss = self._compute_single_scale(lg, tg)
                weight = 1.0 / (2 ** i)
                losses.append(weight * loss)
            return sum(losses) / sum([1.0 / (2 ** i) for i in range(len(losses))])
        else:
            return self._compute_single_scale(logits, target)
    
    def _compute_single_scale(self, logits, target):
        B, C = logits.shape[:2]
        
        # Flatten spatial dims
        logits_flat = logits.view(B, C, -1).transpose(1, 2)  # (B, N_voxels, C)
        target_flat = target.view(B, -1).long()    # (B, N_voxels)
        
        # Per-voxel CE (no reduction)
        ce_per_voxel = F.cross_entropy(
            logits_flat.reshape(-1, C),
            target_flat.reshape(-1),
            ignore_index=self.ignore_label,
            reduction='none'
        ).view(B, -1)
        
        # Select top-k hardest per sample
        losses = []
        for b in range(B):
            voxel_losses = ce_per_voxel[b]
            valid_mask = target_flat[b] != self.ignore_label
            
            if valid_mask.sum() == 0:
                continue
            
            valid_losses = voxel_losses[valid_mask]
            k = max(1, int(len(valid_losses) * self.top_k_percent))
            top_k_losses, _ = torch.topk(valid_losses, k, largest=True)
            losses.append(top_k_losses.mean())
        
        return torch.stack(losses).mean() if losses else torch.tensor(0.0, device=logits.device)


# -------------------------
# 4) CAC head: configurable multiscale pooling from CAC channel logits
# -------------------------
class CACHeadFromSegLogits(nn.Module):
    """
    Uses ONLY the highest-res segmentation logits.
    Uses ONLY CAC channel (index 1).
    Pool sizes configurable: e.g. [1, 2, 4, 8] -> 1³ + 2³ + 4³ + 8³ = 585 features.
    """

    def __init__(self, pool_sizes: List[int]):
        super().__init__()
        self.pool_sizes = pool_sizes
        n_features = sum(p ** 3 for p in self.pool_sizes)
        self.fc = nn.Linear(n_features, 1)
        print(f"[CACHead] pool_sizes={pool_sizes}, n_features={n_features}")

    def forward(self, seg_logits: torch.Tensor) -> torch.Tensor:
        # seg_logits: (B, C, D, H, W) in nnU-Net 3D
        cac = seg_logits[:, 1:2, ...]  # (B, 1, D, H, W)
        feats = []
        for p in self.pool_sizes:
            pooled = nn.functional.adaptive_avg_pool3d(cac, p)  # (B,1,p,p,p)
            feats.append(pooled.flatten(1))  # (B, p^3)
        x = torch.cat(feats, dim=1)  # (B, n_features)
        return self.fc(x)  # (B, 1)


def _pick_logits(seg_out: Any) -> torch.Tensor:
    """
    nnU-Net may return Tensor or list/tuple (deep supervision).
    Use highest-res logits for CAC head (index 0).
    """
    if isinstance(seg_out, (list, tuple)):
        return seg_out[0]
    return seg_out


# -------------------------
# 5) Build trainer with PATCH-BASED CAC supervision
# -------------------------
def build_trainer_with_cac(
    dataset_id: str,
    config: str,
    fold: int,
    exp: Dict[str, Any],
    cac_map: Dict[str, float] = None,
):
    trainer = get_trainer_from_args(dataset_id, config, fold)

    # Apply experiment knobs
    trainer.num_epochs = int(exp["epochs"])
    trainer.oversample_foreground_percent = float(exp["fg_oversample"])

    # Load preprocessing parameters for HU reversal
    print("[CAC] Loading normalization parameters...")
    
    # ✅ DEBUG: Find where the stats are
    normalization_params = None
    
    # Try multiple locations
    print("[DEBUG] Checking trainer attributes...")
    
    # Option 1: plans_manager.dataset_json
    if hasattr(trainer, 'plans_manager'):
        print(f"[DEBUG] plans_manager exists, type: {type(trainer.plans_manager)}")
        print(f"[DEBUG] plans_manager attributes: {dir(trainer.plans_manager)}")
        
        if hasattr(trainer.plans_manager, 'dataset_json'):
            print(f"[DEBUG] dataset_json exists!")
            dataset_json = trainer.plans_manager.dataset_json
        elif hasattr(trainer.plans_manager, 'plans'):
            print(f"[DEBUG] plans exists, checking for foreground_intensity_properties...")
            plans = trainer.plans_manager.plans
            if 'foreground_intensity_properties_per_channel' in plans:
                dataset_json = plans
            else:
                print(f"[DEBUG] plans keys: {list(plans.keys())}")
                dataset_json = None
        else:
            dataset_json = None
    else:
        print("[DEBUG] No plans_manager attribute")
        dataset_json = None
    
    # Option 2: Direct from plans
    if dataset_json is None and hasattr(trainer, 'plans'):
        print(f"[DEBUG] Trying trainer.plans directly...")
        if 'foreground_intensity_properties_per_channel' in trainer.plans:
            dataset_json = trainer.plans
    
    # Now extract normalization params
    if dataset_json is not None and 'foreground_intensity_properties_per_channel' in dataset_json:
        stats = dataset_json['foreground_intensity_properties_per_channel']
        if '0' in stats:  # Channel 0 (CT)
            normalization_params = {
                'mean': float(stats['0']['mean']),
                'std': float(stats['0']['std'])
            }
            print(f"[CAC] ✅ Loaded normalization parameters")
            print(f"      mean={normalization_params['mean']:.2f}, std={normalization_params['std']:.2f}")

    if normalization_params is None:
        print("[WARNING] Could not load normalization params. Assuming CT is already in HU.")
        print("          If predictions are bad, check preprocessing!")
        normalization_params = {'mean': 0.0, 'std': 1.0}

    trainer._normalization_params = normalization_params
    
    # Get spacing from configuration
    trainer._spacing = tuple(trainer.configuration_manager.spacing)
    print(f"[CAC] Using spacing: {trainer._spacing} mm")

    # ===== Hard Negative Mining Support =====
    use_hnm = exp.get("use_hnm", False)
    if use_hnm:
        from nnunetv2.training.loss.dice import SoftDiceLoss
        from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper
        
        top_k_percent = float(exp.get("top_k_percent", 0.3))
        
        def make_hnm_loss():
            # Dice (unchanged)
            dice_loss = SoftDiceLoss(
                apply_nonlin=torch.nn.Softmax(dim=1),
                batch_dice=trainer.configuration_manager.batch_dice,
                smooth=1e-5,
                do_bg=False,
            )
            
            # CE with hard negative mining
            ce_loss = HardNegativeMiningCE(
                top_k_percent=top_k_percent,
                ignore_label=trainer.label_manager.ignore_label,
            )
            
            # Combine (equal weights: Dice + CE)
            class DicePlusHNMCE(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.dice = dice_loss
                    self.ce = ce_loss
                
                def forward(self, x, y):
                    return self.dice(x, y) + self.ce(x, y)
            
            base_loss = DicePlusHNMCE()
            
            # Deep supervision wrapper (if enabled)
            if trainer.enable_deep_supervision:
                deep_supervision_scales = trainer._get_deep_supervision_scales()
                weights = np.array([1 / (2 ** i) for i in range(len(deep_supervision_scales))], dtype=np.float32)
                weights[-1] = 0
                weights = weights / weights.sum()
                return DeepSupervisionWrapper(base_loss, weights)
            
            return base_loss
        
        trainer._build_loss = make_hnm_loss
        trainer.loss = make_hnm_loss()
    else:
        # Default nnU-Net loss
        trainer.loss = trainer._build_loss()

    # CAC config
    trainer._lambda_cac = float(exp["lambda_cac"])
    trainer._cac_loss_fn = nn.MSELoss(reduction="mean")
    trainer._pool_sizes = exp.get("pool_sizes", [1, 2, 4, 8])

    # Attach CAC head INSIDE the nnU-Net network BEFORE optimizer is built
    _orig_build_net = trainer.build_network_architecture

    def build_network_architecture_with_cac(*args, **kwargs):
        net = _orig_build_net(*args, **kwargs)
        if not hasattr(net, "cac_head"):
            net.cac_head = CACHeadFromSegLogits(pool_sizes=trainer._pool_sizes)
        return net

    trainer.build_network_architecture = build_network_architecture_with_cac

    # Initialize training stats
    if hasattr(trainer, "on_train_start"):
        _orig_on_train_start = trainer.on_train_start

        def on_train_start_with_cac(*args, **kwargs):
            out = _orig_on_train_start(*args, **kwargs)
            trainer._epoch_start_time = time.perf_counter()
            trainer._cac_global_step = 0
            return out

        trainer.on_train_start = on_train_start_with_cac

    # Patch train_step to compute PATCH-LEVEL CAC
    _orig_train_step = trainer.train_step

    def train_step_with_cac(batch):
        t_total_start = time.perf_counter()
        
        data = batch['data']
        target = batch['target']
        
        # Move to device
        t_h2d_start = time.perf_counter()
        data = data.to(trainer.device, non_blocking=True)
        if isinstance(target, list):
            target = [i.to(trainer.device, non_blocking=True) for i in target]
        else:
            target = target.to(trainer.device, non_blocking=True)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_h2d_end = time.perf_counter()
        
        trainer.optimizer.zero_grad(set_to_none=True)
        
        # Single forward pass - compute BOTH seg and CAC losses
        t_fwd_start = time.perf_counter()
        with autocast(trainer.device.type, enabled=True) if trainer.device.type == 'cuda' else dummy_context():
            output = trainer.network(data)

            # ✅ DEBUG: Check output shapes
            if trainer._cac_global_step == 0:
                if isinstance(output, (list, tuple)):
                    print("\n[SHAPE DEBUG] Deep supervision outputs:")
                    for i, out in enumerate(output):
                        print(f"  Level {i}: {out.shape}")
                else:
                    print(f"\n[SHAPE DEBUG] Single output: {output.shape}")
                
                if isinstance(target, list):
                    print("\n[SHAPE DEBUG] Targets:")
                    for i, tgt in enumerate(target):
                        print(f"  Level {i}: {tgt.shape}")
                else:
                    print(f"\n[SHAPE DEBUG] Target: {target.shape}")

            # ✅ DEBUG: Check training predictions
            if trainer._cac_global_step % 100 == 0:
                logits = _pick_logits(output)
                probs = torch.softmax(logits, dim=1)
                pred = torch.argmax(probs, dim=1)
                
                # Get target
                if isinstance(target, list):
                    gt = target[0][:, 0, ...]
                else:
                    gt = target[:, 0, ...]
                
                pred_pos = (pred > 0).sum().item()
                gt_pos = (gt > 0).sum().item()
                
                print(f"\n[TRAIN DEBUG] step={trainer._cac_global_step}")
                print(f"  GT positive: {gt_pos}, Pred positive: {pred_pos}")
                print(f"  Max CAC prob: {probs[:, 1].max():.4f}")
                
                if pred_pos == 0 and gt_pos > 0:
                    print(f"  🔴 ERROR: Model not predicting ANY foreground!")
            
            # Segmentation loss (with HNM if enabled)
            seg_loss = trainer.loss(output, target)
            
            # ✅ NEW: Compute PATCH-LEVEL Agatston scores
            B = data.shape[0]  # Batch size
            
            # Get target at highest resolution (if deep supervision)
            if isinstance(target, list):
                target_highres = target[0]  # (B, 1, D, H, W)
            else:
                target_highres = target
            
            patch_agatston_scores = []
            for b in range(B):
                # Extract single sample (remove channel dimension)
                ct_patch = data[b, 0, ...]  # (D, H, W)
                mask_patch = target_highres[b, 0, ...]  # (D, H, W)
                
                # Compute Agatston for this patch
                score = compute_patch_agatston(
                    ct_patch=ct_patch,
                    mask_patch=mask_patch,
                    spacing=trainer._spacing,
                    normalization_params=trainer._normalization_params,
                )

                # ✅ ADD DEBUGGING
                if trainer._cac_global_step == 0 and b == 0:  # First batch, first sample
                    print(f"\n[DEBUG] Patch {b}:")
                    print(f"  CT range: [{ct_patch.min().item():.2f}, {ct_patch.max().item():.2f}]")
                    print(f"  Mask sum: {mask_patch.sum().item():.0f} voxels")
                    print(f"  Norm params: {trainer._normalization_params}")
                    print(f"  Spacing: {trainer._spacing}")
                    print(f"  Agatston score: {score:.2f}")
                    
                    # Check what HU values we get after reversal
                    ct_np = ct_patch.detach().cpu().numpy().astype(np.float32)
                    if trainer._normalization_params is not None:
                        ct_hu = ct_np * trainer._normalization_params['std'] + trainer._normalization_params['mean']
                        print(f"  After reversal - HU range: [{ct_hu.min():.2f}, {ct_hu.max():.2f}]")
                        print(f"  Voxels > 130 HU: {(ct_hu > 130).sum()}")
                
                # Log-transform like whole-scan scores
                patch_agatston_scores.append(math.log1p(score))
            
            # Convert to tensor for CAC head supervision
            cac_gt_patch = torch.tensor(
                patch_agatston_scores, 
                dtype=torch.float32, 
                device=trainer.device
            ).view(-1, 1)  # (B, 1)
            
            # CAC head prediction from same forward pass
            logits = _pick_logits(output)
            cac_pred = trainer.network.cac_head(logits)
            
            # CAC loss using PATCH-LEVEL ground truth
            cac_loss = trainer._cac_loss_fn(cac_pred, cac_gt_patch)
            
            # Joint loss
            loss = seg_loss + trainer._lambda_cac * cac_loss
        
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_fwd_end = time.perf_counter()
        
        # Backward with gradient clipping
        t_bwd_start = time.perf_counter()
        if trainer.grad_scaler is not None:
            trainer.grad_scaler.scale(loss).backward()
            trainer.grad_scaler.unscale_(trainer.optimizer)
            torch.nn.utils.clip_grad_norm_(trainer.network.parameters(), 12)
            trainer.grad_scaler.step(trainer.optimizer)
            trainer.grad_scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainer.network.parameters(), 12)
            trainer.optimizer.step()
        
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_bwd_end = time.perf_counter()
        
        t_total_end = time.perf_counter()
        
        # Timing logging every 50 steps
        step = getattr(trainer, "_cac_global_step", 0)
        trainer._cac_global_step = step + 1
        if step % 50 == 0:
            print(
                f"[timing] step={step} "
                f"h2d={(t_h2d_end-t_h2d_start)*1000:.1f}ms "
                f"fwd={(t_fwd_end-t_fwd_start)*1000:.1f}ms "
                f"bwd={(t_bwd_end-t_bwd_start)*1000:.1f}ms "
                f"total={(t_total_end-t_total_start)*1000:.1f}ms "
                f"patch_cac_mean={np.mean(patch_agatston_scores):.2f}",
                flush=True
            )

        # Accumulators for epoch summary
        if not hasattr(trainer, "_epoch_train_stats"):
            trainer._epoch_train_stats = {"n": 0, "seg_sum": 0.0, "cac_sum": 0.0, "joint_sum": 0.0}

        trainer._epoch_train_stats["n"] += 1
        trainer._epoch_train_stats["seg_sum"] += float(seg_loss.detach().cpu().item())
        trainer._epoch_train_stats["cac_sum"] += float(cac_loss.detach().cpu().item())
        trainer._epoch_train_stats["joint_sum"] += float(loss.detach().cpu().item())

        return {
            'loss': float(loss.detach().cpu().item()),
            'seg_loss': float(seg_loss.detach().cpu().item()),
            'cac_loss': float(cac_loss.detach().cpu().item()),
        }

    trainer.train_step = train_step_with_cac

    # Patch validation_step with PATCH-LEVEL CAC
    _orig_val_step = trainer.validation_step

    def validation_step_with_cac(batch):
        out = _orig_val_step(batch)  # preserves tp_hard/fp_hard/fn_hard etc

        data = batch["data"].to(trainer.device, non_blocking=True)
        
        # Get target
        target = batch["target"]
        if isinstance(target, list):
            target_highres = target[0].to(trainer.device, non_blocking=True)
        else:
            target_highres = target.to(trainer.device, non_blocking=True)

        with torch.no_grad():
            seg_out = trainer.network(data)
            logits = _pick_logits(seg_out)
            cac_pred = trainer.network.cac_head(logits)
            
            # ✅ NEW: Compute patch-level Agatston for validation
            B = data.shape[0]
            patch_agatston_scores = []
            for b in range(B):
                ct_patch = data[b, 0, ...]
                mask_patch = target_highres[b, 0, ...]
                
                score = compute_patch_agatston(
                    ct_patch=ct_patch,
                    mask_patch=mask_patch,
                    spacing=trainer._spacing,
                    normalization_params=trainer._normalization_params,
                )
                patch_agatston_scores.append(math.log1p(score))
            
            cac_gt_patch = torch.tensor(
                patch_agatston_scores,
                dtype=torch.float32,
                device=trainer.device
            ).view(-1, 1)
            
            cac_loss = trainer._cac_loss_fn(cac_pred, cac_gt_patch)

        out["cac_loss"] = float(cac_loss.detach().cpu().item())
        
        seg_loss_scalar = out["loss"]
        if torch.is_tensor(seg_loss_scalar):
            seg_loss_scalar = float(seg_loss_scalar.detach().cpu().item())
        else:
            seg_loss_scalar = float(seg_loss_scalar)

        out["loss_with_cac"] = seg_loss_scalar + trainer._lambda_cac * out["cac_loss"]

        # Accumulators
        if not hasattr(trainer, "_epoch_val_stats"):
            trainer._epoch_val_stats = {"n": 0, "seg_sum": 0.0, "cac_sum": 0.0, "joint_sum": 0.0}

        trainer._epoch_val_stats["n"] += 1
        trainer._epoch_val_stats["seg_sum"] += seg_loss_scalar
        trainer._epoch_val_stats["cac_sum"] += out["cac_loss"]
        trainer._epoch_val_stats["joint_sum"] += out["loss_with_cac"]

        return out

    trainer.validation_step = validation_step_with_cac

    # Epoch end summary with CSV export
    if hasattr(trainer, "on_epoch_end"):
        _orig_on_epoch_end = trainer.on_epoch_end

        def on_epoch_end_with_cac(*args, **kwargs):
            t_epoch_end = time.perf_counter()
            out = _orig_on_epoch_end(*args, **kwargs)

            # Print epoch timing
            t_epoch_start = getattr(trainer, "_epoch_start_time", None)
            if t_epoch_start is not None:
                epoch_duration = t_epoch_end - t_epoch_start
                print(f"[timing] Epoch duration: {epoch_duration:.1f}s", flush=True)

            # Reset epoch start time
            trainer._epoch_start_time = time.perf_counter()

            try:
                ep = getattr(trainer, "current_epoch", None)
                if ep is None:
                    ep = getattr(trainer, "epoch", -1)

                tr = getattr(trainer, "_epoch_train_stats", None)
                va = getattr(trainer, "_epoch_val_stats", None)

                # Print to console
                if tr and tr["n"] > 0:
                    n = tr["n"]
                    print(
                        f"[CAC][epoch {ep}] "
                        f"train_seg={tr['seg_sum']/n:.4f} "
                        f"train_cac={tr['cac_sum']/n:.4f} "
                        f"train_joint={tr['joint_sum']/n:.4f}",
                        flush=True
                    )

                if va and va["n"] > 0:
                    n = va["n"]
                    print(
                        f"[CAC][epoch {ep}] "
                        f"val_seg={va['seg_sum']/n:.4f} "
                        f"val_cac={va['cac_sum']/n:.4f} "
                        f"val_joint={va['joint_sum']/n:.4f}",
                        flush=True
                    )

                # CSV export
                csv_path = os.path.join(trainer.output_folder, "cac_epoch_metrics.csv")
                write_header = not os.path.isfile(csv_path)

                with open(csv_path, "a", newline="") as f:
                    writer = csv.writer(f)
                    if write_header:
                        writer.writerow(["epoch", "train_seg", "train_cac", "train_joint",
                                       "val_seg", "val_cac", "val_joint"])

                    train_seg = tr["seg_sum"] / tr["n"] if (tr and tr["n"] > 0) else float('nan')
                    train_cac = tr["cac_sum"] / tr["n"] if (tr and tr["n"] > 0) else float('nan')
                    train_joint = tr["joint_sum"] / tr["n"] if (tr and tr["n"] > 0) else float('nan')
                    val_seg = va["seg_sum"] / va["n"] if (va and va["n"] > 0) else float('nan')
                    val_cac = va["cac_sum"] / va["n"] if (va and va["n"] > 0) else float('nan')
                    val_joint = va["joint_sum"] / va["n"] if (va and va["n"] > 0) else float('nan')

                    writer.writerow([ep, train_seg, train_cac, train_joint,
                                   val_seg, val_cac, val_joint])

                # Reset accumulators
                trainer._epoch_train_stats = {"n": 0, "seg_sum": 0.0, "cac_sum": 0.0, "joint_sum": 0.0}
                trainer._epoch_val_stats = {"n": 0, "seg_sum": 0.0, "cac_sum": 0.0, "joint_sum": 0.0}

            except Exception as e:
                print(f"[CAC] epoch summary failed: {e}", flush=True)

            return out

        trainer.on_epoch_end = on_epoch_end_with_cac

    return trainer


# -------------------------
# 6) MAIN - WITH CHECKPOINT RESUMPTION
# -------------------------
def main():
    
    DATASET_ID = "Dataset100_LDCT200"  
    CONFIG = "3d_fullres"
    FOLD = 0

    CAC_CSV = None  
    CAC_ID_COL = "filename"
    CAC_VAL_COL = "total"

    if CAC_CSV is not None:
        cac_map = load_cac_csv(CAC_CSV, id_col=CAC_ID_COL, cac_col=CAC_VAL_COL)
    else:
        cac_map = {}
        print("[CAC] No CSV provided - using PATCH-BASED supervision only")

    print(f"[CAC] Note: Using PATCH-BASED Agatston supervision (CSV not needed for training)", flush=True)

    experiments = [
        {
            "name": "ldct_0.6_patch_based_hnm",
            "epochs": 1000,  # Original epochs
            "lambda_cac": 0.1,
            "fg_oversample": 0.6,
            "pool_sizes": [1, 2, 4],
            "use_hnm": True,
            "top_k_percent": 0.9,
        },
    ]

    for exp in experiments:
        print("\n" + "=" * 90)
        print(f"Starting experiment: {exp['name']}")
        print(f"Dataset: {DATASET_ID}")
        print(f"Pool sizes: {exp.get('pool_sizes', [1, 2, 4])}")
        print(f"Hard Negative Mining: {exp.get('use_hnm', False)}")
        print(f"⭐ Using PATCH-BASED Agatston supervision")
        if exp.get('use_hnm'):
            print(f"  Top-k: {exp.get('top_k_percent', 0.3)*100:.0f}%")
        print("=" * 90)

        trainer = build_trainer_with_cac(
            dataset_id=DATASET_ID, 
            config=CONFIG,
            fold=FOLD,
            exp=exp,
            cac_map=cac_map,
        )

        trainer.output_folder = os.path.join(trainer.output_folder_base, f"fold_{FOLD}_{exp['name']}")
        os.makedirs(trainer.output_folder, exist_ok=True)

        print(f"[Run] Output folder: {trainer.output_folder}", flush=True)
        print(f"[Run] epochs={trainer.num_epochs}, fg_oversample={trainer.oversample_foreground_percent}, "
              f"lambda_cac={trainer._lambda_cac}, pool_sizes={trainer._pool_sizes}", flush=True)

        checkpoint_latest = os.path.join(trainer.output_folder, "checkpoint_latest.pth")
        checkpoint_best = os.path.join(trainer.output_folder, "checkpoint_best.pth")
        
        # ✅ CHECKPOINT LOADING WITH LR EXTENSION
        if os.path.isfile(checkpoint_latest):
            print(f"[Resume] Found checkpoint_latest.pth, resuming training...", flush=True)
            trainer.load_checkpoint(checkpoint_latest)
            print(f"[Resume] Resumed from epoch {trainer.current_epoch}", flush=True)
            
            # ✅ FIX: Calculate remaining epochs
            new_total_epochs = 1000
            trainer.num_epochs = new_total_epochs
            remaining_epochs = new_total_epochs - trainer.current_epoch
            
            # Rebuild scheduler for REMAINING epochs only
            from torch.optim.lr_scheduler import PolynomialLR
            trainer.lr_scheduler = PolynomialLR(
                trainer.optimizer,
                total_iters=remaining_epochs,  # ✅ Use remaining, not total!
                power=0.9
            )
            
            current_lr = trainer.optimizer.param_groups[0]['lr']
            print(f"[Resume] Extended to {new_total_epochs} epochs ({remaining_epochs} remaining)", flush=True)
            print(f"[Resume] Current LR: {current_lr:.6f}", flush=True)
            
        elif os.path.isfile(checkpoint_best):
            print(f"[Resume] Found checkpoint_best.pth (no latest), resuming from best...", flush=True)
            trainer.load_checkpoint(checkpoint_best)
            print(f"[Resume] Resumed from epoch {trainer.current_epoch}", flush=True)
            
            # ✅ SAME EXTENSION CODE FOR BEST CHECKPOINT
            new_total_epochs = 1000
            trainer.num_epochs = new_total_epochs
            
            from torch.optim.lr_scheduler import PolynomialLR
            trainer.lr_scheduler = PolynomialLR(
                trainer.optimizer,
                total_iters=new_total_epochs,
                power=0.9
            )
            
            for _ in range(trainer.current_epoch):
                trainer.lr_scheduler.step()
            
            current_lr = trainer.optimizer.param_groups[0]['lr']
            print(f"[Resume] Extended training to {new_total_epochs} epochs, current LR: {current_lr:.6f}", flush=True)
            
        else:
            print(f"[Resume] No checkpoint found, starting from scratch (epoch 0)", flush=True)

        trainer.run_training()
        print(f"Finished {exp['name']} - results in {trainer.output_folder}", flush=True)


if __name__ == "__main__":
    main()