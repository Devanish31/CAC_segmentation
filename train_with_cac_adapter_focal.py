# -*- coding: utf-8 -*-
"""
nnU-Net v2 adapter with:
  - PATCH-LEVEL CAC supervision
  - Focal Loss for class imbalance
  - Positional encoding (xyz coordinates) as additional input channels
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
# 0) Positional Encoding Helper
# -------------------------
def create_positional_encoding_3d(
    batch_size: int,
    spatial_shape: tuple,
    device: torch.device,
    dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """
    Create 3D positional encoding grid with values in [0, 1].
    
    Args:
        batch_size: Number of samples in batch
        spatial_shape: (D, H, W) dimensions
        device: torch device
        dtype: torch dtype
    
    Returns:
        Tensor of shape (B, 3, D, H, W) with normalized x, y, z coordinates
    """
    D, H, W = spatial_shape
    
    # Create 1D coordinate vectors [0, 1, 2, ..., D-1] normalized to [0, 1]
    z_coords = torch.linspace(0, 1, D, device=device, dtype=dtype)
    y_coords = torch.linspace(0, 1, H, device=device, dtype=dtype)
    x_coords = torch.linspace(0, 1, W, device=device, dtype=dtype)
    
    # Create 3D grids via broadcasting
    # z_grid: (D, 1, 1) -> (D, H, W)
    # y_grid: (1, H, 1) -> (D, H, W)
    # x_grid: (1, 1, W) -> (D, H, W)
    z_grid = z_coords.view(D, 1, 1).expand(D, H, W)
    y_grid = y_coords.view(1, H, 1).expand(D, H, W)
    x_grid = x_coords.view(1, 1, W).expand(D, H, W)
    
    # Stack into (3, D, H, W)
    pos_encoding = torch.stack([x_grid, y_grid, z_grid], dim=0)
    
    # Expand to batch: (B, 3, D, H, W)
    pos_encoding = pos_encoding.unsqueeze(0).expand(batch_size, -1, -1, -1, -1)
    
    return pos_encoding


# -------------------------
# 1) Patch-level Agatston computation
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
# 2) ID mapping helpers (kept for compatibility)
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
# 3) CAC CSV loader (kept for reference/validation)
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
# 4) Focal Loss for Extreme Class Imbalance
# -------------------------
class FocalLoss(nn.Module):
    """
    Focal Loss for addressing extreme class imbalance in sparse CAC labels.
    
    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    
    Args:
        alpha: Weighting factor for positive class (0-1). Higher = more weight on rare positives.
        gamma: Focusing parameter. Higher = more focus on hard examples. Typical: 2.0
        ignore_label: Label to ignore in loss computation
    """
    
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, ignore_label: Optional[int] = None):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.ignore_label = ignore_label if ignore_label is not None else -100
        print(f"[FocalLoss] alpha={alpha}, gamma={gamma}, ignore_label={self.ignore_label}")
    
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
            return sum(losses)
        else:
            return self._compute_single_scale(logits, target)
    
    def _compute_single_scale(self, logits, target):
        B, C = logits.shape[:2]
        
        # Flatten spatial dims
        logits_flat = logits.view(B, C, -1).transpose(1, 2)  # (B, N_voxels, C)
        target_flat = target.view(B, -1).long()              # (B, N_voxels)
        
        # Get probabilities
        probs = F.softmax(logits_flat, dim=-1)  # (B, N_voxels, C)
        
        # Standard cross entropy (no reduction yet)
        ce = F.cross_entropy(
            logits_flat.reshape(-1, C),
            target_flat.reshape(-1),
            ignore_index=self.ignore_label,
            reduction='none'
        ).view(B, -1)  # (B, N_voxels)
        
        # Get probability of true class for each voxel
        target_probs = probs.gather(-1, target_flat.unsqueeze(-1)).squeeze(-1)  # (B, N_voxels)
        
        # Focal weight: (1 - p_t)^gamma
        # Hard examples (low p_t) get higher weight
        focal_weight = (1 - target_probs) ** self.gamma
        
        # Class balancing: alpha for positive class, (1-alpha) for background
        alpha_weight = torch.where(
            target_flat > 0,
            torch.tensor(self.alpha, device=logits.device),
            torch.tensor(1 - self.alpha, device=logits.device)
        )
        
        # Combine: focal_weight * alpha_weight * CE
        loss = alpha_weight * focal_weight * ce
        
        # Only compute loss on valid (non-ignored) voxels
        valid_mask = target_flat != self.ignore_label
        
        if valid_mask.sum() == 0:
            return torch.tensor(0.0, device=logits.device)
        
        return loss[valid_mask].mean()


# -------------------------
# 5) CAC head: configurable multiscale pooling from CAC channel logits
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
# 6) Build trainer with POSITIONAL ENCODING + PATCH-BASED CAC + FOCAL LOSS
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
    
    normalization_params = None
    
    # Try multiple locations
    print("[DEBUG] Checking trainer attributes...")
    
    # Option 1: plans_manager.dataset_json
    if hasattr(trainer, 'plans_manager'):
        print(f"[DEBUG] plans_manager exists, type: {type(trainer.plans_manager)}")
        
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

    # ===== Focal Loss Support =====
    use_focal = exp.get("use_focal", False)
    if use_focal:
        from nnunetv2.training.loss.dice import SoftDiceLoss
        from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper
        
        focal_alpha = float(exp.get("focal_alpha", 0.25))
        focal_gamma = float(exp.get("focal_gamma", 2.0))
        
        def make_focal_loss():
            # Dice (unchanged)
            dice_loss = SoftDiceLoss(
                apply_nonlin=torch.nn.Softmax(dim=1),
                batch_dice=trainer.configuration_manager.batch_dice,
                smooth=1e-5,
                do_bg=False,
            )
            
            # Focal Loss for CE component
            focal_loss = FocalLoss(
                alpha=focal_alpha,
                gamma=focal_gamma,
                ignore_label=trainer.label_manager.ignore_label,
            )
            
            # Combine Dice + Focal
            class DicePlusFocal(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.dice = dice_loss
                    self.focal = focal_loss
                
                def forward(self, x, y):
                    return self.dice(x, y) + self.focal(x, y)
            
            base_loss = DicePlusFocal()
            
            # Deep supervision wrapper (if enabled)
            if trainer.enable_deep_supervision:
                deep_supervision_scales = trainer._get_deep_supervision_scales()
                weights = np.array([1 / (2 ** i) for i in range(len(deep_supervision_scales))], dtype=np.float32)
                weights[-1] = 0
                weights = weights / weights.sum()
                return DeepSupervisionWrapper(base_loss, weights)
            
            return base_loss
        
        trainer._build_loss = make_focal_loss
        trainer.loss = make_focal_loss()
    else:
        # Default nnU-Net loss
        trainer.loss = trainer._build_loss()

    # CAC config
    trainer._lambda_cac = float(exp["lambda_cac"])
    trainer._cac_loss_fn = nn.MSELoss(reduction="mean")
    trainer._pool_sizes = exp.get("pool_sizes", [1, 2, 4, 8])
    
    # ✅ Positional encoding config
    trainer._use_positional = exp.get("use_positional", False)
    print(f"[PositionalEncoding] Enabled: {trainer._use_positional}")

    # ✅ Modify network to accept 4 input channels instead of 1
    _orig_build_net = trainer.build_network_architecture

    def build_network_architecture_with_positional(*args, **kwargs):
        net = _orig_build_net(*args, **kwargs)
        
        # Add CAC head
        if not hasattr(net, "cac_head"):
            net.cac_head = CACHeadFromSegLogits(pool_sizes=trainer._pool_sizes)
        
        # ✅ Modify first conv layer to accept 4 channels (CT + xyz)
        if trainer._use_positional:
            # Access the ConvDropoutNormReLU module that contains the conv
            first_module = net.encoder.stages[0][0].convs[0]
            old_conv = first_module.conv
            old_weight = old_conv.weight.data  # (32, 1, 3, 3, 3)
            
            # Create new conv with 4 input channels
            new_conv = nn.Conv3d(
                in_channels=4,  # ✅ Changed from 1 to 4
                out_channels=old_conv.out_channels,
                kernel_size=old_conv.kernel_size,
                stride=old_conv.stride,
                padding=old_conv.padding,
                bias=old_conv.bias is not None
            ).to(old_weight.device)
            
            # Initialize: copy CT channel weights, initialize xyz channels near zero
            with torch.no_grad():
                new_conv.weight[:, 0:1, ...] = old_weight  # CT channel
                new_conv.weight[:, 1:4, ...] = old_weight * 0.01  # xyz channels (small init)
                if old_conv.bias is not None:
                    new_conv.bias.data = old_conv.bias.data
            
            # ✅ CRITICAL: Replace in BOTH locations
            first_module.conv = new_conv
            first_module.all_modules[0] = new_conv  # Also update the Sequential container
            
            print(f"[PositionalEncoding] ✅ Modified first conv: 1→4 input channels")
        
        return net

    trainer.build_network_architecture = build_network_architecture_with_positional

    # Initialize training stats
    if hasattr(trainer, "on_train_start"):
        _orig_on_train_start = trainer.on_train_start

        def on_train_start_with_cac(*args, **kwargs):
            out = _orig_on_train_start(*args, **kwargs)
            trainer._epoch_start_time = time.perf_counter()
            trainer._cac_global_step = 0
            return out

        trainer.on_train_start = on_train_start_with_cac

    # Patch train_step to add positional encoding + compute PATCH-LEVEL CAC
    _orig_train_step = trainer.train_step

    def train_step_with_positional_cac(batch):
        t_total_start = time.perf_counter()
        
        data = batch['data']  # (B, 1, D, H, W) - normalized CT only
        target = batch['target']
        
        # Move to device
        t_h2d_start = time.perf_counter()
        data = data.to(trainer.device, non_blocking=True)
        if isinstance(target, list):
            target = [i.to(trainer.device, non_blocking=True) for i in target]
        else:
            target = target.to(trainer.device, non_blocking=True)
        
        # ✅ ADD POSITIONAL ENCODING
        if trainer._use_positional:
            B, _, D, H, W = data.shape
            pos_encoding = create_positional_encoding_3d(
                batch_size=B,
                spatial_shape=(D, H, W),
                device=trainer.device,
                dtype=data.dtype
            )  # (B, 3, D, H, W) with values in [0, 1]
            
            # Concatenate CT + xyz
            data = torch.cat([data, pos_encoding], dim=1)  # (B, 4, D, H, W)
        
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_h2d_end = time.perf_counter()
        
        trainer.optimizer.zero_grad(set_to_none=True)
        
        # Forward pass
        t_fwd_start = time.perf_counter()
        with autocast(trainer.device.type, enabled=True) if trainer.device.type == 'cuda' else dummy_context():
            output = trainer.network(data)

            # Debug output shapes (first step only)
            if trainer._cac_global_step == 0:
                print(f"\n[SHAPE DEBUG] Input: {data.shape}")
                if isinstance(output, (list, tuple)):
                    print("[SHAPE DEBUG] Deep supervision outputs:")
                    for i, out in enumerate(output):
                        print(f"  Level {i}: {out.shape}")
                else:
                    print(f"[SHAPE DEBUG] Single output: {output.shape}")
                
                if isinstance(target, list):
                    print("[SHAPE DEBUG] Targets:")
                    for i, tgt in enumerate(target):
                        print(f"  Level {i}: {tgt.shape}")
                else:
                    print(f"[SHAPE DEBUG] Target: {target.shape}")

            # Debug training predictions every 100 steps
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
            
            # Segmentation loss (with Focal if enabled)
            seg_loss = trainer.loss(output, target)
            
            # Compute PATCH-LEVEL Agatston scores
            # Note: Use ORIGINAL data (channel 0) without xyz for Agatston
            B = data.shape[0]
            
            # Get target at highest resolution
            if isinstance(target, list):
                target_highres = target[0]
            else:
                target_highres = target
            
            patch_agatston_scores = []
            for b in range(B):
                # Extract CT channel only (channel 0)
                ct_patch = data[b, 0, ...]  # (D, H, W)
                mask_patch = target_highres[b, 0, ...]  # (D, H, W)
                
                # Compute Agatston for this patch
                score = compute_patch_agatston(
                    ct_patch=ct_patch,
                    mask_patch=mask_patch,
                    spacing=trainer._spacing,
                    normalization_params=trainer._normalization_params,
                )

                # Debug first batch/sample only
                if trainer._cac_global_step == 0 and b == 0:
                    print(f"\n[DEBUG] Patch {b}:")
                    print(f"  CT range: [{ct_patch.min().item():.2f}, {ct_patch.max().item():.2f}]")
                    print(f"  Mask sum: {mask_patch.sum().item():.0f} voxels")
                    if trainer._use_positional:
                        print(f"  Positional encoding added: xyz channels in [0, 1]")
                
                # Log-transform
                patch_agatston_scores.append(math.log1p(score))
            
            # CAC head supervision
            cac_gt_patch = torch.tensor(
                patch_agatston_scores, 
                dtype=torch.float32, 
                device=trainer.device
            ).view(-1, 1)
            
            logits = _pick_logits(output)
            cac_pred = trainer.network.cac_head(logits)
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
        
        # Timing logging
        step = getattr(trainer, "_cac_global_step", 0)
        trainer._cac_global_step = step + 1
        if step % 50 == 0:
            print(
                f"[timing] step={step} "
                f"h2d={(t_h2d_end-t_h2d_start)*1000:.1f}ms "
                f"fwd={(t_fwd_end-t_fwd_start)*1000:.1f}ms "
                f"bwd={(t_bwd_end-t_bwd_start)*1000:.1f}ms "
                f"total={(t_total_end-t_total_start)*1000:.1f}ms",
                flush=True
            )

        # Accumulators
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

    trainer.train_step = train_step_with_positional_cac

    # Patch validation_step with positional encoding
    _orig_val_step = trainer.validation_step

    def validation_step_with_positional_cac(batch):
        data = batch["data"].to(trainer.device, non_blocking=True)
        
        # ✅ ADD POSITIONAL ENCODING
        if trainer._use_positional:
            B, _, D, H, W = data.shape
            pos_encoding = create_positional_encoding_3d(
                batch_size=B,
                spatial_shape=(D, H, W),
                device=trainer.device,
                dtype=data.dtype
            )
            data = torch.cat([data, pos_encoding], dim=1)  # (B, 4, D, H, W)
        
        # Update batch data for original validation step
        batch["data"] = data
        out = _orig_val_step(batch)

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
            
            # Compute patch-level Agatston (use channel 0 only)
            B = data.shape[0]
            patch_agatston_scores = []
            for b in range(B):
                ct_patch = data[b, 0, ...]  # Channel 0 = CT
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

    trainer.validation_step = validation_step_with_positional_cac

    # Epoch end summary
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
# 7) MAIN
# -------------------------
def main():
    
    DATASET_ID = "Dataset100_LDCTcropped"  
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

    print(f"[CAC] Note: Using PATCH-BASED Agatston supervision", flush=True)

    experiments = [
        {
            "name": "ldct_focal_positional_1.0",
            "epochs": 1000,
            "lambda_cac": 0.1,
            "fg_oversample": 0.8,
            "pool_sizes": [1, 2, 4],
            
            # Focal Loss
            "use_focal": False,
            "focal_alpha": 0.3,
            "focal_gamma": 1.0,
            
            # ✅ Positional Encoding
            "use_positional": False,
        },
    ]

    for exp in experiments:
        print("\n" + "=" * 90)
        print(f"Starting experiment: {exp['name']}")
        print(f"Dataset: {DATASET_ID}")
        print(f"Pool sizes: {exp.get('pool_sizes', [1, 2, 4])}")
        print(f"Focal Loss: alpha={exp.get('focal_alpha', 0.3)}, gamma={exp.get('focal_gamma', 1.1)}")
        print(f"Positional Encoding: {exp.get('use_positional', False)}")
        print(f"⭐ Using PATCH-BASED Agatston supervision")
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
        
        checkpoint_latest = os.path.join(trainer.output_folder, "checkpoint_latest.pth")
        checkpoint_best   = os.path.join(trainer.output_folder, "checkpoint_best.pth")

        ckpt_to_load = None
        ckpt_name = None

        if os.path.isfile(checkpoint_latest):
            ckpt_to_load = checkpoint_latest
            ckpt_name = "checkpoint_latest.pth"
        elif os.path.isfile(checkpoint_best):
            ckpt_to_load = checkpoint_best
            ckpt_name = "checkpoint_best.pth"

        if ckpt_to_load is not None:
            print(f"[Resume] Found {ckpt_name}, resuming training...", flush=True)
            trainer.load_checkpoint(ckpt_to_load)
            print(f"[Resume] Resumed from epoch {trainer.current_epoch}", flush=True)

            # IMPORTANT: new_total_epochs MUST be > trainer.current_epoch
            new_total_epochs = 4000  # <-- set this appropriately (must exceed current_epoch)
            if new_total_epochs <= trainer.current_epoch:
                raise ValueError(
                    f"new_total_epochs ({new_total_epochs}) must be > current_epoch ({trainer.current_epoch}). "
                    f"Pick something larger, e.g. {trainer.current_epoch + 100}."
                )

            trainer.num_epochs = new_total_epochs
            remaining_epochs = new_total_epochs - trainer.current_epoch

            from torch.optim.lr_scheduler import PolynomialLR
            trainer.lr_scheduler = PolynomialLR(
                trainer.optimizer,
                total_iters=remaining_epochs,
                power=0.9
            )

            current_lr = trainer.optimizer.param_groups[0]["lr"]
            print(f"[Resume] Extended to {new_total_epochs} epochs ({remaining_epochs} remaining)", flush=True)
            print(f"[Resume] Starting LR (from checkpoint optimizer state): {current_lr:.10f}", flush=True)

        else:
            print("[Resume] No checkpoint found, starting from scratch (epoch 0)", flush=True)

        # Run training
        trainer.run_training()
        print(f"Finished {exp['name']} - results in {trainer.output_folder}", flush=True)


if __name__ == "__main__":
    main()