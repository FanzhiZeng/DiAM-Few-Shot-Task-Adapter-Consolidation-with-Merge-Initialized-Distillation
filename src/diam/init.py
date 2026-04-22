"""Initialization methods for the DiAM student adapter.

Two methods are supported:

DARE-TIES (original):
    expert state dicts
        ── dare_drop_rescale (per adapter) ──► preprocessed state dicts
        ── ties_merge ──────────────────────► merged student state dict

MDRE-Merging (v2):
    expert state dicts
        ── magnitude_drop + position_rescale (per adapter) ──► preprocessed
        ── elect_sign ────────────────────────────────────────► sign dict
        ── merge ─────────────────────────────────────────────► merged state dict

Select via the high-level entry points: dare_ties_init / mdre_init.
"""

from __future__ import annotations

import torch


# ── DARE helpers ──────────────────────────────────────────────────────────────

def dare_drop_rescale(
    state_dict: dict[str, torch.Tensor],
    drop_rate: float,
    generator: torch.Generator,
) -> dict[str, torch.Tensor]:
    """Apply DARE drop+rescale to a single adapter state dict.

    Randomly zeros out ``drop_rate`` fraction of each floating-point parameter
    and rescales the remaining values by ``1 / (1 - drop_rate)`` to preserve
    the expected magnitude.

    Args:
        state_dict: Adapter parameters (placeholder-normalised keys).
        drop_rate: Fraction of parameters to drop (e.g. 0.9).
        generator: Seeded RNG shared across adapters for reproducibility.

    Returns:
        Processed state dict with the same keys.
    """
    result: dict[str, torch.Tensor] = {}
    for key, v in state_dict.items():
        if v.dtype.is_floating_point:
            mask = torch.bernoulli(
                torch.full(v.shape, 1.0 - drop_rate), generator=generator
            )
            result[key] = v * mask / (1.0 - drop_rate)
        else:
            result[key] = v.clone()
    return result


# ── TIES helpers ──────────────────────────────────────────────────────────────

def _trim(v: torch.Tensor, density: float) -> torch.Tensor:
    """Zero out all but the top-density fraction of parameters by magnitude."""
    if v.numel() == 0:
        return v.clone()
    threshold = v.abs().flatten().quantile(1.0 - density)
    return v * (v.abs() >= threshold).to(v.dtype)


def ties_merge(
    state_dicts: list[dict[str, torch.Tensor]],
    density: float = 0.2,
) -> dict[str, torch.Tensor]:
    """Merge adapter state dicts via TIES (Trim, Elect Sign & Merge).

    Reference: Yadav et al., "TIES-Merging: Resolving Interference When
    Merging Models", NeurIPS 2023.

    Args:
        state_dicts: List of adapter state dicts (normalised placeholder keys).
        density: Fraction of parameters to keep per adapter (top by magnitude).

    Returns:
        Merged state dict.
    """
    merged: dict[str, torch.Tensor] = {}
    for key in state_dicts[0]:
        v0 = state_dicts[0][key]
        if not v0.dtype.is_floating_point:
            merged[key] = v0.clone()
            continue

        # Step 1: Trim each adapter independently.
        trimmed = torch.stack([_trim(sd[key], density) for sd in state_dicts])  # (M, ...)

        # Step 2: Elect sign — sign of element-wise sum; ties default to +1.
        sign_sum = trimmed.sum(dim=0)
        elected = sign_sum.sign()
        elected = torch.where(elected == 0, torch.ones_like(elected), elected)

        # Step 3: Keep params that agree with elected sign; average over contributors.
        agree = (trimmed.sign() == elected.unsqueeze(0)) & (trimmed != 0)  # (M, ...)
        sum_vals = (trimmed * agree.to(trimmed.dtype)).sum(dim=0)
        count = agree.float().sum(dim=0).clamp(min=1.0)
        merged[key] = sum_vals / count

    return merged


# ── Atomic step functions (shared by DARE-TIES and MDRE) ──────────────────────

def uniform_drop(
    state_dict: dict[str, torch.Tensor],
    drop_rate: float,
    generator: torch.Generator,
) -> dict[str, torch.Tensor]:
    """DARE-style uniform random drop (without rescale).

    Randomly zeros out ``drop_rate`` fraction of each floating-point parameter
    independently. Non-floating-point parameters are passed through unchanged.

    Args:
        state_dict: Single adapter parameter dict.
        drop_rate:  Probability of dropping each parameter element, in [0, 1).
        generator:  PyTorch RNG for reproducibility.

    Returns:
        Dropped parameter dict; zeroed positions have value 0.
    """
    result: dict[str, torch.Tensor] = {}
    for key, v in state_dict.items():
        if v.dtype.is_floating_point:
            mask = torch.bernoulli(
                torch.full(v.shape, 1.0 - drop_rate), generator=generator
            )
            result[key] = v * mask
        else:
            result[key] = v.clone()
    return result


def uniform_rescale(
    state_dict: dict[str, torch.Tensor],
    drop_rate: float,
) -> dict[str, torch.Tensor]:
    """DARE-style uniform rescale.

    Multiplies all floating-point parameters by ``1 / (1 - drop_rate)`` to
    compensate for the expected magnitude change from uniform dropping.

    Args:
        state_dict: Output of uniform_drop.
        drop_rate:  Same drop rate used in uniform_drop.

    Returns:
        Rescaled parameter dict.
    """
    scale = 1.0 / (1.0 - drop_rate)
    result: dict[str, torch.Tensor] = {}
    for key, v in state_dict.items():
        result[key] = v * scale if v.dtype.is_floating_point else v.clone()
    return result


def magnitude_drop(
    state_dict: dict[str, torch.Tensor],
    base_drop_rate: float,
    epsilon: float,
    generator: torch.Generator,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor | None]]:
    """MDRE magnitude-aware drop with row-wise normalisation.

    All floating-point parameters go through magnitude-aware probabilistic
    dropping.  The normalisation granularity is **row-wise**:

    For a 2D parameter matrix each row r is normalised independently:

        ρ_{r,c} = 2 * (|Δ_{r,c}| - a_min^r) / (a_max^r - a_min^r) - 1  ∈ [-1, 1]
        (if a_max^r == a_min^r, ρ_{r,c} = 0, i.e. uniform drop for that row)

        p_{r,c} = clamp(base_drop_rate - epsilon * ρ_{r,c},  0,  1 - 1e-6)

    For 1D parameters (e.g. bias) each element is treated as a single-element
    row; since a_max == a_min for a length-1 row, ρ = 0 and the drop reduces
    to uniform drop at base_drop_rate.

    High-magnitude parameters get lower drop probability; low-magnitude ones
    get higher drop probability.

    Constraints (must be enforced by caller):
        base_drop_rate - epsilon >= 0
        base_drop_rate + epsilon <  1

    Args:
        state_dict:     Single adapter parameter dict.
        base_drop_rate: Base drop probability ΔP.
        epsilon:        Magnitude sensitivity ε.
        generator:      PyTorch RNG for reproducibility.

    Returns:
        (dropped_dict, probs_dict)
        - dropped_dict: Parameter dict after dropping.
        - probs_dict:   Position-dependent drop probabilities (same shape as
                        each floating-point param); None for non-floating params.
    """
    dropped: dict[str, torch.Tensor] = {}
    probs: dict[str, torch.Tensor | None] = {}
    for key, v in state_dict.items():
        if v.dtype.is_floating_point:
            if v.dim() == 2:
                # Row-wise normalisation: each row normalised independently.
                a = v.abs()
                a_min = a.min(dim=1, keepdim=True).values   # (R, 1)
                a_max = a.max(dim=1, keepdim=True).values   # (R, 1)
                valid = a_max > a_min                        # rows with variance
                rho = torch.where(
                    valid,
                    2.0 * (a - a_min) / (a_max - a_min) - 1.0,
                    torch.zeros_like(a),
                )
            else:
                # 1D params: single-element rows → ρ = 0 → uniform drop at p₀.
                rho = torch.zeros_like(v)
            p = (base_drop_rate - epsilon * rho).clamp(0.0, 1.0 - 1e-6)
            mask = torch.bernoulli(1.0 - p, generator=generator)
            dropped[key] = v * mask
            probs[key] = p
        else:
            dropped[key] = v.clone()
            probs[key] = None
    return dropped, probs


def position_rescale(
    dropped_dict: dict[str, torch.Tensor],
    probs_dict: dict[str, torch.Tensor | None],
) -> dict[str, torch.Tensor]:
    """MDRE position-dependent rescale.

    For each retained (non-zero) floating-point position, multiplies by
    ``1 / (1 - p_{r,c})`` to compensate for its individual drop probability.
    Dropped (zero) positions remain zero. Non-floating-point parameters are
    passed through unchanged.

    Args:
        dropped_dict: Output of magnitude_drop.
        probs_dict:   Drop probability tensors from magnitude_drop.

    Returns:
        Rescaled parameter dict.
    """
    result: dict[str, torch.Tensor] = {}
    for key, v in dropped_dict.items():
        p = probs_dict[key]
        if p is not None:
            keep_mask = v != 0
            scale = torch.where(keep_mask, 1.0 / (1.0 - p), torch.zeros_like(v))
            result[key] = v * scale
        else:
            result[key] = v.clone()
    return result


def elect_sign(
    state_dicts: list[dict[str, torch.Tensor]],
) -> dict[str, torch.Tensor]:
    """Elect sign per position via majority vote across M adapters.

    Computes the sign of the element-wise sum across adapters:
        s_{r,c} = sign(Σ_m z_{r,c}^(m))

    where z_{r,c}^(m) is the post-Drop+Rescale value at position (r, c) for
    adapter m.  Tie-breaking: when the sum is exactly 0, s_{r,c} = +1
    (convention, not a redefinition of sign).

    Args:
        state_dicts: M adapter parameter dicts after magnitude_drop + position_rescale.

    Returns:
        sign_dict with +1 / -1 at every floating-point position (no zeros).
    """
    sign_dict: dict[str, torch.Tensor] = {}
    for key in state_dicts[0]:
        v0 = state_dicts[0][key]
        if not v0.dtype.is_floating_point:
            sign_dict[key] = v0.clone()
            continue
        sign_sum = torch.stack([sd[key] for sd in state_dicts]).sum(dim=0)
        elected = sign_sum.sign()
        elected = torch.where(elected == 0, torch.ones_like(elected), elected)
        sign_dict[key] = elected
    return sign_dict


def merge(
    state_dicts: list[dict[str, torch.Tensor]],
    sign_dict: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Aggregate sign-consistent parameters across M adapters.

    For each position (r, c), only adapters whose sign agrees with the elected
    sign and are non-zero contribute to the mean:

        C_{r,c} = {m | sign(z_{r,c}^(m)) = s_{r,c}  and  z_{r,c}^(m) ≠ 0}

        Δ_{r,c}^merge = (1/|C_{r,c}|) * Σ_{m ∈ C_{r,c}} z_{r,c}^(m)
                      = 0  if |C_{r,c}| = 0

    Args:
        state_dicts: M adapter parameter dicts after magnitude_drop + position_rescale.
        sign_dict:   Output of elect_sign.

    Returns:
        Merged parameter dict (student adapter initialisation weights).
    """
    merged: dict[str, torch.Tensor] = {}
    for key in state_dicts[0]:
        v0 = state_dicts[0][key]
        if not v0.dtype.is_floating_point:
            merged[key] = v0.clone()
            continue
        stacked = torch.stack([sd[key] for sd in state_dicts])  # (M, ...)
        elected = sign_dict[key]
        agree = (stacked.sign() == elected.unsqueeze(0)) & (stacked != 0)
        sum_vals = (stacked * agree.to(stacked.dtype)).sum(dim=0)
        count = agree.float().sum(dim=0).clamp(min=1.0)
        merged[key] = sum_vals / count
    return merged


# ── MDRE composite functions ───────────────────────────────────────────────────

def mdre_drop_rescale(
    state_dict: dict[str, torch.Tensor],
    base_drop_rate: float,
    epsilon: float,
    generator: torch.Generator,
) -> dict[str, torch.Tensor]:
    """MDRE magnitude drop + position rescale (single adapter).

    Convenience wrapper:
        dropped, probs = magnitude_drop(state_dict, base_drop_rate, epsilon, generator)
        return position_rescale(dropped, probs)

    Args:
        state_dict:     Single adapter parameter dict.
        base_drop_rate: Base drop probability ΔP.
        epsilon:        Magnitude sensitivity ε.
        generator:      PyTorch RNG.

    Returns:
        Preprocessed parameter dict.
    """
    dropped, probs = magnitude_drop(state_dict, base_drop_rate, epsilon, generator)
    return position_rescale(dropped, probs)


def mdre_init(
    state_dicts: list[dict[str, torch.Tensor]],
    base_drop_rate: float,
    epsilon: float,
    mdre_seed: int,
) -> dict[str, torch.Tensor]:
    """MDRE-Merging initialisation: Magnitude Drop + Position Rescale + Elect + Merge.

    Differences from DARE-TIES:
    - magnitude_drop replaces uniform_drop: high-magnitude params are kept
      with higher probability.
    - position_rescale replaces uniform_rescale: each position is rescaled by
      its own keep probability.
    - No Trim step (equivalent to density=1.0).

    Args:
        state_dicts:    M expert adapter parameter dicts (placeholder-normalised).
        base_drop_rate: Base drop probability ΔP.
        epsilon:        Magnitude sensitivity ε. Must satisfy ΔP ± ε ∈ [0, 1).
        mdre_seed:      Random seed for reproducibility.

    Returns:
        Merged parameter dict for student adapter initialisation.
    """
    if base_drop_rate - epsilon < 0 or base_drop_rate + epsilon >= 1:
        import warnings
        warnings.warn(
            f"MDRE constraint: base_drop_rate ± epsilon should be in [0, 1), "
            f"got ΔP={base_drop_rate}, ε={epsilon} "
            f"(ΔP-ε={base_drop_rate - epsilon:.4f}, ΔP+ε={base_drop_rate + epsilon:.4f}). "
            f"Drop probabilities will be clamped to [0, 1-1e-6].",
            UserWarning,
            stacklevel=2,
        )
    generator = torch.Generator()
    generator.manual_seed(mdre_seed)

    preprocessed = [
        mdre_drop_rescale(sd, base_drop_rate, epsilon, generator)
        for sd in state_dicts
    ]
    signs = elect_sign(preprocessed)
    return merge(preprocessed, signs)


# ── MDRE ablation initialisations ─────────────────────────────────────────────

def mdre_no_magnitude_drop_init(
    state_dicts: list[dict[str, torch.Tensor]],
    base_drop_rate: float,
    mdre_seed: int,
) -> dict[str, torch.Tensor]:
    """MDRE ablation: replace magnitude-aware drop with uniform drop (w/o Magnitude Drop).

    Keeps Rescale + Elect Sign + Merge; replaces magnitude_drop + position_rescale
    with uniform_drop + uniform_rescale at base_drop_rate.  Isolates the contribution
    of magnitude-aware dropping by holding everything else constant.

    Args:
        state_dicts:    M expert adapter parameter dicts.
        base_drop_rate: Uniform drop probability ΔP (used for both drop and rescale).
        mdre_seed:      Random seed.

    Returns:
        Merged parameter dict.
    """
    generator = torch.Generator()
    generator.manual_seed(mdre_seed)
    preprocessed = [
        uniform_rescale(uniform_drop(sd, base_drop_rate, generator), base_drop_rate)
        for sd in state_dicts
    ]
    signs = elect_sign(preprocessed)
    return merge(preprocessed, signs)


def mdre_no_rescale_init(
    state_dicts: list[dict[str, torch.Tensor]],
    base_drop_rate: float,
    epsilon: float,
    mdre_seed: int,
) -> dict[str, torch.Tensor]:
    """MDRE ablation: skip position-dependent rescale (w/o Rescale).

    Keeps Magnitude Drop + Elect Sign + Merge; dropped positions are zeroed
    but surviving positions are NOT rescaled by 1/(1-p_{r,c}).  Isolates the
    contribution of the rescale step.

    Args:
        state_dicts:    M expert adapter parameter dicts.
        base_drop_rate: Base drop probability ΔP.
        epsilon:        Magnitude sensitivity ε.
        mdre_seed:      Random seed.

    Returns:
        Merged parameter dict.
    """
    if base_drop_rate - epsilon < 0 or base_drop_rate + epsilon >= 1:
        raise ValueError(
            f"MDRE constraint violation: need base_drop_rate ± epsilon ∈ [0, 1), "
            f"got ΔP={base_drop_rate}, ε={epsilon}"
        )
    generator = torch.Generator()
    generator.manual_seed(mdre_seed)
    preprocessed = [
        magnitude_drop(sd, base_drop_rate, epsilon, generator)[0]  # [0]=dropped, skip rescale
        for sd in state_dicts
    ]
    signs = elect_sign(preprocessed)
    return merge(preprocessed, signs)


def mdre_no_elect_init(
    state_dicts: list[dict[str, torch.Tensor]],
    base_drop_rate: float,
    epsilon: float,
    mdre_seed: int,
) -> dict[str, torch.Tensor]:
    """MDRE ablation: skip Elect Sign + sign-filtered Merge (w/o Elect Sign).

    Keeps Magnitude Drop + Rescale; merges by plain element-wise mean over all
    adapters (including zero-dropped positions).  Isolates the contribution of
    the sign-election mechanism.

    Args:
        state_dicts:    M expert adapter parameter dicts.
        base_drop_rate: Base drop probability ΔP.
        epsilon:        Magnitude sensitivity ε.
        mdre_seed:      Random seed.

    Returns:
        Merged parameter dict.
    """
    if base_drop_rate - epsilon < 0 or base_drop_rate + epsilon >= 1:
        raise ValueError(
            f"MDRE constraint violation: need base_drop_rate ± epsilon ∈ [0, 1), "
            f"got ΔP={base_drop_rate}, ε={epsilon}"
        )
    generator = torch.Generator()
    generator.manual_seed(mdre_seed)
    preprocessed = [
        mdre_drop_rescale(sd, base_drop_rate, epsilon, generator)
        for sd in state_dicts
    ]
    merged = {}
    for key in preprocessed[0]:
        stacked = torch.stack([sd[key] for sd in preprocessed])
        merged[key] = stacked.mean(dim=0)
    return merged


# ── Public API ────────────────────────────────────────────────────────────────

def dare_init(
    state_dicts: list[dict[str, torch.Tensor]],
    drop_rate: float = 0.9,
    dare_seed: int = 42,
) -> dict[str, torch.Tensor]:
    """DARE-only init: drop+rescale each expert, then simple arithmetic mean.

    Equivalent to dare_ties_init but replaces TIES merge with element-wise mean.
    Used as ablation to isolate the contribution of TIES (Trim+Elect).

    Args:
        state_dicts: Expert adapter state dicts (placeholder-normalised keys).
        drop_rate: DARE drop rate (default 0.9).
        dare_seed: RNG seed for DARE drop masks.

    Returns:
        Merged state dict (arithmetic mean of DARE-processed adapters).
    """
    generator = torch.Generator()
    generator.manual_seed(dare_seed)

    preprocessed = [
        dare_drop_rescale(sd, drop_rate, generator) for sd in state_dicts
    ]
    merged: dict[str, torch.Tensor] = {}
    for key in preprocessed[0]:
        v0 = preprocessed[0][key]
        if v0.dtype.is_floating_point:
            merged[key] = torch.stack([sd[key] for sd in preprocessed]).mean(dim=0)
        else:
            merged[key] = v0.clone()
    return merged


def dare_ties_init(
    state_dicts: list[dict[str, torch.Tensor]],
    drop_rate: float = 0.9,
    dare_seed: int = 42,
    density: float = 0.2,
) -> dict[str, torch.Tensor]:
    """Compute DARE-TIES initialisation for the student adapter.

    Step 1: Apply DARE drop+rescale to each expert adapter (preprocessing only,
    no final averaging).
    Step 2: Feed preprocessed state dicts into TIES merge (trim + elect + merge).

    Args:
        state_dicts: Expert adapter state dicts (placeholder-normalised keys).
        drop_rate: DARE drop rate (default 0.9, matching best DARE baseline).
        dare_seed: RNG seed for DARE drop masks.
        density: TIES density threshold (default 0.2, matching best TIES baseline).

    Returns:
        Merged state dict with placeholder-normalised keys, ready to be loaded
        into the student adapter.
    """
    generator = torch.Generator()
    generator.manual_seed(dare_seed)

    preprocessed = [
        dare_drop_rescale(sd, drop_rate, generator) for sd in state_dicts
    ]
    return ties_merge(preprocessed, density=density)
