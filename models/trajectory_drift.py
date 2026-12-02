"""Trajectory-drift computation and window calibration utilities for DriftIR.

Implements the predicted-clean trajectory drift score described in Section 3
("Predicted-Clean Trajectory Drift", Eqs. 8-11) of the DriftIR paper.
"""

from pathlib import Path
from typing import List, Optional, Sequence, Set

import numpy as np
import torch


DEFAULT_TRAJECTORY_STATS_PATH = "pretrained_models/confidence_stats.npz"


def parse_trajectory_window(
    trajectory_window: Optional[str], num_timesteps: int
) -> List[int]:
    """Parse a trajectory recording window into valid respaced timestep indices.

    Supported formats:
      - ``"Start:Step"`` (e.g., ``"20:10"`` -> ``[0, 10]`` within ``num_timesteps=20``)
      - ``"Start:End:Step"`` (e.g., ``"20:10:1"``)
      - Comma-separated integers (e.g., ``"10,0"``)

    Args:
        trajectory_window: Window specification string or sequence of step indices.
        num_timesteps: Total number of timesteps in the respaced sampling chain.

    Returns:
        Sorted list of unique valid timestep indices in ``[0, num_timesteps)``.
    """
    if trajectory_window is None or trajectory_window == "":
        return []

    if isinstance(trajectory_window, (list, tuple, set)):
        items = list(trajectory_window)
    else:
        window_str = str(trajectory_window)
        if "," in window_str:
            items = window_str.split(",")
        elif ":" in window_str:
            parts = window_str.split(":")
            nums = [int(p) for p in parts if p != ""]
            if len(nums) == 2:
                start, step = nums
                step = abs(step) if step != 0 else 1
                items = list(range(start, -1, -step))
            elif len(nums) == 3:
                start, end, step = nums
                step = abs(step) if step != 0 else 1
                if start <= end:
                    items = list(range(start, min(end, num_timesteps - 1) + 1, step))
                else:
                    items = list(range(start, max(end, 0) - 1, -step))
            else:
                items = nums
        else:
            items = [window_str]

    steps: List[int] = []
    for item in items:
        try:
            step_int = int(item)
        except ValueError:
            continue
        if 0 <= step_int < num_timesteps:
            steps.append(step_int)

    return sorted(list(set(steps)), reverse=False)


def load_calibration_scales(path: Optional[str]) -> Optional[torch.Tensor]:
    """Load offline channel-wise calibration scales ``sigma_delta`` from an NPZ file.

    Args:
        path: Path to the ``.npz`` calibration statistics file containing ``sigma_delta``.

    Returns:
        Tensor with shape ``[1, C, 1, 1]`` if found, otherwise ``None``.
    """
    if path is None or path == "":
        return None
    path_obj = Path(path)
    if not path_obj.exists():
        print(f"Warning: Trajectory calibration stats file not found: {path}")
        return None

    data = np.load(path_obj)
    if "sigma_delta" not in data:
        return None

    sigma_delta = torch.from_numpy(data["sigma_delta"])
    return sigma_delta.view(1, -1, 1, 1)


class TrajectoryDriftAccumulator:
    """Accumulate channel-normalized energy along the predicted-clean trajectory.

    During reverse diffusion sampling, consecutive predicted-clean estimates
    ``x0_hat^{(t_k)}`` recorded at timesteps ``t_k in W`` are differenced
    (Eq. 9), normalized by per-channel calibration scales ``sigma_delta``
    (Eq. 10), and averaged across transitions to form the trajectory-drift
    score ``s_i`` (Eq. 11).

    Supports token tensors ``[N, C]`` and latent maps ``[B, C, H, W]``.
    """

    def __init__(
        self,
        window_steps: Sequence[int],
        sigma_delta: Optional[torch.Tensor] = None,
        eps: float = 1e-6,
    ):
        self.window_steps: Set[int] = set(int(s) for s in window_steps)
        self.sigma_delta = sigma_delta
        self.eps = eps
        self.reset()

    def reset(self) -> None:
        self.drift_accum: Optional[torch.Tensor] = None
        self.x0_prev: Optional[torch.Tensor] = None
        self.cnt: int = 0

    def update(self, t: int, x_start: torch.Tensor, **kwargs) -> None:
        """Record a predicted-clean estimate if timestep ``t`` is in the window."""
        if t not in self.window_steps:
            return

        ndim = x_start.ndim

        if self.drift_accum is None:
            if ndim == 2:
                num_tokens, _ = x_start.shape
                self.drift_accum = torch.zeros(
                    num_tokens, device=x_start.device, dtype=x_start.dtype
                )
            elif ndim == 4:
                bsz, _, height, width = x_start.shape
                self.drift_accum = torch.zeros(
                    bsz, height, width, device=x_start.device, dtype=x_start.dtype
                )
            else:
                raise ValueError(f"Unsupported x_start shape: {x_start.shape}")

            self.x0_prev = x_start.detach().clone()
            return

        if self.x0_prev is not None:
            delta = x_start - self.x0_prev

            if self.sigma_delta is not None:
                if self.sigma_delta.device != delta.device:
                    self.sigma_delta = self.sigma_delta.to(delta.device)

                sigma_flat = self.sigma_delta.flatten()
                if ndim == 2:
                    denom = sigma_flat.view(1, -1)
                elif ndim == 4:
                    denom = sigma_flat.view(1, -1, 1, 1)

                delta = delta / (denom + self.eps)

            step_drift = (delta ** 2).mean(dim=1)
            self.drift_accum += step_drift
            self.cnt += 1
            self.x0_prev = x_start.detach().clone()

    def finalize(self) -> torch.Tensor:
        """Return the mean channel-normalized trajectory-drift score."""
        if self.drift_accum is None or self.cnt == 0:
            return torch.zeros(1)
        return self.drift_accum / max(self.cnt, 1)
