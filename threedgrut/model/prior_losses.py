# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


"""Geometry-prior losses (tac-rsr): depth and normal supervision from known geometry or sensor depth.

The priors come per image from ``<image stem>_prior.npz`` (``threedgrut.datasets.dataset_colmap.load_prior``):
inverse camera-z depth in dataset units, a confidence in [0, 1], and, optionally, camera-frame normals with a planar
flag. Both losses are off by default (``loss.use_depth_prior``, ``loss.use_normal_prior``).

The renderers return ``pred_dist``, the opacity-weighted sum of hit distances along each ray, and ``pred_opacity``;
the expected distance is their ratio, and camera z is that distance times the ray direction's z (rays are unit
length in the camera frame).
"""

import torch

EPS_OPACITY = 1e-4
EPS_DEPTH = 1e-6


def rendered_camera_z(pred_dist: torch.Tensor, pred_opacity: torch.Tensor, rays_dir: torch.Tensor) -> torch.Tensor:
    """[B, H, W, 1] expected camera-z depth of the rendered rays (dataset units)."""
    dist = pred_dist / pred_opacity.clamp_min(EPS_OPACITY)
    return dist * rays_dir[..., 2:3]


def depth_prior_loss(
    pred_dist: torch.Tensor,
    pred_opacity: torch.Tensor,
    rays_dir: torch.Tensor,
    prior_inv_depth: torch.Tensor,
    prior_confidence: torch.Tensor,
    min_confidence: float = 0.5,
) -> torch.Tensor:
    """Confidence-weighted L1 on inverse depth where the prior is at least ``min_confidence``, divided by the median
    prior inverse depth of those pixels (so the weight does not depend on the dataset's scale). Zero when no pixel
    qualifies."""
    w = prior_confidence * (prior_confidence >= min_confidence) * (prior_inv_depth > 0)
    if not bool((w > 0).any()):
        return torch.zeros(1, device=pred_dist.device)
    z = rendered_camera_z(pred_dist, pred_opacity, rays_dir)
    inv_pred = 1.0 / z.clamp_min(EPS_DEPTH)
    scale = prior_inv_depth[w > 0].median().clamp_min(EPS_DEPTH)
    return (w * (inv_pred - prior_inv_depth).abs()).sum() / (w.sum() * scale)


def depth_normals(points: torch.Tensor) -> torch.Tensor:
    """[B, H-1, W-1, 3] unit normals of a camera-frame point map [B, H, W, 3] from forward differences, turned to
    face the camera (negative z component for OpenCV axes)."""
    dx = points[:, :-1, 1:, :] - points[:, :-1, :-1, :]
    dy = points[:, 1:, :-1, :] - points[:, :-1, :-1, :]
    n = torch.nn.functional.normalize(torch.cross(dx, dy, dim=-1), dim=-1)
    flip = (n * points[:, :-1, :-1, :]).sum(-1, keepdim=True) > 0
    return torch.where(flip, -n, n)


def normal_prior_loss(
    pred_dist: torch.Tensor,
    pred_opacity: torch.Tensor,
    rays_ori: torch.Tensor,
    rays_dir: torch.Tensor,
    prior_normal: torch.Tensor,
    prior_planar: torch.Tensor,
    prior_confidence: torch.Tensor,
    min_confidence: float = 0.5,
) -> torch.Tensor:
    """Mean of ``1 - |cos|`` between the rendered depth's normals and the prior normals over planar, confident pixels
    whose right and lower neighbours are planar too (no difference across a crease or an edge). Zero when none."""
    ok = (prior_planar > 0.5) & (prior_confidence >= min_confidence)
    ok = ok[:, :-1, :-1] & ok[:, 1:, :-1] & ok[:, :-1, 1:]
    if not bool(ok.any()):
        return torch.zeros(1, device=pred_dist.device)
    dist = pred_dist / pred_opacity.clamp_min(EPS_OPACITY)
    points = rays_ori + rays_dir * dist
    n = depth_normals(points)
    cos = (n * prior_normal[:, :-1, :-1, :]).sum(-1, keepdim=True).abs()
    w = ok.to(cos.dtype)
    return ((1.0 - cos) * w).sum() / w.sum()
