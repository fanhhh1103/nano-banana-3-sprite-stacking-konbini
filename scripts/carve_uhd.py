#!/usr/bin/env python3
"""Crisp Pixel-Art Zero-Discontinuity Sprite-Stacking Sculptor for B31 (v3).

Fixes the final two art-direction goals:
  1. True Chibi Figurine Body Silhouette (ZERO snowman / matryoshka bloat!):
     - Separates the torso/waist band (z = 16%..55%) into a dainty pinched body+skirt core
       (with protruding front prop: rice bowl / Clawd crab / banana) PLUS a curved rear-draping
       hair curtain instead of inflating one giant full-width egg across front-to-back!
     - Calibrates true 1:1 chibi proportions (no 11% vertical squish) with a crisp neck pinch
       between the big cute round head and slender shoulders.
     - Sculpted thin 3D cat ears on Hakimi + crisp legs/shoes separation.
  2. Restores Authentic Crisp Pixel-Art Soul (zero blurry photo/clay look!):
     - Uses crisp edge-preserving downsampling + gentle color-palette quantization (44 colors)
       so eyes, highlights, hair strands, lace, and ribbons stay razor-crisp pixel art.
     - Still carves at 200-208 continuous SDF slices (~1.1M+ voxels per figurine, rendered with 2x
       GPU sub-stepping = 400 effective sub-layers) -> ZERO horizontal 断层!
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image

UPSTREAM_SCRIPTS = Path(__file__).resolve().parents[3] / "通用底座/sprite-stacking/skills/sprite-stacking/scripts"
sys.path.insert(0, str(UPSTREAM_SCRIPTS))
import views_to_slices as vs  # noqa: E402


def _gauss_kernel1d(sigma: float) -> np.ndarray:
    r = max(1, int(math.ceil(sigma * 2.5)))
    x = np.arange(-r, r + 1, dtype=np.float32)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def gaussian_blur3d(vol: np.ndarray, sigma_z: float, sigma_xy: float) -> np.ndarray:
    out = vol.astype(np.float32, copy=True)

    def convolve_axis(arr: np.ndarray, k: np.ndarray, axis: int) -> np.ndarray:
        r = len(k) // 2
        pad_width = [(0, 0)] * 3
        pad_width[axis] = (r, r)
        p = np.pad(arr, pad_width, mode="constant", constant_values=0.0)
        res = np.zeros_like(arr, dtype=np.float32)
        for i, w in enumerate(k):
            sl = [slice(None)] * 3
            sl[axis] = slice(i, i + arr.shape[axis])
            res += p[tuple(sl)] * w
        return res

    if sigma_z > 0.1:
        out = convolve_axis(out, _gauss_kernel1d(sigma_z), axis=0)
    if sigma_xy > 0.1:
        kxy = _gauss_kernel1d(sigma_xy)
        out = convolve_axis(out, kxy, axis=1)
        out = convolve_axis(out, kxy, axis=2)
    return out


def compute_smooth_normals(occ_f: np.ndarray, sigma_z: float = 2.0, sigma_xy: float = 1.8) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sm = gaussian_blur3d(occ_f, sigma_z=sigma_z, sigma_xy=sigma_xy)
    p = np.pad(sm, 1, mode="constant", constant_values=0.0)
    nz = p[:-2, 1:-1, 1:-1] - p[2:, 1:-1, 1:-1]
    ny = p[1:-1, :-2, 1:-1] - p[1:-1, 2:, 1:-1]
    nx = p[1:-1, 1:-1, :-2] - p[1:-1, 1:-1, 2:]
    mag = np.sqrt(nx * nx + ny * ny + nz * nz)
    zero = mag < 1e-5
    nz = np.where(zero, 1.0, nz)
    mag = np.where(zero, 1.0, mag)
    return nx / mag, ny / mag, nz / mag


def _runs_1d(mask: np.ndarray) -> list[tuple[int, int]]:
    idx = np.nonzero(mask)[0]
    if len(idx) == 0:
        return []
    breaks = np.nonzero(np.diff(idx) > 1)[0]
    starts = np.concatenate(([0], breaks + 1))
    ends = np.concatenate((breaks, [len(idx) - 1]))
    return [(int(idx[s]), int(idx[e])) for s, e in zip(starts, ends)]


def _merge_tiny_gaps(m: np.ndarray, max_gap: int) -> np.ndarray:
    runs = _runs_1d(m)
    if len(runs) <= 1:
        return m
    out_m = m.copy()
    for (_, e0), (s1, _) in zip(runs[:-1], runs[1:]):
        if s1 - e0 - 1 <= max_gap:
            out_m[e0 : s1 + 1] = True
    return out_m


def _dilate2d(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    out = mask.copy()
    for _ in range(radius):
        p = np.pad(out, 1, mode="constant", constant_values=False)
        out = (
            p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
            | p[:-2, :-2] | p[:-2, 2:] | p[2:, :-2] | p[2:, 2:]
        )
    return out


def keep_main_component_fast(occ: np.ndarray, min_ratio: float = 0.003) -> np.ndarray:
    H, L, W = occ.shape
    s = 4 if min(H, L, W) >= 64 else 2
    occ_s = occ[::s, ::s, ::s]
    Hs, Ls, Ws = occ_s.shape
    visited = np.zeros_like(occ_s, dtype=bool)
    comps: list[list[tuple[int, int, int]]] = []
    for z0, y0, x0 in zip(*np.nonzero(occ_s)):
        z0, y0, x0 = int(z0), int(y0), int(x0)
        if visited[z0, y0, x0]:
            continue
        q = deque([(z0, y0, x0)])
        visited[z0, y0, x0] = True
        cells = []
        while q:
            z, y, x = q.popleft()
            cells.append((z, y, x))
            for dz, dy, dx in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                zz, yy, xx = z + dz, y + dy, x + dx
                if 0 <= zz < Hs and 0 <= yy < Ls and 0 <= xx < Ws and occ_s[zz, yy, xx] and not visited[zz, yy, xx]:
                    visited[zz, yy, xx] = True
                    q.append((zz, yy, xx))
        comps.append(cells)

    if not comps:
        return occ
    max_sz = max(len(c) for c in comps)
    keep_s = np.zeros_like(occ_s, dtype=bool)
    for c in comps:
        if len(c) >= max(3, int(max_sz * min_ratio)):
            arr = np.array(c, dtype=np.int32)
            keep_s[arr[:, 0], arr[:, 1], arr[:, 2]] = True
    keep_hi = np.repeat(np.repeat(np.repeat(keep_s, s, axis=0), s, axis=1), s, axis=2)[:H, :L, :W]
    for _ in range(3):
        p = np.pad(keep_hi, 1, mode="constant", constant_values=False)
        keep_hi = (
            p[1:-1, 1:-1, 1:-1]
            | p[:-2, 1:-1, 1:-1] | p[2:, 1:-1, 1:-1]
            | p[1:-1, :-2, 1:-1] | p[1:-1, 2:, 1:-1]
            | p[1:-1, 1:-1, :-2] | p[1:-1, 1:-1, 2:]
        )
    return occ & keep_hi


def smart_fit_pixel_crisp(v: np.ndarray, tw: int, th: int, n_colors: int = 48) -> np.ndarray:
    """Crisp pixel-art downsampler: edge color bleed + BOX resize + optional palette snap.
    Preserves crisp anime eye highlights and pure pixel-art color ramps without muddy Lanczos halos."""
    arr = v.copy()
    alpha = arr[..., 3] > 128
    rgb = arr[..., :3].copy()
    for _ in range(4):
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            shifted_a = np.roll(np.roll(alpha, dy, axis=0), dx, axis=1)
            shifted_rgb = np.roll(np.roll(rgb, dy, axis=0), dx, axis=1)
            fill = (~alpha) & shifted_a
            rgb[fill] = shifted_rgb[fill]
            alpha |= fill

    # Crisp BOX + slight NEAREST blend keeps sharp pixel edges while avoiding aliasing flicker
    rgb_im = Image.fromarray(rgb, mode="RGB").resize((tw, th), Image.BOX)
    if n_colors > 0:
        # Quantize to clean pixel-art palette (dither=NONE for crisp flat pixel ramps!)
        rgb_im = rgb_im.quantize(colors=n_colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).convert("RGB")
    a_im = Image.fromarray(v[..., 3], mode="L").resize((tw, th), Image.BOX)
    out = np.zeros((th, tw, 4), dtype=np.uint8)
    out[..., :3] = np.array(rgb_im)
    out[..., 3] = np.where(np.array(a_im) >= 120, 255, 0)
    return out


def strip_outline_fast(v: np.ndarray, dark: int = 58, passes: int = 2) -> np.ndarray:
    if dark <= 0:
        return v
    out = v.copy()
    for _ in range(passes):
        m = out[..., 3] > 0
        pad = np.pad(m, 1)
        edge = m & ~(
            pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:]
            & pad[:-2, :-2] & pad[:-2, 2:] & pad[2:, :-2] & pad[2:, 2:]
        )
        luma = out[..., :3].astype(np.float32).mean(axis=-1)
        line = edge & (luma < dark)
        ys, xs = np.nonzero(line)
        if len(ys) == 0:
            break
        h, w = m.shape
        for y, x in zip(ys, xs):
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1)):
                yy, xx = y + dy, x + dx
                if 0 <= yy < h and 0 <= xx < w and m[yy, xx] and not line[yy, xx]:
                    out[y, x, :3] = out[yy, xx, :3]
                    break
    return out


def project_view_colors(view: np.ndarray) -> np.ndarray:
    h, w = view.shape[:2]
    out = view[..., :3].copy()
    alpha = view[..., 3] > 0
    for r in range(h):
        xs = np.nonzero(alpha[r])[0]
        if len(xs) == 0:
            continue
        idx = np.arange(w)
        pos = np.searchsorted(xs, idx)
        pos_r = np.clip(pos, 0, len(xs) - 1)
        pos_l = np.clip(pos - 1, 0, len(xs) - 1)
        xr, xl = xs[pos_r], xs[pos_l]
        nearest = np.where(np.abs(idx - xl) <= np.abs(xr - idx), xl, xr)
        out[r] = view[r, nearest, :3]
    return out


def _shift_side_row_front(row_rgba: np.ndarray, old_front: int, new_front: int) -> np.ndarray:
    L = row_rgba.shape[0]
    if new_front == old_front or old_front <= 0:
        return row_rgba
    ys = np.nonzero(row_rgba[:, 3] > 0)[0]
    if len(ys) < 6:
        return row_rgba
    y0 = int(ys[0])
    old_span = max(1, old_front - y0)
    new_span = max(1, new_front - y0)
    out = np.zeros_like(row_rgba)
    ys_new = np.arange(y0, min(L, new_front + 1))
    u = (ys_new - y0) / float(new_span)
    src_y = np.clip(np.round(y0 + u * old_span).astype(np.int32), y0, old_front)
    out[ys_new] = row_rgba[src_y]
    return out


def carve_chibi_sculpted(
    top: np.ndarray,
    side: np.ndarray,
    front: np.ndarray,
    back: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """True Nendoroid Chibi Sculptor (ZERO matryoshka/egg bloat, ZERO horizontal 断层!).

    Key anatomical breakthrough:
      - Head (z = 52%..84%): clean round anime head sphere + anti-awning face support.
      - Neck & Upper Torso (z = 36%..52%): separates a DAINTY pinched torso/arms/prop core in front
        from a curved rear-draping long-hair curtain behind the shoulders! This eliminates the classic
        sprite-stacking "barrel/snowman waist" where side hair width × front prop depth used to inflate
        into a giant round egg!
      - Skirt (z = 16%..36%): graceful A-line flared skirt + rear flowing hair tips / whale or cat tail.
      - Legs/Shoes (z = 0%..16%): crisp two-leg separation.
      - Top Ears/Ahoge (z > 76%): thin 3D sculpted cat ears (no front-to-back loaf extrusion).
    """
    L, W = top.shape[:2]
    H = side.shape[0]
    top_mask = top[..., 3] > 0
    top_tight = _dilate2d(top_mask, radius=1)
    top_med = _dilate2d(top_mask, radius=2)
    yy, xx = np.mgrid[0:L, 0:W]
    occ_raw = np.zeros((H, L, W), dtype=np.float32)
    side_adj = side.copy()

    # 1. Anti-awning front-face smoothing (eyes 100% unobstructed)
    side_y_front = np.full(H, -1, dtype=np.int32)
    side_y_back = np.full(H, -1, dtype=np.int32)
    for z in range(H):
        r = H - 1 - z
        ys = np.nonzero(side[r, :, 3] > 0)[0]
        if len(ys):
            side_y_back[z] = int(ys[0])
            side_y_front[z] = int(ys[-1])

    z_chin = int(H * 0.50)
    z_brow = int(H * 0.80)
    head_fronts = side_y_front[z_chin:z_brow]
    valid_hf = head_fronts[head_fronts >= 0]
    y_face_ref = int(round(np.percentile(valid_hf, 76))) if len(valid_hf) else L - 1

    # Estimate true head center Y from the head band
    head_backs = side_y_back[int(H * 0.56) : int(H * 0.78)]
    valid_hb = head_backs[head_backs >= 0]
    y_head_back = int(round(np.median(valid_hb))) if len(valid_hb) else 0
    y_body_center = 0.52 * y_face_ref + 0.48 * y_head_back
    x_center = (W - 1) * 0.5

    smooth_yf = side_y_front.astype(np.float32).copy()
    for z in range(z_chin, z_brow + 1):
        if side_y_front[z] >= 0:
            t_chin = min(1.0, (z - z_chin) / max(1.0, H * 0.09))
            t_chin = t_chin * t_chin * (3.0 - 2.0 * t_chin)
            yf = float(side_y_front[z])
            target = yf + (y_face_ref - yf) * 0.68 * t_chin
            target = min(float(L - 1), max(yf, target))
            target = min(target, float(min(L - 1, y_face_ref + 1)))
            smooth_yf[z] = target

    k_z = _gauss_kernel1d(2.4)
    rk = len(k_z) // 2
    for z in range(z_chin, z_brow + 1):
        if side_y_front[z] < 0:
            continue
        vals, wts = [], []
        for i, w in enumerate(k_z):
            zz = z + i - rk
            if z_chin <= zz <= z_brow and smooth_yf[zz] >= 0:
                vals.append(smooth_yf[zz])
                wts.append(w)
        if vals:
            final_yf = int(round(sum(v * w for v, w in zip(vals, wts)) / sum(wts)))
            if final_yf != side_y_front[z]:
                r = H - 1 - z
                side_adj[r] = _shift_side_row_front(side[r], side_y_front[z], final_yf)

    # Measure head max width & reference XY height so all XYZ ratios match real 3D GLB chibi anatomy!
    # Ground-truth from dafeiyu_master_v1.glb (H=1.20m):
    #   Head (55%-80%): W/H=0.49, D/H=0.35, Z_front=+0.176*H, Z_back=-0.176*H
    #   Neck/Chest (36%-52%): SLIM tucked torso Z_front=+0.092*H (HALF of face depth!!), W_torso/W_head=0.58
    #   Skirt flare (16%-36%): smooth A-line bell from Z_front=+0.10*H down to +0.19*H, W_skirt/W_head=0.92
    #   Held prop (rice bowl / Clawd / banana): compact centered prop ONLY in front of tummy, NEVER widens chest!
    head_widths = []
    for z in range(int(H * 0.58), int(H * 0.76)):
        r = H - 1 - z
        xs = np.nonzero((front[r, :, 3] > 0) | (back[r, :, 3] > 0))[0]
        if len(xs):
            head_widths.append(xs[-1] - xs[0] + 1)
    head_w = float(np.median(head_widths)) if head_widths else W * 0.72
    # Approximate equivalent physical height in XY pixel units (from head_w ≈ 0.50 * H_xy)
    h_xy_ref = head_w / 0.50

    # 2. Slice-by-slice 3D-GLB-calibrated anatomical sculpting
    for z in range(H):
        r = H - 1 - z
        h_frac = z / float(max(1, H - 1))
        along = side_adj[r, :, 3] > 0
        f_mask = front[r, :, 3] > 0
        b_mask = back[r, :, 3] > 0
        across = f_mask | b_mask
        if not (along.any() and across.any()):
            continue

        gap_lim = 2 if (h_frac < 0.16 or h_frac > 0.74) else 4
        along_m = _merge_tiny_gaps(along, gap_lim)
        across_m = _merge_tiny_gaps(across, gap_lim)
        y_runs = _runs_1d(along_m)
        x_runs = _runs_1d(across_m)
        sl = np.zeros((L, W), dtype=bool)

        if 0.17 <= h_frac <= 0.53:
            # === 3-PART REAL 3D CHIBI DECOMPOSITION (Calibrated to dafeiyu_master_v1.glb XYZ!) ===
            #   Part A: Slim tucked torso / A-line bell skirt (Z_front = +0.092*H at chest -> +0.19*H at hem!)
            #   Part B: Compact front-held prop (rice bowl / Clawd / banana) ONLY where y1_all protrudes!
            #   Part C: Curved rear-draping hair curtain strictly BEHIND the shoulders!
            y0_all, y1_all = y_runs[0][0], y_runs[-1][1]
            x0_all, x1_all = x_runs[0][0], x_runs[-1][1]
            full_rx = 0.5 * (x1_all - x0_all) + 0.5

            # Part A: True GLB-calibrated torso & skirt silhouette
            if h_frac >= 0.43:
                # Neck & upper chest: SLIM & TUCKED WAY BACK under chin! (Fixes giant chest bulge!)
                u = (h_frac - 0.43) / 0.10  # 0 at chest, 1 at neck
                torso_rx = head_w * (0.29 - 0.06 * math.sin(u * math.pi * 0.85))
                front_depth = h_xy_ref * (0.096 - 0.012 * u)
                back_depth = h_xy_ref * (0.105 - 0.010 * u)
            elif h_frac >= 0.34:
                # Mid-torso / waist (arms tucked beside ribcage)
                u = (0.43 - h_frac) / 0.09  # 0 at chest, 1 at waist
                torso_rx = head_w * (0.29 + 0.05 * u)
                front_depth = h_xy_ref * (0.096 + 0.022 * u)
                back_depth = h_xy_ref * (0.105 + 0.028 * u)
            else:
                # Cute A-line flared bell skirt (matching GLB 15%-35%: flares smoothly from waist to hem!)
                u = (0.34 - h_frac) / 0.17  # 0 at waist, 1 at skirt hem
                torso_rx = head_w * (0.34 + 0.15 * (u ** 0.85))
                front_depth = h_xy_ref * (0.118 + 0.072 * (u ** 0.90))
                back_depth = h_xy_ref * (0.133 + 0.065 * (u ** 0.90))

            torso_rx = min(torso_rx, full_rx)
            t_yf = min(float(y1_all), y_body_center + front_depth)
            t_yb = max(float(y0_all), y_body_center - back_depth)
            if t_yf > t_yb + 2.0:
                t_cy = 0.5 * (t_yb + t_yf)
                t_ry = max(3.5, 0.5 * (t_yf - t_yb) + 0.5)
                sl |= ((yy - t_cy) / t_ry) ** 2 + ((xx - x_center) / torso_rx) ** 2 <= 1.0

            # Part B: Compact Held Prop + Hands (rice bowl / Clawd crab / banana) protruding in front of tummy!
            # Only fires where SIDE silhouette genuinely protrudes past the tucked torso front (z = 26%..44%)!
            if 0.25 <= h_frac <= 0.44 and (y1_all - t_yf) >= 2.0:
                # Cute compact bowl/crab/banana width (NEVER stretches into giant chest!)
                prop_rx = min(torso_rx * 0.78, head_w * 0.21)
                if 0.30 <= h_frac <= 0.40:
                    prop_rx = min(full_rx * 0.52, head_w * 0.24)
                p_yb = max(t_yb, t_yf - 3.5)
                p_yf = float(y1_all)
                p_cy = 0.5 * (p_yb + p_yf)
                p_ry = max(2.8, 0.5 * (p_yf - p_yb) + 0.5)
                sl |= ((yy - p_cy) / p_ry) ** 2 + ((xx - x_center) / prop_rx) ** 2 <= 1.0

            # Part C: Flowing Back & Side Hair Curtain (strictly in rear half, behind the shoulders!)
            if full_rx > torso_rx * 1.04 or y0_all < t_yb - 2.0:
                hair_cx = 0.5 * (x0_all + x1_all)
                hair_rx = full_rx
                # Hair curtain stays behind spine/ears (Z_front <= +0.03*H_xy) so it NEVER inflates the chest!
                hair_yf = min(t_yf - 1.0, y_body_center + h_xy_ref * 0.035)
                hair_yb = float(y0_all)
                if hair_yf > hair_yb + 3.0:
                    hair_cy = 0.5 * (hair_yb + hair_yf)
                    hair_ry = max(3.5, 0.5 * (hair_yf - hair_yb) + 0.5)
                    sl |= ((yy - hair_cy) / hair_ry) ** 2 + ((xx - hair_cx) / hair_rx) ** 2 <= 1.0

            # Part D: Slender protruding Whale/Cat Tail spine behind skirt (z = 17%..32%)
            if h_frac < 0.33 and y0_all < y_body_center - h_xy_ref * 0.20:
                tail_cy = 0.5 * (y0_all + y_body_center)
                tail_ry = max(3.0, 0.5 * (y_body_center - y0_all) + 0.5)
                tail_rx = max(3.5, head_w * 0.16)
                sl |= ((yy - tail_cy) / tail_ry) ** 2 + ((xx - x_center) / tail_rx) ** 2 <= 1.0

        elif h_frac > 0.76 and len(x_runs) >= 2:
            # Crisp thin sculpted 3D cat ears / ahoge (never front-to-back loaves!)
            main_y = max(y_runs, key=lambda r_pair: r_pair[1] - r_pair[0])
            for x0, x1 in x_runs:
                cx = 0.5 * (x0 + x1)
                rx = 0.5 * (x1 - x0) + 0.75
                is_center = abs(cx - x_center) <= W * 0.17
                use_ys = y_runs if is_center else [main_y]
                for y0, y1 in use_ys:
                    cy = 0.5 * (y0 + y1)
                    ry = 0.5 * (y1 - y0) + 0.75
                    if (not is_center) and (x1 - x0) < W * 0.42:
                        ry = min(ry, max(4.2, rx * 0.56))
                    sl |= ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1.0
        else:
            # Round cute chibi head (z = 53%..76%) & separated legs/shoes (z < 18%)
            for y0, y1 in y_runs:
                cy = 0.5 * (y0 + y1)
                ry = 0.5 * (y1 - y0) + 0.75
                for x0, x1 in x_runs:
                    cx = 0.5 * (x0 + x1)
                    rx = 0.5 * (x1 - x0) + 0.75
                    # Slight gentle chin taper right at z = 51%..57% so head sits adorably on neck!
                    if 0.51 <= h_frac <= 0.57:
                        t_jaw = (h_frac - 0.51) / 0.06
                        jaw_scale = 0.86 + 0.14 * t_jaw
                        rx *= jaw_scale
                        ry *= (0.90 + 0.10 * t_jaw)
                    sl |= ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1.0

        sl &= along_m[:, None] & across_m[None, :]
        t_mask = top_tight if (h_frac > 0.72 or h_frac < 0.22) else top_med
        sl_top = sl & t_mask
        if sl_top.any():
            lost_y = sl.any(axis=1) & ~sl_top.any(axis=1)
            if lost_y.any() and h_frac <= 0.76:
                xs_nz = np.nonzero(across_m)[0]
                if len(xs_nz):
                    cx_m = 0.5 * (xs_nz[0] + xs_nz[-1])
                    hw_m = max(3.0, 0.24 * (xs_nz[-1] - xs_nz[0]))
                    center_x = np.abs(np.arange(W) - cx_m) <= hw_m
                    sl_top[lost_y] |= sl[lost_y] & center_x[None, :]
            sl = sl_top

        occ_raw[z] = sl.astype(np.float32)

    # 3. Continuous 3D Gaussian SDF smoothing -> zero horizontal 断层 while keeping crisp silhouette!
    occ_smooth = gaussian_blur3d(occ_raw, sigma_z=2.1, sigma_xy=1.35)
    occ = occ_smooth >= 0.45
    occ = keep_main_component_fast(occ, min_ratio=0.003)
    normals = compute_smooth_normals(occ.astype(np.float32), sigma_z=2.0, sigma_xy=1.8)
    return occ, side_adj, normals


def carve_hard_uhd(
    top: np.ndarray,
    side: np.ndarray,
    front: np.ndarray,
    back: np.ndarray,
    bevel: int = 1,
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    L, W = top.shape[:2]
    H = side.shape[0]
    top_mask = top[..., 3] > 0
    occ = np.zeros((H, L, W), dtype=bool)
    for z in range(H):
        r = H - 1 - z
        along = side[r, :, 3] > 0
        across = (front[r, :, 3] > 0) | (back[r, :, 3] > 0)
        occ[z] = top_mask & along[:, None] & across[None, :]
    if bevel > 0:
        occ = vs.bevel_occ(occ, passes=bevel)
    occ = keep_main_component_fast(occ, min_ratio=0.005)
    normals = compute_smooth_normals(occ.astype(np.float32), sigma_z=1.0, sigma_xy=1.0)
    return occ, normals


def color_volume_triplanar(
    occ: np.ndarray,
    normals: tuple[np.ndarray, np.ndarray, np.ndarray],
    top: np.ndarray,
    side: np.ndarray,
    front: np.ndarray,
    back: np.ndarray,
    *,
    chibi: bool = True,
    shade: float = 0.02,
) -> np.ndarray:
    """Crisp directional triplanar coloring (preserves sharp pixel-art eyes & color ramps!)."""
    H, L, W = occ.shape
    nx, ny, nz = normals

    top_rgb = project_view_colors(top).astype(np.float32)
    front_rgb = project_view_colors(front).astype(np.float32)
    back_rgb = project_view_colors(back).astype(np.float32)
    side_rgb = project_view_colors(side).astype(np.float32)

    vol = np.zeros((H, L, W, 4), dtype=np.uint8)
    covered = np.zeros((L, W), dtype=bool)
    z_crown = int(H * 0.85)
    z_prop_top = int(H * 0.46)
    top_opaque = top[..., 3] > 0
    # Detect front boundary of the upper head/hair in TOP view so we only paint the front protruding prop
    # (rice bowl / Clawd / banana) & skirt rim with TOP view — NEVER blue bangs over her tucked chest!
    head_occ_y = np.nonzero(occ[int(H * 0.56) : int(H * 0.72)].any(axis=(0, 2)))[0]
    y_prop_min = int(round(head_occ_y[0] + 0.74 * (head_occ_y[-1] - head_occ_y[0]))) if len(head_occ_y) else int(L * 0.72)
    yy_col = np.arange(L)[:, None]

    for z in range(H - 1, -1, -1):
        r = H - 1 - z
        o = occ[z]
        above = covered.copy()
        covered |= o
        if not o.any():
            continue

        c_top = top_rgb
        c_front = np.broadcast_to(front_rgb[r][None, :, :], (L, W, 3))
        c_back = np.broadcast_to(back_rgb[r][None, :, :], (L, W, 3))
        c_side = np.broadcast_to(side_rgb[r][:, None, :], (L, W, 3))
        nxz, nyz, nzz = nx[z], ny[z], nz[z]

        if chibi:
            # High-exponent crisp triplanar (keeps pixel-art colors pure & razor-sharp, soft only at exact seam)
            wf = np.maximum(0.0, nyz) * 1.50
            wb = np.maximum(0.0, -nyz) * 1.50
            ws = np.abs(nxz) * 0.80
            pw = 8.0
            wf = wf ** pw
            wb = wb ** pw
            ws = ws ** pw
            wsum = wf + wb + ws

            neutral = wsum < 1e-5
            if neutral.any():
                ys_o = np.nonzero(o)[0]
                cy = 0.5 * (ys_o.min() + ys_o.max())
                wf = np.where(neutral & (yy_col >= cy), 1.0, wf)
                wb = np.where(neutral & (yy_col < cy), 1.0, wb)
                wsum = wf + wb + ws

            inv = 1.0 / np.maximum(wsum, 1e-6)
            rgb = (c_front * wf[..., None] + c_back * wb[..., None] + c_side * ws[..., None]) * inv[..., None]

            if z >= z_crown:
                wt = np.clip((nzz - 0.68) / 0.22, 0.0, 1.0)
                wt = wt * wt * (3.0 - 2.0 * wt)
                wt = np.where((~above) & (nyz < 0.28) & (nyz > -0.35), wt, 0.0)
                rgb = rgb * (1.0 - wt[..., None]) + c_top * wt[..., None]
            elif z <= z_prop_top:
                # Use LOCAL open air (~occ[z+2]) instead of global `above` (which was blocked by the overhanging head!)
                # so the ENTIRE top of Dafeiyu's white rice bowl / Daju's Clawd / Hakimi's banana paints from TOP view!
                local_exposed = ~occ[min(H - 1, z + 2)]
                is_bright_prop = c_top.max(axis=-1) > 165.0
                wt = np.clip((nzz - 0.36) / 0.24, 0.0, 1.0)
                wt = wt * wt * (3.0 - 2.0 * wt)
                wt = np.where(local_exposed & top_opaque & is_bright_prop & (yy_col >= y_prop_min), wt, 0.0)
                rgb = rgb * (1.0 - wt[..., None]) + c_top * wt[..., None]
        else:
            use_top = (~above) & (nzz >= 0.72)
            use_front = (~use_top) & (nyz > 0.18) & (nyz >= np.abs(nxz) * 0.68)
            use_back = (~use_top) & (~use_front) & (-nyz > 0.18) & (-nyz >= np.abs(nxz) * 0.68)
            rgb = c_side.copy()
            rgb[use_back] = c_back[use_back]
            rgb[use_front] = c_front[use_front]
            rgb[use_top] = c_top[use_top]

        if shade > 0:
            ao = 1.0 - shade * (1.0 - z / max(H - 1, 1))
            rgb = rgb * ao

        vol[z, o, :3] = np.clip(rgb[o], 0, 255).astype(np.uint8)
        vol[z, o, 3] = 255

    return vol


def add_pedestal_uhd(
    vol: np.ndarray,
    *,
    height: int = 9,
    rim_color: tuple[int, int, int],
    top_color: tuple[int, int, int],
    accent_color: tuple[int, int, int],
    body_color: tuple[int, int, int],
) -> np.ndarray:
    H, L, W = vol.shape[:3]
    foot = (vol[: min(22, H), ..., 3] > 0).any(axis=0)
    if foot.any():
        fy, fx = np.nonzero(foot)
        cy, cx = (fy.min() + fy.max()) * 0.5, (fx.min() + fx.max()) * 0.5
    else:
        cy, cx = (L - 1) * 0.5, (W - 1) * 0.5

    pad_r = max(int(round(max(L, W) * 0.36)), 26)
    new_L = max(L, pad_r * 2 + 6)
    new_W = max(W, pad_r * 2 + 6)
    oy = (new_L - L) // 2
    ox = (new_W - W) // 2
    cy += oy
    cx += ox

    out = np.zeros((H + height, new_L, new_W, 4), dtype=np.uint8)
    yy, xx = np.mgrid[0:new_L, 0:new_W]
    dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)

    for z in range(height):
        rad = pad_r - 1.6 if (z == 0 or z == height - 1) else float(pad_r)
        disc = dist <= rad
        outer_ring = disc & (dist > rad - 3.2)
        gold_ring = disc & (dist <= rad - 3.2) & (dist > rad - 5.8)

        if z >= height - 2:
            out[z, disc, :3] = top_color
            out[z, gold_ring, :3] = accent_color
            out[z, outer_ring, :3] = rim_color
        else:
            shade_f = 0.80 + 0.20 * (z / max(height - 1, 1))
            out[z, disc, :3] = tuple(min(255, int(c * shade_f)) for c in body_color)
            out[z, outer_ring, :3] = tuple(min(255, int(c * shade_f)) for c in rim_color)
            if z == height // 2:
                out[z, outer_ring, :3] = accent_color
        out[z, disc, 3] = 255

    out[height:, oy : oy + L, ox : ox + W] = vol
    return out


def compute_machine_emissive(vol: np.ndarray) -> np.ndarray:
    H, L, W = vol.shape[:3]
    emi = np.zeros((H, L, W), dtype=np.uint8)
    occ = vol[..., 3] > 128
    r = vol[..., 0].astype(np.float32)
    g = vol[..., 1].astype(np.float32)
    b = vol[..., 2].astype(np.float32)
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    maxc = np.maximum(np.maximum(r, g), b)
    minc = np.minimum(np.minimum(r, g), b)
    sat = (maxc - minc) / np.maximum(maxc, 1.0)
    zz = np.arange(H)[:, None, None] / float(H)
    yy = np.arange(L)[None, :, None] / float(L)

    neon_marquee = (zz >= 0.76) & (zz <= 0.90) & (((b > 165) & (g > 135)) | ((r > 195) & (b > 115)) | (luma > 190))
    window_glow = (zz >= 0.38) & (zz <= 0.72) & (yy >= 0.44) & (((luma > 142) & (r > 138)) | ((b > 160) & (g > 145)))
    arcade_btn = (zz >= 0.26) & (zz <= 0.39) & (yy >= 0.56) & (sat > 0.45) & (maxc > 170)

    emi[occ & (neon_marquee | window_glow | arcade_btn)] = 255
    return emi


def pack_atlas(vol: np.ndarray, cols: int = 16) -> tuple[Image.Image, dict]:
    H, L, W = vol.shape[:3]
    rows = math.ceil(H / cols)
    atlas = np.zeros((rows * L, cols * W, 4), dtype=np.uint8)
    for z in range(H):
        rr, cc = z // cols, z % cols
        atlas[rr * L : (rr + 1) * L, cc * W : (cc + 1) * W] = vol[z]
    meta = {"slices": H, "w": W, "h": L, "cols": cols, "rows": rows, "atlasW": cols * W, "atlasH": rows * L}
    return Image.fromarray(atlas, mode="RGBA"), meta


def pack_mask_atlas(mask: np.ndarray, cols: int = 16) -> Image.Image:
    H, L, W = mask.shape
    rows = math.ceil(H / cols)
    atlas = np.zeros((rows * L, cols * W), dtype=np.uint8)
    for z in range(H):
        rr, cc = z // cols, z % cols
        atlas[rr * L : (rr + 1) * L, cc * W : (cc + 1) * W] = mask[z]
    return Image.fromarray(atlas, mode="L")


def render_quick_preview(vol: np.ndarray, angles=(0, 30, 45, 90, 180, 315), squash=0.55, spacing=0.50) -> Image.Image:
    H, L, W = vol.shape[:3]
    tiles = []
    for ang in angles:
        rad = math.radians(ang)
        ca, sa = math.cos(rad), math.sin(rad)
        diag = int(math.ceil(math.hypot(W, L))) + 8
        lift_max = int(math.ceil(H * spacing)) + 8
        cw = diag + 12
        ch = int(math.ceil(diag * squash)) + lift_max + 16
        cx = cw // 2
        base_y = ch - int(math.ceil(diag * squash * 0.5)) - 8
        hw, hh = (W - 1) * 0.5, (L - 1) * 0.5
        inv_sq = 1.0 / squash

        out = np.zeros((ch, cw, 4), dtype=np.uint8)
        out[..., :3] = (244, 241, 233)
        out[..., 3] = 255
        xs_grid = np.arange(cw, dtype=np.float32) - cx
        for z in range(H):
            sl = vol[z]
            if not (sl[..., 3] > 0).any():
                continue
            yc = base_y - int(round(z * spacing))
            half_ry = int(math.ceil(diag * squash * 0.5)) + 2
            y0 = max(0, yc - half_ry)
            y1 = min(ch, yc + half_ry + 1)
            ys_g = (np.arange(y0, y1, dtype=np.float32) - yc) * inv_sq
            sx = np.round(xs_grid[None, :] * ca + ys_g[:, None] * sa + hw).astype(np.int32)
            sy = np.round(-xs_grid[None, :] * sa + ys_g[:, None] * ca + hh).astype(np.int32)
            valid = (sx >= 0) & (sx < W) & (sy >= 0) & (sy < L)
            vy, vx = np.nonzero(valid)
            if len(vy) == 0:
                continue
            pix = sl[sy[vy, vx], sx[vy, vx]]
            opa = pix[:, 3] > 128
            if opa.any():
                out[y0 + vy[opa], vx[opa]] = pix[opa]

        fg = ~((out[..., 0] == 244) & (out[..., 1] == 241) & (out[..., 2] == 233))
        pad = np.pad(fg, 1)
        border = (~fg) & (pad[:-2, 1:-1] | pad[2:, 1:-1] | pad[1:-1, :-2] | pad[1:-1, 2:])
        out[border, :3] = (28, 32, 46)
        tiles.append(Image.fromarray(out, mode="RGBA"))

    tw = max(t.width for t in tiles)
    th = max(t.height for t in tiles)
    strip = Image.new("RGBA", (tw * len(tiles), th), (244, 241, 233, 255))
    for i, t in enumerate(tiles):
        strip.paste(t, (i * tw + (tw - t.width) // 2, th - t.height))
    return strip


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("sheet", type=Path)
    p.add_argument("out_prefix", type=Path)
    p.add_argument("--chibi", action="store_true")
    p.add_argument("--machine-emissive", action="store_true")
    p.add_argument("--slices", type=int, default=200)
    p.add_argument("--z-scale", type=float, default=1.60)
    p.add_argument("--colors", type=int, default=48)
    p.add_argument("--pedestal", action="store_true")
    p.add_argument("--pedestal-height", type=int, default=9)
    p.add_argument("--pedestal-rim", type=str, default="42,68,128")
    p.add_argument("--pedestal-top", type=str, default="246,242,232")
    p.add_argument("--pedestal-accent", type=str, default="198,162,92")
    p.add_argument("--pedestal-body", type=str, default="56,88,154")
    p.add_argument("--cols", type=int, default=16)
    p.add_argument("--preview", type=Path, default=None)
    a = p.parse_args()

    sheet = np.array(Image.open(a.sheet).convert("RGBA"))
    clean = vs.remove_background(sheet, tol=28)
    top, side, front, back = vs.find_views(clean, order="reading")
    side_aligned = side[:, ::-1]

    H = a.slices
    xy_h = H / a.z_scale
    L = max(8, round(xy_h * side.shape[1] / side.shape[0]))
    W = max(8, round(xy_h * front.shape[1] / front.shape[0]))

    top = smart_fit_pixel_crisp(top, W, L, n_colors=a.colors)
    side_aligned = smart_fit_pixel_crisp(side_aligned, L, H, n_colors=a.colors)
    front = smart_fit_pixel_crisp(front, W, H, n_colors=a.colors)
    back = smart_fit_pixel_crisp(back, W, H, n_colors=a.colors)
    back_aligned = back[:, ::-1]

    top = strip_outline_fast(top, dark=58, passes=2 if a.chibi else 1)
    side_aligned = strip_outline_fast(side_aligned, dark=58, passes=2 if a.chibi else 1)
    front = strip_outline_fast(front, dark=58, passes=2 if a.chibi else 1)
    back_aligned = strip_outline_fast(back_aligned, dark=58, passes=2 if a.chibi else 1)

    top_upper = top[..., 3] > 0
    side_head_band = side_aligned[int(H * 0.12) : int(H * 0.42), :, 3] > 0
    if top_upper.any() and side_head_band.any():
        side_y_prof = side_head_band.sum(axis=0)
        sy_idx = np.nonzero(side_y_prof >= 0.4 * side_y_prof.max())[0]
        side_head_cy = 0.5 * (sy_idx[0] + sy_idx[-1])
        top_w_prof = top_upper.sum(axis=1)
        head_rows = np.nonzero(top_w_prof >= 0.65 * top_w_prof.max())[0]
        top_head_cy = 0.5 * (head_rows[0] + head_rows[-1]) if len(head_rows) else (L - 1) * 0.5
        shift_y = int(round(side_head_cy - top_head_cy))
        if abs(shift_y) >= 3 and abs(shift_y) <= L // 3:
            new_L = L + abs(shift_y)
            top_pad = np.zeros((new_L, W, 4), dtype=np.uint8)
            side_pad = np.zeros((H, new_L, 4), dtype=np.uint8)
            if shift_y > 0:
                top_pad[shift_y : shift_y + L] = top
                side_pad[:, :L] = side_aligned
            else:
                top_pad[:L] = top
                side_pad[:, -shift_y : -shift_y + L] = side_aligned
            top = top_pad
            side_aligned = side_pad
            L = new_L

    if a.chibi:
        occ, side_aligned, normals = carve_chibi_sculpted(top, side_aligned, front, back_aligned)
    else:
        occ, normals = carve_hard_uhd(top, side_aligned, front, back_aligned, bevel=1)

    vol = color_volume_triplanar(
        occ, normals, top, side_aligned, front, back_aligned,
        chibi=a.chibi, shade=0.02 if a.chibi else 0.05,
    )

    if a.pedestal:
        parse_rgb = lambda s: tuple(int(x) for x in s.split(","))
        vol = add_pedestal_uhd(
            vol,
            height=a.pedestal_height,
            rim_color=parse_rgb(a.pedestal_rim),
            top_color=parse_rgb(a.pedestal_top),
            accent_color=parse_rgb(a.pedestal_accent),
            body_color=parse_rgb(a.pedestal_body),
        )

    a.out_prefix.parent.mkdir(parents=True, exist_ok=True)
    atlas_im, meta = pack_atlas(vol, cols=a.cols)
    atlas_path = Path(f"{a.out_prefix}_atlas.png")
    meta_path = Path(f"{a.out_prefix}_meta.json")
    atlas_im.save(atlas_path, optimize=True)

    meta["voxels"] = int((vol[..., 3] > 0).sum())
    meta["gridTotal"] = int(vol.shape[0] * vol.shape[1] * vol.shape[2])
    meta["chibi"] = bool(a.chibi)
    meta["pedestalHeight"] = a.pedestal_height if a.pedestal else 0

    if a.machine_emissive:
        emi = compute_machine_emissive(vol)
        emi_im = pack_mask_atlas(emi, cols=a.cols)
        emi_path = Path(f"{a.out_prefix}_emissive.png")
        emi_im.save(emi_path, optimize=True)
        meta["hasEmissive"] = True
    else:
        meta["hasEmissive"] = False

    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    kb = atlas_path.stat().st_size / 1024
    print(f"CRISP-HD {meta['slices']} slices of {meta['w']}x{meta['h']} ({meta['gridTotal']:,} grid / {meta['voxels']:,} solid) -> {atlas_path.name} ({kb:.1f} KB)")

    if a.preview:
        a.preview.parent.mkdir(parents=True, exist_ok=True)
        prev = render_quick_preview(vol, squash=0.55, spacing=0.50 if a.chibi else 0.48)
        prev.convert("RGB").save(a.preview)
        print(f"preview -> {a.preview}")


if __name__ == "__main__":
    main()
