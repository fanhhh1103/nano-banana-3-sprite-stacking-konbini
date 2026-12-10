#!/usr/bin/env python3
"""Procedural Ultra-HD Voxel Asset Generator for the Complete Japanese Konbini Street (B31).

Generates museum-grade, high-resolution sprite-stacked voxel volumes (albedo + emissive atlases)
for a complete AI-MART 24H Japanese Convenience Store Street:
  1. konbini_store   (196 x 124 x 156 = 3.79M voxels) — Flagship AI-MART 24H Konbini with deep
     visible 3D interior (shelves, glowing drink coolers, bento island, checkout counter, pendant
     lights), iconic 3-stripe illuminated fascia, glowing rooftop "AI-24H" sign, striped awning,
     rooftop AC units, vent ducts, side alley delivery crates & drainpipe.
  2. drink_vending   (60 x 44 x 116   = 306K voxels)  — Japanese red/white beverage vending machine
     with glowing backlit bottle rows & hot/cold button bars.
  3. kei_van         (126 x 62 x 82   = 640K voxels)  — Boxy mint-cream Japanese K-Car delivery van
     with headlights, taillights, roof rack, cabin interior & alloy wheels.
  4. sakura_tree     (92 x 92 x 152   = 1.29M voxels) — Sculpted Japanese street sakura tree in
     stone curb planter with multi-tone layered pink blossom canopy.
  5. street_lamp     (34 x 34 x 156   = 180K voxels)  — Retro cast-iron Japanese streetlamp with
     cyan neon accent band & warm amber lantern globe.
  6. utility_pole    (44 x 44 x 192   = 372K voxels)  — Iconic Tokyo concrete utility pole with
     steel cross-arms, ceramic insulators, transformer drum, glowing vertical shop sign & orange
     convex traffic mirror.
  7. traffic_light   (54 x 36 x 180   = 350K voxels)  — Japanese pedestrian/road signal pole with
     glowing green/amber/red lamps.
  8. patio_set       (64 x 64 x 94    = 385K voxels)  — Outdoor café umbrella table with coffee
     cups, warm table lantern & 2 chairs.
  9. postbox         (30 x 30 x 76    = 68K voxels)   — Iconic Japanese red cylindrical postbox.
 10. trash_bins      (48 x 28 x 46    = 62K voxels)   — Konbini burnable / PET / can recycling bins.
 11. nobori_flag     (28 x 18 x 106   = 53K voxels)   — Japanese vertical store banner flag.
 12. bicycle         (56 x 24 x 46    = 62K voxels)   — Parked Japanese mamachari bicycle with basket.

All assets export as compact 2D tile-grid atlases ({name}_atlas.png, {name}_emissive.png, {name}_meta.json)
ready for WebGL2 GPU instanced sprite-stacking at 60fps.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

OUT_DIR = Path("/Volumes/AIGO-Work/Project/漫画X/商单工坊/实验场/B31-AI娘像素盲盒叠层/uhd_assets/street")


def _hash3(x: np.ndarray, y: np.ndarray, z: np.ndarray, seed: int = 1) -> np.ndarray:
    s = np.uint32((seed * 1442695041) & 0xFFFFFFFF)
    with np.errstate(over="ignore"):
        n = (
            x.astype(np.uint32) * np.uint32(374761393)
            + y.astype(np.uint32) * np.uint32(668265263)
            + z.astype(np.uint32) * np.uint32(2147483647)
            + s
        )
        n = (n ^ (n >> np.uint32(13))) * np.uint32(1274126177)
        n = n ^ (n >> np.uint32(16))
    return (n & np.uint32(0xFFFF)).astype(np.float32) / 65535.0


class VoxelCanvas:
    """Fast NumPy-backed 3D voxel sculptor [H, L, W] (z up, y front = +y, x right = +x)."""

    def __init__(self, W: int, L: int, H: int):
        self.W, self.L, self.H = W, L, H
        self.occ = np.zeros((H, L, W), dtype=bool)
        self.rgb = np.zeros((H, L, W, 3), dtype=np.uint8)
        self.emi = np.zeros((H, L, W), dtype=np.uint8)

    def box(self, x0, x1, y0, y1, z0, z1, col, fill=True, emi=0):
        xa = max(0, int(math.floor(min(x0, x1))))
        xb = min(self.W - 1, int(math.ceil(max(x0, x1))))
        ya = max(0, int(math.floor(min(y0, y1))))
        yb = min(self.L - 1, int(math.ceil(max(y0, y1))))
        za = max(0, int(math.floor(min(z0, z1))))
        zb = min(self.H - 1, int(math.ceil(max(z0, z1))))
        if xa > xb or ya > yb or za > zb:
            return
        if fill:
            self.occ[za : zb + 1, ya : yb + 1, xa : xb + 1] = True
            self.rgb[za : zb + 1, ya : yb + 1, xa : xb + 1] = col
            self.emi[za : zb + 1, ya : yb + 1, xa : xb + 1] = int(emi)
        else:
            self.occ[za : zb + 1, ya : yb + 1, xa : xb + 1] = False
            self.emi[za : zb + 1, ya : yb + 1, xa : xb + 1] = 0

    def cyl_z(self, cx, cy, r, z0, z1, col, fill=True, emi=0, r_in=0.0):
        xa = max(0, int(math.floor(cx - r)))
        xb = min(self.W - 1, int(math.ceil(cx + r)))
        ya = max(0, int(math.floor(cy - r)))
        yb = min(self.L - 1, int(math.ceil(cy + r)))
        za = max(0, int(math.floor(min(z0, z1))))
        zb = min(self.H - 1, int(math.ceil(max(z0, z1))))
        if xa > xb or ya > yb or za > zb:
            return
        yy, xx = np.mgrid[ya : yb + 1, xa : xb + 1]
        d2 = (xx - cx) ** 2 + (yy - cy) ** 2
        m = (d2 <= r * r) & (d2 >= r_in * r_in)
        if not m.any():
            return
        for z in range(za, zb + 1):
            if fill:
                self.occ[z, ya : yb + 1, xa : xb + 1][m] = True
                self.rgb[z, ya : yb + 1, xa : xb + 1][m] = col
                self.emi[z, ya : yb + 1, xa : xb + 1][m] = int(emi)
            else:
                self.occ[z, ya : yb + 1, xa : xb + 1][m] = False
                self.emi[z, ya : yb + 1, xa : xb + 1][m] = 0

    def cyl_y(self, cx, cz, r, y0, y1, col, fill=True, emi=0, r_in=0.0):
        xa = max(0, int(math.floor(cx - r)))
        xb = min(self.W - 1, int(math.ceil(cx + r)))
        za = max(0, int(math.floor(cz - r)))
        zb = min(self.H - 1, int(math.ceil(cz + r)))
        ya = max(0, int(math.floor(min(y0, y1))))
        yb = min(self.L - 1, int(math.ceil(max(y0, y1))))
        if xa > xb or ya > yb or za > zb:
            return
        zz, xx = np.mgrid[za : zb + 1, xa : xb + 1]
        d2 = (xx - cx) ** 2 + (zz - cz) ** 2
        m = (d2 <= r * r) & (d2 >= r_in * r_in)
        if not m.any():
            return
        for y in range(ya, yb + 1):
            if fill:
                self.occ[za : zb + 1, y, xa : xb + 1][m] = True
                self.rgb[za : zb + 1, y, xa : xb + 1][m] = col
                self.emi[za : zb + 1, y, xa : xb + 1][m] = int(emi)
            else:
                self.occ[za : zb + 1, y, xa : xb + 1][m] = False
                self.emi[za : zb + 1, y, xa : xb + 1][m] = 0

    def sphere(self, cx, cy, cz, rx, ry, rz, col, fill=True, emi=0):
        xa = max(0, int(math.floor(cx - rx)))
        xb = min(self.W - 1, int(math.ceil(cx + rx)))
        ya = max(0, int(math.floor(cy - ry)))
        yb = min(self.L - 1, int(math.ceil(cy + ry)))
        za = max(0, int(math.floor(cz - rz)))
        zb = min(self.H - 1, int(math.ceil(cz + rz)))
        if xa > xb or ya > yb or za > zb:
            return
        zz, yy, xx = np.mgrid[za : zb + 1, ya : yb + 1, xa : xb + 1]
        d2 = ((xx - cx) / max(rx, 0.5)) ** 2 + ((yy - cy) / max(ry, 0.5)) ** 2 + ((zz - cz) / max(rz, 0.5)) ** 2
        m = d2 <= 1.0
        if fill:
            self.occ[za : zb + 1, ya : yb + 1, xa : xb + 1][m] = True
            self.rgb[za : zb + 1, ya : yb + 1, xa : xb + 1][m] = col
            self.emi[za : zb + 1, ya : yb + 1, xa : xb + 1][m] = int(emi)
        else:
            self.occ[za : zb + 1, ya : yb + 1, xa : xb + 1][m] = False
            self.emi[za : zb + 1, ya : yb + 1, xa : xb + 1][m] = 0

    def draw_pixel_text_y(self, x_start: int, y0: int, y1: int, z_bottom: int, text: str, col, scale: int = 2, emi: int = 255):
        """Stamp crisp 5x7 pixel font on a +y/-y facing wall."""
        FONT = {
            "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
            "I": ["11111", "00100", "00100", "00100", "00100", "00100", "11111"],
            "-": ["00000", "00000", "00000", "11111", "00000", "00000", "00000"],
            "2": ["01110", "10001", "00001", "00110", "01000", "10000", "11111"],
            "4": ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
            "H": ["10001", "10001", "10001", "11111", "10001", "10001", "10001"],
            "M": ["10001", "11011", "10101", "10001", "10001", "10001", "10001"],
            "R": ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
            "T": ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
            "O": ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
            "P": ["11110", "10001", "10001", "11110", "10000", "10000", "10000"],
            "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
            "N": ["10001", "11001", "10101", "10011", "10001", "10001", "10001"],
            " ": ["000", "000", "000", "000", "000", "000", "000"],
        }
        cx = x_start
        for ch in text:
            g = FONT.get(ch.upper(), FONT[" "])
            gw = len(g[0])
            for row_i, row in enumerate(g):
                for col_i, bit in enumerate(row):
                    if bit == "1":
                        px = cx + col_i * scale
                        pz = z_bottom + (6 - row_i) * scale
                        self.box(px, px + scale - 1, y0, y1, pz, pz + scale - 1, col, emi=emi)
            cx += (gw + 1) * scale

    def export(self, name: str, cols: int = 16) -> dict:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        H, L, W = self.H, self.L, self.W
        rows = math.ceil(H / cols)
        atlas = np.zeros((rows * L, cols * W, 4), dtype=np.uint8)
        emi_atlas = np.zeros((rows * L, cols * W), dtype=np.uint8)
        has_emi = bool((self.emi > 0).any())
        for z in range(H):
            rr = z // cols
            cc = z % cols
            sl = atlas[rr * L : (rr + 1) * L, cc * W : (cc + 1) * W]
            sl[..., :3] = self.rgb[z]
            sl[..., 3] = np.where(self.occ[z], 255, 0)
            if has_emi:
                emi_atlas[rr * L : (rr + 1) * L, cc * W : (cc + 1) * W] = self.emi[z]

        atlas_path = OUT_DIR / f"{name}_atlas.png"
        Image.fromarray(atlas, mode="RGBA").save(atlas_path, optimize=True)
        if has_emi:
            emi_path = OUT_DIR / f"{name}_emissive.png"
            Image.fromarray(emi_atlas, mode="L").save(emi_path, optimize=True)

        meta = {
            "id": name,
            "slices": H,
            "w": W,
            "h": L,
            "cols": cols,
            "rows": rows,
            "atlasW": cols * W,
            "atlasH": rows * L,
            "voxels": int(self.occ.sum()),
            "gridTotal": int(H * L * W),
            "hasEmissive": has_emi,
            "chibi": False,
            "pedestalHeight": 0,
        }
        (OUT_DIR / f"{name}_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        kb = atlas_path.stat().st_size / 1024
        print(f"  [street] {name:16s} {W}x{L}x{H} ({meta['gridTotal']:9,d} grid / {meta['voxels']:8,d} solid) -> {kb:6.1f} KB")
        return meta


# ============================================================
# 1. FLAGSHIP AI-MART 24H JAPANESE CONVENIENCE STORE
# ============================================================
def build_konbini_store() -> VoxelCanvas:
    W, L, H = 196, 124, 156
    v = VoxelCanvas(W, L, H)

    # Palette
    PLINTH = (76, 84, 102)
    WALL_CREAM = (242, 237, 226)
    WALL_TILE_GROUT = (224, 217, 204)
    INTERIOR_FLOOR = (232, 224, 208)
    INTERIOR_FLOOR_ALT = (218, 210, 195)
    INTERIOR_WALL = (248, 244, 234)
    CEIL_WARM = (255, 246, 222)
    CEIL_LED = (255, 250, 232)
    ROOF_GRAVEL = (118, 124, 136)
    PARAPET = (212, 208, 200)
    TRIM_NAVY = (34, 42, 62)
    FRAME_ALU = (176, 186, 202)
    GLASS_TINT = (178, 226, 248)

    STRIPE_MINT = (34, 214, 148)
    STRIPE_ORANGE = (255, 138, 42)
    STRIPE_CYAN = (56, 196, 255)
    SIGN_BG = (24, 32, 54)

    # Building footprint: x in [8, 188], y in [10, 104] (front wall at y=104, awning overhangs to y=118!)
    bx0, bx1 = 8, 188
    by0, by1 = 10, 104
    roof_z = 114

    # 1) Foundation concrete step & warm checkerboard interior floor
    v.box(bx0 - 2, bx1 + 2, by0 - 2, by1 + 6, 0, 4, PLINTH)
    v.box(bx0 + 4, bx1 - 4, by0 + 4, by1 + 2, 4, 6, INTERIOR_FLOOR)
    # Checkerboard floor tiles inside store
    for tx in range(bx0 + 6, bx1 - 6, 10):
        for ty in range(by0 + 6, by1, 10):
            if ((tx // 10) + (ty // 10)) % 2 == 0:
                v.box(tx, min(bx1 - 6, tx + 8), ty, min(by1 - 1, ty + 8), 6, 6, INTERIOR_FLOOR_ALT)

    # Welcome entrance floor mat (blue-mint mat right inside front doors)
    v.box(106, 146, 94, 106, 5, 6, (44, 96, 148))
    v.box(110, 142, 96, 104, 6, 6, (72, 144, 196))

    # 2) Exterior walls (back, left, right) + architectural tile lines
    v.box(bx0, bx1, by0, by0 + 5, 5, roof_z, WALL_CREAM)      # Back wall
    v.box(bx0, bx0 + 5, by0, by1, 5, roof_z, WALL_CREAM)      # Left wall
    v.box(bx1 - 5, bx1, by0, by1, 5, roof_z, WALL_CREAM)      # Right wall
    # Subtle horizontal porcelain tile joints on exterior walls
    for zt in range(14, roof_z, 12):
        v.box(bx0, bx0, by0, by1, zt, zt, WALL_TILE_GROUT)
        v.box(bx1, bx1, by0, by1, zt, zt, WALL_TILE_GROUT)
        v.box(bx0, bx1, by0, by0, zt, zt, WALL_TILE_GROUT)

    # Dark lower masonry wainscot kickplate
    v.box(bx0 - 1, bx1 + 1, by0 - 1, by0 + 5, 5, 16, PLINTH)
    v.box(bx0 - 1, bx0 + 5, by0 - 1, by1 + 1, 5, 16, PLINTH)
    v.box(bx1 - 5, bx1 + 1, by0 - 1, by1 + 1, 5, 16, PLINTH)

    # 3) Deep 3D Interior Store Furnishings (visible right through the wide panoramic front glass!)
    # Interior warm white walls
    v.box(bx0 + 6, bx1 - 6, by0 + 6, by0 + 7, 7, roof_z - 8, INTERIOR_WALL)

    # Back-wall illuminated Beverage Coolers (x = 18..118, y = 18..32, z = 8..88)
    v.box(18, 120, 18, 30, 7, 88, (226, 234, 244))  # Cooler shell
    v.box(22, 116, 22, 30, 16, 82, (236, 248, 255), emi=200)  # Glowing LED cooler interior backplate!
    # 4 vertical glass cooler door mullions
    for mx in (20, 44, 68, 92, 118):
        v.box(mx, mx + 2, 29, 32, 14, 84, (124, 138, 162))
    # Stocked colorful drink shelves inside cooler (4 tiers!)
    bottle_colors = [
        (56, 189, 248), (248, 113, 113), (74, 222, 128), (250, 204, 21),
        (192, 132, 252), (251, 146, 60), (244, 114, 182), (45, 212, 191),
    ]
    for tier_i, sz in enumerate((22, 38, 54, 70)):
        v.box(21, 117, 22, 30, sz, sz + 1, (186, 198, 214))
        for bx in range(25, 114, 7):
            c = bottle_colors[(bx // 7 + tier_i * 3) % len(bottle_colors)]
            v.box(bx, bx + 3, 25, 29, sz + 2, sz + 11, c, emi=160)
            v.box(bx + 1, bx + 2, 26, 28, sz + 12, sz + 13, (255, 255, 255), emi=180)

    # Central Snack & Bento Display Island (x = 28..96, y = 52..72, z = 7..48)
    v.box(28, 96, 52, 72, 7, 44, (238, 232, 218))
    v.box(28, 96, 61, 63, 7, 52, (212, 204, 190))  # Center spine
    for sz in (18, 30, 42):
        v.box(28, 96, 50, 74, sz, sz + 1, (198, 190, 178))
        # Colorful bento boxes, onigiri triangles & snack bags
        for sx in range(32, 92, 9):
            c1 = bottle_colors[(sx // 9 + sz) % len(bottle_colors)]
            c2 = (255, 242, 210) if (sx // 9) % 2 == 0 else (245, 108, 88)
            v.box(sx, sx + 5, 65, 72, sz + 2, sz + 8, c1)
            v.box(sx + 1, sx + 4, 52, 58, sz + 2, sz + 8, c2)

    # Right-side Checkout Counter + POS + Warm Nikuman/Karaage Food Case (x = 132..180, y = 26..66)
    v.box(134, 178, 34, 56, 7, 36, (232, 224, 210))
    v.box(132, 180, 32, 58, 36, 39, (186, 134, 86))  # Warm oak counter top
    # POS Cash Register monitor (glowing cyan screen)
    v.box(142, 154, 42, 52, 40, 44, (52, 58, 72))
    v.box(143, 153, 45, 48, 44, 54, (44, 52, 66))
    v.box(144, 152, 49, 50, 45, 53, (88, 232, 255), emi=220)
    # Glowing Hot-Food Steamer / Karaage Warmer Box!
    v.box(160, 176, 40, 54, 40, 58, (255, 216, 132), emi=220)
    v.box(160, 176, 40, 54, 57, 59, (214, 72, 58))
    v.box(162, 174, 42, 52, 46, 47, (198, 128, 62))

    # Glowing Interior Ceiling Light Panels (warm daylight LEDs casting cozy glow!)
    v.box(bx0 + 6, bx1 - 6, by0 + 6, by1 - 2, roof_z - 7, roof_z - 3, CEIL_WARM)
    for lx in (28, 76, 126, 162):
        v.box(lx, lx + 20, 36, 88, roof_z - 8, roof_z - 7, CEIL_LED, emi=255)
    # Warm hanging pendant lamps near the front window
    for px in (44, 84, 156):
        v.box(px, px + 1, 82, 83, roof_z - 22, roof_z - 8, TRIM_NAVY)
        v.cyl_z(px + 0.5, 82.5, 4.2, roof_z - 26, roof_z - 22, (242, 168, 76))
        v.cyl_z(px + 0.5, 82.5, 2.8, roof_z - 29, roof_z - 25, (255, 236, 174), emi=255)

    # 4) Front Storefront Facade (y = 100..104): Pillars, Panoramic Windows, Magazine Rack, Sliding Doors
    # Front corner pillars & lower window knee wall
    v.box(bx0, bx0 + 10, by1 - 4, by1, 5, roof_z, WALL_CREAM)
    v.box(bx1 - 10, bx1, by1 - 4, by1, 5, roof_z, WALL_CREAM)
    v.box(bx0 + 10, 102, by1 - 4, by1, 5, 24, WALL_CREAM)   # Left knee wall under big window
    v.box(bx0 + 10, 102, by1 - 4, by1 + 1, 5, 15, PLINTH)
    v.box(150, bx1 - 10, by1 - 4, by1, 5, 24, WALL_CREAM)   # Right knee wall
    v.box(150, bx1 - 10, by1 - 4, by1 + 1, 5, 15, PLINTH)

    # Aluminum storefront mullions & transom beams
    v.box(bx0 + 10, bx1 - 10, by1 - 3, by1, 96, 102, FRAME_ALU)  # Top window header
    v.box(bx0 + 10, 102, by1 - 3, by1, 24, 27, FRAME_ALU)        # Left sill
    v.box(150, bx1 - 10, by1 - 3, by1, 24, 27, FRAME_ALU)        # Right sill
    for mx in (54, 100, 102, 148, 150):
        v.box(mx, mx + 2, by1 - 3, by1, 6 if mx >= 100 else 24, 98, FRAME_ALU)

    # Automatic Sliding Glass Doors (center-right x = 104..148, partially open gap in center!)
    # Left door leaf slightly open, right door leaf slightly open -> warm interior spills out!
    v.box(103, 118, by1 - 2, by1 - 1, 7, 95, FRAME_ALU)
    v.box(106, 115, by1 - 2, by1 - 1, 14, 88, GLASS_TINT, fill=False)  # Open/clear glass pane!
    v.box(105, 116, by1 - 2, by1 - 1, 48, 51, STRIPE_MINT, emi=140)    # Safety glass stripe
    v.box(134, 149, by1 - 2, by1 - 1, 7, 95, FRAME_ALU)
    v.box(137, 146, by1 - 2, by1 - 1, 14, 88, GLASS_TINT, fill=False)
    v.box(136, 147, by1 - 2, by1 - 1, 48, 51, STRIPE_MINT, emi=140)
    # Glowing "OPEN" neon sign hanging inside the left window!
    v.box(24, 48, by1 - 4, by1 - 2, 68, 84, (22, 28, 46))
    v.draw_pixel_text_y(26, by1 - 2, by1 - 1, 72, "OPEN", (255, 88, 148), scale=1, emi=255)
    # Colorful promo poster on right window
    v.box(156, 174, by1 - 2, by1, 42, 72, (255, 244, 206), emi=160)
    v.box(158, 172, by1 - 1, by1, 56, 68, (248, 92, 128), emi=190)
    v.box(158, 172, by1 - 1, by1, 45, 53, (56, 189, 248), emi=180)

    # Interior Magazine Stand right behind left window (classic Konbini!)
    v.box(22, 92, 92, 99, 7, 36, (216, 212, 204))
    for mag_x in range(24, 88, 8):
        mc = bottle_colors[(mag_x // 8) % len(bottle_colors)]
        v.box(mag_x, mag_x + 5, 95, 99, 28, 40, mc, emi=80)

    # 5) Iconic Striped Storefront Awning (overhangs left window y = 104..118, z = 92..106)
    for ay in range(104, 119):
        t = (ay - 104) / 14.0
        az = int(round(104 - t * 12))
        for ax in range(bx0 + 6, 102):
            stripe = ((ax - bx0) // 8) % 2 == 0
            col = (32, 186, 134) if stripe else (252, 248, 238)
            v.box(ax, ax, ay, ay, az, az + 2, col)
    # Scalloped valance edge
    for ax in range(bx0 + 6, 102):
        stripe = ((ax - bx0) // 8) % 2 == 0
        col = (26, 162, 118) if stripe else (238, 232, 220)
        drop = 4 if ((ax % 8) in (2, 3, 4, 5)) else 2
        v.box(ax, ax, 118, 118, 92 - drop, 92, col)

    # 6) Iconic 3-Stripe Illuminated Konbini Fascia Signboard (z = 104..128, wraps front & sides!)
    v.box(bx0 - 3, bx1 + 3, by0 - 2, by1 + 5, 104, 128, (248, 246, 240))
    # Glowing 3-stripe bands wrapping front, left, and right
    for y_face in (by1 + 5, by1 + 4):
        v.box(bx0 - 3, bx1 + 3, y_face, y_face, 120, 124, STRIPE_MINT, emi=255)
        v.box(bx0 - 3, bx1 + 3, y_face, y_face, 114, 118, STRIPE_ORANGE, emi=255)
        v.box(bx0 - 3, bx1 + 3, y_face, y_face, 108, 112, STRIPE_CYAN, emi=255)
    for x_face in (bx0 - 3, bx1 + 3):
        v.box(x_face, x_face, by0 - 2, by1 + 5, 120, 124, STRIPE_MINT, emi=240)
        v.box(x_face, x_face, by0 - 2, by1 + 5, 114, 118, STRIPE_ORANGE, emi=240)
        v.box(x_face, x_face, by0 - 2, by1 + 5, 108, 112, STRIPE_CYAN, emi=240)
    # Trim cap above and below fascia
    v.box(bx0 - 4, bx1 + 4, by0 - 3, by1 + 6, 127, 129, TRIM_NAVY)
    v.box(bx0 - 4, bx1 + 4, by0 - 3, by1 + 6, 103, 105, TRIM_NAVY)

    # Center Hero Glowing Marquee Box: "AI-24H"
    v.box(58, 146, by1 + 3, by1 + 9, 106, 128, SIGN_BG)
    v.box(59, 145, by1 + 8, by1 + 9, 126, 127, STRIPE_CYAN, emi=255)
    v.box(59, 145, by1 + 8, by1 + 9, 107, 108, STRIPE_MINT, emi=255)
    v.draw_pixel_text_y(66, by1 + 8, by1 + 10, 110, "AI-24H", (255, 250, 236), scale=2, emi=255)

    # 7) Rooftop Parapet, Gravel Roof, AC Condenser Units & Vent Ducts (z = 114..155)
    v.box(bx0, bx1, by0, by1, roof_z, roof_z + 4, ROOF_GRAVEL)
    # Recessed parapet wall around roof perimeter
    v.box(bx0 - 2, bx1 + 2, by0 - 2, by0 + 3, roof_z + 4, 134, PARAPET)
    v.box(bx0 - 2, bx0 + 3, by0 - 2, by1 + 2, roof_z + 4, 134, PARAPET)
    v.box(bx1 - 3, bx1 + 2, by0 - 2, by1 + 2, roof_z + 4, 134, PARAPET)
    v.box(bx0 - 2, bx1 + 2, by1 - 2, by1 + 3, roof_z + 4, 134, PARAPET)
    # Dark coping cap
    v.box(bx0 - 3, bx1 + 3, by0 - 3, by0 + 3, 134, 136, TRIM_NAVY)
    v.box(bx0 - 3, bx0 + 3, by0 - 3, by1 + 3, 134, 136, TRIM_NAVY)
    v.box(bx1 - 3, bx1 + 3, by0 - 3, by1 + 3, 134, 136, TRIM_NAVY)

    # Rooftop Twin AC Outdoor Condenser Units
    for ac_x in (28, 66):
        v.box(ac_x, ac_x + 28, 24, 48, roof_z + 5, roof_z + 28, (214, 218, 224))
        v.box(ac_x + 2, ac_x + 26, 26, 46, roof_z + 28, roof_z + 30, (172, 178, 190))
        # Dark circular fan grille on front (+y) of AC
        v.cyl_y(ac_x + 14, roof_z + 16, 8.5, 47, 49, (46, 52, 64))
        v.cyl_y(ac_x + 14, roof_z + 16, 3.0, 48, 49, (92, 100, 114))
        # Cooling pipes
        v.box(ac_x + 28, ac_x + 34, 34, 37, roof_z + 6, roof_z + 10, (144, 150, 162))

    # Rooftop Stainless Exhaust Duct & Skylight/Access Hatch
    v.box(122, 164, 24, 52, roof_z + 5, roof_z + 22, (186, 194, 206))
    v.box(126, 160, 28, 48, roof_z + 22, roof_z + 26, (148, 156, 172))
    v.box(164, 174, 34, 44, roof_z + 8, roof_z + 18, (158, 166, 180))

    # Rooftop Glowing "AI-MART" Elevated Neon Crown Sign (z = 132..154)
    v.box(68, 72, 74, 78, roof_z + 4, 146, TRIM_NAVY)
    v.box(134, 138, 74, 78, roof_z + 4, 146, TRIM_NAVY)
    v.box(52, 154, 72, 80, 134, 154, SIGN_BG)
    v.box(53, 153, 79, 81, 152, 153, STRIPE_ORANGE, emi=255)
    v.box(53, 153, 79, 81, 135, 136, STRIPE_CYAN, emi=255)
    v.draw_pixel_text_y(60, 79, 81, 137, "AI MART", (255, 246, 218), scale=2, emi=255)

    # 8) Side-Alley Details (left exterior wall: delivery crates & rainwater drainpipe)
    # Rainwater pipe
    v.cyl_z(bx0 - 2, by0 + 10, 2.2, 5, roof_z + 4, (132, 140, 154))
    # Stacked blue & yellow Japanese plastic delivery crates on right back corner
    v.box(bx0 - 6, bx0 - 1, 44, 62, 5, 16, (52, 128, 214))
    v.box(bx0 - 5, bx0 - 1, 46, 60, 16, 26, (238, 182, 56))
    v.box(bx0 - 6, bx0 - 1, 66, 82, 5, 15, (52, 128, 214))

    return v


# ============================================================
# 2. JAPANESE RED-AND-WHITE DRINK VENDING MACHINE
# ============================================================
def build_drink_vending() -> VoxelCanvas:
    W, L, H = 60, 44, 116
    v = VoxelCanvas(W, L, H)
    RED = (218, 56, 64)
    RED_DARK = (176, 38, 46)
    WHITE = (244, 242, 238)
    DARK = (42, 48, 64)
    # Legs & main cabinet
    for lx in (8, 48):
        for ly in (8, 34):
            v.box(lx, lx + 4, ly, ly + 4, 0, 5, DARK)
    v.box(6, 54, 6, 38, 5, 110, WHITE)
    v.box(6, 54, 6, 38, 104, 112, RED)
    v.box(6, 12, 6, 38, 5, 108, RED)
    v.box(48, 54, 6, 38, 5, 108, RED)
    v.box(6, 54, 6, 12, 5, 108, RED_DARK)
    # Glowing drink showcase window (front +y = 36..39, z = 54..98)
    v.box(12, 48, 32, 39, 54, 98, (236, 248, 255), emi=235)
    v.box(10, 50, 38, 40, 52, 54, DARK)
    v.box(10, 50, 38, 40, 98, 100, DARK)
    # 3 shelves of tiny colorful pixel beverage cans + glowing blue/red hot-cold buttons
    can_cols = [(56, 189, 248), (248, 113, 113), (74, 222, 128), (250, 204, 21), (251, 146, 60), (168, 85, 247)]
    for ti, sz in enumerate((58, 72, 86)):
        v.box(12, 48, 35, 39, sz - 2, sz - 1, (164, 174, 190))
        for cx in range(14, 46, 5):
            c = can_cols[(cx // 5 + ti * 2) % len(can_cols)]
            v.box(cx, cx + 3, 35, 38, sz, sz + 8, c, emi=190)
            # Hot (red) or Cold (cyan) indicator button under each can
            btn_c = (255, 78, 78) if ti == 0 else (56, 212, 255)
            v.box(cx + 1, cx + 2, 38, 40, sz - 4, sz - 3, btn_c, emi=255)
    # Coin slot, bill acceptor & digital price LED
    v.box(36, 46, 37, 40, 34, 46, DARK)
    v.box(38, 44, 39, 40, 42, 44, (82, 255, 152), emi=255)
    # Recessed dark pickup chute at bottom
    v.box(14, 46, 30, 39, 12, 26, (30, 34, 46))
    v.box(14, 46, 37, 40, 25, 27, (176, 184, 198))
    return v


# ============================================================
# 3. JAPANESE K-CAR DELIVERY VAN (MINT & CREAM)
# ============================================================
def build_kei_van() -> VoxelCanvas:
    W, L, H = 126, 62, 82
    v = VoxelCanvas(W, L, H)
    MINT = (116, 206, 186)
    MINT_DARK = (76, 168, 148)
    CREAM = (248, 244, 232)
    BUMPER = (58, 66, 82)
    TIRE = (34, 38, 48)
    RIM = (212, 218, 228)
    GLASS = (68, 92, 126)
    GLASS_HI = (146, 198, 236)
    INTERIOR = (52, 58, 74)

    # Boxy Japanese Kei Van facing +x (front at x = 114, rear at x = 10)
    # Lower mint body (z = 14..42)
    v.box(12, 114, 10, 52, 14, 42, MINT)
    v.box(10, 116, 9, 53, 13, 18, BUMPER)       # Wrap-around bumper
    v.box(12, 114, 9, 53, 39, 41, MINT_DARK)    # Beltline trim
    # Side orange/cyan Konbini delivery stripe!
    v.box(20, 88, 9, 53, 28, 32, (255, 142, 48))
    v.box(20, 88, 9, 53, 25, 27, (56, 196, 255))

    # Upper cream cabin (z = 42..70) with gentle sloped nose
    v.box(14, 104, 11, 51, 42, 68, CREAM)
    for dz in range(0, 24):
        x_nose = int(round(114 - dz * 0.42))
        v.box(100, x_nose, 11, 51, 42 + dz, 42 + dz, CREAM)
    # Roof bevel
    v.box(18, 100, 14, 48, 68, 71, CREAM)

    # Dark interior + windows
    v.box(20, 96, 15, 47, 43, 64, INTERIOR)
    # Front windshield (sloped, tinted glossy glass!)
    for dz in range(3, 21):
        x_nose = int(round(114 - dz * 0.42))
        v.box(x_nose - 2, x_nose, 15, 47, 42 + dz, 42 + dz, GLASS)
        if dz in (15, 16, 17):
            v.box(x_nose, x_nose, 20, 32, 42 + dz, 42 + dz, GLASS_HI)
    # Side cab & cargo windows
    v.box(78, 98, 10, 52, 45, 63, GLASS)
    v.box(24, 68, 10, 52, 46, 62, GLASS)
    # Rear window
    v.box(13, 15, 16, 46, 46, 62, GLASS)

    # Glowing Warm Headlights (front x=114..116) & Amber Blinkers
    v.box(113, 116, 13, 21, 24, 33, (255, 244, 198), emi=255)
    v.box(113, 116, 41, 49, 24, 33, (255, 244, 198), emi=255)
    v.box(113, 115, 12, 15, 21, 23, (255, 168, 42), emi=220)
    v.box(113, 115, 47, 50, 21, 23, (255, 168, 42), emi=220)
    # Front grille & white Japanese Kei yellow license plate!
    v.box(114, 116, 23, 39, 24, 31, (44, 50, 62))
    v.box(115, 117, 26, 36, 15, 21, (250, 216, 68))

    # Glowing Red Taillights (rear x=10..12)
    v.box(10, 12, 13, 19, 22, 34, (255, 58, 68), emi=255)
    v.box(10, 12, 43, 49, 22, 34, (255, 58, 68), emi=255)
    v.box(10, 11, 26, 36, 15, 21, (250, 216, 68))

    # Roof Cargo Rack + Stacked Delivery Boxes!
    v.box(24, 86, 16, 46, 71, 73, (88, 96, 112))
    v.box(26, 84, 18, 44, 71, 73, (88, 96, 112), fill=False)
    v.box(32, 54, 21, 41, 71, 80, (214, 168, 112))  # Cardboard delivery box
    v.box(58, 76, 22, 38, 71, 78, (64, 148, 224))   # Blue Konbini crate

    # Side mirrors
    v.box(96, 102, 5, 10, 44, 51, BUMPER)
    v.box(96, 102, 52, 57, 44, 51, BUMPER)

    # 4 Wheels (with wheel arches carved cleanly)
    for wx in (32, 94):
        # Carve wheel wells
        v.cyl_y(wx, 13, 13.5, 8, 17, TIRE, fill=False)
        v.cyl_y(wx, 13, 13.5, 45, 54, TIRE, fill=False)
        # Left & right rubber tires + alloy rims
        for wy0, wy1 in ((7, 15), (47, 55)):
            v.cyl_y(wx, 12, 11.5, wy0, wy1, TIRE)
            v.cyl_y(wx, 12, 6.0, wy0 if wy0 < 20 else wy1 - 1, wy0 + 1 if wy0 < 20 else wy1, RIM)
            v.cyl_y(wx, 12, 2.2, wy0 if wy0 < 20 else wy1 - 1, wy0 + 1 if wy0 < 20 else wy1, BUMPER)
    return v


# ============================================================
# 4. JAPANESE STREET SAKURA TREE IN CURB PLANTER
# ============================================================
def build_sakura_tree() -> VoxelCanvas:
    W, L, H = 92, 92, 152
    v = VoxelCanvas(W, L, H)
    cx, cy = 46, 46
    # Stone curb tree planter + dark rich soil
    v.box(26, 66, 26, 66, 0, 10, (148, 154, 166))
    v.box(30, 62, 30, 62, 4, 11, (76, 58, 46))
    # Cute little curb shrubs & clover
    for sx, sy in ((34, 34), (56, 36), (35, 56), (57, 55)):
        v.sphere(sx, sy, 12, 5.5, 5.5, 4.5, (68, 148, 86))

    # Organic gently curving dark cherry-bark trunk
    BARK1 = (88, 60, 52)
    BARK2 = (68, 44, 38)
    for z in range(9, 88):
        t = (z - 9) / 79.0
        tx = cx + math.sin(t * 2.1) * 3.5
        ty = cy + math.cos(t * 1.7) * 2.5
        r = max(3.6, 8.2 * (1.0 - 0.55 * t))
        v.cyl_z(tx, ty, r, z, z, BARK1 if (z % 5 != 0) else BARK2)

    # 4 Main spreading branches
    branches = [
        (cx - 18, cy - 10, 102),
        (cx + 18, cy - 8, 106),
        (cx - 10, cy + 18, 98),
        (cx + 14, cy + 16, 104),
    ]
    for bx, by, bz in branches:
        for i in range(24):
            u = i / 23.0
            px = cx + (bx - cx) * u
            py = cy + (by - cy) * u
            pz = 74 + (bz - 74) * u
            v.sphere(px, py, pz, 3.6 - u * 1.4, 3.6 - u * 1.4, 3.6 - u * 1.4, BARK1)

    # Lush multi-layered Sakura Pink Blossom Clouds!
    clusters = [
        (46, 46, 124, 28, 28, 22),
        (28, 40, 106, 22, 22, 18),
        (64, 42, 110, 22, 20, 18),
        (42, 62, 104, 22, 20, 17),
        (56, 60, 108, 20, 20, 17),
        (36, 28, 110, 20, 18, 16),
        (60, 30, 114, 18, 18, 16),
        (46, 46, 138, 18, 18, 12),
    ]
    zz, yy, xx = np.mgrid[0:H, 0:L, 0:W]
    noise = _hash3(xx, yy, zz, seed=77)
    canopy = np.zeros((H, L, W), dtype=bool)
    for px, py, pz, rx, ry, rz in clusters:
        d2 = ((xx - px) / rx) ** 2 + ((yy - py) / ry) ** 2 + ((zz - pz) / rz) ** 2
        # Organic bumpy pixel-art leaf silhouette
        canopy |= d2 <= (0.86 + noise * 0.28)
    # Remove any low stray pixels
    canopy[:84] = False
    v.occ |= canopy
    # Rich 4-tone sakura palette shaded by height + hash
    h_norm = np.clip((zz - 86) / 62.0, 0.0, 1.0)
    v.rgb[canopy & (h_norm < 0.32)] = (218, 124, 158)
    v.rgb[canopy & (h_norm >= 0.32) & (h_norm < 0.62)] = (244, 162, 192)
    v.rgb[canopy & (h_norm >= 0.62) & (h_norm < 0.85)] = (255, 196, 218)
    v.rgb[canopy & (h_norm >= 0.85)] = (255, 226, 238)
    # Occasional bright petal sparkles
    v.rgb[canopy & (noise > 0.84)] = (255, 238, 244)
    return v


# ============================================================
# 5. RETRO JAPANESE STREET LAMP (HIGH-RES)
# ============================================================
def build_street_lamp() -> VoxelCanvas:
    W, L, H = 34, 34, 156
    v = VoxelCanvas(W, L, H)
    cx, cy = 17, 17
    IRON = (50, 58, 80)
    IRON_HI = (72, 84, 112)
    # Fluted plinth base
    v.cyl_z(cx, cy, 7.2, 0, 6, IRON)
    v.cyl_z(cx, cy, 5.2, 6, 16, IRON_HI)
    v.cyl_z(cx, cy, 3.6, 16, 24, IRON)
    # Slender iron pole
    v.cyl_z(cx, cy, 2.3, 24, 140, IRON)
    # Glowing cyan neon accent ring mid-pole
    v.cyl_z(cx, cy, 2.9, 78, 83, (74, 228, 255), emi=255)
    # Curved arm extending toward +x
    for i in range(13):
        px = cx + i
        pz = 138 + int(round(math.sin((i / 12.0) * math.pi) * 6))
        v.sphere(px, cy, pz, 1.8, 1.8, 1.8, IRON_HI)
    # Retro lantern hood + glowing warm amber glass globe
    lx = cx + 11
    v.cyl_z(lx, cy, 6.2, 134, 137, IRON)
    v.cyl_z(lx, cy, 3.5, 137, 140, IRON_HI)
    v.cyl_z(lx, cy, 4.4, 120, 133, (255, 232, 154), emi=255)
    v.cyl_z(lx, cy, 2.8, 117, 120, (255, 198, 98), emi=255)
    return v


# ============================================================
# 6. ICONIC JAPANESE CONCRETE UTILITY POLE + TRAFFIC MIRROR
# ============================================================
def build_utility_pole() -> VoxelCanvas:
    W, L, H = 44, 44, 192
    v = VoxelCanvas(W, L, H)
    cx, cy = 22, 22
    CONC = (164, 168, 174)
    CONC_DARK = (134, 138, 146)
    STEEL = (74, 82, 98)
    # Tapered concrete pole
    for z in range(0, 190):
        r = max(3.0, 5.2 - (z / 190.0) * 2.0)
        v.cyl_z(cx, cy, r, z, z, CONC if (z % 18 > 2) else CONC_DARK)
    # Yellow/black warning stripes near bottom
    for z in range(18, 42):
        col = (244, 204, 42) if ((z // 4) % 2 == 0) else (36, 40, 48)
        v.cyl_z(cx, cy, 5.2, z, z, col)
    # Glowing vertical shop address sign ("AI")
    v.box(cx + 4, cx + 11, cy - 3, cy + 3, 62, 108, (246, 248, 255), emi=220)
    v.box(cx + 5, cx + 10, cy - 3, cy + 3, 96, 106, (34, 214, 148), emi=240)
    v.box(cx + 5, cx + 10, cy - 3, cy + 3, 64, 72, (56, 196, 255), emi=240)
    # Iconic Japanese Orange Convex Street Safety Mirror!
    v.box(cx - 12, cx - 3, cy - 1, cy + 1, 96, 98, STEEL)
    v.cyl_y(cx - 12, 98, 7.2, cy - 2, cy + 1, (246, 118, 36))
    v.cyl_y(cx - 12, 98, 5.4, cy + 1, cy + 2, (206, 228, 246))
    # Pole-mounted transformer drum
    v.cyl_z(cx - 8, cy, 6.2, 126, 152, (98, 108, 122))
    v.cyl_z(cx - 8, cy, 6.6, 152, 155, STEEL)
    # Two steel cross-arms with white ceramic insulators
    for az in (164, 180):
        v.box(cx - 18, cx + 18, cy - 2, cy + 2, az, az + 3, STEEL)
        for ix in (cx - 15, cx - 7, cx + 7, cx + 15):
            v.cyl_z(ix, cy, 1.8, az + 3, az + 7, (232, 238, 246))
    return v


# ============================================================
# 7. JAPANESE CROSSWALK TRAFFIC LIGHT (GLOWING LED SIGNALS)
# ============================================================
def build_traffic_light() -> VoxelCanvas:
    W, L, H = 54, 36, 180
    v = VoxelCanvas(W, L, H)
    POLE = (158, 166, 178)
    HOUSING = (44, 50, 62)
    # Pole at x=42, y=18
    v.cyl_z(42, 18, 4.4, 0, 12, (92, 98, 110))
    v.cyl_z(42, 18, 3.0, 12, 174, POLE)
    # Horizontal cantilever arm toward -x (over the road)
    v.box(10, 43, 16, 20, 156, 160, POLE)
    v.box(10, 43, 16, 20, 168, 171, POLE)
    # Horizontal 3-lamp Japanese vehicle signal head
    v.box(8, 36, 13, 23, 154, 172, HOUSING)
    # Green, Amber, Red glowing LED lamps (facing +y and -y)
    v.cyl_y(14, 163, 3.4, 21, 24, (46, 242, 138), emi=255)   # Green GO!
    v.cyl_y(22, 163, 3.4, 21, 24, (255, 196, 48), emi=110)   # Amber dim
    v.cyl_y(30, 163, 3.4, 21, 24, (255, 68, 76), emi=110)    # Red dim
    # Pedestrian walk signal box halfway down the pole
    v.box(34, 42, 10, 26, 98, 126, HOUSING)
    v.box(35, 41, 24, 27, 114, 122, (255, 76, 76), emi=140)
    v.box(35, 41, 24, 27, 102, 110, (56, 242, 168), emi=255)
    return v


# ============================================================
# 8. OUTDOOR KONBINI PATIO UMBRELLA TABLE + CHAIRS
# ============================================================
def build_patio_set() -> VoxelCanvas:
    W, L, H = 64, 64, 94
    v = VoxelCanvas(W, L, H)
    cx, cy = 32, 32
    WOOD = (186, 134, 82)
    WOOD_DARK = (138, 92, 52)
    IRON = (58, 66, 82)
    # Table base & top
    v.cyl_z(cx, cy, 8.5, 0, 3, IRON)
    v.cyl_z(cx, cy, 2.2, 3, 90, IRON)
    v.cyl_z(cx, cy, 16.5, 28, 31, WOOD)
    # 2 cute iced coffee cups & glowing warm mini lantern on table
    v.cyl_z(cx - 7, cy + 5, 2.2, 31, 38, (246, 242, 232))
    v.cyl_z(cx - 7, cy + 5, 1.5, 38, 41, (56, 196, 255))
    v.cyl_z(cx + 8, cy - 4, 2.2, 31, 38, (246, 242, 232))
    v.cyl_z(cx + 2, cy + 2, 2.6, 31, 40, (255, 224, 136), emi=255)
    # 2 cute cafe chairs (left & right)
    for sx in (-20, 20):
        px = cx + sx
        v.box(px - 6, px + 6, cy - 6, cy + 6, 16, 19, WOOD)
        for dx in (-5, 5):
            for dy in (-5, 5):
                v.box(px + dx, px + dx + 1, cy + dy, cy + dy + 1, 0, 16, IRON)
        bx = px - 6 if sx < 0 else px + 5
        v.box(bx, bx + 1, cy - 6, cy + 6, 19, 34, WOOD_DARK)
    # Striped Mint & Cream Patio Umbrella Canopy (z = 66..92)
    for z in range(68, 92):
        t = (z - 68) / 23.0
        r_out = 29.0 * (1.0 - t * 0.92)
        r_in = max(0.0, r_out - 3.0)
        yy, xx = np.mgrid[0:L, 0:W]
        dist = np.hypot(xx - cx, yy - cy)
        m = (dist <= r_out) & (dist >= r_in)
        ang = (np.arctan2(yy - cy, xx - cx) + math.pi) / (2 * math.pi)
        stripe = ((ang * 8).astype(np.int32) % 2) == 0
        v.occ[z][m] = True
        v.rgb[z][m & stripe] = (38, 196, 146)
        v.rgb[z][m & (~stripe)] = (252, 248, 238)
    return v


# ============================================================
# 9-12. COMPACT STREET PROPS (POSTBOX, TRASH BINS, NOBORI, BICYCLE)
# ============================================================
def build_postbox() -> VoxelCanvas:
    W, L, H = 30, 30, 76
    v = VoxelCanvas(W, L, H)
    cx, cy = 15, 15
    RED = (218, 46, 52)
    RED_HI = (242, 74, 78)
    v.cyl_z(cx, cy, 8.0, 0, 6, (88, 94, 106))
    v.cyl_z(cx, cy, 4.8, 6, 32, RED)
    v.cyl_z(cx, cy, 8.6, 32, 64, RED)
    v.cyl_z(cx, cy, 9.6, 64, 68, RED_HI)
    v.sphere(cx, cy, 68, 9.0, 9.0, 6.0, RED_HI)
    # Mail slot & white postal T-mark on front (+y)
    v.box(cx - 5, cx + 5, cy + 7, cy + 9, 54, 57, (30, 34, 44))
    v.box(cx - 4, cx + 4, cy + 8, cy + 9, 44, 46, (252, 250, 246))
    v.box(cx - 1, cx + 1, cy + 8, cy + 9, 38, 44, (252, 250, 246))
    return v


def build_trash_bins() -> VoxelCanvas:
    W, L, H = 48, 28, 46
    v = VoxelCanvas(W, L, H)
    # Left bin: Burnable (warm cream + orange lid); Right bin: PET/Cans (cream + blue lid)
    for bx, lid in ((4, (242, 134, 52)), (26, (56, 168, 236))):
        v.box(bx, bx + 18, 4, 24, 0, 36, (236, 234, 228))
        v.box(bx - 1, bx + 19, 3, 25, 36, 44, lid)
        v.box(bx + 4, bx + 14, 20, 25, 28, 34, (42, 48, 62))  # Throw-in slot
    return v


def build_nobori_flag() -> VoxelCanvas:
    W, L, H = 28, 18, 106
    v = VoxelCanvas(W, L, H)
    # Water-filled white base block
    v.box(8, 20, 4, 14, 0, 12, (226, 232, 240))
    # Pole + top horizontal arm
    v.box(6, 7, 8, 9, 12, 104, (236, 240, 246))
    v.box(6, 24, 8, 9, 102, 104, (236, 240, 246))
    # Colorful fluttering banner cloth (orange/mint/cream stripes)
    for z in range(28, 102):
        wave_y = int(round(9 + math.sin(z * 0.14) * 1.6))
        if z > 84 or z < 40:
            col = (255, 118, 56)
        elif z % 12 < 4:
            col = (42, 206, 152)
        else:
            col = (254, 248, 236)
        v.box(9, 23, wave_y, wave_y + 1, z, z, col, emi=90 if col == (254, 248, 236) else 0)
    return v


def build_bicycle() -> VoxelCanvas:
    W, L, H = 56, 24, 46
    v = VoxelCanvas(W, L, H)
    FRAME = (236, 108, 124)
    TIRE = (36, 40, 50)
    RIM = (196, 204, 216)
    cy = 12
    # Two spoked wheels
    for wx in (12, 44):
        v.cyl_y(wx, 12, 10.5, cy - 1, cy + 1, TIRE)
        v.cyl_y(wx, 12, 7.6, cy - 1, cy + 1, RIM, fill=False)
        v.cyl_y(wx, 12, 2.0, cy - 1, cy + 1, RIM)
    # Frame tubes
    for i in range(24):
        u = i / 23.0
        v.box(12 + u * 16, 13 + u * 16, cy - 1, cy + 1, 12 + u * 16, 14 + u * 16, FRAME)
        v.box(28 + u * 14, 29 + u * 14, cy - 1, cy + 1, 28 - u * 6, 30 - u * 6, FRAME)
        v.box(14 + u * 26, 15 + u * 26, cy - 1, cy + 1, 14 + u * 12, 16 + u * 12, FRAME)
    # Saddle, handlebars & front wire basket!
    v.box(22, 30, cy - 2, cy + 2, 30, 33, (78, 52, 42))
    v.box(39, 43, cy - 1, cy + 1, 24, 38, RIM)
    v.box(38, 42, cy - 8, cy + 8, 37, 39, RIM)
    v.box(44, 52, cy - 5, cy + 5, 25, 34, (198, 156, 98))  # Rattan front basket
    v.box(45, 51, cy - 4, cy + 4, 27, 34, (198, 156, 98), fill=False)
    return v


def main() -> None:
    print("Building Complete Japanese Konbini Street Ultra-HD Voxel Library...")
    builders = [
        ("konbini_store", build_konbini_store, 14),
        ("drink_vending", build_drink_vending, 12),
        ("kei_van", build_kei_van, 10),
        ("sakura_tree", build_sakura_tree, 14),
        ("street_lamp", build_street_lamp, 14),
        ("utility_pole", build_utility_pole, 16),
        ("traffic_light", build_traffic_light, 15),
        ("patio_set", build_patio_set, 10),
        ("postbox", build_postbox, 10),
        ("trash_bins", build_trash_bins, 8),
        ("nobori_flag", build_nobori_flag, 12),
        ("bicycle", build_bicycle, 8),
    ]
    manifest = {}
    total_grid = 0
    total_solid = 0
    for name, fn, cols in builders:
        vol = fn()
        meta = vol.export(name, cols=cols)
        manifest[name] = meta
        total_grid += meta["gridTotal"]
        total_solid += meta["voxels"]
    (OUT_DIR / "street_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"DONE! 12 street assets: {total_grid:,} grid voxels / {total_solid:,} solid voxels -> {OUT_DIR}")


if __name__ == "__main__":
    main()
