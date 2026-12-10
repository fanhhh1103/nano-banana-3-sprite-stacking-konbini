#!/usr/bin/env python3
"""Build self-contained Ultra-HD AI-Chan Pixel Konbini Street Studio (viewer/index.html)
powered by WebGL2 GPU instanced sprite-stacking (zero 3D meshes, >100x voxel detail).
"""

from __future__ import annotations

import base64
import io
import json
import math
from pathlib import Path

from PIL import Image

BASE = Path(__file__).resolve().parents[1]
UHD_DIR = BASE / "uhd_assets"
STREET_DIR = UHD_DIR / "street"
SLICE_DIR = BASE / "slices"
RAW_DIR = BASE / "raw_flow"


def encode_png_path(path: Path) -> str:
    data = path.read_bytes()
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


def encode_strip_as_atlas(strip_path: Path, count: int, cols: int = 8) -> dict:
    """Convert legacy 1D horizontal slice strip (for v01 raw baseline) into tile-grid atlas metadata."""
    im = Image.open(strip_path).convert("RGBA")
    sw = im.width // count
    sh = im.height
    rows = math.ceil(count / cols)
    atlas = Image.new("RGBA", (cols * sw, rows * sh), (0, 0, 0, 0))
    for z in range(count):
        rr, cc = z // cols, z % cols
        atlas.paste(im.crop((z * sw, 0, (z + 1) * sw, sh)), (cc * sw, rr * sh))
    buf = io.BytesIO()
    atlas.save(buf, format="PNG", optimize=True)
    uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    return {
        "slices": count,
        "w": sw,
        "h": sh,
        "cols": cols,
        "rows": rows,
        "atlasW": cols * sw,
        "atlasH": rows * sh,
        "voxels": 0,
        "gridTotal": count * sw * sh,
        "chibi": False,
        "pedestalHeight": 0,
        "hasEmissive": False,
        "atlas": uri,
        "emissive": None,
    }


def make_clean_4view_strip(raw_path: Path, max_w: int = 760) -> str:
    import numpy as np

    im = Image.open(raw_path).convert("RGBA")
    arr = np.array(im)
    non_white = (arr[..., 0] < 248) | (arr[..., 1] < 248) | (arr[..., 2] < 248)
    ys, xs = np.nonzero(non_white)
    if len(xs):
        pad = 24
        y0, y1 = max(0, int(ys.min()) - pad), min(arr.shape[0], int(ys.max()) + pad)
        x0, x1 = max(0, int(xs.min()) - pad), min(arr.shape[1], int(xs.max()) + pad)
        im = im.crop((x0, y0, x1, y1))
    if im.width > max_w:
        nh = round(im.height * max_w / im.width)
        im = im.resize((max_w, nh), Image.LANCZOS)
    buf = io.BytesIO()
    im.convert("RGB").save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def load_uhd_asset(asset_id: str, prefix: Path, *, name: str = "", subtitle: str = "",
                   accent: str = "#3b82f6", raw_path: Path | None = None,
                   eye_band: tuple[float, float] | None = None) -> dict:
    meta = json.loads(Path(f"{prefix}_meta.json").read_text(encoding="utf-8"))
    atlas_uri = encode_png_path(Path(f"{prefix}_atlas.png"))
    emi_path = Path(f"{prefix}_emissive.png")
    emi_uri = encode_png_path(emi_path) if emi_path.exists() else None
    out = {
        "id": asset_id,
        "name": name or asset_id,
        "subtitle": subtitle or f"{meta['slices']} Slices · {meta['w']}×{meta['h']}",
        "accent": accent,
        **meta,
        "atlas": atlas_uri,
        "emissive": emi_uri,
    }
    if raw_path and raw_path.exists():
        out["views4"] = make_clean_4view_strip(raw_path)
    if eye_band:
        out["eyeBand"] = list(eye_band)
    return out


def main() -> None:
    heroes = [
        load_uhd_asset(
            "dafeiyu", UHD_DIR / "dafeiyu",
            name="DeepSeek · 大肥鱼",
            subtitle="209 Slices · 79×79 · 1.30M Voxels",
            accent="#3b82f6",
            raw_path=RAW_DIR / "02_dafeiyu_clean_4view.png",
            eye_band=(0.56, 0.65),
        ),
        load_uhd_asset(
            "machine", UHD_DIR / "machine",
            name="AI-Chan 盲盒贩卖机",
            subtitle="180 Slices · 53×67 · 639K Voxels",
            accent="#ec4899",
            raw_path=RAW_DIR / "05_blindbox_machine_4view.png",
        ),
        load_uhd_asset(
            "daju", UHD_DIR / "daju",
            name="Claude · 大橘 × Clawd",
            subtitle="209 Slices · 74×68 · 1.05M Voxels",
            accent="#ea580c",
            raw_path=RAW_DIR / "03_daju_clawd_4view.png",
            eye_band=(0.58, 0.67),
        ),
        load_uhd_asset(
            "hakimi", UHD_DIR / "hakimi",
            name="Gemini · 哈基米 × Banana",
            subtitle="215 Slices · 70×76 · 1.14M Voxels",
            accent="#8b5cf6",
            raw_path=RAW_DIR / "04_hakimi_banana_4view.png",
            eye_band=(0.56, 0.65),
        ),
    ]

    raw_v01 = {
        "id": "dafeiyu_v01",
        "name": "DeepSeek · v01 Raw",
        "subtitle": "48 Slices · 26×28 (Raw Default)",
        "accent": "#64748b",
        "views4": make_clean_4view_strip(RAW_DIR / "01_dafeiyu_4view.png"),
        **encode_strip_as_atlas(SLICE_DIR / "dafeiyu_v01_raw_slices.png", 48, cols=8),
    }

    street_names = [
        "konbini_store", "drink_vending", "kei_van", "sakura_tree",
        "street_lamp", "utility_pole", "traffic_light", "patio_set",
        "postbox", "trash_bins", "nobori_flag", "bicycle",
    ]
    street = [load_uhd_asset(n, STREET_DIR / n) for n in street_names]

    total_grid = sum(a["gridTotal"] for a in heroes) + sum(a["gridTotal"] for a in street)
    # Count instanced scene total (e.g. 2 sakura trees, 2 lamps, 2 utility poles, 2 nobori flags + ground)
    scene_grid = total_grid + (
        next(a["gridTotal"] for a in street if a["id"] == "sakura_tree")
        + next(a["gridTotal"] for a in street if a["id"] == "street_lamp") * 2
        + next(a["gridTotal"] for a in street if a["id"] == "utility_pole")
        + next(a["gridTotal"] for a in street if a["id"] == "nobori_flag")
        + 440 * 360 * 24  # high-res street ground slab
    )

    payload = {
        "heroes": heroes,
        "rawV01": raw_v01,
        "street": street,
        "stats": {
            "uniqueGridVoxels": total_grid,
            "sceneGridVoxels": scene_grid,
            "oldSceneGridVoxels": 646000,
        },
    }

    tpl_path = BASE / "scripts" / "studio_template.html"
    out_path = BASE / "viewer" / "index.html"
    html = tpl_path.read_text(encoding="utf-8")
    marker = "/*__STUDIO_DATA__*/null"
    assert marker in html, "Marker /*__STUDIO_DATA__*/null not found in studio_template.html"
    out_path.write_text(html.replace(marker, json.dumps(payload), 1), encoding="utf-8")
    size_kb = out_path.stat().st_size / 1024
    print(f"Built {out_path} ({size_kb:.1f} KB, {len(heroes)} UHD heroes + {len(street)} street assets, scene={scene_grid:,} grid voxels)")


if __name__ == "__main__":
    main()
