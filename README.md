# Nano Banana 3 × WebGL2 Sprite-Stacking Konbini Street

> **Zero 3D modeling software.** Turn 4 orthographic pixel-art views into living, blinking, hopping 360° voxel figurines and a complete interactive Japanese convenience store street (`AI-MART 24H`), running at 60fps in a single zero-dependency WebGL2 HTML file.

- **Live Playable Demo (GitHub Pages)**: https://fanhhh1103.github.io/nano-banana-3-sprite-stacking-konbini/
- **Prior Art / Upstream Base (MIT)**: [danielwh2/sprite-stacking](https://github.com/danielwh2/sprite-stacking)
- **Author**: Evan ([@evanpunk2077](https://x.com/evanpunk2077))

![Technical Breakdown](preview/breakdown.png)

## Highlights

- **Zero Horizontal Discontinuity + Crisp Pixel-Art Soul**: Carves 4-view Nano Banana 3 sheets into 209–215 continuous 3D-SDF slices (`~1.3M` voxels per figurine) rendered via WebGL2 `TEXTURE_2D_ARRAY` with `2×` Z sub-stepping, then quantized back onto crisp `3×` / `2×` integer pixel-art grids (`gl.NEAREST`) with 3-step cel shading and 1-art-pixel outlines.
- **3D-Calibrated Chibi Anatomy**: Decomposes torso/waist, compact front-held props (rice bowl / Clawd crab / banana), and rear-draping wavy hair curtains so figurines never inflate into bulky barrels, plus thin sculpted 3D cat ears and exposed local `TOP`-view prop coloring.
- **Living GPU Motion**: Real-time breathing, blinking, curious head look-around, hair/tail sway, staggered cheerful hops, fluttering nobori banners, swaying sakura canopies, and cycling traffic signals.
- **Complete Japanese Konbini Street (`16` voxel stacks, `17.57M` grid voxels)**: Flagship `AI-MART 24H` store with visible 3D interior shelves & backlit coolers, blind-box machine, drink vending machine, Kei delivery van, sakura trees, utility poles with overhead power lines, zebra crosswalk, daytime sakura petals, neon rain with real-time inverted mirror reflections & stencil shadows, and 3D-normal winter snow accumulation.

## Quick Start

Double-click `index.html` (zero build step, zero external assets required), or serve locally:

```bash
python3 -m http.server 8000
# Open http://localhost:8000/
```

### Controls
- **Drag**: Orbit 360° & adjust camera pitch
- **Shift + Drag**: Move sun direction
- **Scroll**: Zoom in/out
- **Toolbar**: Switch between Full Konbini Street / 4-to-3D Close-up / Slice Scan / Exploded View / `Pixel: Crisp (3× / 2× / 1×)` / Live Motion / Day-Sunset-Night / Sakura-Rain-Snow

## License

MIT License. Built on top of and inspired by [danielwh2/sprite-stacking](https://github.com/danielwh2/sprite-stacking) (MIT).
