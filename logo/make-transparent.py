#!/usr/bin/env python3
"""Regenerate the transparent SOVEREIGNIX Ultra logo assets from the source crest.

Source : logo/Sovereignix Ultra Healthcare Crest.png  (opaque, dark navy backdrop)
Outputs: logo/sovereignix-full-transparent.png       complete logo, 900px wide (web)
         logo/sovereignix-full-transparent@2x.png     complete logo, 1362px wide (retina)
         logo/sovereignix-emblem.png                  emblem only (shield + orbit)
         logo/sovereignix-icon.png                    square shield icon (favicon / apple-touch)

How the cut-out works
---------------------
The artwork is bright gold/cyan on a near-uniform dark navy backdrop (~RGB 1,15,42).
Instead of a blunt colour key we build the matte from the difference between every
pixel and a smooth polynomial model of that backdrop:

    alpha = smoothstep(lo, hi, max_channel(pixel - background))

Soft glows keep a gradual alpha ramp, so the logo blends onto any surface. The dark
navy fill *inside* the shield is protected by an enclosed-region fill so the emblem
keeps a solid body instead of turning hollow, while letter counters in the wordmark
stay transparent. Colour is un-premultiplied so the glow keeps the right brightness.

Requires: pillow, numpy, scipy
Usage   : python3 logo/make-transparent.py

The script writes full-quality PNGs. To keep the files small (~96 KB instead of
~400 KB) the shipped assets are palette-optimised afterwards with sharp:

    npx --yes sharp-cli -i logo/sovereignix-full-transparent.png \
        -o logo/ --png.palette --png.quality 100 --png.dither 0.3
"""

import os

import numpy as np
from PIL import Image
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "Sovereignix Ultra Healthcare Crest.png")

im = Image.open(SRC).convert("RGB")
A = np.asarray(im).astype(np.float32)
H, W, _ = A.shape

# ---------------------------------------------------------------- backdrop model
small = np.asarray(im.resize((W // 8, H // 8), Image.LANCZOS)).astype(np.float32)
sh, sw, _ = small.shape
ys, xs = np.mgrid[0:sh, 0:sw]
xn = xs / (sw - 1) * 2 - 1
yn = ys / (sh - 1) * 2 - 1
w = ndimage.gaussian_filter((small.mean(2) < 40).astype(np.float32), 1.0)


def design(xn, yn, deg=4):
    cols = [(xn ** i) * (yn ** j)
            for i in range(deg + 1) for j in range(deg + 1 - i)]
    return np.stack(cols, axis=-1)


Phi = design(xn, yn)
coef = np.zeros((3, Phi.shape[-1]), np.float32)
for c in range(3):
    wd = w.ravel()
    coef[c] = np.linalg.lstsq(Phi.reshape(-1, Phi.shape[-1]) * wd[:, None],
                              small[:, :, c].ravel() * wd, rcond=None)[0]

YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)
B = np.stack([design((XX / (W - 1) * 2 - 1).ravel(),
                     (YY / (H - 1) * 2 - 1).ravel()) @ coef[c] for c in range(3)], -1)
B = np.clip(B.reshape(H, W, 3), 0, 255)

# ---------------------------------------------------------------------- the matte
LO, HI = 4.0, 58.0
dev = np.maximum((A - B).max(axis=2), 0.0)
t = np.clip((dev - LO) / (HI - LO), 0.0, 1.0)
alpha = t * t * (3 - 2 * t)

fg = ndimage.binary_opening(ndimage.binary_closing(dev > 30, np.ones((5, 5))), np.ones((3, 3)))
# close anti-aliasing seams so the emblem's enclosed interior counts as one region
filled = ndimage.binary_fill_holes(ndimage.binary_closing(fg, np.ones((9, 9))))
emblem_h = int(H * 0.55)                       # wordmark sits below this line
interior = ndimage.binary_erosion(filled, np.ones((5, 5)))
interior[emblem_h:, :] = False                 # never fill letter counters

body = fg | interior
holes = ndimage.binary_fill_holes(fg) & ~fg
lab, n = ndimage.label(holes)
for i, sz in enumerate(ndimage.sum(holes, lab, range(1, n + 1)), start=1):
    if sz >= int(H * W * 0.004):               # very large holes anywhere
        body |= (lab == i)

alpha = np.maximum(alpha, np.clip(ndimage.gaussian_filter(body.astype(np.float32), 1.2), 0, 1))
alpha = np.where(alpha < 0.004, 0.0, alpha)

# ---------------------------------------------------------------- un-premultiply
eps = 0.06
af = np.clip(alpha, eps, 1.0)[:, :, None]
F = np.clip(B + (A - B) / af, 0, 255)
mixw = np.clip((alpha - eps) / (0.35 - eps), 0, 1)[:, :, None]
F = F * mixw + A * (1 - mixw)

res = Image.fromarray(np.dstack([F, alpha * 255.0]).round().clip(0, 255).astype(np.uint8), "RGBA")
pad = 18
bb = res.getchannel("A").point(lambda v: 255 if v > 2 else 0).getbbox()
res = res.crop((max(bb[0] - pad, 0), max(bb[1] - pad, 0),
                min(bb[2] + pad, W), min(bb[3] + pad, H)))

w0, h0 = res.size
res.save(os.path.join(HERE, "sovereignix-full-transparent@2x.png"))
res.resize((900, round(900 * h0 / w0)), Image.LANCZOS).save(
    os.path.join(HERE, "sovereignix-full-transparent.png"))

# ------------------------------------------------------- emblem only (no wordmark)
rows = (np.asarray(res)[:, :, 3] > 8).sum(1)
zero = np.where(rows == 0)[0]
gap = zero[(zero > h0 * 0.45) & (zero < h0 * 0.75)]
cut = int(gap.min()) if len(gap) else int(h0 * 0.64)
emb = res.crop((0, 0, w0, cut))
eb = emb.getchannel("A").point(lambda v: 255 if v > 2 else 0).getbbox()
emb = emb.crop((max(eb[0] - 10, 0), max(eb[1] - 10, 0),
                min(eb[2] + 10, emb.size[0]), min(eb[3] + 10, emb.size[1])))
emb.resize((640, round(640 * emb.size[1] / emb.size[0])), Image.LANCZOS).save(
    os.path.join(HERE, "sovereignix-emblem.png"))

# ------------------------------------- square shield icon (orbit ribbons dropped)
A2 = np.asarray(emb).copy()
lab, n = ndimage.label(A2[..., 3] > 120, np.ones((3, 3)))
main = int(np.argmax(ndimage.sum(A2[..., 3] > 120, lab, range(1, n + 1)))) + 1
keep = ndimage.binary_dilation(ndimage.binary_fill_holes(lab == main), np.ones((5, 5)))
A2[..., 3] = np.where(keep, A2[..., 3], 0)
shield = Image.fromarray(A2, "RGBA")
sb = shield.getchannel("A").point(lambda v: 255 if v > 2 else 0).getbbox()
shield = shield.crop(sb)
side = max(shield.size)
pad = int(side * 0.04)
canvas = Image.new("RGBA", (side + 2 * pad, side + 2 * pad), (0, 0, 0, 0))
canvas.paste(shield, ((canvas.size[0] - shield.size[0]) // 2,
                      (canvas.size[1] - shield.size[1]) // 2), shield)
canvas.resize((512, 512), Image.LANCZOS).save(os.path.join(HERE, "sovereignix-icon.png"))

print("wrote transparent logo assets to", HERE)
