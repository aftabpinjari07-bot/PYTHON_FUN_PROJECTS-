#!/usr/bin/env python3
"""
lakeside.py - a procedural, dot-matrix "pixel" scene: a willow by a lake with a
swing, cycling through summer -> autumn -> winter -> spring.

Everything is drawn with numpy on a small grid of cells; every cell is then
shown as a round dot (the LED / halftone look).

Run live (needs pygame + numpy):   python lakeside.py
Export a video (numpy + ffmpeg):   python lakeside.py --export lakeside.mp4 --seconds 21
Save a few test frames (PIL):      python lakeside.py --frames out_dir
"""
import argparse
import math
import subprocess
import sys

import numpy as np

# ----------------------------------------------------------------- settings
W, H = 96, 112            # grid size in cells
CELL = 8                  # pixels per cell
FPS = 30
LOOP = 21.0               # seconds for one full year
SEASON_NAMES = ["summer", "autumn", "winter", "spring"]

HORIZON = int(H * 0.40)   # far shore line
LAKE_TOP = int(H * 0.46)
LAKE_BOT = int(H * 0.68)  # grass starts here

YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)
rng = np.random.default_rng(7)


# ------------------------------------------------------------------ helpers
def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def lerp(a, b, k):
    return a + (b - a) * k


def col(r, g, b):
    return np.array([r, g, b], np.float32) / 255.0


def keyed(t, table):
    """Smoothly interpolate a looping table of keyframes (len 4 -> seasons).
    Keys sit at t=0, .25, .5, .75 (of the year) and wrap around."""
    table = np.asarray(table, np.float32)
    n = len(table)
    p = (t % 1.0) * n
    i = int(p) % n
    k = smooth(p - int(p))
    return lerp(table[i], table[(i + 1) % n], k)


def hash2(x, y, seed=0):
    h = np.sin(x * 127.1 + y * 311.7 + seed * 74.7) * 43758.5453
    return h - np.floor(h)


def fbm(x, y, t=0.0, seed=0):
    """cheap smooth-ish noise from a few drifting sines"""
    v = np.sin(x * 0.31 + t * 0.4 + seed) * np.cos(y * 0.27 - t * 0.3 + seed * 1.7)
    v += 0.5 * np.sin(x * 0.67 - y * 0.41 + t * 0.7 + seed * 2.3)
    v += 0.25 * np.sin(x * 1.3 + y * 1.1 - t * 0.9 + seed * 3.1)
    return v / 1.75 * 0.5 + 0.5


def stamp(mask, cx, cy, r):
    """add a filled disc to a boolean mask"""
    x0, x1 = int(max(cx - r - 1, 0)), int(min(cx + r + 2, W))
    y0, y1 = int(max(cy - r - 1, 0)), int(min(cy + r + 2, H))
    if x0 >= x1 or y0 >= y1:
        return
    sub = (XX[y0:y1, x0:x1] - cx) ** 2 + (YY[y0:y1, x0:x1] - cy) ** 2 <= r * r
    mask[y0:y1, x0:x1] |= sub


def bezier(p0, p1, p2, n=80):
    s = np.linspace(0, 1, n)[:, None]
    p0, p1, p2 = map(np.array, (p0, p1, p2))
    return (1 - s) ** 2 * p0 + 2 * (1 - s) * s * p1 + s ** 2 * p2


# ------------------------------------------------------- static tree layout
def build_tree():
    trunk = np.zeros((H, W), bool)
    # trunk: slightly tapering column on the right edge
    for y in range(H):
        half = 6.5 + 2.0 * (y / H) + 0.8 * math.sin(y * 0.25)
        stamp(trunk, W - 4 + 1.5 * math.sin(y * 0.08), y, half)

    branches = np.zeros((H, W), bool)
    paths = []
    # main limb arching left over the lake, two smaller ones
    for (a, b, c, r0, r1) in [
        ((W - 8, H * 0.30), (W * 0.72, H * 0.02), (W * 0.22, H * 0.10), 3.0, 1.0),
        ((W - 8, H * 0.20), (W * 0.80, H * 0.00), (W * 0.52, H * 0.02), 2.2, 0.8),
        ((W - 8, H * 0.40), (W * 0.84, H * 0.20), (W * 0.62, H * 0.20), 1.8, 0.7),
    ]:
        pts = bezier(a, b, c)
        paths.append(pts)
        for i, (x, y) in enumerate(pts):
            stamp(branches, x, y, lerp(r0, r1, i / len(pts)))
    return trunk, branches, paths


TRUNK, BRANCHES, PATHS = build_tree()
WOOD = TRUNK | BRANCHES

# willow strands hang from points along the branches
STRANDS = []
for pts in PATHS:
    for i in range(6, len(pts), 2):
        x, y = pts[i]
        if x < W - 16:
            STRANDS.append(dict(
                x=x + rng.uniform(-0.6, 0.6), y=y,
                length=rng.uniform(H * 0.14, H * 0.42) * (0.55 + 0.45 * (1 - x / W)),
                ph=rng.uniform(0, 6.28), shade=rng.uniform(0.75, 1.1)))

# --------------------------------------------------------------- scene state
SWING_X1, SWING_X2 = W * 0.50, W * 0.64
SWING_TOP = H * 0.09
SEAT_Y = H * 0.70


class Particles:
    def __init__(self):
        self.leaves = []   # falling leaves / snow flakes
        self.flies = [dict(ph=rng.uniform(0, 6.28), sp=rng.uniform(.5, 1.0),
                           cx=rng.uniform(W * .15, W * .6),
                           cy=rng.uniform(H * .5, H * .62)) for _ in range(4)]
        self.fish = []
        self.ripples = []
        self.t_last = 0.0

    def update(self, t, dt, season_t, leaf_amt, snow_amt):
        # leaves drop while autumn is turning
        if leaf_amt > 0.05 and rng.random() < leaf_amt * 60 * dt:
            self.leaves.append(dict(x=rng.uniform(0, W * .85), y=rng.uniform(0, H * .15),
                                    vy=rng.uniform(14, 24), ph=rng.uniform(0, 6.28),
                                    amp=rng.uniform(2, 5), kind="leaf"))
        if snow_amt > 0.05 and rng.random() < snow_amt * 120 * dt:
            self.leaves.append(dict(x=rng.uniform(0, W), y=-1, vy=rng.uniform(20, 38),
                                    ph=rng.uniform(0, 6.28), amp=rng.uniform(1, 3),
                                    kind="snow"))
        for p in self.leaves:
            p["y"] += p["vy"] * dt
            p["x"] += math.sin(t * 1.5 + p["ph"]) * p["amp"] * dt
        for p in self.leaves:
            if p["kind"] == "leaf" and LAKE_TOP < p["y"] < LAKE_BOT - 2 and not p.get("hit"):
                p["hit"] = True
                self.ripples.append(dict(x=p["x"], y=p["y"], t0=t))
        self.leaves = [p for p in self.leaves if p["y"] < H]
        # a fish jumps now and then (not in deep winter)
        if snow_amt < 0.3 and rng.random() < 0.35 * dt:
            self.fish.append(dict(x=rng.uniform(W * .1, W * .6),
                                  y=rng.uniform(LAKE_TOP + 4, LAKE_BOT - 4), t0=t))
        for f in list(self.fish):
            if t - f["t0"] > 1.0:
                self.ripples.append(dict(x=f["x"], y=f["y"], t0=t))
                self.fish.remove(f)
        self.ripples = [r for r in self.ripples if t - r["t0"] < 2.5]


# ------------------------------------------------------------------ palette
#              summer          autumn          winter          spring
LEAF_A = [col(60, 150, 30), col(220, 90, 20), col(110, 100, 90), col(110, 190, 70)]
LEAF_B = [col(150, 205, 50), col(250, 190, 40), col(150, 150, 140), col(190, 230, 110)]
GRASS = [col(85, 165, 35), col(200, 175, 50), col(235, 240, 250), col(110, 185, 55)]
GRASS_DK = [col(30, 100, 25), col(110, 90, 30), col(170, 185, 210), col(45, 115, 30)]
SKY_TOP = [col(150, 205, 170), col(190, 190, 150), col(165, 185, 215), col(170, 215, 190)]
SKY_BOT = [col(215, 240, 200), col(240, 225, 170), col(215, 225, 240), col(225, 245, 215)]
WATER = [col(25, 150, 160), col(30, 130, 150), col(75, 100, 130), col(35, 150, 165)]
WATER_DK = [col(10, 95, 115), col(15, 85, 110), col(45, 65, 100), col(15, 100, 120)]
FOLIAGE = [1.0, 0.95, 0.0, 0.9]       # canopy density by season keyframe
SNOW = [0.0, 0.0, 1.0, 0.0]
SUN = [1.0, 0.75, 0.3, 0.9]


def year_fraction(t):
    return (t % LOOP) / LOOP


def foliage_amount(y):
    """0..1 canopy fullness. full in summer, thins out in late autumn,
    bare in winter, grows back in spring."""
    y = y % 1.0
    if y < 0.20:  return 1.0
    if y < 0.50:  return 1.0 - smooth((y - 0.20) / 0.26)      # autumn: leaves fall
    if y < 0.72:  return 0.0
    return smooth((y - 0.72) / 0.22)                           # spring: regrow


def snow_amount(y):
    y = y % 1.0
    if y < 0.40: return 0.0
    if y < 0.50: return smooth((y - 0.40) / 0.10)
    if y < 0.68: return 1.0
    if y < 0.80: return 1.0 - smooth((y - 0.68) / 0.12)
    return 0.0


def autumn_amount(y):
    """how orange/yellow the foliage is (peaks in autumn)"""
    y = y % 1.0
    return smooth((y - 0.12) / 0.14) * (1 - smooth((y - 0.50) / 0.12))


def season_name(y):
    return SEASON_NAMES[int((y % 1.0) * 4) % 4]


# ------------------------------------------------------------------ render
def render(t, P, dt=1 / FPS):
    y = year_fraction(t)
    fol = foliage_amount(y)
    snow = snow_amount(y)
    aut = autumn_amount(y)
    sun = float(np.interp(y * 4, [0, 1, 2, 3, 4], SUN + [SUN[0]]))
    # (palette keyframes are at the start of each season; y*4 selects between them)
    kt = y

    leaf_a = lerp(keyed(kt, LEAF_A), LEAF_A[1], 0.0)
    leaf_b = keyed(kt, LEAF_B)
    grass = keyed(kt, GRASS)
    grass_dk = keyed(kt, GRASS_DK)
    sky_t, sky_b = keyed(kt, SKY_TOP), keyed(kt, SKY_BOT)
    water, water_dk = keyed(kt, WATER), keyed(kt, WATER_DK)

    # leaf-falling & snow particles are strongest at the transitions
    leaf_fall = aut * (1 - fol) * 1.6 if 0.18 < y < 0.5 else 0.0
    P.update(t, dt, y, leaf_fall, snow)

    img = np.zeros((H, W, 3), np.float32)

    # ---- sky --------------------------------------------------------------
    sk = smooth(YY / HORIZON)[..., None]
    img[:] = lerp(sky_t, sky_b, sk)

    # ---- far shore (hazy silhouette) -------------------------------------
    edge = HORIZON - 6 * fbm(XX * 0.35, 0 * XX, 0, 3)
    far = (YY >= edge) & (YY < LAKE_TOP)
    far_col = lerp(lerp(col(40, 105, 70), col(150, 120, 70), aut),
                   col(150, 165, 190), snow)
    far_col = lerp(far_col, sky_b, 0.45)
    img[far] = far_col

    # ---- lake ------------------------------------------------------------
    lake = (YY >= LAKE_TOP) & (YY < LAKE_BOT)
    d = np.clip((YY - LAKE_TOP) / (LAKE_BOT - LAKE_TOP), 0, 1)[..., None]
    wcol = lerp(water, water_dk, smooth(d))
    # long ripples stretched in x, drifting slowly
    rip = np.sin(YY * (1.6 + d[..., 0] * 1.2) + t * 1.4
                 + 1.5 * np.sin(XX * 0.12 + t * 0.3)) * 0.5 + 0.5
    wcol = wcol + (rip[..., None] - 0.5) * 0.18
    # mirrored far shore / tree colour tint
    refl = fbm(XX * 0.5, YY * 1.5, t * 0.5, 1)[..., None]
    wcol = lerp(wcol, lerp(leaf_a, far_col, 0.5) * 0.7, 0.20 * refl * (1 - snow))
    # sun path glitter
    sx = W * 0.42
    path = np.exp(-((XX - sx) / (6 + 8 * d[..., 0])) ** 2)
    spark = hash2(XX, YY, math.floor(t * 6)) > (0.93 - 0.05 * d[..., 0])
    glit = (path * spark * sun)[..., None]
    wcol = wcol + glit * 0.9 + path[..., None] * 0.05 * sun
    # ice in winter
    ice = snow * 0.55
    wcol = lerp(wcol, col(185, 205, 225) * (0.8 + 0.2 * rip[..., None]), ice)
    img[lake] = wcol[lake]

    # ---- ground ----------------------------------------------------------
    gr = YY >= LAKE_BOT
    tex = fbm(XX * 0.9, YY * 0.5, 0, 5)[..., None]
    blade = (hash2(XX, YY, 3) > 0.7)[..., None] * 0.12
    gcol = lerp(grass_dk, grass, np.clip(tex * 1.3 + blade, 0, 1))
    # canopy shadow on the ground
    sh = np.exp(-(((XX - W * 0.38) / (W * 0.30)) ** 2 + ((YY - H * 0.86) / (H * 0.08)) ** 2))
    sh *= 0.35 + 0.6 * fol
    sh *= fbm(XX * 0.35, YY * 0.5, 0, 9) * 0.7 + 0.5
    gcol = gcol * (1 - 0.55 * sh[..., None])
    # snow settles
    snowcol = col(238, 244, 252) * (0.92 + 0.08 * tex)
    gcol = lerp(gcol, snowcol, smooth(snow * 1.3 + (tex[..., 0] - 0.5) * 0.3)[..., None] * (snow > 0.02))
    img[gr] = gcol[gr]

    # ---- sun shafts ------------------------------------------------------
    shaft = np.sin((XX + YY * 0.55) * 0.42 + 1.2) * 0.5 + 0.5
    shaft = smooth((shaft - 0.55) * 3) * np.exp(-((YY / H) * 1.4))
    shaft *= (0.6 + 0.4 * np.sin(t * 0.5 + XX * 0.05)) * sun * (0.4 + 0.6 * fol + 0.4 * (1 - fol))
    img += (shaft * 0.28)[..., None] * col(255, 250, 215)

    # ---- canopy ----------------------------------------------------------
    cano_n = fbm(XX * 1.1, YY * 1.1, t * 0.35, 11)
    top_fall = np.clip(1.15 - YY / (H * 0.33), 0, 1)
    top_fall *= np.clip(1.1 - np.abs(XX - W * 0.55) / (W * 0.62), 0.3, 1)
    cano = (cano_n * 0.8 + top_fall * 0.9) > (1.12 - 0.92 * fol)
    cano &= YY < H * 0.36
    cano &= ~WOOD
    if fol > 0.01:
        lc = lerp(leaf_a, leaf_b, np.clip(cano_n * 1.4 - 0.15 + aut * 0.2, 0, 1)[..., None])
        # autumn: orange/red, patchy
        patch = fbm(XX * 0.6, YY * 0.6, 0, 21)[..., None]
        lc = lerp(lc, lerp(col(190, 50, 20), col(255, 175, 30), patch), aut)
        lc = lc * (0.75 + 0.35 * hash2(XX, YY, 7)[..., None])
        img[cano] = lc[cano]

    # ---- wood ------------------------------------------------------------
    bark = hash2(np.floor(XX * 0.6), YY * 0.2, 2)[..., None]
    wood_col = lerp(col(55, 32, 18), col(95, 60, 36), bark)
    wood_col = lerp(wood_col, col(70, 62, 66), 0.0)
    # snow on top of limbs in winter
    img[WOOD] = wood_col[WOOD]
    if snow > 0.05:
        topedge = BRANCHES & ~np.roll(BRANCHES, 1, axis=0)
        img[topedge] = lerp(img[topedge], col(240, 245, 255), snow)

    # ---- willow strands --------------------------------------------------
    wind = 1.2 * math.sin(t * 0.8) + 0.6 * math.sin(t * 1.9)
    strand_leaf = lerp(lerp(leaf_a, leaf_b, 0.5), col(215, 140, 30), aut)
    strand_len_k = 0.25 + 0.75 * fol
    for s in STRANDS:
        L = s["length"] * strand_len_k
        if L < 1:
            continue
        n = int(L)
        ys = s["y"] + np.arange(n)
        sway = np.sin(t * 1.1 + s["ph"] + ys * 0.08) * (0.4 + 0.015 * np.arange(n)) \
            + wind * (np.arange(n) / max(L, 1)) ** 1.5 * 1.4
        xs = np.round(s["x"] + sway).astype(int)
        ok = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
        c = lerp(strand_leaf, col(220, 235, 110), np.arange(n)[:, None] / max(L, 1) * 0.5) * s["shade"]
        # fade where strand is bare/wintry
        c = lerp(c, col(120, 105, 75), 1 - fol * 0.85 if fol < 0.95 else 0.0)
        wood_m = WOOD[np.clip(ys, 0, H - 1).astype(int), np.clip(xs, 0, W - 1)]
        ok &= ~wood_m
        img[ys[ok].astype(int), xs[ok]] = c[ok]
    # ---- swing -----------------------------------------------------------
    ang = math.radians(2.5) * math.sin(t * 1.35) + math.radians(1.0) * math.sin(t * 2.7)
    length = SEAT_Y - SWING_TOP
    rope_c = lerp(col(175, 150, 95), col(150, 140, 125), snow)
    for sx0 in (SWING_X1, SWING_X2):
        for i in range(int(length) + 1):
            f = i
            px = sx0 + math.sin(ang) * f
            py = SWING_TOP + math.cos(ang) * f
            xi, yi = int(round(px)), int(round(py))
            if 0 <= xi < W and 0 <= yi < H:
                img[yi, xi] = rope_c
    # seat
    ex1 = (SWING_X1 + math.sin(ang) * length, SWING_TOP + math.cos(ang) * length)
    ex2 = (SWING_X2 + math.sin(ang) * length, SWING_TOP + math.cos(ang) * length)
    for k in np.linspace(0, 1, 40):
        px = lerp(ex1[0], ex2[0], k) - 1
        py = lerp(ex1[1], ex2[1], k)
        for dy in (0, 1):
            xi, yi = int(round(px)), int(round(py)) + dy
            if 0 <= xi < W and 0 <= yi < H:
                img[yi, xi] = col(120, 85, 50) if dy == 0 else col(70, 48, 28)
    if snow > 0.2:   # snow on the seat
        for k in np.linspace(0, 1, 40):
            xi = int(round(lerp(ex1[0], ex2[0], k) - 1))
            yi = int(round(lerp(ex1[1], ex2[1], k))) - 1
            if 0 <= xi < W and 0 <= yi < H:
                img[yi, xi] = lerp(img[yi, xi], col(245, 248, 255), snow)

    # ---- ripples & fish --------------------------------------------------
    for r in P.ripples:
        age = t - r["t0"]
        rad = age * 7
        dd = np.sqrt(((XX - r["x"]) / 1.0) ** 2 + ((YY - r["y"]) * 2.4) ** 2)
        ring = np.exp(-((dd - rad) / 0.9) ** 2) * (1 - age / 2.5)
        m = lake & True
        img[m] += (ring[m] * 0.35)[..., None]
    for f in P.fish:
        a = (t - f["t0"]) / 1.0
        fy = f["y"] - 9 * math.sin(a * math.pi)
        fx = f["x"] + a * 6
        for dx, dy in ((0, 0), (1, 0), (-1, 0), (2, 0), (-2, 1)):
            xi, yi = int(fx + dx), int(fy + dy)
            if 0 <= xi < W and 0 <= yi < H:
                img[yi, xi] = col(255, 250, 235)

    # ---- falling leaves / snow ------------------------------------------
    for p in P.leaves:
        xi, yi = int(p["x"]), int(p["y"])
        if 0 <= xi < W and 0 <= yi < H:
            if p["kind"] == "snow":
                img[yi, xi] = col(255, 255, 255)
            else:
                img[yi, xi] = col(240, 120, 20) if (xi + yi) % 2 else col(255, 190, 40)

    # ---- butterflies (warm months) --------------------------------------
    warm = max(0.0, 1.0 - snow * 2) * (1 - aut * 0.8)
    if warm > 0.3:
        for b in P.flies:
            bx = b["cx"] + 12 * math.sin(t * b["sp"] + b["ph"]) + 4 * math.sin(t * 2.3 + b["ph"])
            by = b["cy"] + 5 * math.sin(t * b["sp"] * 1.7 + b["ph"] * 2)
            flap = math.sin(t * 14 + b["ph"]) > 0
            xi, yi = int(bx), int(by)
            for dx, dy, c in ((0, 0, col(60, 40, 20)),
                              (-1, -1 if flap else 0, col(255, 220, 90)),
                              (1, -1 if flap else 0, col(255, 220, 90))):
                if 0 <= xi + dx < W and 0 <= yi + dy < H:
                    img[yi + dy, xi + dx] = c

    # ---- vignette + haze in winter --------------------------------------
    v = 1 - 0.18 * (((XX - W / 2) / (W * .8)) ** 2 + ((YY - H / 2) / (H * .8)) ** 2)
    img *= v[..., None]
    img = lerp(img, col(205, 215, 230), 0.10 * snow)

    return np.clip(img, 0, 1), y


# ------------------------------------------------------------- dot rendering
def make_dot_mask():
    r = CELL / 2 - 0.35
    yy, xx = np.mgrid[0:CELL, 0:CELL].astype(np.float32) + 0.5
    d = np.sqrt((xx - CELL / 2) ** 2 + (yy - CELL / 2) ** 2)
    m = np.clip(r + 0.5 - d, 0, 1)             # soft anti-aliased edge
    return np.tile(m, (H, W))[..., None]


DOT = make_dot_mask()


def dotify(cells):
    """(H,W,3) float 0..1  ->  (H*CELL, W*CELL, 3) uint8 with round dots"""
    big = np.repeat(np.repeat(cells, CELL, axis=0), CELL, axis=1)
    bg = np.array([0.03, 0.05, 0.04], np.float32)
    out = big * DOT + bg * (1 - DOT)
    return (out * 255).astype(np.uint8)


# ----------------------------------------------------------------------- run
def run_live():
    import pygame
    pygame.init()
    screen = pygame.display.set_mode((W * CELL, H * CELL))
    pygame.display.set_caption("lakeside")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("monospace", 14)
    P = Particles()
    t = 0.0
    running = True
    while running:
        dt = clock.tick(FPS) / 1000.0
        t += dt
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                running = False
        cells, y = render(t, P, dt)
        frame = dotify(cells)
        pygame.surfarray.blit_array(screen, frame.swapaxes(0, 1))
        label = font.render(f"summer  autumn  winter  spring   [{season_name(y)}]", True, (200, 220, 200))
        screen.blit(label, (10, H * CELL - 22))
        pygame.display.flip()
    pygame.quit()


def run_export(path, seconds):
    P = Particles()
    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{W * CELL}x{H * CELL}", "-r", str(FPS), "-i", "-",
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "veryfast", path]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    n = int(seconds * FPS)
    for i in range(n):
        cells, _ = render(i / FPS, P)
        proc.stdin.write(dotify(cells).tobytes())
    proc.stdin.close()
    proc.wait()
    print("wrote", path)


def run_frames(outdir, times):
    from PIL import Image
    import os
    os.makedirs(outdir, exist_ok=True)
    P = Particles()
    step = 1 / FPS
    t = 0.0
    targets = sorted(times)
    k = 0
    while k < len(targets):
        cells, _ = render(t, P)
        if t >= targets[k] - 1e-6:
            Image.fromarray(dotify(cells)).save(f"{outdir}/t{targets[k]:05.1f}.png")
            k += 1
        t += step


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", help="write an mp4 instead of opening a window")
    ap.add_argument("--seconds", type=float, default=LOOP)
    ap.add_argument("--frames", help="dir: save test frames as PNG")
    a = ap.parse_args()
    if a.frames:
        run_frames(a.frames, [1, 4, 7, 9, 12, 15, 18, 20])
    elif a.export:
        run_export(a.export, a.seconds)
    else:
        try:
            run_live()
        except ImportError:
            sys.exit("pygame not installed: pip install pygame numpy  (or use --export out.mp4)")
