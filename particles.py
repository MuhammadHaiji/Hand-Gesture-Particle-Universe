"""
particles.py
A point-cloud particle system that smoothly morphs between target shapes
(cloud, saturn, love-text, galaxy) based on the current gesture mode.

Tiap shape function balikin (points, colors) — jadi tiap partikel bisa
punya warna sendiri-sendiri (dipakai buat efek "band" & speckle di Saturnus).
"""

import numpy as np
import cv2
from OpenGL.GL import (
    GL_POINTS,
    GL_VERTEX_ARRAY,
    GL_COLOR_ARRAY,
    GL_FLOAT,
    glEnableClientState,
    glDisableClientState,
    glVertexPointer,
    glColorPointer,
    glDrawArrays,
)

MODE_CLOUD = "cloud"
MODE_SATURN = "saturn"
MODE_LOVE = "love"
MODE_GALAXY = "galaxy"
MODE_HEART = "heart"

BASE_COLORS = {
    MODE_CLOUD: (0.30, 0.60, 1.00),   # biru
    MODE_LOVE: (0.20, 0.90, 1.00),    # cyan
    MODE_GALAXY: (0.75, 0.40, 1.00),  # ungu
    MODE_HEART: (1.00, 0.15, 0.35),   # merah muda/pink
}


def _tint(base, count, jitter=0.12):
    """n baris warna base + sedikit noise biar nggak flat rata semua."""
    c = np.array(base, dtype=np.float64)
    noise = np.random.uniform(-jitter, jitter, size=(count, 3))
    out = np.clip(c + noise, 0.0, 1.0)
    return out


def _shape_cloud(n):
    pts = np.random.normal(0, 1.0, size=(n, 3))
    colors = _tint(BASE_COLORS[MODE_CLOUD], n, jitter=0.10)
    return pts, colors


def _shape_saturn(n):
    # Lebih banyak porsi ke cincin (75%) biar cincinnya rapat & detail,
    # inti planet cukup 25%.
    core_n = n // 4
    ring_n = n - core_n

    # --- inti planet (solid sphere) dengan efek "band" warna ---
    phi = np.random.uniform(0, np.pi * 2, core_n)
    costheta = np.random.uniform(-1, 1, core_n)
    theta = np.arccos(costheta)
    r = 1.15 * np.cbrt(np.random.uniform(0, 1, core_n))
    cx = r * np.sin(theta) * np.cos(phi)
    cy = r * np.sin(theta) * np.sin(phi)
    cz = r * np.cos(theta)
    core = np.stack([cx, cy, cz], axis=1)

    # band warna berdasarkan ketinggian (cy) -> selang-seling oranye tua/muda
    band = 0.5 + 0.5 * np.sin(cy * 6.0)
    core_colors = np.zeros((core_n, 3))
    core_colors[:, 0] = 0.85 + 0.15 * band          # R
    core_colors[:, 1] = 0.45 + 0.20 * band          # G
    core_colors[:, 2] = 0.10 + 0.15 * (1 - band)    # B
    core_colors = np.clip(core_colors + np.random.uniform(-0.03, 0.03, (core_n, 3)), 0, 1)

    # --- cincin dengan celah (Cassini division) + kemiringan ~25 derajat ---
    gap_lo, gap_hi = 2.15, 2.35
    ring_r = np.random.uniform(1.7, 3.0, ring_n)
    # geser sample yang jatuh di celah supaya ada garis kosong yang jelas
    in_gap = (ring_r > gap_lo) & (ring_r < gap_hi)
    ring_r[in_gap] = np.where(
        np.random.rand(in_gap.sum()) < 0.5, gap_lo - 0.05, gap_hi + 0.05
    )
    ring_a = np.random.uniform(0, np.pi * 2, ring_n)
    rx = ring_r * np.cos(ring_a)
    rz = ring_r * np.sin(ring_a)
    ry = np.random.normal(0, 0.02, ring_n)
    ring_flat = np.stack([rx, ry, rz], axis=1)

    # miringkan cincin di sumbu X biar kelihatan elips kayak Saturnus asli
    tilt = np.radians(25)
    rot = np.array([
        [1, 0, 0],
        [0, np.cos(tilt), -np.sin(tilt)],
        [0, np.sin(tilt), np.cos(tilt)],
    ])
    ring = ring_flat @ rot.T

    # warna cincin: krem/keemasan dengan speckle biar nggak flat
    speckle = np.random.uniform(0.7, 1.0, ring_n)
    ring_colors = np.zeros((ring_n, 3))
    ring_colors[:, 0] = 0.85 * speckle
    ring_colors[:, 1] = 0.75 * speckle
    ring_colors[:, 2] = 0.55 * speckle

    pts = np.concatenate([core, ring], axis=0)
    colors = np.concatenate([core_colors, ring_colors], axis=0)
    return pts, colors


def _shape_text(text, n):
    font = cv2.FONT_HERSHEY_DUPLEX
    scale = 4.2
    thickness = 9

    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    pad = 40
    canvas = np.zeros((th + baseline + pad * 2, tw + pad * 2), dtype=np.uint8)
    org = (pad, pad + th)
    cv2.putText(canvas, text, org, font, scale, 255, thickness=thickness, lineType=cv2.LINE_AA)

    ys, xs = np.nonzero(canvas)
    if len(xs) == 0:
        return _shape_cloud(n)

    idx = np.random.choice(len(xs), size=n, replace=True)
    xs, ys = xs[idx].astype(np.float64), ys[idx].astype(np.float64)

    scale_div = 120.0
    x = (xs - canvas.shape[1] / 2) / scale_div
    y = -(ys - canvas.shape[0] / 2) / scale_div
    z = np.random.normal(0, 0.05, n)  # dibikin lebih tipis biar rapi pas dilihat depan
    pts = np.stack([x, y, z], axis=1)
    colors = _tint(BASE_COLORS[MODE_LOVE], n, jitter=0.08)
    return pts, colors


def _shape_heart(n):
    # Kurva implisit hati: titik (x,y) di dalam hati kalau nilainya <= 0.
    # Isi seluruh area (bukan cuma garis luar) pakai rejection sampling.
    collected = np.empty((0, 2))
    while len(collected) < n:
        batch = n * 3
        x = np.random.uniform(-1.5, 1.5, batch)
        y = np.random.uniform(-1.4, 1.5, batch)
        val = (x**2 + y**2 - 1) ** 3 - (x**2) * (y**3)
        inside = val <= 0
        collected = np.concatenate([collected, np.stack([x[inside], y[inside]], axis=1)], axis=0)
    collected = collected[:n]

    scale = 1.6
    px = collected[:, 0] * scale
    py = collected[:, 1] * scale
    pz = np.random.normal(0, 0.06, n)  # tipis, biar rapi dilihat dari depan
    pts = np.stack([px, py, pz], axis=1)

    colors = _tint(BASE_COLORS[MODE_HEART], n, jitter=0.10)
    return pts, colors


def _shape_galaxy(n):
    arm = np.random.randint(0, 3, n)
    t = np.random.uniform(0, 1, n) ** 0.5
    angle = t * 6.0 + arm * (2 * np.pi / 3)
    r = t * 3.2
    x = r * np.cos(angle) + np.random.normal(0, 0.1, n)
    z = r * np.sin(angle) + np.random.normal(0, 0.1, n)
    y = np.random.normal(0, 0.15, n)
    pts = np.stack([x, y, z], axis=1)
    colors = _tint(BASE_COLORS[MODE_GALAXY], n, jitter=0.12)
    return pts, colors


SHAPE_FUNCS = {
    MODE_CLOUD: _shape_cloud,
    MODE_SATURN: _shape_saturn,
    MODE_LOVE: lambda n: _shape_text("I LOVE YOU", n),
    MODE_GALAXY: _shape_galaxy,
    MODE_HEART: _shape_heart,
}


class ParticleSystem:
    def __init__(self, n=2500):
        self.n = n
        pts, colors = _shape_cloud(n)
        self.pos = pts.astype(np.float32)
        self.target = self.pos.copy()
        self.color = colors.astype(np.float32)
        self.target_color = self.color.copy()
        self.mode = MODE_CLOUD

    def set_target(self, mode):
        if mode == self.mode:
            return
        self.mode = mode
        pts, colors = SHAPE_FUNCS[mode](self.n)
        self.target = pts.astype(np.float32)
        self.target_color = colors.astype(np.float32)

    def update(self, speed=0.06):
        # lerp posisi & warna menuju target -> efek morphing yang halus
        self.pos += (self.target - self.pos) * speed
        self.color += (self.target_color - self.color) * speed

    def draw(self):
        glEnableClientState(GL_VERTEX_ARRAY)
        glEnableClientState(GL_COLOR_ARRAY)
        glVertexPointer(3, GL_FLOAT, 0, self.pos)
        glColorPointer(3, GL_FLOAT, 0, self.color)
        glDrawArrays(GL_POINTS, 0, self.n)
        glDisableClientState(GL_VERTEX_ARRAY)
        glDisableClientState(GL_COLOR_ARRAY)
