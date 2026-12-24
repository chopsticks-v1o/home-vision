"""
geometry.py - v9 maths for accurate furniture (numpy only, no pictures kept).

* camera axes / rays / projection that match perception.py (plan feet: x east, y south, z up)
* auto-calibration: metric depth -> floor plane (height, pitch, roll) -> line the wall points
  up with the real walls in floorplan/house.json (yaw, x, y, depth scale) + a confidence score
* furniture: mask points -> oriented box on the floor (minimum-area rectangle), fused over frames
  and cameras, locked when stable, snapped to the floor and to nearby parallel walls
* v11 cross-camera matching: the same couch / TV seen by two cameras (within ~30 cm) picks the right
  candidate pose out of look-alike rooms
* v12: pose search only inside the camera's listed room, sanity checks (locked / approximate / feed-only), steady poses
  between passes (hysteresis), furniture kept inside its camera's room
"""
import math
from collections import deque

import numpy as np

FT_PER_M = 3.28084
CM_PER_FT = 30.48


# ---- camera model -------------------------------------------------------------
def cam_axes(yaw_deg, pitch_deg, roll_deg=0.0):
    yaw, p, ro = math.radians(yaw_deg), math.radians(pitch_deg), math.radians(roll_deg or 0.0)
    f = np.array([math.cos(p) * math.cos(yaw), math.cos(p) * math.sin(yaw), math.sin(p)])
    r = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
    up = np.cross(f, r)
    if ro:
        r, up = r * math.cos(ro) + up * math.sin(ro), up * math.cos(ro) - r * math.sin(ro)
    return f, r, up


def focal(W, fov_deg):
    return (W / 2) / math.tan(math.radians(fov_deg) / 2)


def pixel_rays(pose, us, vs, W, H):
    """World ray directions with forward length 1 (so point = cam + ray * planar_depth)."""
    f, r, up = cam_axes(pose["yaw_deg"], pose.get("pitch_deg", -30.0), pose.get("roll_deg", 0.0))
    fx = focal(W, pose.get("fov_deg", 90))
    xn, yn = (us - W / 2) / fx, (vs - H / 2) / fx
    k1 = pose.get("k1") or 0.0
    if k1:                                      # Brown k1 lens model: straighten the picture's edges
        g = 1 + k1 * (xn * xn + yn * yn)
        xn, yn = xn * g, yn * g
    return f[None] + xn[:, None] * r[None] - yn[:, None] * up[None]


def project(pose, P, W, H):
    """World points (N,3) -> pixel u, v and planar depth."""
    f, r, up = cam_axes(pose["yaw_deg"], pose.get("pitch_deg", -30.0), pose.get("roll_deg", 0.0))
    d = np.asarray(P, float) - np.asarray(pose["position"], float)[None]
    zc = d @ f
    fx = focal(W, pose.get("fov_deg", 90))
    zs = np.maximum(zc, 1e-6)
    xu, yu = (d @ r) / zs, -(d @ up) / zs
    k1 = pose.get("k1") or 0.0
    if k1:                                      # invert xu = xd * (1 + k1 r_d^2)
        xd, yd = xu.copy(), yu.copy()
        for _ in range(8):
            g = 1 + k1 * (xd * xd + yd * yd)
            xd, yd = xu / g, yu / g
        xu, yu = xd, yd
    return W / 2 + xu * fx, H / 2 + yu * fx, zc


# ---- walls ----------------------------------------------------------------------
def seg_dist(px, py, segs):
    """Distance from points to the nearest segment. px, py any shape; segs (S,4)."""
    best = np.full(np.shape(px), np.inf)
    for ax, ay, bx, by in segs:
        dx, dy = bx - ax, by - ay
        L = dx * dx + dy * dy
        t = np.clip(((px - ax) * dx + (py - ay) * dy) / L, 0, 1) if L > 1e-9 else 0.0
        best = np.minimum(best, np.hypot(px - (ax + t * dx), py - (ay + t * dy)))
    return best


def ray_walls(ox, oy, dx, dy, segs):
    """2D distance along (dx, dy) (not normalised) from (ox, oy) to the first wall; inf if none."""
    t = np.full(len(dx), np.inf)
    for ax, ay, bx, by in segs:
        ex, ey = bx - ax, by - ay
        den = dx * ey - dy * ex
        with np.errstate(divide="ignore", invalid="ignore"):
            tt = ((ax - ox) * ey - (ay - oy) * ex) / den
            ss = ((ax - ox) * dy - (ay - oy) * dx) / den
        hit = (np.abs(den) > 1e-9) & (tt > 0.05) & (ss >= 0) & (ss <= 1)
        t = np.where(hit & (tt < t), tt, t)
    return t


def walls_near(segs, box, margin):
    x0, y0, x1, y1 = box
    out = []
    for s in segs:
        if max(s[0], s[2]) >= x0 - margin and min(s[0], s[2]) <= x1 + margin and \
           max(s[1], s[3]) >= y0 - margin and min(s[1], s[3]) <= y1 + margin:
            out.append(s)
    return np.array(out, float).reshape(-1, 4)


class Field:
    """Truncated distance-to-wall grid for fast lookups."""

    def __init__(self, segs, box, res=0.25, cap=1.5):
        self.x0, self.y0, x1, y1 = box
        self.res, self.cap = res, cap
        xs = np.arange(self.x0, x1, res) + res / 2
        ys = np.arange(self.y0, y1, res) + res / 2
        X, Y = np.meshgrid(xs, ys)
        self.D = np.minimum(seg_dist(X, Y, segs), cap).astype(np.float32)
        self.ny, self.nx = self.D.shape

    def lookup_idx(self, ix, iy):
        ok = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
        return np.where(ok, self.D[np.clip(iy, 0, self.ny - 1), np.clip(ix, 0, self.nx - 1)], self.cap)

    def lookup(self, x, y):
        return self.lookup_idx(np.floor((x - self.x0) / self.res).astype(int), np.floor((y - self.y0) / self.res).astype(int))


# ---- floor plane ------------------------------------------------------------------
def fit_floor(Pc, rng=None, iters=300):
    """Pc: camera-frame points (x right, y down, z forward), feet. Returns (n_up, height, inlier_frac) or None."""
    rng = rng or np.random.default_rng(0)
    cand = Pc[(Pc[:, 1] > 0.05 * Pc[:, 2]) & (Pc[:, 2] > 1) & (Pc[:, 2] < 40)]
    if len(cand) < 200:
        return None
    if len(cand) > 6000:
        cand = cand[rng.choice(len(cand), 6000, replace=False)]
    best, best_s = None, 0
    tol = 0.12 + 0.012 * cand[:, 2]
    for _ in range(iters):
        a, b, c = cand[rng.choice(len(cand), 3, replace=False)]
        n = np.cross(b - a, c - a)
        nn = np.linalg.norm(n)
        if nn < 1e-6:
            continue
        n /= nn
        if n[1] > 0:
            n = -n                                  # point "up" (camera y is down)
        if -n[1] < 0.2:
            continue
        h = -float(n @ a)
        if not (2.5 <= h <= 16):
            continue
        inl = np.abs(cand @ n + h) < tol
        s = inl.sum() * (1 + 0.03 * h)              # the floor is the biggest low plane
        if s > best_s:
            best, best_s = (n, inl), s
    if best is None:
        return None
    inl = best[1]
    P = cand[inl]
    ctr = P.mean(0)
    n = np.linalg.svd(P - ctr, full_matrices=False)[2][-1]
    if n[1] > 0:
        n = -n
    h = -float(n @ ctr)
    return n, h, float(inl.mean())


def pitch_roll(n_up):
    pitch = math.degrees(math.asin(float(np.clip(n_up[2], -1, 1))))
    cp = max(math.cos(math.radians(pitch)), 1e-6)
    roll = math.degrees(math.asin(float(np.clip(n_up[0] / cp, -1, 1))))
    return pitch, roll


# ---- auto-calibration -------------------------------------------------------------
def calibrate(depth_ft, W, H, fov_deg, room, segs, guess=None, step=4, k1=0.0, scales=(0.8, 0.9, 1.0, 1.12, 1.25), yaw_window=None):
    """
    depth_ft: (h, w) planar metric depth in feet for a W x H picture (nan = ignore, e.g. people).
    room: {"x","y","w","h"} the camera's room; segs: house wall_lines [[x1,y1,x2,y2], ...].
    Returns a dict with pose + err_cm + confidence + why.
    """
    guess = guess or {}
    dh, dw = depth_ft.shape
    gy, gx = np.mgrid[0:dh:step, 0:dw:step]
    z = depth_ft[gy.ravel(), gx.ravel()]
    us = (gx.ravel() + 0.5) * W / dw
    vs = (gy.ravel() + 0.5) * H / dh
    ok = np.isfinite(z) & (z > 0.8) & (z < 45)
    z, us, vs = z[ok], us[ok], vs[ok]
    fx = focal(W, fov_deg)
    xn, yn = (us - W / 2) / fx, (vs - H / 2) / fx
    if k1:
        g_ = 1 + k1 * (xn * xn + yn * yn)
        xn, yn = xn * g_, yn * g_
    Pc = np.stack([xn * z, yn * z, z], 1)
    fl = fit_floor(Pc)
    if fl is None:
        return {"ok": False, "why": "no floor found", "confidence": 0.0}
    n_up, h, floor_frac = fl
    pitch, roll = pitch_roll(n_up)
    # points in a yaw = 0 frame with the camera at (0, 0, h)
    base = pixel_rays({"yaw_deg": 0.0, "pitch_deg": pitch, "roll_deg": roll, "fov_deg": fov_deg, "k1": k1}, us, vs, W, H) * z[:, None]
    base[:, 2] += h
    wsel = (base[:, 2] > 1.5) & (base[:, 2] < 7.5)
    wall = base[wsel][:, :2]
    if len(wall) < 150:
        return {"ok": False, "why": "not enough wall seen", "confidence": 0.0, "height": h, "pitch_deg": pitch, "roll_deg": roll}
    rng = np.random.default_rng(1)
    coarse = wall[rng.choice(len(wall), min(350, len(wall)), replace=False)]
    fine = wall[rng.choice(len(wall), min(1500, len(wall)), replace=False)]

    rb = (room["x"], room["y"], room["x"] + room["w"], room["y"] + room["h"])
    near = walls_near(segs, rb, 25)
    if not len(near):
        return {"ok": False, "why": "no walls in plan", "confidence": 0.0}
    span = float(np.abs(base[:, :2]).max()) * 1.15 + 1
    fbox = (rb[0] - span, rb[1] - span, rb[2] + span, rb[3] + span)
    F = Field(near, fbox, res=0.25, cap=1.5)
    res = F.res
    m = 0.4
    gx0, gy0 = guess.get("x"), guess.get("y")
    rad = guess.get("radius", 9.0)                    # the camera is mounted near where cameras.json says
    lo_x, hi_x = (max(rb[0] + m, gx0 - rad), min(rb[2] - m, gx0 + rad)) if gx0 is not None else (rb[0] + m, rb[2] - m)
    lo_y, hi_y = (max(rb[1] + m, gy0 - rad), min(rb[3] - m, gy0 + rad)) if gy0 is not None else (rb[1] + m, rb[3] - m)
    if hi_x < lo_x or hi_y < lo_y:
        lo_x, hi_x, lo_y, hi_y = rb[0] + m, rb[2] - m, rb[1] + m, rb[3] - m
    pxs = np.arange(lo_x, hi_x + 1e-6, 0.75)
    pys = np.arange(lo_y, hi_y + 1e-6, 0.75)
    PX, PY = np.meshgrid(pxs, pys)
    PX, PY = PX.ravel(), PY.ravel()
    ipx = np.round((PX - F.x0) / res).astype(int)
    ipy = np.round((PY - F.y0) / res).astype(int)
    gyaw = guess.get("yaw_deg")
    yaws = np.arange(0, 360, 2.0)
    if yaw_window is not None and gyaw is not None:
        yaws = (gyaw + np.arange(-yaw_window, yaw_window + 0.1, 2.0)) % 360
    per_yaw = np.full(len(yaws), np.inf)
    arg = {}
    for i, yw in enumerate(yaws):
        c, s = math.cos(math.radians(yw)), math.sin(math.radians(yw))
        prior = 0.0 if gyaw is None else 0.04 * abs((yw - gyaw + 180) % 360 - 180) / 180
        for sc in scales:
            R = sc * np.stack([coarse[:, 0] * c - coarse[:, 1] * s, coarse[:, 0] * s + coarse[:, 1] * c], 1)
            rel = np.round(R / res).astype(int)
            cost = F.lookup_idx(ipx[:, None] + rel[None, :, 0], ipy[:, None] + rel[None, :, 1]).mean(1) + prior
            j = int(cost.argmin())
            if cost[j] < per_yaw[i]:
                per_yaw[i] = cost[j]
                arg[i] = (yw, sc, PX[j], PY[j])
    bi = int(per_yaw.argmin())
    best_c = per_yaw[bi]
    far = np.abs((yaws - yaws[bi] + 180) % 360 - 180) >= 20
    second = float(per_yaw[far].min()) if far.any() else best_c * 2
    second_arg = arg[int(np.flatnonzero(far)[per_yaw[far].argmin()])] if far.any() else None
    margin = (second - best_c) / max(best_c, 1e-3)

    # refine around the best guess with continuous positions
    yw0, sc0, x0, y0 = arg[bi]
    best = (np.inf, None)
    for yw in np.arange(yw0 - 3, yw0 + 3.01, 1.0):
        c, s = math.cos(math.radians(yw)), math.sin(math.radians(yw))
        for sc in np.arange(sc0 - 0.08, sc0 + 0.081, 0.02):
            R = sc * np.stack([fine[:, 0] * c - fine[:, 1] * s, fine[:, 0] * s + fine[:, 1] * c], 1)
            for dx in np.arange(-0.75, 0.76, 0.25):
                for dy in np.arange(-0.75, 0.76, 0.25):
                    cost = F.lookup(R[:, 0] + x0 + dx, R[:, 1] + y0 + dy).mean()
                    if cost < best[0]:
                        best = (cost, (yw, sc, x0 + dx, y0 + dy))
    yw, sc, px, py = best[1]
    c, s = math.cos(math.radians(yw)), math.sin(math.radians(yw))
    R = sc * np.stack([wall[:, 0] * c - wall[:, 1] * s, wall[:, 0] * s + wall[:, 1] * c], 1)
    d = seg_dist(R[:, 0] + px, R[:, 1] + py, near)
    inl = d < 0.5
    inlier_frac = float(inl.mean())
    close = d[d < 1.0]
    err_cm = float(np.sqrt(np.mean(close ** 2)) * CM_PER_FT) if len(close) else 999.0
    # free-space check: along each wall-height ray, the plan's first wall should be where the depth says
    # (points far BEHIND a wall mean the pose is wrong - a random picture can't pass this)
    ri = np.flatnonzero(wsel)
    ri = ri[np.random.default_rng(2).choice(len(ri), min(2500, len(ri)), replace=False)]
    dirs = (base[ri, :2]) / np.maximum(z[ri, None], 1e-6)        # horizontal ray part per unit planar depth
    wide = walls_near(segs, rb, span)

    def free_space(yw_, sc_, px_, py_):
        c_, s_ = math.cos(math.radians(yw_)), math.sin(math.radians(yw_))
        t_exp = ray_walls(px_, py_, dirs[:, 0] * c_ - dirs[:, 1] * s_, dirs[:, 0] * s_ + dirs[:, 1] * c_, wide)
        zm = z[ri] * sc_
        return float((np.abs(zm - t_exp) < 0.1 * t_exp + 0.3).mean()), float((zm > t_exp * 1.15 + 0.5).mean())
    agree, behind = free_space(yw, sc, px, py)
    # diagnosis: would a different depth scale (same pose) explain the free-space failure?
    sweep = [(round(float(t_), 2), free_space(yw, t_, px, py)[0]) for t_ in np.arange(0.6, 1.61, 0.1)]
    sb = max(sweep, key=lambda a_: a_[1])
    agree2 = free_space(*second_arg)[0] if second_arg else 0.0
    unique = max(margin / 0.2, (agree - agree2) / 0.15)        # is the runner-up clearly worse?
    # how wide a slice of the view the matching wall points cover (a tiny patch of wall proves nothing)
    ang = np.degrees(np.arctan2(wall[inl, 1], wall[inl, 0])) if inl.any() else np.zeros(1)
    spread = float(np.percentile(ang, 95) - np.percentile(ang, 5))
    gz = guess.get("z")
    height_ok = 5.0 <= h * sc <= 12.5 and (gz is None or abs(h * sc - gz) <= 2.5)
    conf = float(np.clip(inlier_frac / 0.55, 0, 1) * np.clip(unique, 0, 1) * np.clip(floor_frac / 0.25, 0, 1)
                 * np.clip((agree - 0.2) / 0.4, 0, 1) * np.clip((0.4 - behind) / 0.2, 0, 1))
    return {"ok": True, "confidence": round(conf, 3), "err_cm": round(err_cm, 1), "inliers": round(inlier_frac, 3),
            "margin": round(float(margin), 3), "floor_frac": round(floor_frac, 3),
            "agree": round(agree, 3), "behind": round(behind, 3), "agree_runner_up": round(agree2, 3),
            "k1": k1, "scale_best": sb[0], "agree_at_scale_best": round(sb[1], 3),
            "wall_points": int(len(wall)), "view_spread_deg": round(spread, 1), "height_ok": bool(height_ok),
            "pose": {"position": [float(px), float(py), float(h * sc)], "yaw_deg": float(yw % 360),
                     "pitch_deg": float(pitch), "roll_deg": float(roll), "fov_deg": float(fov_deg), "k1": float(k1),
                     "depth_scale": float(sc)}}


def good_enough(res):
    return bool(res.get("ok") and res["confidence"] >= 0.6 and res["err_cm"] <= 18 and res.get("agree", 0) >= 0.5
                and res.get("behind", 1) <= 0.2 and -80 <= res["pose"]["pitch_deg"] <= 5 and res.get("height_ok")
                and res.get("wall_points", 0) >= 600 and res.get("view_spread_deg", 0) >= 30
                and (0.85 <= res["pose"]["depth_scale"] <= 1.15
                     # a camera whose metric depth reads ~20% long: only when the fit is clearly right
                     or (0.75 <= res["pose"]["depth_scale"] <= 1.25 and res["confidence"] >= 0.8 and res.get("agree", 0) >= 0.7)))


# ---- furniture boxes --------------------------------------------------------------
def cross2(a, b):
    return a[0] * b[1] - a[1] * b[0]


def convex_hull(P):
    P = np.unique(np.round(P, 3), axis=0)
    if len(P) < 3:
        return P
    P = P[np.lexsort((P[:, 1], P[:, 0]))]

    def half(pts):
        h = []
        for p in pts:
            while len(h) >= 2 and cross2(h[-1] - h[-2], p - h[-2]) <= 0:
                h.pop()
            h.append(p)
        return h
    lo, hi = half(P), half(P[::-1])
    return np.array(lo[:-1] + hi[:-1])


def min_area_rect(xy):
    """(cx, cy, w, d, yaw) with w = the long side along yaw (radians)."""
    hull = convex_hull(xy)
    if len(hull) < 3:
        c = xy.mean(0)
        return float(c[0]), float(c[1]), 0.3, 0.3, 0.0
    best = None
    edges = np.roll(hull, -1, 0) - hull
    for e in edges:
        a = math.atan2(e[1], e[0])
        ca, sa = math.cos(a), math.sin(a)
        u = hull @ np.array([ca, sa]); v = hull @ np.array([-sa, ca])
        area = np.ptp(u) * np.ptp(v)
        if best is None or area < best[0]:
            best = (area, a, u.min(), u.max(), v.min(), v.max())
    _, a, u0, u1, v0, v1 = best
    ca, sa = math.cos(a), math.sin(a)
    cu, cv = (u0 + u1) / 2, (v0 + v1) / 2
    cx, cy = cu * ca - cv * sa, cu * sa + cv * ca
    w, d = u1 - u0, v1 - v0
    if d > w:
        w, d, a = d, w, a + math.pi / 2
    return float(cx), float(cy), float(w), float(d), wrap_half(a)


def wrap_half(a):
    """Box yaw is the same every 180 deg: -> (-pi/2, pi/2]."""
    a = (a + math.pi / 2) % math.pi - math.pi / 2
    return a if a > -math.pi / 2 + 1e-9 else a + math.pi


def fit_box(q, cam_xy, min_size, max_size, tv=False):
    """q: (N,3) world points of one mask (feet). max_size = (w, d, h) class-plausible limits.
    Returns dict (with z0 = height of the underside, 0 unless a wall TV) or None."""
    if len(q) < 8:
        return None
    mxw, mxd, mxh = max_size
    zt = np.percentile(q[:, 2], 92)
    if tv:                                          # a TV hangs / sits up high: size = its own extent
        zb = np.percentile(q[:, 2], 6)
        h = float(min(max(zt - zb, 0.8), mxh))
        z0 = float(max(zt - h, 0.0))
        body = q
    else:
        z0, h = 0.0, float(min(max(zt, 0.3), mxh))
        body = q[(q[:, 2] > min(0.3, 0.3 * zt)) & (q[:, 2] < zt + 0.3)]
        if len(body) < 6:
            body = q
    xy = body[:, :2]
    med = np.median(xy, 0)
    r = np.hypot(*(xy - med).T)
    mad = np.median(r) + 1e-3
    xy = xy[r < 3.0 * mad + 0.3]
    if len(xy) < 6:
        return None
    cx, cy, w, d, yaw = min_area_rect(xy)
    # shave the outer 1.5% on each side (a few stray points must not stretch the box)
    ca0, sa0 = math.cos(yaw), math.sin(yaw)
    u_ = (xy[:, 0] - cx) * ca0 + (xy[:, 1] - cy) * sa0
    v_ = -(xy[:, 0] - cx) * sa0 + (xy[:, 1] - cy) * ca0
    u0, u1 = np.percentile(u_, [1.5, 98.5]); v0, v1 = np.percentile(v_, [1.5, 98.5])
    if (u1 - u0) > 0.3 and (v1 - v0) > 0.15:
        cx, cy = cx + ((u0 + u1) / 2) * ca0 - ((v0 + v1) / 2) * sa0, cy + ((u0 + u1) / 2) * sa0 + ((v0 + v1) / 2) * ca0
        w, d = float(u1 - u0), float(v1 - v0)
    mw, md, mh = min_size
    ca, sa = math.cos(yaw), math.sin(yaw)
    ax_w, ax_d = np.array([ca, sa]), np.array([-sa, ca])
    away = np.array([cx, cy]) - np.asarray(cam_xy, float)[:2]
    away /= np.linalg.norm(away) + 1e-6
    c = np.array([cx, cy])
    # the camera only sees the front: grow a too-thin box AWAY from the camera
    if w < mw:
        c += ax_w * np.sign(ax_w @ away or 1) * (mw - w) / 2; w = mw
    if d < md:
        c += ax_d * np.sign(ax_d @ away or 1) * (md - d) / 2; d = md
    if tv:
        md = min(md, mxd)
    w, d = min(w, mxw), min(d, mxd)          # class-plausible caps (a TV is never 1 m deep)
    if d > w:
        w, d, yaw = d, w, wrap_half(yaw + math.pi / 2)
    return {"x": float(c[0]), "y": float(c[1]), "w": float(w), "d": float(d), "h": float(min(max(h, mh * 0.6), mxh)),
            "z0": float(z0), "yaw": float(yaw), "n": int(len(q))}


def box_corners(b):
    ca, sa = math.cos(b["yaw"]), math.sin(b["yaw"])
    hw, hd = b["w"] / 2, b["d"] / 2
    return np.array([[b["x"] + ca * u - sa * v, b["y"] + sa * u + ca * v] for u, v in ((hw, hd), (-hw, hd), (-hw, -hd), (hw, -hd))])


def overlap(a, b, n=7):
    """Share of box a's footprint inside box b (sampled)."""
    g = (np.arange(n) + 0.5) / n - 0.5
    U, V = np.meshgrid(g * a["w"], g * a["d"])
    ca, sa = math.cos(a["yaw"]), math.sin(a["yaw"])
    X = a["x"] + ca * U - sa * V; Y = a["y"] + sa * U + ca * V
    cb, sb = math.cos(b["yaw"]), math.sin(b["yaw"])
    du, dv = (X - b["x"]) * cb + (Y - b["y"]) * sb, -(X - b["x"]) * sb + (Y - b["y"]) * cb
    return float(((np.abs(du) <= b["w"] / 2) & (np.abs(dv) <= b["d"] / 2)).mean())


def snap_to_walls(b, segs, dist_ft=0.5, ang_deg=10):
    """If a side of the box is within ~15 cm of a parallel wall, turn it square and push it flush."""
    if segs is None or not len(segs):
        return b, None
    best = None
    C = box_corners(b)
    for k in range(4):
        p, q = C[k], C[(k + 1) % 4]
        ea = math.atan2(q[1] - p[1], q[0] - p[0])
        mid = (p + q) / 2
        for s in segs:
            wa = math.atan2(s[3] - s[1], s[2] - s[0])
            da = (ea - wa + math.pi / 2) % math.pi - math.pi / 2
            if abs(da) > math.radians(ang_deg):
                continue
            wx, wy = s[2] - s[0], s[3] - s[1]
            L = math.hypot(wx, wy)
            if L < 0.3:
                continue
            ux, uy = wx / L, wy / L
            t1, t2 = sorted(((p[0] - s[0]) * ux + (p[1] - s[1]) * uy, (q[0] - s[0]) * ux + (q[1] - s[1]) * uy))
            if min(t2, L) - max(t1, 0) < 0.3:              # the side has to run along the wall
                continue
            dd = abs((mid[0] - s[0]) * -uy + (mid[1] - s[1]) * ux)
            if dd <= dist_ft and (best is None or dd < best[0]):
                best = (dd, k, da, s)
    if best is None:
        return b, None
    _, k, da, s = best
    out = dict(b)
    out["yaw"] = wrap_half(b["yaw"] - da)
    C = box_corners(out)
    p, q = C[k], C[(k + 1) % 4]
    mid = (p + q) / 2
    wx, wy = s[2] - s[0], s[3] - s[1]
    L = math.hypot(wx, wy) or 1.0
    nx, ny = -wy / L, wx / L
    signed = (mid[0] - s[0]) * nx + (mid[1] - s[1]) * ny
    out["x"] -= signed * nx
    out["y"] -= signed * ny
    return out, round(best[0] * CM_PER_FT, 1)


class FurnitureMap:
    """One list of furniture for the whole house, fused across frames and cameras."""
    KEEP_UNLOCKED_S = 120
    KEEP_LOCKED_S = 1800          # gone for 30 minutes -> removed
    MERGE_FT = 2.0                # v12: same class seen by DIFFERENT cameras, centres this close -> one item

    def __init__(self, segs=None):
        self.segs = np.array(segs if segs is not None else [], float).reshape(-1, 4)
        self.items = {}
        self.next = 1

    def _match(self, f, cam_id=None):
        best, bs = None, 0.0
        for t in self.items.values():
            if t["cls"] != f["cls"]:
                continue
            ov = max(overlap(f, t), overlap(t, f))
            dist = math.hypot(t["x"] - f["x"], t["y"] - f["y"])
            # v12: an item merged from two cameras sits between their views: also compare with this camera's own samples
            own = min((math.hypot(s["x"] - f["x"], s["y"] - f["y"]) for s in t["_samples"] if s.get("cam") == cam_id),
                      default=np.inf) if cam_id is not None else np.inf
            dist_own = min(dist, own)
            score = ov + (0.5 if dist_own < max(1.0, 0.35 * max(t["w"], f["w"])) else 0)
            if score > bs and (ov > 0.2 or dist_own < max(1.5, 0.5 * max(t["w"], t["d"], f["w"], f["d"]))):
                best, bs = t, score
        return best

    def update(self, cam_id, found, now, approximate=False, rough=False):
        """approximate=True: this camera's pose is only approximate (v12); shown items say so when all sources are.
        rough=True (v12.1): the pose is a rough one (forced height); also counts as approximate."""
        approximate = approximate or rough
        for f in found:
            t = self._match(f, cam_id)
            if t is None:
                t = {"id": f"f{self.next}", "cls": f["cls"], "x": f["x"], "y": f["y"], "w": f["w"], "d": f["d"], "h": f["h"],
                     "yaw": f["yaw"], "z0": f.get("z0", 0.0), "hits": 0, "first": now, "locked": False, "_samples": deque(maxlen=24),
                     "_sources": {}, "_src_approx": {}, "_src_rough": {}}
                self.next += 1
                self.items[t["id"]] = t
            s = dict(f)
            dy = (s["yaw"] - t["yaw"] + math.pi / 2) % math.pi - math.pi / 2
            if abs(dy) > math.pi / 4:               # same box seen turned 90 deg: swap sides
                s["w"], s["d"] = s["d"], s["w"]
                dy = (dy - math.pi / 2) if dy > 0 else (dy + math.pi / 2)
            s["yaw"] = t["yaw"] + dy
            s["cam"] = cam_id
            s["t"] = now
            t["_samples"].append(s)
            t["_sources"][cam_id] = now
            t.setdefault("_src_approx", {})[cam_id] = bool(approximate)
            t.setdefault("_src_rough", {})[cam_id] = bool(rough)
            if f.get("room"):
                t["room"] = f["room"]
            t["hits"] += 1
            t["seen"] = now
            t["conf"] = round(f.get("conf", 0), 2)
            if f.get("_crop") is not None and (t.get("_crop") is None or f.get("_crop_area", 0) >= 0.6 * t.get("_crop_area", 0)
                                                 or now - t.get("_crop_t", 0) > 60):
                t["_crop"], t["_crop_t"], t["_crop_area"], t["_tex"] = f["_crop"], now, f.get("_crop_area", 0), f.get("_tex")
                t["color"] = f.get("color")
                t["tex_v"] = t.get("tex_v", 0) + 1
            self._estimate(t)
        self._merge_and_expire(now)

    def _estimate(self, t):
        S = list(t["_samples"])
        wts = np.array([s.get("wt", 1.0) for s in S])
        def wmed(key):
            v = np.array([s[key] for s in S])
            o = np.argsort(v)
            c = np.cumsum(wts[o])
            return float(v[o][np.searchsorted(c, c[-1] / 2)])
        est = {k: wmed(k) for k in ("x", "y", "w", "d", "h", "yaw", "z0")}
        xs, ys = np.array([s["x"] for s in S]), np.array([s["y"] for s in S])
        spread = float(np.hypot(np.std(xs), np.std(ys)))
        size_spread = float(max(np.std([s["w"] for s in S]), np.std([s["d"] for s in S])))
        if t["locked"]:
            # only a clear, repeated move unlocks it
            if math.hypot(est["x"] - t["x"], est["y"] - t["y"]) > 1.5:
                t["locked"] = False
            else:
                return
        t.update(est)
        t["yaw"] = wrap_half(t["yaw"])
        t["spread_ft"] = round(spread, 2)
        if t["hits"] >= 6 and spread < 0.35 and size_spread < 0.5:
            t["locked"] = True
            t["locked_at"] = t["seen"]

    def _merge_and_expire(self, now):
        ids = list(self.items)
        for i, a in enumerate(ids):
            for b in ids[i + 1:]:
                A, B = self.items.get(a), self.items.get(b)
                if not A or not B or A["cls"] != B["cls"]:
                    continue
                ov = max(overlap(A, B), overlap(B, A))
                # v12: two cameras (approximate poses) see the same couch a little apart: overlapping or centres within
                # MERGE_FT -> one item. Only when no camera saw both (one camera telling two chairs apart wins).
                cross = not (set(A["_sources"]) & set(B["_sources"])) and (
                    ov > 0 or math.hypot(A["x"] - B["x"], A["y"] - B["y"]) <= self.MERGE_FT)
                if ov > 0.5 or cross:
                    keep, drop = (A, B) if A["hits"] >= B["hits"] else (B, A)
                    keep["_samples"].extend(drop["_samples"])
                    keep["_sources"].update(drop["_sources"])
                    keep.setdefault("_src_approx", {}).update(drop.get("_src_approx", {}))
                    keep.setdefault("_src_rough", {}).update(drop.get("_src_rough", {}))
                    keep["locked"] = False
                    self._estimate(keep)
                    keep["hits"] += drop["hits"]
                    del self.items[drop["id"]]
        for k in [k for k, t in self.items.items()
                  if now - t["seen"] > (self.KEEP_LOCKED_S if t["locked"] else self.KEEP_UNLOCKED_S)]:
            del self.items[k]

    def forget_camera(self, cam_id):
        """A camera's pose changed: what only it saw was measured with the old pose."""
        for k in [k for k, t in self.items.items() if set(t["_sources"]) <= {cam_id}]:
            del self.items[k]
        for t in self.items.values():
            if cam_id in t["_sources"]:
                t["_samples"] = deque((s for s in t["_samples"] if s.get("cam") != cam_id), maxlen=24)
                del t["_sources"][cam_id]
                t.get("_src_approx", {}).pop(cam_id, None)
                t.get("_src_rough", {}).pop(cam_id, None)
                t["locked"] = False

    def view(self, now):
        out = []
        for t in self.items.values():
            if t["hits"] < 2:
                continue
            b = {k: t[k] for k in ("x", "y", "w", "d", "h", "yaw")}
            b, snap_cm = snap_to_walls(b, self.segs)
            row = {"id": t["id"], "cls": t["cls"], "x": round(b["x"], 2), "y": round(b["y"], 2), "w": round(b["w"], 2),
                   "d": round(b["d"], 2), "h": round(b["h"], 2), "z0": round(t.get("z0", 0.0), 2), "yaw": round(b["yaw"], 4), "hits": t["hits"],
                   "conf": t.get("conf"), "locked": t["locked"], "sources": sorted(t["_sources"]),
                   "size_m": [round(b["w"] / FT_PER_M, 2), round(b["d"] / FT_PER_M, 2), round(b["h"] / FT_PER_M, 2)],
                   "spread_ft": t.get("spread_ft"), "snapped_cm": snap_cm, "age_s": round(now - t["seen"], 1),
                   "color": t.get("color"), "tex_v": t.get("tex_v", 0), "tex": t.get("_tex"), "room": t.get("room"),
                   "approximate": bool(t["_sources"]) and all(t.get("_src_approx", {}).get(c) for c in t["_sources"]),
                   "rough": bool(t["_sources"]) and all(t.get("_src_rough", {}).get(c) for c in t["_sources"])}
            out.append(row)
        return out

    def drop_by_room_rule(self, allows=None):
        """v12.1: remove items whose class is not allowed in their room (room_allows) -> {room: number removed}."""
        allows = allows or room_allows
        gone = {}
        for k in [k for k, t in self.items.items() if t.get("room") and not allows(t["room"], t["cls"])]:
            room = self.items.pop(k)["room"]
            gone[room] = gone.get(room, 0) + 1
        return gone


# ---- v10: global pose solve (no priors from cameras.json) ---------------------------
_FIELD_CACHE = {}


def house_field(segs, res=0.25, cap=1.5, margin=6.0):
    key = (id(segs), len(segs), res)
    if key not in _FIELD_CACHE:
        S = np.asarray(segs, float).reshape(-1, 4)
        box = (S[:, [0, 2]].min() - margin, S[:, [1, 3]].min() - margin, S[:, [0, 2]].max() + margin, S[:, [1, 3]].max() + margin)
        _FIELD_CACHE.clear()
        _FIELD_CACHE[key] = Field(S, box, res=res, cap=cap)
    return _FIELD_CACHE[key]


def wall_points(depth_ft, W, H, fov_deg, k1=0.0, step=4):
    """Metric depth -> floor (height, pitch, roll) + wall-height points in a yaw = 0 frame (camera at 0, 0)."""
    dh, dw = depth_ft.shape
    gy, gx = np.mgrid[0:dh:step, 0:dw:step]
    z = depth_ft[gy.ravel(), gx.ravel()]
    us = (gx.ravel() + 0.5) * W / dw
    vs = (gy.ravel() + 0.5) * H / dh
    ok = np.isfinite(z) & (z > 0.8) & (z < 45)
    z, us, vs = z[ok], us[ok], vs[ok]
    fx = focal(W, fov_deg)
    xn, yn = (us - W / 2) / fx, (vs - H / 2) / fx
    if k1:
        g_ = 1 + k1 * (xn * xn + yn * yn)
        xn, yn = xn * g_, yn * g_
    fl = fit_floor(np.stack([xn * z, yn * z, z], 1))
    if fl is None:
        return None
    n_up, h, floor_frac = fl
    pitch, roll = pitch_roll(n_up)
    base = pixel_rays({"yaw_deg": 0.0, "pitch_deg": pitch, "roll_deg": roll, "fov_deg": fov_deg, "k1": k1}, us, vs, W, H) * z[:, None]
    base[:, 2] += h
    wall = base[(base[:, 2] > 1.5) & (base[:, 2] < 7.5)][:, :2]
    return {"h": h, "pitch": pitch, "roll": roll, "floor_frac": floor_frac, "wall": wall}


def scan_rooms(wall, rooms, F, scales=(0.8, 0.9, 1.0, 1.12, 1.25), yaw_step=3.0, pos_step=1.0, keep=3, n_pts=160):
    """Coarse multi-start search over every room, every turn and every spot. -> [(cost, room, yaw, scale, x, y)]."""
    rng = np.random.default_rng(4)
    P = wall[rng.choice(len(wall), min(n_pts, len(wall)), replace=False)]
    yaws = np.arange(0, 360, yaw_step)
    cos_, sin_ = np.cos(np.radians(yaws)), np.sin(np.radians(yaws))
    out = []
    for room in rooms:
        m = 0.4
        pxs = np.arange(room["x"] + m, room["x"] + room["w"] - m + 1e-6, pos_step)
        pys = np.arange(room["y"] + m, room["y"] + room["h"] - m + 1e-6, pos_step)
        if not len(pxs) or not len(pys):
            continue
        PX, PY = np.meshgrid(pxs, pys)
        PX, PY = PX.ravel(), PY.ravel()
        ipx = np.round((PX - F.x0) / F.res).astype(int)
        ipy = np.round((PY - F.y0) / F.res).astype(int)
        per = []
        for i in range(len(yaws)):
            best = (np.inf, None)
            for sc in scales:
                R = sc * np.stack([P[:, 0] * cos_[i] - P[:, 1] * sin_[i], P[:, 0] * sin_[i] + P[:, 1] * cos_[i]], 1)
                rel = np.round(R / F.res).astype(int)
                cost = F.lookup_idx(ipx[:, None] + rel[None, :, 0], ipy[:, None] + rel[None, :, 1]).mean(1)
                j = int(cost.argmin())
                if cost[j] < best[0]:
                    best = (float(cost[j]), (float(yaws[i]), sc, float(PX[j]), float(PY[j])))
            per.append(best)
        order = np.argsort([c for c, _ in per])
        took = []
        for i in order:
            yw = per[i][1][0]
            if all(abs((yw - t + 180) % 360 - 180) >= 20 for t in took):
                took.append(yw)
                out.append((per[i][0], room["name"], *per[i][1]))
            if len(took) >= keep:
                break
    out.sort(key=lambda a: a[0])
    return out


def solve_global(depth_ft, W, H, fov_deg, rooms, segs, k1_list=(-0.25, -0.12, 0.12, 0.25), top=6, listed_room=None, seeds=3):
    """Find a camera's room + pose from its own depth only (multi-start, no cameras.json priors).
    v11.1: listed_room (cameras.json "room") only adds up to `seeds` refined same-room candidates to
    candidate_poses for cross-camera matching; it never changes which pose wins here."""
    prep = wall_points(depth_ft, W, H, fov_deg)
    if prep is None:
        return {"ok": False, "why": "no floor found", "confidence": 0.0}
    if len(prep["wall"]) < 150:
        return {"ok": False, "why": "not enough wall seen", "confidence": 0.0}
    F = house_field(segs)
    rooms = [r for r in rooms if r["w"] >= 3 and r["h"] >= 3]
    scanned = scan_rooms(prep["wall"], rooms, F)
    cands = scanned[:top]
    by_name = {r["name"]: r for r in rooms}

    def refine(cost, rname, yw, sc, px, py, k1=0.0):
        r = calibrate(depth_ft, W, H, fov_deg, by_name[rname], segs, guess={"yaw_deg": yw, "x": px, "y": py, "radius": 2.5},
                      scales=tuple(s for s in (sc - 0.1, sc, sc + 0.1) if 0.7 <= s <= 1.35), yaw_window=24, k1=k1)
        if r.get("ok"):
            r["room"] = rname
            r["coarse_cost"] = round(cost, 3)
            return r
        return None
    refined = [r for r in (refine(*c) for c in cands) if r]
    if not refined:
        return {"ok": False, "why": "no candidate pose", "confidence": 0.0}

    def score(r):
        return (good_enough(r), r.get("agree", 0) - r.get("behind", 1), r.get("confidence", 0))
    best = max(refined, key=score)
    # lens: try k1 around the best candidate (narrow)
    if not good_enough(best):
        p = best["pose"]
        for k1 in k1_list:
            r = calibrate(depth_ft, W, H, fov_deg, by_name[best["room"]], segs,
                          guess={"yaw_deg": p["yaw_deg"], "x": p["position"][0], "y": p["position"][1], "radius": 2.5},
                          k1=k1, yaw_window=24)
            if r.get("ok"):
                r["room"] = best["room"]
                r["coarse_cost"] = best["coarse_cost"]
                if score(r) > score(best):
                    best = r
    # global uniqueness: the best pose must clearly beat any different pose elsewhere in the house
    bp = best["pose"]

    def different(r):
        q = r["pose"]
        return (abs((q["yaw_deg"] - bp["yaw_deg"] + 180) % 360 - 180) >= 20
                or math.hypot(q["position"][0] - bp["position"][0], q["position"][1] - bp["position"][1]) >= 4)
    rivals = [r for r in refined if r is not best and different(r)]
    rival_agree = max((r.get("agree", 0) for r in rivals), default=0.0)
    rival_cost = min((r["coarse_cost"] for r in rivals), default=best["coarse_cost"] * 2)
    unique = max((rival_cost - best["coarse_cost"]) / max(best["coarse_cost"], 1e-3) / 0.2,
                 (best.get("agree", 0) - rival_agree) / 0.15)
    own = best
    best = dict(best)
    best["confidence"] = round(float(min(best["confidence"], np.clip(unique, 0, 1))), 3)
    best["rival_agree"] = round(float(rival_agree), 3)
    best["candidates"] = [{"room": r["room"], "agree": r.get("agree"), "err_cm": r.get("err_cm"),
                           "yaw": round(r["pose"]["yaw_deg"], 1)} for r in refined]
    # v11: every distinct refined pose (best first) with its OWN confidence, for cross-camera matching
    poses = []
    for r in [own] + sorted((r for r in refined if r is not own), key=score, reverse=True):
        if all(not same_pose(r["pose"], q["pose"]) for q in poses):
            poses.append(candidate_of(r))
    # v11.1: same-room seeds - the listed room's own coarse spots (often beaten by a look-alike room), refined with
    # this camera's lens too; only used as extra candidates for cross-camera matching
    if listed_room in by_name and seeds:
        same = [r for r in refined if r["room"] == listed_room]
        for c in [c for c in scanned if c[1] == listed_room and c not in cands][:seeds]:
            r = refine(*c)
            if own.get("k1"):
                rk = refine(*c, k1=own["k1"])
                if rk and (not r or score(rk) > score(r)):
                    r = rk
            if r:
                same.append(r)
        for r in sorted(same, key=score, reverse=True)[:seeds]:
            if all(not same_pose(r["pose"], q["pose"]) for q in poses):
                poses.append(dict(candidate_of(r), seed="room"))
    best["candidate_poses"] = poses
    return best


def candidate_of(r):
    """A refined pose with the fields good_enough() needs (its own numbers, no global-rival penalty)."""
    c = {k: r.get(k) for k in ("ok", "room", "agree", "behind", "err_cm", "confidence", "inliers", "k1",
                               "wall_points", "view_spread_deg", "height_ok", "margin", "floor_frac", "coarse_cost")}
    c["pose"] = dict(r["pose"], room=r.get("room"))
    c["good"] = good_enough(c)
    return c


def same_pose(p, q, pos_ft=2.0, yaw_deg=10.0):
    return (math.hypot(p["position"][0] - q["position"][0], p["position"][1] - q["position"][1]) < pos_ft
            and abs((p["yaw_deg"] - q["yaw_deg"] + 180) % 360 - 180) < yaw_deg)


def gate_fail(res):
    """The first good_enough() gate this result fails (short name + numbers), or None."""
    p = res.get("pose") or {}
    ds, conf, agree = p.get("depth_scale", 0), res.get("confidence") or 0, res.get("agree") or 0
    checks = (("not ok", res.get("ok")), (f"conf {conf}<0.6", conf >= 0.6),
              (f"err {res.get('err_cm')}cm>18", (res.get("err_cm") or 999) <= 18), (f"agree {agree}<0.5", agree >= 0.5),
              (f"behind {res.get('behind')}>0.2", (res.get("behind") if res.get("behind") is not None else 1) <= 0.2),
              (f"pitch {p.get('pitch_deg')}", -80 <= p.get("pitch_deg", 99) <= 5), ("height", res.get("height_ok")),
              (f"wall_points {res.get('wall_points')}<600", (res.get("wall_points") or 0) >= 600),
              (f"spread {res.get('view_spread_deg')}<30", (res.get("view_spread_deg") or 0) >= 30),
              (f"depth_scale {round(ds, 2)}", 0.85 <= ds <= 1.15 or (0.75 <= ds <= 1.25 and conf >= 0.8 and agree >= 0.7)))
    return next((name for name, ok in checks if not ok), None)


def approximate_ok(res):
    """Not good enough to save, but plausible enough to place things roughly (kept in memory only)."""
    return bool(res.get("ok") and res.get("agree", 0) >= 0.5 and res.get("behind", 1) <= 0.3 and res.get("err_cm", 999) <= 20
                and res.get("pose") and 5.0 <= res["pose"]["position"][2] <= 12.5 and 0.75 <= res["pose"]["depth_scale"] <= 1.25)


# ---- v11: cross-camera matching (the same couch seen by two cameras confirms both poses) ---
MATCH_FT = 1.0                 # footprint centres within ~30 cm


def local_objects(dets3d):
    """Furniture measured in a camera-local frame (camera at plan (0, 0), yaw 0, its real height / pitch / roll,
    depth not yet scaled). Each item: {"cls", "q": (N,3) points, "min_size", "max_size", "tv", "rgb"} or an
    already fitted box {"cls", "x", "y", "w", "d", "h", "yaw", "rgb"}. -> [{"cls", "x", "y", "w", "d", "h", "yaw", "rgb"}]"""
    out = []
    for m in dets3d:
        b = m
        if m.get("q") is not None:
            b = fit_box(np.asarray(m["q"], float), (0.0, 0.0), m.get("min_size", (1.5, 1.5, 1.5)),
                        m.get("max_size", (8, 8, 8)), tv=bool(m.get("tv")))
            if b is None:
                continue
        o = {k: float(b[k]) for k in ("x", "y", "w", "d", "h", "yaw")}
        o["z0"] = float(b.get("z0", 0.0))
        o["cls"] = m["cls"]
        o["rgb"] = [float(v) for v in m["rgb"]] if m.get("rgb") is not None else None
        out.append(o)
    return out


def local_points(z, us, vs, W, H, fov_deg, prep, k1=0.0):
    """Depth samples -> camera-local 3D points (camera at plan 0, 0, yaw 0, height / pitch / roll from the floor fit made
    with the same k1; depth not scaled). Pixel rays use the same Brown k1 lens model as pixel_rays()."""
    R = pixel_rays({"yaw_deg": 0.0, "pitch_deg": prep["pitch"], "roll_deg": prep["roll"], "fov_deg": fov_deg, "k1": k1}, us, vs, W, H)
    return np.array([0.0, 0.0, prep["h"]])[None] + R * np.asarray(z, float)[:, None]


def to_plan(obj, pose):
    """Local object -> plan coords for one candidate pose (rotate by yaw, scale by depth_scale, move to the camera)."""
    sc = float(pose.get("depth_scale", 1.0) or 1.0)
    a = math.radians(pose["yaw_deg"])
    c, s = math.cos(a), math.sin(a)
    px, py = pose["position"][0], pose["position"][1]
    out = dict(obj)
    out.update(x=px + sc * (obj["x"] * c - obj["y"] * s), y=py + sc * (obj["x"] * s + obj["y"] * c),
               w=obj["w"] * sc, d=obj["d"] * sc, h=obj["h"] * sc, z0=obj.get("z0", 0.0) * sc, yaw=wrap_half(obj["yaw"] + a))
    return out


def same_object(a, b):
    """Same class, sizes within 35% or 0.5 ft, colours close (mean RGB difference < 60)."""
    if a["cls"] != b["cls"]:
        return False
    for k in ("w", "d", "h"):
        if abs(a[k] - b[k]) > max(0.35 * max(a[k], b[k]), 0.5):
            return False
    if a.get("rgb") is not None and b.get("rgb") is not None:
        if float(np.mean(np.abs(np.asarray(a["rgb"], float) - np.asarray(b["rgb"], float)))) >= 60:
            return False
    return True


def match_objects(objsA_plan, objsB_plan):
    """Same objects whose footprint centres are within MATCH_FT (one-to-one, nearest first). -> [{"a", "b", "cls", "dist_ft"}]"""
    pairs = []
    for i, a in enumerate(objsA_plan):
        for j, b in enumerate(objsB_plan):
            dist = math.hypot(a["x"] - b["x"], a["y"] - b["y"])
            if dist <= MATCH_FT and same_object(a, b):
                pairs.append((dist, i, j, a["cls"]))
    pairs.sort()
    used_a, used_b, out = set(), set(), []
    for dist, i, j, cls in pairs:
        if i not in used_a and j not in used_b:
            used_a.add(i)
            used_b.add(j)
            out.append({"a": i, "b": j, "cls": cls, "dist_ft": round(dist, 3)})
    return out


def objects_for(cam, pose):
    """A camera's local objects measured with this pose's lens k1 (objects_by_k1), else its plain objects."""
    by = cam.get("objects_by_k1")
    if by:
        k = k1_key(pose.get("k1"))
        if k in by:
            return by[k]
    return cam.get("objects") or []


def k1_key(k1):
    return round(float(k1 or 0.0), 3)


def nearest_shared(A, B):
    """Nearest pair of the same object (same_object) between two plan lists -> (dist_ft, cls) or None; plus 'any shared class'."""
    best, shared = None, False
    for a in A:
        for b in B:
            if a["cls"] != b["cls"]:
                continue
            shared = True
            if same_object(a, b):
                d = math.hypot(a["x"] - b["x"], a["y"] - b["y"])
                if best is None or d < best[0]:
                    best = (d, a["cls"])
    return best, shared


MATCH_TIE_FT = 0.4             # a different pose of the same camera within 12 cm of the best match = a tie (not sure)


def joint_solve(cams, report=None):
    """cams: {id: {"room", "locked_pose" (or None), "candidates": candidate_poses, "objects": local objects,
    optional "objects_by_k1": {k1: local objects measured with that lens}}}.
    A camera is CONFIRMED by camera B when the pair of candidates (one per camera) with the smallest shared-object distance
    is within MATCH_FT, and no different pose of this camera matches B within MATCH_TIE_FT of that (ties = not confirmed).
    report (dict, optional) gets {"why": {id: short reason}, "pairs": [{"a", "b", "best_ft", "cls", "cand_a", "room_a", ...}]}.
    -> {id: {"candidate_index", "pose", "room", "confirmed_by", "match_cm", "shared"} or None}"""
    ids = list(cams)
    poses = {}
    for cid in ids:
        c = cams[cid]
        poses[cid] = [c["locked_pose"]] if c.get("locked_pose") else [k["pose"] for k in c.get("candidates") or []]
    plan = {cid: [[to_plan(o, p) for o in objects_for(cams[cid], p)] for p in poses[cid]] for cid in ids}
    has_obj = {cid: any(plan[cid]) for cid in ids}

    def room_of(cid, i):
        cand = cams[cid].get("candidates") or []
        if cams[cid].get("locked_pose"):
            return poses[cid][0].get("room") or cams[cid].get("room")
        return (cand[i].get("room") if i < len(cand) else None) or poses[cid][i].get("room")

    def cand_txt(cid, i):
        return "locked" if cams[cid].get("locked_pose") else f"cand {i} {room_of(cid, i)}"

    hits = {}                                   # (a, b) -> [(dist, a's candidate, b's candidate, classes)]
    near = {}                                   # (a, b) -> (best dist, cls, a's cand, b's cand) or None; + any shared class
    for n, a in enumerate(ids):
        for b in ids[n + 1:]:
            best, shared = None, False
            for i, A in enumerate(plan[a]):
                for j, B in enumerate(plan[b]):
                    nb, sh = nearest_shared(A, B)
                    shared |= sh
                    if nb is None:
                        continue
                    if best is None or nb[0] < best[0]:
                        best = (nb[0], nb[1], i, j)
                    if nb[0] <= MATCH_FT:
                        ms = match_objects(A, B)
                        if ms:
                            d = min(m["dist_ft"] for m in ms)
                            cls = sorted({m["cls"] for m in ms})
                            hits.setdefault((a, b), []).append((d, i, j, cls))
                            hits.setdefault((b, a), []).append((d, j, i, cls))
            near[(a, b)] = (best, shared)
            near[(b, a)] = ((best[0], best[1], best[3], best[2]) if best else None, shared)

    def pair_why(a, b):
        """(sort key, reason) for camera a vs partner b; smaller key = closer to a confirmation."""
        if not poses[b]:
            return 50.0, "partner has no pose"
        if not has_obj[b]:
            return 60.0, "partner: no furniture seen"
        best, shared = near[(a, b)]
        if best is None:
            return (40.0, "shared class, sizes/colours differ") if shared else (45.0, "no shared class")
        d, cls, i, _ = best
        if d > MATCH_FT:
            return d, f"nearest shared object {d:.1f} ft > {MATCH_FT:.1f} ft limit ({cls}, {cand_txt(a, i)})"
        return d, f"match {d:.2f} ft ({cls}, {cand_txt(a, i)})"

    out, why = {}, {}
    for a in ids:
        if not poses[a]:
            out[a], why[a] = None, "no pose candidates"
            continue
        if not has_obj[a]:
            out[a], why[a] = None, "no furniture seen"
            continue
        votes, ties = [], []                    # (dist, candidate, confirming camera, classes)
        for b in ids:
            lst = sorted(hits.get((a, b)) or [])
            if not lst:
                continue
            d, i, _, cls = lst[0]
            rival = next((x for x in lst[1:] if x[0] <= d + MATCH_TIE_FT and not same_pose(poses[a][x[1]], poses[a][i])), None)
            if rival:                           # another pose of this camera fits camera b about as well: no proof
                ties.append(f"{b}: tie between candidates ({cand_txt(a, i)} {d:.2f} ft, {cand_txt(a, rival[1])} {rival[0]:.2f} ft)")
                continue
            votes.append((d, i, b, cls))
        if not votes:
            out[a] = None
            if ties:
                why[a] = ties[0]
            else:
                others = sorted((pair_why(a, b) + (b,) for b in ids if b != a), key=lambda t: t[0])
                why[a] = f"{others[0][2]}: {others[0][1]}" if others else "only 1 camera with objects"
            continue
        votes.sort()
        i0 = votes[0][1]
        odd = next((v for v in votes if not same_pose(poses[a][v[1]], poses[a][i0])), None)
        if odd:
            out[a] = None                       # two cameras confirm two different poses: not sure
            why[a] = f"partners disagree ({votes[0][2]}: {cand_txt(a, i0)}, {odd[2]}: {cand_txt(a, odd[1])})"
            continue
        out[a] = {"candidate_index": i0, "pose": poses[a][i0], "room": room_of(a, i0) or cams[a].get("room"),
                  "confirmed_by": sorted({v[2] for v in votes}), "match_cm": round(votes[0][0] * CM_PER_FT, 1),
                  "shared": sorted({c for v in votes for c in v[3]})}
        why[a] = f"confirmed by {','.join(out[a]['confirmed_by'])} ({out[a]['match_cm']} cm, {cand_txt(a, i0)})"
    if report is not None:
        report["why"] = why
        report["pairs"] = []
        for n, a in enumerate(ids):
            for b in ids[n + 1:]:
                best, shared = near[(a, b)]
                report["pairs"].append({"a": a, "b": b, "best_ft": round(best[0], 2) if best else None, "cls": best and best[1],
                                        "cand_a": best and best[2], "room_a": best and room_of(a, best[2]),
                                        "cand_b": best and best[3], "room_b": best and room_of(b, best[3]),
                                        "shared_class": shared, "why": pair_why(a, b)[1]})
    return out


# ---- v12: search only the camera's listed room, sanity checks, steady poses -------------
# Plain rooms look alike, so a search over every room lands most cameras in a wrong room. v12 trusts cameras.json's
# "room" (the owner listed it) and only searches inside it: every spot of the room rect (the 0.4 ft inset grid reaches
# the 1 ft band along the walls where most cameras hang), every turn, the depth-scale sweep and the lens k1 sweep.
# One room instead of ~19 makes it much faster. Three outcomes:
#   locked      - passes every good_enough() gate (strict; saved to cameras.json as before)
#   approximate - fails those gates but passes the SANITY checks below (rough placement; config/approx_poses.json)
#   feed-only   - fails sanity (its live picture is shown instead)
SANE_SCALE = (0.75, 1.25)
SANE_HEIGHT_FT = (4.9, 11.5)              # 1.5 - 3.5 m
SANE_FORWARD_FT = 3.0                     # free space in front of the camera (not staring at a wall)
SANE_FOOTPRINT = 0.5                      # share of the seen floor that lands inside the room rect + 2 ft
SANE_FLOOR_FRAC = 0.1                     # floor plane fit: share of the low points on it


def _sample(depth_ft, W, H, step=4):
    dh, dw = depth_ft.shape
    gy, gx = np.mgrid[0:dh:step, 0:dw:step]
    z = depth_ft[gy.ravel(), gx.ravel()].astype(float)
    us = (gx.ravel() + 0.5) * W / dw
    vs = (gy.ravel() + 0.5) * H / dh
    ok = np.isfinite(z) & (z > 0.8) & (z < 45)
    return z[ok], us[ok], vs[ok]


def evaluate_pose(depth_ft, W, H, fov_deg, pose, room, segs, floor_frac=None, step=4):
    """Score one FIXED pose against one depth map (same numbers for the old and the new pose of a camera, so they can
    be compared): wall agreement / points behind walls / wall error, plus the view checks for sanity():
      forward_ft  - median horizontal distance of what the middle third of the picture (left-right) sees; with a
                    camera staring at a wall 1 ft away this is ~1 ft. The plan's first wall straight along the yaw
                    caps it too (a pose looking at the wall it hangs on).
      footprint_in - share of the floor points (world z < 1 ft with this pose) inside the room rect + 2 ft.
    -> dict with ok, agree, behind, err_cm, forward_ft, footprint_in, floor_frac, score, pose, sanity, sane."""
    z, us, vs = _sample(depth_ft, W, H, step)
    pose = dict(pose, fov_deg=pose.get("fov_deg", fov_deg))
    out = {"ok": len(z) >= 200, "pose": pose, "floor_frac": floor_frac}
    if not out["ok"]:
        out.update(why="no depth")
        return _with_sanity(out, room)
    sc = float(pose.get("depth_scale", 1.0) or 1.0)
    C = np.asarray(pose["position"], float)
    R = pixel_rays(pose, us, vs, W, H)
    zm = z * sc
    P = C[None] + R * zm[:, None]
    rb = (room["x"], room["y"], room["x"] + room["w"], room["y"] + room["h"])
    near = walls_near(segs, rb, 25)
    wsel = (P[:, 2] > 1.5 * sc) & (P[:, 2] < 7.5 * sc)
    if wsel.sum() >= 30 and len(near):
        ri = np.flatnonzero(wsel)
        ri = ri[np.random.default_rng(2).choice(len(ri), min(1500, len(ri)), replace=False)]
        t_exp = ray_walls(C[0], C[1], R[ri, 0], R[ri, 1], near)
        agree = float((np.abs(zm[ri] - t_exp) < 0.1 * t_exp + 0.3).mean())
        behind = float((zm[ri] > t_exp * 1.15 + 0.5).mean())
        d = seg_dist(P[ri, 0], P[ri, 1], near)
        close = d[d < 1.0]
        err_cm = float(np.sqrt(np.mean(close ** 2)) * CM_PER_FT) if len(close) else 999.0
    else:
        agree, behind, err_cm = 0.0, 1.0, 999.0
    horiz = np.hypot(P[:, 0] - C[0], P[:, 1] - C[1])
    mid = np.abs(us - W / 2) < W / 6
    fwd = float(np.median(horiz[mid])) if mid.any() else 0.0
    yw = math.radians(pose["yaw_deg"])
    if len(near):
        plan_fwd = float(ray_walls(C[0], C[1], np.array([math.cos(yw)]), np.array([math.sin(yw)]), near)[0])
        fwd = min(fwd, plan_fwd)
    fl = P[:, 2] < 1.0
    if fl.sum() < 30:
        fl = P[:, 2] < 7.5 * sc
    fx, fy = P[fl, 0], P[fl, 1]
    inside = (fx > rb[0] - 2) & (fx < rb[2] + 2) & (fy > rb[1] - 2) & (fy < rb[3] + 2)
    out.update(agree=round(agree, 3), behind=round(behind, 3), err_cm=round(err_cm, 1), forward_ft=round(fwd, 2),
               footprint_in=round(float(inside.mean()) if len(inside) else 0.0, 3))
    out["score"] = pose_score(out)
    return _with_sanity(out, room)


def pose_score(r):
    """Same-camera comparison only: wall agreement minus points behind walls minus a little for wall error."""
    return round(float(r.get("agree") or 0) - float(r.get("behind") if r.get("behind") is not None else 1)
                 - min(float(r.get("err_cm") if r.get("err_cm") is not None else 999), 50.0) / 100, 3)


def sanity(r):
    """The rough-placement checks (no confidence / margin / rival gates): {name: {"ok", "value", "need"}}."""
    p = r.get("pose") or {}
    pos = p.get("position") or [None, None, None]
    ff, ds, h = r.get("floor_frac"), p.get("depth_scale"), pos[2]
    fwd, fp = r.get("forward_ft"), r.get("footprint_in")
    return {"floor": {"ok": bool(r.get("ok") is not False and ff is not None and ff >= SANE_FLOOR_FRAC), "value": ff,
                      "need": f">={SANE_FLOOR_FRAC}"},
            "depth_scale": {"ok": ds is not None and SANE_SCALE[0] <= ds <= SANE_SCALE[1], "value": None if ds is None else round(ds, 3),
                            "need": f"{SANE_SCALE[0]}-{SANE_SCALE[1]}"},
            "height": {"ok": h is not None and SANE_HEIGHT_FT[0] <= h <= SANE_HEIGHT_FT[1], "value": None if h is None else round(h, 2),
                       "need": f"{SANE_HEIGHT_FT[0]}-{SANE_HEIGHT_FT[1]} ft"},
            "forward": {"ok": fwd is not None and fwd >= SANE_FORWARD_FT, "value": fwd, "need": f">={SANE_FORWARD_FT} ft"},
            "footprint": {"ok": fp is not None and fp >= SANE_FOOTPRINT, "value": fp, "need": f">={SANE_FOOTPRINT}"}}


def sanity_fail(r):
    """Short reason for the first failed sanity check ('height 3.0 (need 4.9-11.5 ft)'), or None."""
    if r.get("ok") is False and r.get("why"):
        return r["why"]
    s = r.get("sanity") or sanity(r)
    return next((f"{k} {v['value']} (need {v['need']})" for k, v in s.items() if not v["ok"]), None)


def _with_sanity(r, room=None):
    r["sanity"] = sanity(r)
    r["sane"] = all(v["ok"] for v in r["sanity"].values())
    return r


def status_of(r):
    """locked (every strict gate) / approximate (sanity only) / feed-only."""
    if r.get("ok") and r.get("pose") and r.get("confidence") is not None and r.get("err_cm") is not None and good_enough(r):
        return "locked"
    return "approximate" if r.get("ok") and r.get("sane") else "feed-only"


def solve_in_room(depth_ft, W, H, fov_deg, room, segs, k1_list=(-0.25, -0.12, 0.12, 0.25), top=4):
    """v12: a camera's pose searched ONLY inside its listed room (no other room can win). Same pipeline as
    solve_global (coarse scan -> calibrate() refine -> lens k1 sweep), confidence capped by same-room rivals, plus
    evaluate_pose()'s view checks / sanity / score and a status (locked / approximate / feed-only)."""
    base = {"room": room["name"], "confidence": 0.0}
    prep = wall_points(depth_ft, W, H, fov_deg)
    if prep is None:
        return _with_sanity(dict(base, ok=False, why="no floor found", status="feed-only"))
    if len(prep["wall"]) < 150:
        r = dict(base, ok=False, why="not enough wall seen", floor_frac=round(prep["floor_frac"], 3), status="feed-only")
        return _with_sanity(r)
    F = house_field(segs)
    cands = scan_rooms(prep["wall"], [room], F, keep=top)

    def refine(cost, rname, yw, sc, px, py, k1=0.0):
        r = calibrate(depth_ft, W, H, fov_deg, room, segs, guess={"yaw_deg": yw, "x": px, "y": py, "radius": 2.5},
                      scales=tuple(s for s in (sc - 0.1, sc, sc + 0.1) if 0.7 <= s <= 1.35), yaw_window=24, k1=k1)
        if r.get("ok"):
            r["room"] = room["name"]
            r["coarse_cost"] = round(cost, 3)
            return r
        return None
    refined = [r for r in (refine(*c) for c in cands) if r]
    if not refined:
        return _with_sanity(dict(base, ok=False, why="no candidate pose", floor_frac=round(prep["floor_frac"], 3), status="feed-only"))

    def score(r):
        return (good_enough(r), r.get("agree", 0) - r.get("behind", 1), r.get("confidence", 0))
    best = max(refined, key=score)
    if not good_enough(best):
        p = best["pose"]
        for k1 in k1_list:
            r = calibrate(depth_ft, W, H, fov_deg, room, segs,
                          guess={"yaw_deg": p["yaw_deg"], "x": p["position"][0], "y": p["position"][1], "radius": 2.5},
                          k1=k1, yaw_window=24)
            if r.get("ok"):
                r["room"], r["coarse_cost"] = room["name"], best["coarse_cost"]
                if score(r) > score(best):
                    best = r
    bp = best["pose"]
    rivals = [r for r in refined if r is not best and not same_pose(r["pose"], bp, pos_ft=4.0, yaw_deg=20.0)]
    rival_agree = max((r.get("agree", 0) for r in rivals), default=0.0)
    rival_cost = min((r["coarse_cost"] for r in rivals), default=best["coarse_cost"] * 2)
    unique = max((rival_cost - best["coarse_cost"]) / max(best["coarse_cost"], 1e-3) / 0.2,
                 (best.get("agree", 0) - rival_agree) / 0.15)
    out = dict(best)
    out["confidence"] = round(float(min(best["confidence"], np.clip(unique, 0, 1))), 3)
    out["rival_agree"] = round(float(rival_agree), 3)
    out["pose"] = dict(bp, room=room["name"])
    out["candidates"] = [{"room": r["room"], "agree": r.get("agree"), "err_cm": r.get("err_cm"),
                          "yaw": round(r["pose"]["yaw_deg"], 1)} for r in refined]
    poses = []                              # for the (optional) v11 cross-camera matching
    for r in [best] + sorted((r for r in refined if r is not best), key=score, reverse=True):
        if all(not same_pose(r["pose"], q["pose"]) for q in poses):
            poses.append(candidate_of(r))
    out["candidate_poses"] = poses
    ev = evaluate_pose(depth_ft, W, H, fov_deg, out["pose"], room, segs, floor_frac=out.get("floor_frac"))
    out.update(forward_ft=ev.get("forward_ft"), footprint_in=ev.get("footprint_in"), score=ev.get("score"))
    _with_sanity(out)
    out["status"] = status_of(out)
    out["height_ft"] = round(out["pose"]["position"][2], 2)
    return out


# Steady poses between passes (hysteresis). The camera keeps its current pose unless the new pass is CLEARLY better.
# Both poses are scored by evaluate_pose() on the SAME new pictures (score = agree - behind - err/100; only ever
# compared for one camera). Rule:
#   * no current pose            -> take the new one if it is sane
#   * current pose fails sanity on the new pictures -> take the new one if sane, else drop to feed-only
#   * new score >= current score + STEADY_BETTER and new is sane -> replace
#   * otherwise keep the current pose; if the new one is close (< STEADY_NEAR_FT and < STEADY_NEAR_DEG) average the two
#     (position + yaw, STEADY_GAIN of the way) so jitter dies out instead of flipping
# The room never changes (the search only looks in the listed room).
STEADY_BETTER = 0.1
STEADY_NEAR_FT = 3.0
STEADY_NEAR_DEG = 15.0
STEADY_GAIN = 0.5


def steady_update(cur, new, old_eval):
    """cur: {"pose", "score"} or None; new: {"pose", "score", "sane"} (new pass); old_eval: evaluate_pose() of cur's pose on
    the new pictures (or None). -> (state {"pose", "score"} or None, action: new / replace / smooth / keep / drop / none)."""
    new_ok = bool(new and new.get("sane") and new.get("pose"))
    if cur is None:
        return ({"pose": dict(new["pose"]), "score": new["score"]}, "new") if new_ok else (None, "none")
    old_score = old_eval["score"] if old_eval and old_eval.get("score") is not None else cur.get("score", 0.0)
    if old_eval is not None and not old_eval.get("sane"):
        return ({"pose": dict(new["pose"]), "score": new["score"]}, "replace") if new_ok else (None, "drop")
    if new_ok and new["score"] >= old_score + STEADY_BETTER:
        return {"pose": dict(new["pose"]), "score": new["score"]}, "replace"
    if new_ok:
        p, q = cur["pose"], new["pose"]
        dyaw = (q["yaw_deg"] - p["yaw_deg"] + 180) % 360 - 180
        if math.hypot(q["position"][0] - p["position"][0], q["position"][1] - p["position"][1]) < STEADY_NEAR_FT \
                and abs(dyaw) < STEADY_NEAR_DEG:
            sm = dict(p)
            sm["position"] = [float(a + STEADY_GAIN * (b - a)) for a, b in zip(p["position"], q["position"])]
            sm["yaw_deg"] = float((p["yaw_deg"] + STEADY_GAIN * dyaw) % 360)
            return {"pose": sm, "score": round(max(old_score, new["score"]), 3)}, "smooth"
    return {"pose": dict(cur["pose"]), "score": old_score}, "keep"


def fit_in_room(b, room, gap=0.1, min_keep=0.5):
    """Keep a furniture box's whole footprint inside its camera's room rect (gap ft off the walls). Bigger than the room:
    shrink the side(s) that don't fit; reject (None) if a side would have to shrink below min_keep of its size."""
    W_, D_ = room["w"] - 2 * gap, room["h"] - 2 * gap
    if W_ <= 0.2 or D_ <= 0.2:
        return None
    out = dict(b)
    ca, sa = abs(math.cos(b["yaw"])), abs(math.sin(b["yaw"]))

    def half():
        return (out["w"] * ca + out["d"] * sa) / 2, (out["w"] * sa + out["d"] * ca) / 2
    ex, ey = half()
    fx, fy = min(1.0, W_ / (2 * ex)), min(1.0, D_ / (2 * ey))
    if fx < 1 or fy < 1:
        fw, fd = (fx, fy) if ca >= sa else (fy, fx)        # the long side runs mostly along x (ca >= sa) or y
        out["w"], out["d"] = out["w"] * fw, out["d"] * fd
        ex, ey = half()
        f = min(1.0, W_ / (2 * ex), D_ / (2 * ey))         # a turned box may still stick out: shrink both
        out["w"], out["d"] = out["w"] * f, out["d"] * f
        if out["w"] < min_keep * b["w"] or out["d"] < min_keep * b["d"]:
            return None
        ex, ey = half()
        if out["d"] > out["w"]:
            out["w"], out["d"], out["yaw"] = out["d"], out["w"], wrap_half(out["yaw"] + math.pi / 2)
    x0, x1 = room["x"] + gap + ex, room["x"] + room["w"] - gap - ex
    y0, y1 = room["y"] + gap + ey, room["y"] + room["h"] - gap - ey
    out["x"] = float(min(max(out["x"], x0), x1)) if x0 <= x1 else room["x"] + room["w"] / 2
    out["y"] = float(min(max(out["y"], y0), y1)) if y0 <= y1 else room["y"] + room["h"] / 2
    return out


# ---- v12.1: "rough" third tier + room-type furniture rule ---------------------------------------------------------
# On the real house most listed-room fits failed sanity only on the floor-derived numbers (height 2-13 ft, depth scale
# 0.6-1.3, weak floor plane) while position / turn looked plausible. A camera whose fit fails ONLY height, depth_scale
# and/or floor keeps its x, y, yaw, pitch, roll, k1, gets a FORCED plausible height (the room's ceiling, clamped to
# 2.5-2.7 m) and a depth scale re-derived so the measured floor lands at z = 0. Forward / footprint / no-geometry
# failures stay feed-only. Rough poses go to config/approx_poses.json with "tier": "rough", never cameras.json.
ROUGH_OVERRIDABLE = ("height", "depth_scale", "floor")
ROUGH_HEIGHT_RANGE_FT = (2.5 * FT_PER_M, 2.7 * FT_PER_M)   # 2.5 - 2.7 m (8.2 - 8.86 ft)
ROUGH_SCALE = (0.5, 2.0)
ROUGH_GUESS_PITCHES = (-20.0, -35.0, -50.0)        # no-floor camera: fixed-height guess over these pitches (roll 0)
ROUGH_GUESS_AGREE = 0.4
ROUGH_GUESS_BEHIND = 0.35
ROOM_CEILING_KEYS = ("ceiling_ft", "ceiling_height_ft", "height_ft", "wall_height_ft")   # room["h"] is its depth, not height


def rough_height_ft(room=None, house_ceiling_ft=None):
    """Forced mounting height: the room's ceiling if house.json has one (else the house-wide wall height, else
    HV_ROUGH_HEIGHT_FT / 8.5 ft), clamped to ROUGH_HEIGHT_RANGE_FT."""
    import os
    v = next((room[k] for k in ROOM_CEILING_KEYS if room and isinstance(room.get(k), (int, float))), None)
    if v is None:
        v = house_ceiling_ft
    if v is None:
        try:
            v = float(os.environ.get("HV_ROUGH_HEIGHT_FT", "8.5"))
        except ValueError:
            v = 8.5
    return float(min(max(float(v), ROUGH_HEIGHT_RANGE_FT[0]), ROUGH_HEIGHT_RANGE_FT[1]))


def rough_overrides(r):
    """The failed sanity checks if ALL of them may be overridden by the rough tier (non-empty list), else None."""
    if not (r.get("ok") and r.get("pose")):
        return None
    failed = [k for k, v in (r.get("sanity") or sanity(r)).items() if not v["ok"]]
    return failed if failed and all(k in ROUGH_OVERRIDABLE for k in failed) else None


def rough_sane(ev):
    """Sanity for a rough pose: only the checks that can't be overridden (forward, footprint) + a measured view."""
    s = ev.get("sanity") or sanity(ev)
    return bool(ev.get("ok") is not False and all(s[k]["ok"] for k in s if k not in ROUGH_OVERRIDABLE))


def _rough_eval(depth_ft, W, H, fov_deg, pose, room, segs, floor_frac):
    ev = evaluate_pose(depth_ft, W, H, fov_deg, pose, room, segs, floor_frac=floor_frac)
    ev["rough_sane"] = rough_sane(ev)
    return ev


def make_rough(depth_ft, W, H, fov_deg, r, room, segs, height_ft):
    """A listed-room fit that failed only height / depth_scale / floor -> the same x, y, yaw, pitch, roll, k1 at the forced
    height with depth_scale = height / measured floor height (clamped 0.5-2.0), plus a cheap polish of x, y, yaw at that
    scale. -> result dict with status "rough" (or None if forward / footprint fail with the forced pose)."""
    over = rough_overrides(r)
    if not over:
        return None
    p = dict(r["pose"])
    sc0 = float(p.get("depth_scale") or 1.0)
    h_meas = float(p["position"][2]) / max(sc0, 1e-6)              # floor height in raw (unscaled) depth units
    want = height_ft / max(h_meas, 1e-3)
    sc = float(min(max(want, ROUGH_SCALE[0]), ROUGH_SCALE[1]))
    pose = dict(p, position=[float(p["position"][0]), float(p["position"][1]), float(height_ft)], depth_scale=sc, room=room["name"])
    ff = r.get("floor_frac")
    best = _rough_eval(depth_ft, W, H, fov_deg, pose, room, segs, ff)
    # polish x, y, yaw at the corrected scale (calibrate() with one scale, near the pose; keeps the forced height / scale)
    pol = calibrate(depth_ft, W, H, fov_deg, room, segs, k1=float(p.get("k1") or 0.0), scales=(sc,), yaw_window=10,
                    guess={"yaw_deg": p["yaw_deg"], "x": p["position"][0], "y": p["position"][1], "radius": 2.0})
    if pol.get("ok"):
        q = dict(pose, position=[pol["pose"]["position"][0], pol["pose"]["position"][1], float(height_ft)], yaw_deg=pol["pose"]["yaw_deg"])
        ev = _rough_eval(depth_ft, W, H, fov_deg, q, room, segs, ff)
        if ev.get("score") is not None and ev["score"] > (best.get("score") or -9) and ev["rough_sane"]:
            best = ev
            best["polished"] = True
    if not best["rough_sane"]:
        return None
    out = dict(r)
    out.update({k: best.get(k) for k in ("agree", "behind", "err_cm", "forward_ft", "footprint_in", "score", "sanity", "sane", "rough_sane")})
    out["pose"] = dict(best["pose"], room=room["name"])
    out["status"] = "rough"
    out["rough"] = True
    out["rough_overrode"] = over
    out["height_ft"] = round(height_ft, 2)
    out["measured"] = {"height_ft": round(float(p["position"][2]), 2), "depth_scale": round(sc0, 3), "floor_frac": ff}
    clamp = " (scale clamped)" if abs(sc - want) > 1e-6 else ""
    out["rough_why"] = (f"rough: overrode {', '.join(over)} - measured h={p['position'][2]:.1f} ft scale={sc0:.2f}"
                        f"{'' if ff is None else f' floor={ff:.3f}'} -> forced h={height_ft:.1f} ft scale={sc:.2f}{clamp}")
    out["polished"] = bool(best.get("polished"))
    return out


def fixed_height_guess(depth_ft, W, H, fov_deg, room, segs, height_ft, pitches=ROUGH_GUESS_PITCHES, step=4, n_pts=160):
    """No floor found (e.g. a camera on a cabinet top looking across): assume the forced height, try a few pitches (roll 0),
    scan x, y, yaw (and depth scale 0.9-1.1) inside the listed room on wall-height points only, polish the best and accept
    as "rough" when agree >= ROUGH_GUESS_AGREE and behind <= ROUGH_GUESS_BEHIND (and forward / footprint pass).
    -> (result dict with status "rough") or (None, reason)."""
    z, us, vs = _sample(depth_ft, W, H, step)
    if len(z) < 200:
        return None, "no floor, fixed-height guess failed (no depth)"
    F = house_field(segs)
    best = None
    for pitch in pitches:
        base = pixel_rays({"yaw_deg": 0.0, "pitch_deg": pitch, "roll_deg": 0.0, "fov_deg": fov_deg}, us, vs, W, H) * z[:, None]
        base[:, 2] += height_ft
        wall = base[(base[:, 2] > 1.5) & (base[:, 2] < 7.5)][:, :2]
        if len(wall) < 150:
            continue
        cands = scan_rooms(wall, [room], F, scales=(0.9, 1.0, 1.1), keep=2, n_pts=n_pts)
        fine = wall[np.random.default_rng(3).choice(len(wall), min(800, len(wall)), replace=False)]
        for cost, _, yw0, sc, x0, y0 in cands:
            b = (np.inf, None)                       # local polish: yaw +-2 deg, position +-0.75 ft
            for yw in np.arange(yw0 - 2, yw0 + 2.01, 1.0):
                c, s = math.cos(math.radians(yw)), math.sin(math.radians(yw))
                Rw = sc * np.stack([fine[:, 0] * c - fine[:, 1] * s, fine[:, 0] * s + fine[:, 1] * c], 1)
                for dx in np.arange(-0.75, 0.76, 0.25):
                    for dy in np.arange(-0.75, 0.76, 0.25):
                        cc = F.lookup(Rw[:, 0] + x0 + dx, Rw[:, 1] + y0 + dy).mean()
                        if cc < b[0]:
                            b = (cc, (yw % 360, x0 + dx, y0 + dy))
            yw, px, py = b[1]
            pose = {"position": [float(px), float(py), float(height_ft)], "yaw_deg": float(yw), "pitch_deg": float(pitch),
                    "roll_deg": 0.0, "fov_deg": float(fov_deg), "k1": 0.0, "depth_scale": float(sc), "room": room["name"]}
            ev = _rough_eval(depth_ft, W, H, fov_deg, pose, room, segs, None)
            if ev.get("score") is not None and (best is None or ev["score"] > best["score"]):
                best = ev
    if best is None:
        return None, "no floor, fixed-height guess failed (no wall seen)"
    if not (best.get("agree", 0) >= ROUGH_GUESS_AGREE and best.get("behind", 1) <= ROUGH_GUESS_BEHIND and best["rough_sane"]):
        return None, (f"no floor, fixed-height guess failed (agree {best.get('agree')}, behind {best.get('behind')}, "
                      f"forward {best.get('forward_ft')} ft)")
    out = {"ok": True, "room": room["name"], "confidence": 0.0, "pose": dict(best["pose"]), "status": "rough", "rough": True,
           "rough_overrode": ["floor"], "guess": "fixed height", "height_ft": round(height_ft, 2), "floor_frac": None}
    out.update({k: best.get(k) for k in ("agree", "behind", "err_cm", "forward_ft", "footprint_in", "score", "sanity", "sane", "rough_sane")})
    out["rough_why"] = (f"rough: no floor found - fixed-height guess h={height_ft:.1f} ft pitch={best['pose']['pitch_deg']:.0f} "
                        f"(agree {best.get('agree')}, behind {best.get('behind')})")
    return out, None


def try_rough(depth_ft, W, H, fov_deg, res, room, segs, height_ft):
    """The rough tier for a listed-room result that is feed-only: make_rough() when only height / depth_scale / floor
    failed, fixed_height_guess() when no floor was found. -> (rough result or None, reason when not rough)."""
    if res.get("status") in ("locked", "approximate"):
        return None, None
    if res.get("why") == "no floor found":
        return fixed_height_guess(depth_ft, W, H, fov_deg, room, segs, height_ft)
    over = rough_overrides(res)
    if not over:
        return None, None
    r = make_rough(depth_ft, W, H, fov_deg, res, room, segs, height_ft)
    return (r, None) if r else (None, "rough: forced height fails forward/footprint")


# Room-type furniture rule (v12.1): what may stand in a room, by keywords of its (upper-case) name. The first matching
# row wins (so "MASTER BATH / CLOSET" is a bath, not a bedroom); items of a DENIED class are dropped (not shown);
# a room name matching no row allows everything; classes not listed (plant, toilet, sink, fridge, bench, ...) are allowed.
#   keywords                                                           denied classes
#   GARAGE LAUNDRY BATH POWDER UTILITY MUD CLOSET STORAGE PANTRY        bed, couch, tv, dining table
#   HALL ENTRY CORRIDOR FOYER                                           bed, couch, tv, dining table   (chair ok)
#   BEDROOM MASTER                                                      dining table, oven, microwave
#   LIVING DINING THEATER FAMILY                                        bed
#   KITCHEN                                                             bed, couch, tv
#   OFFICE                                                              bed            (a desk reads as dining table: ok)
ROOM_RULES = (
    (("GARAGE", "LAUNDRY", "BATH", "POWDER", "UTILITY", "MUD", "CLOSET", "STORAGE", "PANTRY"), {"bed", "couch", "tv", "dining table"}),
    (("HALL", "ENTRY", "CORRIDOR", "FOYER"), {"bed", "couch", "tv", "dining table"}),
    (("BEDROOM", "MASTER"), {"dining table", "oven", "microwave"}),
    (("LIVING", "DINING", "THEATER", "FAMILY"), {"bed"}),
    (("KITCHEN",), {"bed", "couch", "tv"}),
    (("OFFICE",), {"bed"}),
)


def room_allows(room_name, cls):
    """True if furniture class cls may stand in the room (ROOM_RULES); unknown / missing room names allow everything."""
    name = str(room_name or "").upper()
    for keys, denied in ROOM_RULES:
        if any(k in name for k in keys):
            return cls not in denied
    return True
