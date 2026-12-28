"""Draw the planned 3D move on the source video.

A dashed white box marks the old pose and a green box with a tinted front the new one. The
boxes live in the reconstructed scene and are projected with its cameras, so they stay
fixed to the scene while the camera moves. When the object is moved, the original is faded
and a copy slides along with the green box. The copy is never rotated: the reconstruction
only holds the sides that the source video shows, so a rotated copy would look like a
squashed cardboard cutout. A rotation is shown by the box alone.
"""
import cv2
import numpy as np
from scipy import ndimage
from scipy.spatial.transform import Rotation, Slerp

from .geometry import object_transform

NEW, OLD, CASING = (70, 235, 120), (255, 255, 255), (20, 20, 20)
SS = 2  # supersampling of the lines
EDGES = [(i, j) for i in range(8) for j in range(i + 1, 8) if bin(i ^ j).count("1") == 1]
FACES = [(0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)]
UPRIGHT = (0, 1, 4, 5)  # faces that are not the top or the bottom


def interpolate_cameras(w2c, K, at):
    """Cameras known at frames `at` -> one camera for every frame up to at[-1]."""
    t = np.arange(at[-1] + 1)
    c2w = np.linalg.inv(w2c)
    out = np.tile(np.eye(4), (len(t), 1, 1))
    out[:, :3, :3] = Slerp(at, Rotation.from_matrix(c2w[:, :3, :3]))(t).as_matrix()
    lerp = lambda y: np.stack([np.interp(t, at, y[:, i]) for i in range(y.shape[1])], 1)
    out[:, :3, 3] = lerp(c2w[:, :3, 3])
    return np.linalg.inv(out), lerp(K.reshape(len(K), 9)).reshape(-1, 3, 3)


def _apply(M, p):
    return p @ M[:3, :3].T + M[:3, 3]


def _project(p, w2c, K):
    c = _apply(w2c, p)
    return c[:, :2] / np.maximum(c[:, 2:], 1e-4) * [K[0, 0], K[1, 1]] + K[:2, 2], c[:, 2]


def _eye(w2c):
    return -w2c[:3, :3].T @ w2c[:3, 3]


def upright_box(pts, w2c0):
    """Tightest box [8,3] around the points that stands upright in the first camera."""
    centre = np.median(pts, axis=0)
    axes = np.diag([1.0, -1.0, -1.0]) @ w2c0[:3, :3]  # rows: right, up, to viewer
    q = ((pts - centre) @ axes.T)[::max(1, len(pts) // 50000)]
    best = None
    for a in np.radians(np.arange(0, 90, 1.0)):
        c, s = np.cos(a), np.sin(a)
        ends = [np.percentile(v, [3, 97]) for v in (q[:, 0] * c + q[:, 2] * s, -q[:, 0] * s + q[:, 2] * c)]
        area = np.ptp(ends[0]) * np.ptp(ends[1])
        if best is None or area < best[0]:
            best = (area, c, s, ends)
    _, c, s, (ex, ez) = best
    ey = np.percentile(q[:, 1], [1, 99])
    b = np.array([[x, y, z] for x in ex for y in ey for z in ez])
    return np.stack([b[:, 0] * c - b[:, 2] * s, b[:, 1], b[:, 0] * s + b[:, 2] * c], 1) @ axes + centre


def _facing(box, face, eye):
    middle = box[list(face)].mean(0)
    normal = middle - box.mean(0)
    return normal @ (eye - middle) / np.linalg.norm(normal) / np.linalg.norm(eye - middle)


def _line(img, p, q, colour, width, dash):
    length = np.linalg.norm(q - p)
    if length < 1:
        return
    for t in np.arange(0, length, 2 * dash) if dash else [0]:
        u = min(t + dash, length) if dash else length
        a, b = (tuple(int(round(v * 16)) for v in p + (q - p) * k / length) for k in (t, u))
        cv2.line(img, a, b, colour, width, cv2.LINE_AA, 4)


def _draw_box(img, box, w2c, K, colour, dashed):
    """img is supersampled by SS. Edges behind the box are thinner and fainter."""
    uv = _project(box, w2c, K)[0] * SS
    eye, H = _eye(w2c), img.shape[0] // SS
    seen = {e for f in FACES if _facing(box, f, eye) > 0 for e in EDGES if set(e) <= set(f)}
    for hidden in (True, False):
        top = img.copy()
        width = max(1, round(H / 200 * SS * (0.6 if hidden else 1)))
        for e in EDGES:
            if (e in seen) != hidden:
                for c, w in ((CASING, width + 2 * SS), (colour, width)):
                    _line(top, uv[e[0]], uv[e[1]], c, w, 6 * SS if dashed else 0)
        alpha = (0.4 if hidden else 1.0) * (0.8 if dashed else 1.0)
        img = cv2.addWeighted(top, alpha, img, 1 - alpha, 0)
    return img


def _outline(uv, H, W):
    """Soft mask [H,W,1] of the area covered by projected points."""
    m = np.zeros((H, W), bool)
    for dy in (0, 1):
        for dx in (0, 1):
            x, y = (np.floor(uv - 0.5).astype(int) + [dx, dy]).T
            ok = (x >= 0) & (x < W) & (y >= 0) & (y < H)
            m[y[ok], x[ok]] = True
    m = ndimage.binary_closing(np.pad(m, 6, mode="edge"), iterations=3)[6:-6, 6:-6] | m
    return cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.0)[..., None]


def draw_move(video, scene, t=(0, 0, 0), axis=(0, 1, 0), angle=0.0, intro=True, stride=4):
    """Draw the move given by `t`, `axis` and `angle` (see geometry.object_transform).

    video [F,H,W,3] uint8, scene from preprocessing/reconstruct_wan.py with one entry per
    `stride` frames. Returns (frames, index): frame i is drawn on video[index[i]], and
    the intro repeats index 0.
    """
    w2c, K = interpolate_cameras(scene["w2c"], scene["K"], stride * np.arange(len(scene["w2c"])))
    mask = scene["pts_mask"]
    pts, frame = scene["pts3d"][mask].astype(float), scene["pts_frame"][mask]
    n, (H, W) = min(len(video), len(w2c)), video.shape[1:3]
    # The object drifts a little between the reconstructed frames; the drawing follows it.
    middle = np.stack([np.median(pts[frame == i], axis=0) if (frame == i).any() else np.full(3, np.nan) for i in range(len(scene["w2c"]))])
    known = np.isfinite(middle[:, 0])
    middle = np.stack([np.interp(np.arange(len(w2c)) / stride, np.nonzero(known)[0], c) for c in middle[known].T], 1)
    drift = middle - middle[0]
    box = upright_box(pts - drift[frame * stride], scene["w2c"][0])
    front = list(max((FACES[k] for k in UPRIGHT), key=lambda f: _facing(box, f, _eye(w2c[0]))))
    moves, turns = any(t), angle != 0

    def draw(f, u, r):
        """u: part of the shift, r: part of the rotation, both from 0 to 1."""
        M = object_transform(pts, scene["w2c"][0], scene["K"][0], scene["image_size"][1], [v * u for v in t], axis, angle * r)
        old, img = box + drift[f], video[f].astype(np.float32)
        new = _apply(M, old)
        if moves:
            near = pts[frame == min(round(f / stride), len(scene["w2c"]) - 1)]
            mask = _outline(_project(near, w2c[f], K[f])[0], H, W)
            img = img * (1 - 0.8 * mask) + (img.mean(-1, keepdims=True) * 0.385 + 91) * 0.8 * mask
        face = img.copy()
        cv2.fillPoly(face, [np.round(_project(new, w2c[f], K[f])[0][front]).astype(int)], NEW, cv2.LINE_AA)
        img = cv2.addWeighted(face, 0.28, img, 0.72, 0)
        if moves and r < 1:  # slide and scale the object's pixels as a whole
            T = object_transform(pts, scene["w2c"][0], scene["K"][0], scene["image_size"][1], [v * u for v in t])
            (a, b), z = _project(np.stack([middle[f], _apply(T, middle[f][None])[0]]), w2c[f], K[f])
            k = z[0] / z[1]
            A = np.array([[k, 0, b[0] - k * a[0]], [0, k, b[1] - k * a[1]]])
            warp = lambda x: cv2.warpAffine(x, A, (W, H), flags=cv2.INTER_LINEAR)
            alpha = 0.9 * (1 - r) * warp(mask)[..., None]
            img = img * (1 - alpha) + warp(video[f]) * alpha
        img = cv2.resize(img.clip(0, 255).astype(np.uint8), (W * SS, H * SS), interpolation=cv2.INTER_CUBIC)
        img = _draw_box(img, old, w2c[f], K[f], OLD, dashed=True)
        img = _draw_box(img, new, w2c[f], K[f], NEW, dashed=False)
        return cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)

    end = float(turns)
    steps = [(f, 1.0, end) for f in range(n)]
    if intro:
        x = np.linspace(0, 1, 20)
        ease = list(x * x * (3 - 2 * x))
        path = [(0.0, 0.0)] * 8
        path += [(u, 0.0) for u in ease] if moves else []
        path += [(1.0, r) for r in ease] if turns else []
        steps = [(0, u, r) for u, r in path + [(1.0, end)] * 8] + steps
    return np.stack([draw(*s) for s in steps]), np.array([s[0] for s in steps])
