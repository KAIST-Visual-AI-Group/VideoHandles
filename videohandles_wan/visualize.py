"""Draw where the object moves from and to: dashed 3D axes at the source pose
and solid ones at the target pose.

The axes live in the reconstructed scene and are projected with its cameras, so they
stay fixed to the scene while the camera moves. Red is right, green up, blue towards
the viewer, as seen from the first camera.
"""
import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

RED, GREEN, BLUE = (240, 62, 62), (64, 200, 84), (56, 132, 255)
SS = 4  # supersampling


def interpolate_cameras(w2c, K, at):
    """Cameras known at frames `at` -> one camera for every frame up to at[-1]."""
    t = np.arange(at[-1] + 1)
    c2w = np.linalg.inv(w2c)
    out = np.tile(np.eye(4), (len(t), 1, 1))
    out[:, :3, :3] = Slerp(at, Rotation.from_matrix(c2w[:, :3, :3]))(t).as_matrix()
    lerp = lambda y: np.stack([np.interp(t, at, y[:, i]) for i in range(y.shape[1])], 1)
    out[:, :3, 3] = lerp(c2w[:, :3, 3])
    return np.linalg.inv(out), lerp(K.reshape(len(K), 9)).reshape(-1, 3, 3)


def _segment(img, a, b, colour, width, head=0.0, dashed=False):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    n = np.linalg.norm(d)
    if n < 1:
        return
    d /= n
    if head:
        side = np.array([-d[1], d[0]])
        h = min(head, 0.6 * n)
        tri = np.array([b, b - d * h + side * h * 0.5, b - d * h - side * h * 0.5])
        cv2.fillPoly(img, [np.round(tri).astype(np.int32)], colour)
        b = b - d * h * 0.8
        n = np.linalg.norm(b - a)
    dash = width * 3.0
    starts = np.arange(0, n, 2 * dash) if dashed else [0.0]
    for s in starts:
        e = min(s + dash, n) if dashed else n
        cv2.line(img, tuple(int(v) for v in np.round(a + d * s)), tuple(int(v) for v in np.round(a + d * e)), colour, int(width))


def draw_move(video, w2c, K, pts_obj, M, w2c0=None):
    """video [F,H,W,3] uint8 with one camera per frame (K in its pixels). Returns a copy."""
    w2c0 = w2c[0] if w2c0 is None else w2c0
    centre = np.median(pts_obj, axis=0)
    spread = np.percentile(np.linalg.norm(pts_obj - centre, axis=1), 90)
    depth = (w2c0[:3, :3] @ centre + w2c0[:3, 3])[2]
    # follow the object's size, but keep the axes readable: at most 18% of the frame height
    spread = min(spread, 0.18 * video.shape[1] * depth / K[0][1, 1])
    axes = (np.diag([1.0, -1.0, -1.0]) @ w2c0[:3, :3]) * spread * 0.9  # rows: right, up, to viewer
    old = np.vstack([centre, centre + axes])
    new = old @ M[:3, :3].T + M[:3, 3]
    H, W = video.shape[1:3]
    lw = max(2.0, H / 160) * SS
    out = []
    for f, E, k in zip(video, w2c, K):
        big = cv2.resize(f, (W * SS, H * SS), interpolation=cv2.INTER_LINEAR)

        def proj(p):
            c = p @ E[:3, :3].T + E[:3, 3]
            return (c[:, :2] / np.maximum(c[:, 2:], 1e-4) * [k[0, 0], k[1, 1]] + k[:2, 2]) * SS, c[:, 2]
        (po, zo), (pn, zn) = proj(old), proj(new)
        layers = [(po, zo, 0.55, True), (pn, zn, 1.0, False)]
        for p, z, alpha, dashed in layers:
            top = big.copy()
            for i in sorted((1, 2, 3), key=lambda i: -z[i]):
                for colour, w in (((255, 255, 255), lw * 1.7), ((RED, GREEN, BLUE)[i - 1], lw)):
                    _segment(top, p[0], p[i], colour, w, head=lw * (4.6 if w > lw else 3.6), dashed=dashed and w == lw)
            big = cv2.addWeighted(top, alpha, big, 1 - alpha, 0)
        for p, r in ((po, 1.6), (pn, 1.6)):
            c = tuple(int(v) for v in np.round(p[0]))
            cv2.circle(big, c, int(lw * r), (30, 30, 30), -1)
            cv2.circle(big, c, int(lw * r * 0.65), (255, 255, 255), -1)
        out.append(cv2.resize(big, (W, H), interpolation=cv2.INTER_AREA))
    return np.stack(out)
