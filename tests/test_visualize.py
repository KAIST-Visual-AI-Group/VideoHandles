"""CPU test: the green box shows up at the new place, the object and the rest stay."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from videohandles_wan.visualize import draw_move


def test_draw_move():
    H, W, f = 120, 200, 200.0
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
    y, x = np.mgrid[40:80, 30:70] + 0.5
    z = 4 + 0.01 * (y - 60)
    pts = np.stack([(x - W / 2) / f * z, (y - H / 2) / f * z, z], -1).reshape(-1, 3)
    scene = dict(pts3d=np.tile(pts, (2, 1)), pts_mask=np.ones(2 * len(pts), bool), pts_frame=np.repeat([0, 1], len(pts)),
                 w2c=np.tile(np.eye(4), (2, 1, 1)), K=np.tile(K, (2, 1, 1)), image_size=np.array([H, W]))
    video = np.full((5, H, W, 3), 128, np.uint8)
    video[:, 40:80, 30:70] = (220, 30, 30)
    out, index = draw_move(video, scene, (0.4, 0, 0))
    assert len(out) == len(index) == 41 and (index[:36] == 0).all() and list(index[36:]) == [0, 1, 2, 3, 4]
    r, g, _ = out[-1][60, 130].astype(int)
    assert g > r + 20  # tinted front of the new box, 0.4 * 200 pixels to the right
    assert (abs(out[-1][60, 45].astype(int) - (220, 30, 30)) < 10).all()  # the object is left as it is
    assert (out[-1][5] == 128).all()  # untouched elsewhere
    out, _ = draw_move(video, scene, angle=30, intro=False)
    assert len(out) == 5 and out[-1][60, 45, 1] > 60  # turned in place: the tint lies on the object


if __name__ == "__main__":
    test_draw_move(); print("visualize ok")
