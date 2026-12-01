"""Demo: MoG background model on a synthetic moving-object sequence.

Builds 30 frames of a 60x80 scene: a static noisy background (~100)
for the first 20 frames, then a bright square (value 200) moving
right across the scene.  The model trains on the static frames and
the demo prints the foreground pixel count per frame and the IoU
against the known square mask on the last frame.
"""

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from background_model_mog.model import MoGBackgroundModel


def make_sequence(n_frames=30, height=60, width=80, seed=0):
    """Return (frames, truth_masks) for the moving-square sequence."""
    rng = np.random.default_rng(seed)
    frames = []
    truths = []
    for t in range(n_frames):
        frame = rng.normal(100.0, 3.0, size=(height, width))
        truth = np.zeros((height, width), dtype=bool)
        if t >= 20:
            x = 10 + 4 * (t - 20)
            y = 25
            frame[y:y + 12, x:x + 12] = 200.0
            truth[y:y + 12, x:x + 12] = True
        frames.append(np.clip(frame, 0, 255))
        truths.append(truth)
    return frames, truths


def _iou(mask, truth):
    inter = int(np.logical_and(mask, truth).sum())
    union = int(np.logical_or(mask, truth).sum())
    return inter / union if union else 1.0


def main():
    frames, truths = make_sequence()
    model = MoGBackgroundModel(60, 80, n_gaussians=3, alpha=0.05,
                               bg_threshold=0.7, match_sigma=3.0)
    counts = []
    for t, frame in enumerate(frames):
        mask = model.update(frame)
        counts.append(int(mask.sum()))
    static_fp = counts[19]
    print(f"frames: {len(frames)} of 60x80; first 20 static (training), "
          f"square moves from frame 20")
    print(f"foreground px on last training frame (19): {static_fp} "
          f"({100.0 * static_fp / 4800:.2f}% false positives)")
    for t in (20, 24, 29):
        print(f"frame {t}: foreground {counts[t]} px "
              f"(true square: {int(truths[t].sum())} px)")
    last_mask = None
    # Re-run the sequence through a fresh model to capture the
    # frame-29 mask for the IoU check.
    model2 = MoGBackgroundModel(60, 80, n_gaussians=3, alpha=0.05,
                                bg_threshold=0.7, match_sigma=3.0)
    for frame in frames:
        last_mask = model2.update(frame)
    print(f"IoU vs true square on frame 29: {_iou(last_mask, truths[-1]):.3f}")
    print("After training, the static background is almost entirely "
          "background; the moving square is detected as foreground.")
    return {"counts": counts, "iou": _iou(last_mask, truths[-1])}


if __name__ == "__main__":
    main()
