"""Assignment 5, Part B: object tracking (starter code).

Fill in every TODO. Run check_env.py first: KCF and CSRT need opencv-contrib-python.
"""
import argparse
import csv
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np


def load_frames(path):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    if not frames:
        raise FileNotFoundError(path)
    return frames


def load_ground_truth(path):
    """Return an N x 4 int array of (x, y, w, h), one row per frame."""
    with open(path) as fh:
        return np.array([[int(r['x']), int(r['y']), int(r['w']), int(r['h'])]
                         for r in csv.DictReader(fh)])


def iou(a, b):
    """Intersection over union of two (x, y, w, h) boxes."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    return inter / (aw * ah + bw * bh - inter) if inter > 0 else 0.0


FEATURE_PARAMS = dict(maxCorners=100, qualityLevel=0.01, minDistance=3, blockSize=7)
LK_PARAMS = dict(winSize=(15, 15), maxLevel=2,
                 criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
BAR = (360, 390)  # x range of the grey bar (make_video.py)


def track_lk(frames, first_box, scale_aware=False):
    """Task B1: Lucas-Kanade point tracking.

    TODO:
      - Shi-Tomasi corners (cv2.goodFeaturesToTrack) inside first_box only (use a mask).
      - For every next frame: cv2.calcOpticalFlowPyrLK, keep the points with status 1,
        move the box by the median displacement of the kept points.
    Return (boxes: list of (x, y, w, h) per frame, n_points: list of int per frame).
    With scale_aware=True (bonus) the box is also scaled by the median ratio of pair distances.
    """
    gray0 = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY)
    x, y, w, h = first_box
    mask = np.zeros_like(gray0)
    mask[y:y + h, x:x + w] = 255
    pts = cv2.goodFeaturesToTrack(gray0, mask=mask, **FEATURE_PARAMS)
    box = [float(x), float(y), float(w), float(h)]
    boxes = [tuple(box)]
    n_points = [0 if pts is None else len(pts)]
    point_history = [None if pts is None else pts.reshape(-1, 2).copy()]
    prev = gray0
    for frame in frames[1:]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if pts is not None and len(pts) > 0:
            new, status, _ = cv2.calcOpticalFlowPyrLK(prev, gray, pts, None, **LK_PARAMS)
            keep = status.ravel() == 1
            old_k, new_k = pts.reshape(-1, 2)[keep], new.reshape(-1, 2)[keep]
            if len(new_k) > 0:
                # our own box update: shift by the median displacement
                d = new_k - old_k
                box[0] += float(np.median(d[:, 0]))
                box[1] += float(np.median(d[:, 1]))
                if scale_aware and len(new_k) >= 2:
                    i, j = np.triu_indices(len(new_k), 1)
                    d_old = np.linalg.norm(old_k[i] - old_k[j], axis=1)
                    d_new = np.linalg.norm(new_k[i] - new_k[j], axis=1)
                    ok = d_old > 5.0
                    if ok.any():
                        sc = float(np.median(d_new[ok] / d_old[ok]))
                        cx, cy = box[0] + box[2] / 2, box[1] + box[3] / 2
                        box[2] *= sc; box[3] *= sc
                        box[0], box[1] = cx - box[2] / 2, cy - box[3] / 2
            pts = new_k.reshape(-1, 1, 2).astype(np.float32)
        boxes.append(tuple(box))
        n_points.append(0 if pts is None else len(pts))
        point_history.append(None if pts is None else pts.reshape(-1, 2).copy())
        prev = gray
    track_lk.last_points = point_history
    return boxes, n_points



def track_box(frames, first_box, name):
    """Task B2: run one OpenCV box tracker ('MIL', 'KCF' or 'CSRT').

    TODO: create the tracker (cv2.TrackerMIL_create, ...), init it on frames[0],
    call update() on every next frame and time the loop.
    Return (boxes per frame, frames per second). Use (0, 0, 1, 1) when update() fails.
    """
    tracker = {'MIL': cv2.TrackerMIL_create, 'KCF': cv2.TrackerKCF_create,
               'CSRT': cv2.TrackerCSRT_create}[name]()
    tracker.init(frames[0], tuple(first_box))
    boxes = [tuple(first_box)]
    t0 = time.perf_counter()
    for frame in frames[1:]:
        ok, b = tracker.update(frame)
        boxes.append(tuple(b) if ok else (0, 0, 1, 1))
    fps = (len(frames) - 1) / (time.perf_counter() - t0)
    return boxes, fps


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--video', type=Path, default=Path('tracking_clip.mp4'))
    p.add_argument('--gt', type=Path, default=Path('ground_truth.csv'))
    p.add_argument('--out-dir', type=Path, default=Path('results_partB'))
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    frames = load_frames(args.video)
    gt = load_ground_truth(args.gt)
    first_box = tuple(int(v) for v in gt[0])

    log = open(args.out_dir / 'results_partB.txt', 'w')

    def say(*a):
        print(*a); print(*a, file=log)

    # frames where the target box overlaps the bar
    on_bar = np.array([(g[0] < BAR[1]) and (g[0] + g[2] > BAR[0]) for g in gt])
    bar_frames = np.where(on_bar)[0]
    say(f'Target overlaps the bar in frames {bar_frames[0]}-{bar_frames[-1]}')

    # Task B1
    t0 = time.perf_counter()
    lk_boxes, n_pts = track_lk(frames, first_box)
    lk_fps = (len(frames) - 1) / (time.perf_counter() - t0)
    pts_hist = track_lk.last_points
    for f in (0, 50, 100, 104, 110, 120, 142, 150, 199):
        p = pts_hist[f]
        xs = '' if p is None or len(p) == 0 else f' x-range {p[:,0].min():.0f}-{p[:,0].max():.0f}'
        say(f'LK frame {f}: {n_pts[f]} points, box {tuple(round(v) for v in lk_boxes[f])}, gt {tuple(gt[f])}{xs}')
    fig, a = plt.subplots(figsize=(7, 3.5))
    a.plot(n_pts); a.axvspan(bar_frames[0], bar_frames[-1], color='grey', alpha=.3, label='target overlaps bar')
    a.set_xlabel('Frame'); a.set_ylabel('Tracked points (status = 1)'); a.set_title('LK: tracked points per frame')
    a.legend(); a.grid(alpha=.3); fig.tight_layout(); fig.savefig(args.out_dir / 'B1_points.png', dpi=150); plt.close(fig)
    fig, ax = plt.subplots(1, 5, figsize=(17, 3.4))
    for a, f in zip(ax, (0, 100, 120, 150, 199)):
        im = frames[f].copy()
        gx, gy, gw, gh = gt[f]; cv2.rectangle(im, (gx, gy), (gx + gw, gy + gh), (0, 200, 0), 2)
        x, y, w, h = (int(round(v)) for v in lk_boxes[f]); cv2.rectangle(im, (x, y), (x + w, y + h), (0, 0, 255), 2)
        if pts_hist[f] is not None:
            for px, py in pts_hist[f]: cv2.circle(im, (int(px), int(py)), 2, (255, 0, 0), -1)
        a.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)); a.set_title(f'Frame {f} ({n_pts[f]} pts)'); a.axis('off')
    fig.suptitle('LK box (red), ground truth (green), tracked points (blue)')
    fig.tight_layout(); fig.savefig(args.out_dir / 'B1_frames.png', dpi=150); plt.close(fig)

    # Task B2
    results = {'LK': (lk_boxes, lk_fps)}
    for name in ('MIL', 'KCF', 'CSRT'):
        results[name] = track_box(frames, first_box, name)
    ious = {k: np.array([iou(b, g) for b, g in zip(v[0], gt)]) for k, v in results.items()}
    say('\nTracker | success rate (IoU>0.5) | mean IoU | FPS | mean IoU before bar | mean IoU after bar | box size at 103 / 199')
    after = np.arange(len(gt)) > bar_frames[-1]
    before = np.arange(len(gt)) < bar_frames[0]
    for k, v in results.items():
        b = v[0]
        say(f'{k} | {100 * (ious[k] > 0.5).mean():.1f}% | {ious[k].mean():.3f} | {v[1]:.1f} | '
            f'{ious[k][before].mean():.3f} | {ious[k][after].mean():.3f} | '
            f'{b[bar_frames[0]-1][2]:.0f}x{b[bar_frames[0]-1][3]:.0f} / {b[-1][2]:.0f}x{b[-1][3]:.0f}')
    fig, a = plt.subplots(figsize=(8, 4))
    for k in ious: a.plot(ious[k], label=k)
    a.axvspan(bar_frames[0], bar_frames[-1], color='grey', alpha=.3, label='target overlaps bar')
    a.axhline(0.5, ls='--', c='k', lw=.8)
    a.set_xlabel('Frame'); a.set_ylabel('IoU with ground truth'); a.set_title('IoU per frame for the four trackers')
    a.legend(); a.grid(alpha=.3); fig.tight_layout(); fig.savefig(args.out_dir / 'B2_iou.png', dpi=150); plt.close(fig)

    # Bonus
    sa_boxes, _ = track_lk(frames, first_box, scale_aware=True)
    sa_iou = np.array([iou(b, g) for b, g in zip(sa_boxes, gt)])
    say(f'\nBonus scale-aware LK: success {100 * (sa_iou > 0.5).mean():.1f}%, mean IoU {sa_iou.mean():.3f}, '
        f'before bar {sa_iou[before].mean():.3f} (plain {ious["LK"][before].mean():.3f}), '
        f'after bar {sa_iou[after].mean():.3f}, box at frame {bar_frames[0]-1}: '
        f'{sa_boxes[bar_frames[0]-1][2]:.1f} (gt {gt[bar_frames[0]-1][2]}), final box {sa_boxes[-1][2]:.1f}')
    fig, a = plt.subplots(figsize=(8, 4))
    a.plot(ious['LK'], label='plain LK'); a.plot(sa_iou, label='scale-aware LK')
    a.axvspan(bar_frames[0], bar_frames[-1], color='grey', alpha=.3, label='target overlaps bar')
    a.set_xlabel('Frame'); a.set_ylabel('IoU with ground truth'); a.set_title('Plain vs scale-aware LK')
    a.legend(); a.grid(alpha=.3); fig.tight_layout(); fig.savefig(args.out_dir / 'Bonus_scale_lk.png', dpi=150); plt.close(fig)
    log.close()


if __name__ == '__main__':
    main()
