"""Assignment 5, Part A: K-means colour segmentation (starter code).

Fill in every TODO. Do not use cv2.kmeans or scikit-learn for your solution;
you may use cv2.kmeans only to check your result (Task A1).
"""
import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np


def load_pixels(path):
    """Return the RGB image (H x W x 3, uint8) and its pixels as an N x 3 float array."""
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise FileNotFoundError(path)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return rgb, rgb.reshape(-1, 3).astype(np.float64)


def kmeans(X, K, seed=4603, max_iter=100, init_centres=None):
    """Cluster the rows of X into K groups.

    Returns (centres K x D, labels N, sse, iterations).
    TODO (Task A1):
      1. Initial centres: K distinct random rows of X (use np.random.default_rng(seed)),
         or init_centres if given.
      2. Assign every row to its nearest centre (squared Euclidean distance).
      3. Recompute every centre as the mean of its rows (keep the old centre if a cluster is empty).
      4. Stop when no label changes, or after max_iter iterations.
      5. SSE = sum of squared distances of every row to its centre.
    Vectorise the distance step with NumPy; do not loop over pixels.
    """
    rng = np.random.default_rng(seed)
    if init_centres is None:
        # K distinct random pixel colours as starting centres
        uniq = np.unique(X, axis=0)
        centres = uniq[rng.choice(len(uniq), K, replace=False)].copy()
    else:
        centres = np.array(init_centres, dtype=np.float64).copy()

    labels = None
    for it in range(1, max_iter + 1):
        # assignment step: (N, K) matrix of squared distances, no loop over pixels
        d2 = (X ** 2).sum(1)[:, None] - 2 * X @ centres.T + (centres ** 2).sum(1)[None, :]
        new_labels = d2.argmin(1)
        if labels is not None and np.array_equal(new_labels, labels):
            break  # stopping rule: no assignment changed
        labels = new_labels
        # centre update: sum of rows per cluster divided by its size
        counts = np.bincount(labels, minlength=K)
        sums = np.zeros_like(centres)
        np.add.at(sums, labels, X)
        nonempty = counts > 0
        centres[nonempty] = sums[nonempty] / counts[nonempty, None]
    sse = float(((X - centres[labels]) ** 2).sum())
    return centres, labels, sse, it


def paint(labels, centres, shape):
    """Paint every pixel with the colour of its centre."""
    return np.clip(centres[labels, :3], 0, 255).astype(np.uint8).reshape(shape)


def check_with_opencv(X, K=3, seed=4603):
    """Task A1: run cv2.kmeans from the same initial centres and compare SSE."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(X, axis=0)
    init = uniq[rng.choice(len(uniq), K, replace=False)]
    c, lab, sse, it = kmeans(X, K, init_centres=init)
    # give cv2.kmeans our starting labels so it starts from the same centres
    d2 = ((X[:, None, :] - init[None]) ** 2).sum(2)
    start = d2.argmin(1).astype(np.int32).reshape(-1, 1)
    crit = (cv2.TERM_CRITERIA_MAX_ITER, 100, 0)
    cv_sse, _, _ = cv2.kmeans(X.astype(np.float32), K, start, crit, 1, cv2.KMEANS_USE_INITIAL_LABELS)
    return sse, float(cv_sse), it


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--image', type=Path, default=Path('kmeans_image.jpg'))
    p.add_argument('--out-dir', type=Path, default=Path('results_partA'))
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    img, X = load_pixels(args.image)

    log = open(args.out_dir / 'results_partA.txt', 'w')

    def say(*a):
        print(*a)
        print(*a, file=log)

    # Task A1: check against cv2.kmeans
    for K in (3, 5):
        mine, theirs, it = check_with_opencv(X, K)
        say(f'A1 K={K}: our SSE={mine:.1f}  cv2 SSE={theirs:.1f}  '
            f'difference={abs(mine - theirs) / theirs * 100:.4f}%  iterations={it}')

    # Task A2: K = 2, 3, 5, 8
    fig, ax = plt.subplots(1, 5, figsize=(16, 3.2))
    ax[0].imshow(img); ax[0].set_title('Original')
    for a, K in zip(ax[1:], (2, 3, 5, 8)):
        c, lab, sse, it = kmeans(X, K)
        a.imshow(paint(lab, c, img.shape)); a.set_title(f'K = {K}')
        say(f'A2 K={K}: SSE={sse:.1f} iterations={it} centres(RGB)={np.round(c).astype(int).tolist()}')
    for a in ax: a.axis('off')
    fig.tight_layout(); fig.savefig(args.out_dir / 'A2_segmentations.png', dpi=150); plt.close(fig)

    # Task A3: elbow
    sses = []
    for K in range(1, 11):
        _, _, sse, it = kmeans(X, K)
        sses.append(sse)
        say(f'A3 K={K}: SSE={sse:.1f} iterations={it}')
    fig, a = plt.subplots(figsize=(6, 4))
    a.plot(range(1, 11), np.array(sses) / 1e6, 'o-')
    a.set_xlabel('K (number of clusters)'); a.set_ylabel('SSE (millions)')
    a.set_title('SSE against K (elbow plot)'); a.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(args.out_dir / 'A3_elbow.png', dpi=150); plt.close(fig)

    # Task A4: seeds 1, 2, 3
    fig, ax = plt.subplots(1, 3, figsize=(10, 3.2))
    for a, seed in zip(ax, (1, 2, 3)):
        c, lab, sse, it = kmeans(X, 5, seed=seed)
        a.imshow(paint(lab, c, img.shape)); a.axis('off')
        a.set_title(f'seed {seed}: SSE {sse / 1e6:.2f}M, {it} it.')
        say(f'A4 seed={seed}: SSE={sse:.1f} iterations={it} centres={np.round(c).astype(int).tolist()}')
    fig.tight_layout(); fig.savefig(args.out_dir / 'A4_seeds.png', dpi=150); plt.close(fig)

    # Task A5: colour + position
    H, W = img.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W]
    pos = np.stack([xx.ravel() / (W - 1) * 255, yy.ravel() / (H - 1) * 255], 1)
    X5 = np.hstack([X, pos])
    c3, l3, s3, i3 = kmeans(X, 5)
    c5, l5, s5, i5 = kmeans(X5, 5)
    say(f'A5 colour only: SSE={s3:.1f} it={i3}; colour+position: SSE={s5:.1f} it={i5} '
        f'centres={np.round(c5).astype(int).tolist()}')
    fig, ax = plt.subplots(1, 3, figsize=(10, 3.2))
    ax[0].imshow(img); ax[0].set_title('Original')
    ax[1].imshow(paint(l3, c3, img.shape)); ax[1].set_title('K = 5, colour only')
    ax[2].imshow(paint(l5, c5, img.shape)); ax[2].set_title('K = 5, colour + (x, y)')
    for a in ax: a.axis('off')
    fig.tight_layout(); fig.savefig(args.out_dir / 'A5_position.png', dpi=150); plt.close(fig)
    log.close()


if __name__ == '__main__':
    main()
