import numpy as np
import sklearn.neighbors
import scipy.sparse
import scipy.sparse.linalg
import scipy.ndimage
import warnings
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import cv2
import os
import time

os.makedirs('./result_comparison', exist_ok=True)

# ================================================================
# SHARED UTILITIES
# ================================================================
def composite(alpha, image_bgr, bg_bgr):
    h, w = image_bgr.shape[:2]
    a3 = alpha[:, :, np.newaxis]
    if bg_bgr is not None:
        out = a3 * image_bgr.astype(np.float32) + (1.0 - a3) * cv2.resize(bg_bgr, (w, h)).astype(np.float32)
    else:
        out = a3 * image_bgr.astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


# ================================================================
# KNN MATTING  (your original, best configs)
# ================================================================
def gaussian_kernel(distances, sigma=0.1):
    return np.exp(-(distances ** 2) / (2.0 * sigma ** 2))


def compute_edge_strength(image_f, kernel=3, blur_sigma=0.0):
    gray = cv2.cvtColor(image_f, cv2.COLOR_BGR2GRAY)
    if blur_sigma > 0.0:
        gray = cv2.GaussianBlur(gray, (0, 0), blur_sigma)
    sx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=kernel)
    sy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=kernel)
    mag = np.sqrt(sx ** 2 + sy ** 2)
    return mag / (mag.max() + 1e-7)


def build_seed_distance_features(trimap):
    fg_known = (trimap == 255).astype(np.uint8)
    bg_known = (trimap == 0).astype(np.uint8)
    d_fg = cv2.distanceTransform(1 - fg_known, cv2.DIST_L2, 3)
    d_bg = cv2.distanceTransform(1 - bg_known, cv2.DIST_L2, 3)
    d_fg = d_fg / (d_fg.max() + 1e-7)
    d_bg = d_bg / (d_bg.max() + 1e-7)
    return d_fg.astype(np.float32), d_bg.astype(np.float32)


def build_features(image_f, spatial_weight=0.05, use_edges=False,
                   use_hsv=True, seed_features=None, distance_weight=0.35,
                   edge_weight=1.0, edge_kernel=3, edge_blur=0.0):
    h, w = image_f.shape[:2]
    xg, yg = np.meshgrid(np.arange(w), np.arange(h))
    xn = xg.flatten() / float(w) * spatial_weight
    yn = yg.flatten() / float(h) * spatial_weight

    if use_hsv:
        hsv = cv2.cvtColor(image_f, cv2.COLOR_BGR2HSV)
        H_rad = hsv[:, :, 0].flatten() * (np.pi / 180.0)
        S = hsv[:, :, 1].flatten()
        V = hsv[:, :, 2].flatten()
        cols = [np.cos(H_rad), np.sin(H_rad), S, V, xn, yn]
    else:
        lab = cv2.cvtColor(image_f, cv2.COLOR_BGR2Lab)
        L_ = lab[:, :, 0].flatten() / 100.0
        a_ = (lab[:, :, 1].flatten() + 128) / 255.0
        b_ = (lab[:, :, 2].flatten() + 128) / 255.0
        cols = [L_, a_, b_, xn, yn]

    if use_edges:
        edge_mag = compute_edge_strength(image_f, kernel=edge_kernel, blur_sigma=edge_blur)
        cols.append(edge_mag.flatten() * edge_weight)

    if seed_features is not None:
        d_fg, d_bg = seed_features
        cols.append(d_fg.flatten() * distance_weight)
        cols.append(d_bg.flatten() * distance_weight)

    return np.column_stack(cols).astype(np.float64)


def knn_matting(image_bgr, trimap, my_lambda=100, K=10, spatial_weight=0.05,
                sigma=0.1, use_edges=False, use_hsv=True, use_seed_distance=True,
                distance_weight=0.35, edge_weight=1.0, edge_kernel=3, edge_blur=0.0,
                dilate_radius=0, **kwargs):
    h, w = image_bgr.shape[:2]
    N = h * w
    image_f = image_bgr.astype(np.float32) / 255.0
    trimap_f = trimap.astype(np.float32) / 255.0

    seed_features = build_seed_distance_features(trimap) if use_seed_distance else None
    X = build_features(image_f, spatial_weight=spatial_weight, use_edges=use_edges,
                       use_hsv=use_hsv, seed_features=seed_features,
                       distance_weight=distance_weight, edge_weight=edge_weight,
                       edge_kernel=edge_kernel, edge_blur=edge_blur)

    nn = sklearn.neighbors.NearestNeighbors(n_neighbors=K + 1, algorithm='ball_tree', n_jobs=-1)
    nn.fit(X)
    distances, indices = nn.kneighbors(X)
    distances, indices = distances[:, 1:], indices[:, 1:]

    kv = gaussian_kernel(distances, sigma=sigma)
    ri = np.repeat(np.arange(N), K)
    ci = indices.flatten()
    A = scipy.sparse.csr_matrix((kv.flatten(), (ri, ci)), shape=(N, N), dtype=np.float64)
    A = A.maximum(A.T)
    D = scipy.sparse.diags(np.array(A.sum(axis=1)).flatten(), format='csr')
    L = (D - A).tocsr()

    is_fg = (trimap_f == 1.0).astype(np.float64).flatten()
    is_bg = (trimap_f == 0.0).astype(np.float64).flatten()
    M = scipy.sparse.diags(is_fg + is_bg, format='csr')
    v = is_fg

    LHS = (L + my_lambda * M).tocsr()
    RHS = my_lambda * v
    warnings.filterwarnings('ignore')
    try:
        alpha_1d = scipy.sparse.linalg.spsolve(LHS, RHS)
    except Exception:
        alpha_1d = scipy.sparse.linalg.lsqr(LHS, RHS, atol=1e-6, btol=1e-6)[0]

    alpha_1d[is_fg.astype(bool)] = 1.0
    alpha_1d[is_bg.astype(bool)] = 0.0
    return np.clip(alpha_1d, 0.0, 1.0).reshape((h, w))


# ================================================================
# BAYESIAN MATTING  (Chuang et al., CVPR'01)
# ================================================================
def _fit_gaussian(pixels, weights):
    """Fit weighted Gaussian to a set of RGB pixels."""
    W = weights.sum() + 1e-8
    mu = (weights[:, None] * pixels).sum(axis=0) / W
    diff = pixels - mu
    cov = (weights[:, None] * diff).T @ diff / W + np.eye(3) * 1e-5
    return mu, cov


def _solve_alpha_fb(C, F_mu, F_cov, B_mu, B_cov, sigma_c=0.01, max_iter=50):
    """Iteratively solve for alpha, F, B given observed color C."""
    alpha = 0.5
    F = F_mu.copy()
    B = B_mu.copy()
    F_cov_inv = np.linalg.inv(F_cov)
    B_cov_inv = np.linalg.inv(B_cov)
    I = np.eye(3)

    for _ in range(max_iter):
        # Fix alpha → solve for F, B
        a = alpha
        A_mat = np.block([
            [F_cov_inv + I * a**2 / sigma_c,     I * a * (1 - a) / sigma_c],
            [I * a * (1 - a) / sigma_c,           B_cov_inv + I * (1 - a)**2 / sigma_c]
        ])
        b_vec = np.concatenate([
            F_cov_inv @ F_mu + C * a / sigma_c,
            B_cov_inv @ B_mu + C * (1 - a) / sigma_c
        ])
        try:
            fb = np.linalg.solve(A_mat, b_vec)
        except np.linalg.LinAlgError:
            break
        F = np.clip(fb[:3], 0, 1)
        B = np.clip(fb[3:], 0, 1)

        # Fix F, B → solve for alpha
        denom = np.dot(F - B, F - B) + 1e-8
        alpha = np.clip(np.dot(C - B, F - B) / denom, 0, 1)

    return alpha, F, B


def bayesian_matting(image_bgr, trimap, sigma_c=0.01, n_clusters=5,
                     window_radius=25, min_pixels=10, **kwargs):
    """
    Bayesian Matting — Chuang et al. CVPR'01.
    For each unknown pixel, collect nearby FG/BG samples, fit Gaussians,
    and iteratively solve for alpha.
    """
    print("  [Bayesian] running...")
    t0 = time.time()
    h, w = image_bgr.shape[:2]
    image_f = image_bgr.astype(np.float64) / 255.0

    fg_mask = (trimap == 255)
    bg_mask = (trimap == 0)
    unk_mask = (trimap == 128)

    alpha = np.zeros((h, w), dtype=np.float64)
    alpha[fg_mask] = 1.0

    # Precompute fg/bg pixel positions and colors
    fg_pos = np.argwhere(fg_mask)   # (N,2) row,col
    bg_pos = np.argwhere(bg_mask)

    fg_colors = image_f[fg_pos[:, 0], fg_pos[:, 1]]  # (N,3)
    bg_colors = image_f[bg_pos[:, 0], bg_pos[:, 1]]

    unk_pixels = np.argwhere(unk_mask)
    total = len(unk_pixels)

    for idx, (r, c) in enumerate(unk_pixels):
        if idx % 5000 == 0:
            print(f"    Bayesian: {idx}/{total} pixels done...")

        C = image_f[r, c]

        # Spatial Gaussian weights for FG samples
        dist_fg = np.sqrt((fg_pos[:, 0] - r)**2 + (fg_pos[:, 1] - c)**2)
        w_fg = np.exp(-dist_fg**2 / (2 * window_radius**2))
        # Keep only nearby samples
        mask_fg = w_fg > 0.05
        if mask_fg.sum() < min_pixels:
            mask_fg = np.argsort(dist_fg)[:max(min_pixels, 5)]
            w_fg_use = w_fg[mask_fg]
            fg_use = fg_colors[mask_fg]
        else:
            w_fg_use = w_fg[mask_fg]
            fg_use = fg_colors[mask_fg]

        dist_bg = np.sqrt((bg_pos[:, 0] - r)**2 + (bg_pos[:, 1] - c)**2)
        w_bg = np.exp(-dist_bg**2 / (2 * window_radius**2))
        mask_bg = w_bg > 0.05
        if mask_bg.sum() < min_pixels:
            mask_bg = np.argsort(dist_bg)[:max(min_pixels, 5)]
            w_bg_use = w_bg[mask_bg]
            bg_use = bg_colors[mask_bg]
        else:
            w_bg_use = w_bg[mask_bg]
            bg_use = bg_colors[mask_bg]

        F_mu, F_cov = _fit_gaussian(fg_use, w_fg_use)
        B_mu, B_cov = _fit_gaussian(bg_use, w_bg_use)

        a, _, _ = _solve_alpha_fb(C, F_mu, F_cov, B_mu, B_cov, sigma_c=sigma_c)
        alpha[r, c] = a

    print(f"  [Bayesian] done in {time.time()-t0:.1f}s")
    return alpha.astype(np.float64)


# ================================================================
# ROBUST MATTING  (Wang & Cohen, CVPR'07) — simplified
# ================================================================
def _collect_samples_along_boundary(mask, n_samples=500):
    """Sample pixels along the boundary of a known region."""
    # Erode to find inner boundary
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    eroded = cv2.erode(mask.astype(np.uint8), kernel)
    boundary = mask.astype(np.uint8) - eroded
    pos = np.argwhere(boundary > 0)
    if len(pos) == 0:
        pos = np.argwhere(mask)
    if len(pos) > n_samples:
        idx = np.random.choice(len(pos), n_samples, replace=False)
        pos = pos[idx]
    return pos


def _distance_ratio(C, F, B):
    """Compute distance ratio R_d for a sample pair (F, B)."""
    FB = F - B
    denom = np.dot(FB, FB) + 1e-8
    alpha_hat = np.clip(np.dot(C - B, FB) / denom, 0, 1)
    C_hat = alpha_hat * F + (1 - alpha_hat) * B
    R_d = np.linalg.norm(C - C_hat) / (np.linalg.norm(FB) + 1e-8)
    return R_d, alpha_hat


def robust_matting(image_bgr, trimap, n_samples=300, sigma_conf=0.1,
                   top_pairs=3, **kwargs):
    """
    Robust Matting — Wang & Cohen CVPR'07 (simplified).
    For each unknown pixel, find best FG/BG sample pairs by confidence,
    then refine with a graph-based optimization using color-line weights.
    """
    print("  [Robust] running...")
    t0 = time.time()
    np.random.seed(42)

    h, w = image_bgr.shape[:2]
    image_f = image_bgr.astype(np.float64) / 255.0

    fg_mask = (trimap == 255)
    bg_mask = (trimap == 0)
    unk_mask = (trimap == 128)

    alpha = np.zeros((h, w), dtype=np.float64)
    alpha[fg_mask] = 1.0
    confidence = np.zeros((h, w), dtype=np.float64)
    confidence[fg_mask] = 1.0

    # Sample boundary pixels from FG and BG
    fg_pos = _collect_samples_along_boundary(fg_mask, n_samples)
    bg_pos = _collect_samples_along_boundary(bg_mask, n_samples)

    fg_colors = image_f[fg_pos[:, 0], fg_pos[:, 1]]
    bg_colors = image_f[bg_pos[:, 0], bg_pos[:, 1]]

    unk_pixels = np.argwhere(unk_mask)
    total = len(unk_pixels)

    for idx, (r, c) in enumerate(unk_pixels):
        if idx % 5000 == 0:
            print(f"    Robust: {idx}/{total} pixels done...")

        C = image_f[r, c]

        # Proximity weights for FG samples (Eq. from slide 54)
        dist_fg = np.linalg.norm(fg_colors - C, axis=1)
        D_F = dist_fg.min() + 1e-8
        w_fg = np.exp(-(dist_fg**2) / (D_F**2))

        # Proximity weights for BG samples
        dist_bg = np.linalg.norm(bg_colors - C, axis=1)
        D_B = dist_bg.min() + 1e-8
        w_bg = np.exp(-(dist_bg**2) / (D_B**2))

        # Evaluate all FG×BG pairs and pick top_pairs by confidence
        best_pairs = []
        # Subsample to keep runtime reasonable
        fg_idx = np.argsort(w_fg)[-min(30, len(w_fg)):]
        bg_idx = np.argsort(w_bg)[-min(30, len(w_bg)):]

        for fi in fg_idx:
            for bi in bg_idx:
                F = fg_colors[fi]
                B = bg_colors[bi]
                R_d, alpha_hat = _distance_ratio(C, F, B)
                conf = np.exp(-(R_d**2 * w_fg[fi] * w_bg[bi]) / (sigma_conf**2))
                best_pairs.append((conf, alpha_hat))

        if not best_pairs:
            continue

        best_pairs.sort(key=lambda x: -x[0])
        top = best_pairs[:top_pairs]
        total_conf = sum(p[0] for p in top) + 1e-8
        alpha_est = sum(p[0] * p[1] for p in top) / total_conf
        conf_est = sum(p[0] for p in top) / top_pairs

        alpha[r, c] = np.clip(alpha_est, 0, 1)
        confidence[r, c] = conf_est

    # ---- Graph refinement (color-line neighbor weights) ----
    print("  [Robust] graph refinement...")
    N = h * w
    alpha_init = alpha.flatten()
    conf_flat = confidence.flatten()

    # Build neighbor weight matrix using local color-line model (3x3 windows)
    rows, cols_list, vals = [], [], []
    pad = cv2.copyMakeBorder(image_f, 1, 1, 1, 1, cv2.BORDER_REFLECT)
    for i in range(h):
        for j in range(w):
            patch = pad[i:i+3, j:j+3].reshape(9, 3)
            mu_k = patch.mean(axis=0)
            cov_k = np.cov(patch.T) + (1/9) * np.eye(3)
            try:
                cov_inv = np.linalg.inv(cov_k)
            except np.linalg.LinAlgError:
                cov_inv = np.eye(3)
            idx_i = i * w + j
            for di in [-1, 0, 1]:
                for dj in [-1, 0, 1]:
                    ni, nj = i + di, j + dj
                    if 0 <= ni < h and 0 <= nj < w:
                        idx_j = ni * w + nj
                        Ci = image_f[i, j] - mu_k
                        Cj = image_f[ni, nj] - mu_k
                        w_ij = (1/9) * (1 + Ci @ cov_inv @ Cj)
                        rows.append(idx_i)
                        cols_list.append(idx_j)
                        vals.append(w_ij)

    W = scipy.sparse.csr_matrix((vals, (rows, cols_list)), shape=(N, N))
    W = W.maximum(0)
    W = W.maximum(W.T)
    D_mat = scipy.sparse.diags(np.array(W.sum(axis=1)).flatten())
    L = (D_mat - W).tocsr()

    # Data term: anchor known and estimated pixels
    is_fg_flat = fg_mask.flatten().astype(np.float64)
    is_bg_flat = bg_mask.flatten().astype(np.float64)
    is_known = is_fg_flat + is_bg_flat
    is_unk = unk_mask.flatten().astype(np.float64)

    gamma = 0.1
    lam = 100.0

    # Confidence-weighted data term for unknown pixels
    data_weight = lam * is_known + gamma * is_unk * conf_flat
    M_data = scipy.sparse.diags(data_weight)
    v_data = lam * is_fg_flat + gamma * is_unk * conf_flat * alpha_init

    LHS = (L + M_data).tocsr()
    RHS = v_data
    warnings.filterwarnings('ignore')
    try:
        alpha_1d = scipy.sparse.linalg.spsolve(LHS, RHS)
    except Exception:
        alpha_1d = scipy.sparse.linalg.lsqr(LHS, RHS, atol=1e-6, btol=1e-6)[0]

    alpha_1d[is_fg_flat.astype(bool)] = 1.0
    alpha_1d[is_bg_flat.astype(bool)] = 0.0
    print(f"  [Robust] done in {time.time()-t0:.1f}s")
    return np.clip(alpha_1d, 0, 1).reshape((h, w))


# ================================================================
# COMPARISON TABLE FIGURE
# ================================================================
def save_comparison_table(results, img_name, original_image, bg_bgr):
    """
    results: list of dict with keys:
        'method': str
        'alpha': np.ndarray (H,W) float [0,1]
    Saves a figure: rows = methods, cols = [alpha matte, composited result]
    """
    n_methods = len(results)
    fig, axes = plt.subplots(n_methods, 2,
                             figsize=(10, 3.5 * n_methods),
                             gridspec_kw={'wspace': 0.05, 'hspace': 0.35})

    if n_methods == 1:
        axes = axes[np.newaxis, :]

    col_titles = ['Alpha Matte', 'Composited Result']
    for col, title in enumerate(col_titles):
        axes[0, col].set_title(title, fontsize=13, fontweight='bold', pad=8)

    for row, res in enumerate(results):
        alpha = res['alpha']
        method_label = res['method']

        comp = composite(alpha, original_image, bg_bgr)
        comp_rgb = cv2.cvtColor(comp, cv2.COLOR_BGR2RGB)

        axes[row, 0].imshow(alpha, cmap='gray', vmin=0, vmax=1)
        axes[row, 0].axis('off')
        axes[row, 1].imshow(comp_rgb)
        axes[row, 1].axis('off')

        # Row label on the left
        axes[row, 0].set_ylabel(method_label, fontsize=11,
                                rotation=0, labelpad=90,
                                va='center', ha='right')
        axes[row, 0].yaxis.set_label_position('left')
        axes[row, 0].tick_params(left=False, labelleft=False)

    plt.suptitle(f'{img_name.upper()} — Matting Method Comparison',
                 fontsize=14, fontweight='bold', y=1.01)
    plt.tight_layout()
    out_path = f'./result_comparison/{img_name}_method_comparison.png'
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved comparison table -> {out_path}")


# ================================================================
# CONFIGS
# ================================================================
IMAGE_CONFIGS = {
    'bear': {
        'knn': dict(
            K=15, spatial_weight=0.08, sigma=0.08, my_lambda=100,
            use_edges=False, use_hsv=True, use_seed_distance=True,
            distance_weight=0.35
        ),
        'bayesian': dict(
            sigma_c=0.01, window_radius=30, min_pixels=10
        ),
        'robust': dict(
            n_samples=400, sigma_conf=0.1, top_pairs=3
        ),
    },
    'woman': {
        'knn': dict(
            K=12, spatial_weight=0.08, sigma=0.08, my_lambda=100,
            use_edges=False, use_hsv=False, use_seed_distance=False
        ),
        'bayesian': dict(
            sigma_c=0.01, window_radius=25, min_pixels=10
        ),
        'robust': dict(
            n_samples=400, sigma_conf=0.1, top_pairs=3
        ),
    },
    'white_cloth': {
        'knn': dict(
            K=20, spatial_weight=0.22, sigma=0.05, my_lambda=400,
            use_edges=True, use_hsv=False, use_seed_distance=True,
            distance_weight=0.65, edge_weight=1.0, edge_kernel=3
        ),
        'bayesian': dict(
            sigma_c=0.005, window_radius=20, min_pixels=15
        ),
        'robust': dict(
            n_samples=500, sigma_conf=0.05, top_pairs=3
        ),
    },
}

METHOD_LABELS = {
    'knn':     'KNN Matting\n(ours, best config)',
    'bayesian':'Bayesian Matting\n(Chuang et al., CVPR\'01)',
    'robust':  'Robust Matting\n(Wang & Cohen, CVPR\'07)',
}


# ================================================================
# MAIN
# ================================================================
if __name__ == '__main__':
    bg_original = cv2.imread('./background/garden.png')
    if bg_original is None:
        print("Warning: background not found — compositing on black.")

    for img_name, cfg_map in IMAGE_CONFIGS.items():
        print(f"\n{'='*60}")
        print(f"  IMAGE: {img_name.upper()}")
        print(f"{'='*60}")

        image = cv2.imread(f'./image/{img_name}.png')
        trimap = cv2.imread(f'./trimap/{img_name}.png', cv2.IMREAD_GRAYSCALE)
        if image is None or trimap is None:
            print(f"  Skipping {img_name}: files not found.")
            continue

        results = []

        # --- KNN ---
        print(f"\n  [KNN] config: {cfg_map['knn']}")
        t0 = time.time()
        alpha_knn = knn_matting(image, trimap, **cfg_map['knn'])
        print(f"  [KNN] total time: {time.time()-t0:.1f}s")
        cv2.imwrite(f'./result_comparison/{img_name}_knn_alpha.png',
                    (alpha_knn * 255).astype(np.uint8))
        cv2.imwrite(f'./result_comparison/{img_name}_knn_composite.png',
                    composite(alpha_knn, image, bg_original))
        results.append({'method': METHOD_LABELS['knn'], 'alpha': alpha_knn})

        # --- Bayesian ---
        print(f"\n  [Bayesian] config: {cfg_map['bayesian']}")
        alpha_bay = bayesian_matting(image, trimap, **cfg_map['bayesian'])
        cv2.imwrite(f'./result_comparison/{img_name}_bayesian_alpha.png',
                    (alpha_bay * 255).astype(np.uint8))
        cv2.imwrite(f'./result_comparison/{img_name}_bayesian_composite.png',
                    composite(alpha_bay, image, bg_original))
        results.append({'method': METHOD_LABELS['bayesian'], 'alpha': alpha_bay})

        # --- Robust ---
        print(f"\n  [Robust] config: {cfg_map['robust']}")
        alpha_rob = robust_matting(image, trimap, **cfg_map['robust'])
        cv2.imwrite(f'./result_comparison/{img_name}_robust_alpha.png',
                    (alpha_rob * 255).astype(np.uint8))
        cv2.imwrite(f'./result_comparison/{img_name}_robust_composite.png',
                    composite(alpha_rob, image, bg_original))
        results.append({'method': METHOD_LABELS['robust'], 'alpha': alpha_rob})

        # --- Comparison table figure ---
        save_comparison_table(results, img_name, image, bg_original)

    print("\n\nAll done! Results saved to ./result_comparison/")