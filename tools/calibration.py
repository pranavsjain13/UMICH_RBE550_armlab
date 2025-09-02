#!/usr/bin/env python3
import numpy as np
import cv2

# (u, v, depth)  
pix_depth = np.array([
    [621.0, 276.0, 989.0],
    [849.0, 367.0, 1007.0],
    [389.0, 363.0, 1010.0],
    [528.0, 364.0, 1007.0],
    [1020.0, 588.0, 1055.0],  
    [929.0, 586.0, 1059.0],
    [309.0, 585.0, 1065.0],
    [285.0, 173.0, 970.0],
    [857.0, 228.0, 976.0],
], dtype=np.float64)

world_mm = np.array([
    [   0.0,  275.0,   0.0],
    [ 250.0,  175.0,   0.0],
    [-125.0,  175.0,   0.0],
    [-100.0,  175.0,   0.0],
    [ 450.0,  -75.0,   0.0],
    [ 350.0,  -75.0,   0.0],
    [-350.0,  -75.0,   0.0],
    [-350.0,  375.0,   0.0],
    [ 250.0,  325.0,   0.0],
], dtype=np.float64)

K = np.array([
    [927.739446,     0.0, 618.417519],
    [    0.0,   926.716809, 370.891777],
    [    0.0,        0.0,        1.0 ],
], dtype=np.float64)

dist = np.zeros((5, 1), dtype=np.float64)

WORLD_SCALE = 1
DEPTH_SCALE = 1

uv = pix_depth[:, :2].copy()
z_mm = pix_depth[:, 2].copy()  # may contain NaN

world_m = world_mm * WORLD_SCALE

def rt_to_T(R, t):
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3]  = t.reshape(3)
    return T

def backproject_uvz(K, uv, z_m):
    Kinv = np.linalg.inv(K)
    N = uv.shape[0]
    uv1 = np.hstack([uv, np.ones((N, 1))])
    rays = (Kinv @ uv1.T).T
    cam = (z_m.reshape(-1, 1) * rays)
    return cam

def solve_pnp(world_m, uv, K, dist):
    ok, rvec, tvec, inliers = cv2.solvePnPRansac(
        world_m, uv, K, dist,
        reprojectionError=2.0, confidence=0.999, iterationsCount=2000,
        flags=cv2.SOLVEPNP_ITERATIVE
    )
    if not ok:
        raise RuntimeError("solvePnPRansac failed")

    # refine with LM on inliers
    if inliers is not None and len(inliers) >= 4:
        rvec, tvec = cv2.solvePnPRefineLM(world_m[inliers[:,0]], uv[inliers[:,0]], K, dist, rvec, tvec)

    R, _ = cv2.Rodrigues(rvec)
    t = tvec.reshape(3)
    return R, t, inliers

def reprojection_error(world_m, uv, K, dist, R, t):
    rvec, _ = cv2.Rodrigues(R)
    proj, _ = cv2.projectPoints(world_m, rvec, t, K, dist)
    proj = proj.reshape(-1, 2)
    err = np.linalg.norm(proj - uv, axis=1)
    return err

def solve_3d3d(world_m, uv, z_m, K):
    mask = np.isfinite(z_m)
    if mask.sum() < 3:
        raise RuntimeError("Depth-available points < 3")

    uv_d = uv[mask]
    z_d  = z_m[mask]
    Xc   = backproject_uvz(K, uv_d, z_d)        # Nx3 (camera)
    Xw   = world_m[mask]                         # Nx3 (world)

    mu_w = Xw.mean(axis=0)
    mu_c = Xc.mean(axis=0)
    Xw0 = Xw - mu_w
    Xc0 = Xc - mu_c

    H = Xw0.T @ Xc0  # 3x3
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T

    if np.linalg.det(R) < 0:
        Vt[2, :] *= -1
        R = Vt.T @ U.T
    t = mu_c - R @ mu_w
    return R, t, mask, Xc

z_m = z_mm * DEPTH_SCALE
R_svd, t_svd, mask_svd, Xc_used = solve_3d3d(world_m, uv, z_m, K)

res = (R_svd @ world_m[mask_svd].T + t_svd.reshape(3,1) - Xc_used.T).T
rmse_m = np.sqrt((res**2).sum(axis=1).mean())
print(f"[3D-3D] alignment RMSE (m): {rmse_m:.6f} on {mask_svd.sum()} points")

T_CW_svd = rt_to_T(R_svd, t_svd)
T_WC_svd = np.linalg.inv(T_CW_svd)
print("[3D-3D] T_CW:\n", T_CW_svd)
print("[3D-3D] T_WC:\n", T_WC_svd)

R_pnp, t_pnp, inl = solve_pnp(world_m, uv, K, dist)
err_pix = reprojection_error(world_m, uv, K, dist, R_pnp, t_pnp)
print("[PnP] inliers:", None if inl is None else inl.ravel().tolist())
print(f"[PnP] reproj RMSE (px): {np.sqrt((err_pix**2).mean()):.3f}, median: {np.median(err_pix):.3f}")

T_CW_pnp = rt_to_T(R_pnp, t_pnp)  # X_c = R X_w + t
T_WC_pnp = np.linalg.inv(T_CW_pnp)

print("[PnP] T_CW (camera from world):\n", T_CW_pnp)
print("[PnP] T_WC (world from camera):\n", T_WC_pnp)

