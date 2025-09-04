#!/usr/bin/env python3
import numpy as np
import cv2
# ============================= Input =============================
# (u, v, depth)   <- set depth to np.nan to ignore that point in 3D-3D alignment
pix_depth = np.array([
    [621.0, 276.0,  989.0],
    [849.0, 367.0, 1007.0],
    [389.0, 363.0, 1010.0],
    [528.0, 364.0, 1007.0],
    [1020.0,588.0, 1055.0],  
    [929.0, 586.0, 1059.0],
    [309.0, 585.0, 1065.0],
    [285.0, 173.0,  970.0],
    [857.0, 228.0,  976.0],
    [620, 519, 983],
    [619,366,1007],
    [389,317,1001]
], dtype=np.float64)

# Target/world (X', Y', Z')
world_mm = np.array([
    [   0.0,  275.0,  0.0],
    [ 250.0,  175.0,  0.0],
    [-150.0,  175.0,  0.0],
    [-100.0,  175.0,  0.0],
    [ 450.0,  -75.0,  0.0],
    [ 350.0,  -75.0,  0.0],
    [-350.0,  -75.0,  0.0],
    [-350.0,  375.0,  0.0],
    [ 250.0,  325.0,  0.0],
    [0.0, 0.0, 0.0],
    [0.0, 125.0, 0.0],
    [-250, 225, 0.0],
], dtype=np.float64)

# Intrinsics
K = np.array([
    [927.739446,   0.0,       618.417519],
    [0.0,          926.716809, 370.891777],
    [0.0,          0.0,         1.0     ],
], dtype=np.float64)
dist = np.zeros((5, 1), dtype=np.float64)

# Unit scales (set both to 1 if already consistent)
WORLD_SCALE = 1.0  # e.g., 0.001 if world_mm is in mm but you want meters
DEPTH_SCALE = 1.0  # e.g., 0.001 if depths are in mm but you want meters
# =================================================================

np.set_printoptions(precision=6, suppress=True)
uv = pix_depth[:, :2].copy()
z = pix_depth[:, 2].copy() * DEPTH_SCALE
world = world_mm * WORLD_SCALE

def rt_to_T(R, t):
    T = np.eye(4)
    T[:3,:3] = R
    T[:3, 3] = t.reshape(3)
    return T

def backproject_uvz(K, uv, z):
    """Back-project pixels (u,v) with pinhole Z-depth z to camera 3D."""
    fx, fy = K[0,0], K[1,1]
    cx, cy = K[0,2], K[1,2]
    X = z * (uv[:,0] - cx) / fx
    Y = z * (uv[:,1] - cy) / fy
    Z = z
    return np.stack([X, Y, Z], axis=1)

def solve_3d3d(world, uv, z, K):
    mask = np.isfinite(z)
    if mask.sum() < 3:
        raise RuntimeError("Depth-available points < 3")

    Xw = world[mask]                   # Nx3 world
    Xc = backproject_uvz(K, uv[mask], z[mask])  # Nx3 camera

    mu_w = Xw.mean(axis=0)
    mu_c = Xc.mean(axis=0)
    Xw0 = Xw - mu_w
    Xc0 = Xc - mu_c

    H = Xw0.T @ Xc0
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[2,:] *= -1
        R = Vt.T @ U.T
    t = mu_c - R @ mu_w
    return R, t, mask, Xc

def solve_pnp(world, uv, K, dist):
    ok, rvec, tvec, inliers = cv2.solvePnPRansac(
        world, uv, K, dist, flags=cv2.SOLVEPNP_ITERATIVE,
        iterationsCount=100, reprojectionError=2.0, confidence=0.90
    )
    if not ok:
        raise RuntimeError("solvePnPRansac failed")
    # refine on inliers (if any)
    if inliers is not None and len(inliers) >= 4:
        rvec, tvec = cv2.solvePnPRefineLM(world[inliers[:,0]], uv[inliers[:,0]], K, dist, rvec, tvec)
    R, _ = cv2.Rodrigues(rvec)
    t = tvec.reshape(3)
    return R, t, inliers

def reprojection_error(world, uv, K, dist, R, t):
    rvec, _ = cv2.Rodrigues(R)
    proj, _ = cv2.projectPoints(world, rvec, t, K, dist)
    proj = proj.reshape(-1, 2)
    err = proj - uv
    e2 = np.linalg.norm(err, axis=1)
    return proj, err, e2

# ============================= 3D-3D =============================
R_svd, t_svd, mask_svd, Xc_used = solve_3d3d(world, uv, z, K)
pred_c = (R_svd @ world[mask_svd].T).T + t_svd  # world -> camera
res_3d = Xc_used - pred_c                        # 3D residuals (same units as WORLD/DEPTH)
res_3d_norm = np.linalg.norm(res_3d, axis=1)
rmse_3d = np.sqrt((res_3d**2).sum(axis=1).mean())

print("\n[3D-3D] SE(3) (camera from world)")
print("R =\n", R_svd)
print("t =", t_svd)
print("T_CW =\n", rt_to_T(R_svd, t_svd))
print(f"[3D-3D] RMSE: {rmse_3d:.6f} (units of your world/depth) on {mask_svd.sum()} pts")

# Per-point table (only for points with valid depth)
print("\n# Per-point 3D residuals (only depth-valid rows)")
hdr = f"{'idx':>3} | {'predX':>10} {'predY':>10} {'predZ':>10} || {'obsX':>10} {'obsY':>10} {'obsZ':>10} || {'dX':>9} {'dY':>9} {'dZ':>9} | {'|res|':>9}"
print(hdr); print("-"*len(hdr))
j = 0
for i, use in enumerate(mask_svd):
    if not use:
        continue
    p = pred_c[j]; g = Xc_used[j]; r = res_3d[j]; rn = res_3d_norm[j]
    print(f"{i:3d} | {p[0]:10.6f} {p[1]:10.6f} {p[2]:10.6f} || "
          f"{g[0]:10.6f} {g[1]:10.6f} {g[2]:10.6f} || "
          f"{r[0]:9.6f} {r[1]:9.6f} {r[2]:9.6f} | {rn:9.6f}")
    j += 1

# ============================== PnP ==============================
R_pnp, t_pnp, inliers = solve_pnp(world, uv, K, dist)
proj, err_pix, err_pix_norm = reprojection_error(world, uv, K, dist, R_pnp, t_pnp)
rmse_px = np.sqrt((err_pix_norm**2).mean())

print("\n[PnP] SE(3) (camera from world)")
print("R =\n", R_pnp)
print("t =", t_pnp)
print("T_CW =\n", rt_to_T(R_pnp, t_pnp))
print("[PnP] inliers:", None if inliers is None else inliers.ravel().tolist())
print(f"[PnP] Reprojection RMSE: {rmse_px:.3f} px")

# Per-point pixel residuals
print("\n# Per-point reprojection residuals (pixels)")
hdr = f"{'idx':>3} | {'u_hat':>10} {'v_hat':>10} || {'u':>10} {'v':>10} || {'du':>9} {'dv':>9} | {'|e|':>9}"
print(hdr); print("-"*len(hdr))
for i, (ph, uvi, e, en) in enumerate(zip(proj, uv, err_pix, err_pix_norm)):
    print(f"{i:3d} | {ph[0]:10.3f} {ph[1]:10.3f} || {uvi[0]:10.3f} {uvi[1]:10.3f} || "
          f"{e[0]:9.3f} {e[1]:9.3f} | {en:9.3f}")

# Optional: also 3D comparison for PnP on depth-valid points
mask = np.isfinite(z)
world_valid = world[mask]
cam_from_world_pnp = (R_pnp @ world_valid.T).T + t_pnp
obs_cam = backproject_uvz(K, uv[mask], z[mask])
res_cam = obs_cam - cam_from_world_pnp
res_cam_norm = np.linalg.norm(res_cam, axis=1)
rmse_cam = np.sqrt((res_cam**2).sum(axis=1).mean())

print(f"\n[PnP] 3D residuals on depth-valid points (camera frame) — RMSE: {rmse_cam:.6f} (world/depth units)")
hdr = f"{'idx':>3} | {'predX':>10} {'predY':>10} {'predZ':>10} || {'obsX':>10} {'obsY':>10} {'obsZ':>10} || {'dX':>9} {'dY':>9} {'dZ':>9} | {'|res|':>9}"
print(hdr); print("-"*len(hdr))
k = 0
for i, use in enumerate(mask):
    if not use:
        continue
    p = cam_from_world_pnp[k]; g = obs_cam[k]; r = res_cam[k]; rn = res_cam_norm[k]
    print(f"{i:3d} | {p[0]:10.6f} {p[1]:10.6f} {p[2]:10.6f} || "
          f"{g[0]:10.6f} {g[1]:10.6f} {g[2]:10.6f} || "
          f"{r[0]:9.6f} {r[1]:9.6f} {r[2]:9.6f} | {rn:9.6f}")
    k += 1
