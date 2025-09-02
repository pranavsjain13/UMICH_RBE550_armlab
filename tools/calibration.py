#!/usr/bin/env python3
import numpy as np

# ------------------------------------------------------------
# Fill your correspondences
# Left side: (u, v, z) or already (X, Y, Z)
# NOTE: One row is missing z; we put np.nan so it will be skipped.
src_raw = np.array([
    [621.0, 276.0,  989.0],
    [849.0, 367.0, 1007.0],
    [389.0, 363.0, 1010.0],
    [528.0, 364.0, 1007.0],
    [1020.0, 588.0, 1055], 
    [929.0, 586.0, 1059.0],
    [309.0, 585.0, 1065.0],
    [285.0, 173.0,  970.0],
    [857.0, 228.0,  976.0],
    [389.0, 317.0, 1001.0],
    [619.0, 366.0, 1007.0],
    [620.0, 519.0, 983.0]
], dtype=np.float64)

# Right side: (X', Y', Z') in target/world
tgt = np.array([
    [   0.0,  275.0,        0.0],
    [ 250.0,  175.0,        0.0],
    [-250.0,  175.0,        0.0],
    [-100.0,  175.0,        0.0],
    [ 450.0,  -75.0,        0.0],
    [ 350.0,  -75.0,        0.0],
    [-350.0,  -75.0,        0.0],
    [-350.0,  375.0,        0.0],
    [ 250.0,  325.0,        0.0],
    [-250.0, 225.0, 0.0],
    [0.0, 175.0, 0.0],
    [0.0, 0.0, 0.0],
], dtype=np.float64)

# If your left triples are pixel+depth (u,v,z) with pinhole Z-depth,
# set this True and provide K below. Otherwise set False to treat src_raw as 3D already.
USE_BACKPROJECTION = True

# Intrinsic matrix K (example; replace with yours)
K = np.array([
    [927.739446,   0.0,       618.417519],
    [0.0,          926.716809, 370.891777],
    [0.0,          0.0,         1.0     ],
], dtype=np.float64)

# Optional unit scaling (e.g., your pixel-depth might be in mm, targets in mm -> set both to 1.0)
SRC_UNIT_TO_M = 1.0  # if z is in mm and you want meters; set 1.0 if consistent
TGT_UNIT_TO_M = 1.0  # set to match target units
# ------------------------------------------------------------

def backproject_uvz(K, uvz):
    """
    uvz: Nx3 array with columns (u,v,z) where z is pinhole depth (Z in camera frame).
    Returns Nx3 camera-frame 3D points: (X,Y,Z) with X = z*(u-cx)/fx, Y = z*(v-cy)/fy, Z = z.
    """
    uvz = np.asarray(uvz, dtype=np.float64)
    u, v, z = uvz[:, 0], uvz[:, 1], uvz[:, 2]
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    X = z * (u - cx) / fx
    Y = z * (v - cy) / fy
    Z = z
    return np.stack([X, Y, Z], axis=1)

def umeyama_rigid(A, B, allow_scaling=False):
    """
    Solve R, t (and optionally s) that best aligns A -> B (least squares), using Umeyama.
    A, B: Nx3
    Returns R (3x3), t (3,), s (float)
    """
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    assert A.shape == B.shape and A.shape[1] == 3

    mu_A = A.mean(axis=0)
    mu_B = B.mean(axis=0)
    A0 = A - mu_A
    B0 = B - mu_B

    # Covariance
    H = A0.T @ B0 / A.shape[0]
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T

    # Ensure right-handed (det=+1)
    if np.linalg.det(R) < 0:
        Vt[2, :] *= -1
        R = Vt.T @ U.T

    if allow_scaling:
        varA = (A0**2).sum() / A.shape[0]
        s = np.sum(S) / varA
    else:
        s = 1.0

    t = mu_B - s * (R @ mu_A)
    return R, t, s

def make_T(R, t, s=1.0):
    T = np.eye(4)
    T[:3, :3] = s * R
    T[:3, 3]  = t
    return T

# ---- Build filtered pairs (skip rows with NaN anywhere) ----
mask_src_valid = np.isfinite(src_raw).all(axis=1)
mask_tgt_valid = np.isfinite(tgt).all(axis=1)
mask = mask_src_valid & mask_tgt_valid
src_raw = src_raw[mask]
tgt = tgt[mask]

if USE_BACKPROJECTION:
    # Convert (u,v,z) to (X,Y,Z) in camera coordinates
    # Apply unit scaling to z if needed (e.g., mm->m)
    src_bp = src_raw.copy()
    src_bp[:, 2] = src_bp[:, 2] * SRC_UNIT_TO_M
    src_3d = backproject_uvz(K, src_bp)
else:
    src_3d = src_raw.copy()

# Match units with target
tgt_3d = tgt.copy()
src_3d *= SRC_UNIT_TO_M if not USE_BACKPROJECTION else 1.0  # if you didn't already scale
tgt_3d *= TGT_UNIT_TO_M

# ---- Solve rigid alignment (no scaling for SE(3)) ----
R, t, s = umeyama_rigid(src_3d, tgt_3d, allow_scaling=False)

T_src_to_tgt = make_T(R, t, s)

# ---- Report errors ----
pred = (R @ src_3d.T).T + t  # Nx3
res = tgt_3d - pred
rmse = np.sqrt((res**2).sum(axis=1).mean())
print(f"Used {src_3d.shape[0]} pairs")
print(f"RMSE (target units): {rmse:.6f}")
print("R =\n", R)
print("t =", t)
print("SE(3) T (src->tgt) =\n", T_src_to_tgt)


np.set_printoptions(precision=6, suppress=True)

# Use the same filtered/processed source points (src_3d) and targets (tgt_3d)
# Build homogeneous and apply SE(3)
src_h = np.hstack([src_3d, np.ones((src_3d.shape[0], 1))])          # Nx4
pred_h = (T_src_to_tgt @ src_h.T).T                                  # Nx4
pred   = pred_h[:, :3]                                               # Nx3

# Residuals (target - prediction) and norms
res    = tgt_3d - pred
res_n  = np.linalg.norm(res, axis=1)

# Pretty print per-point comparison
print("\n# Comparison:  (src_3d * T)  vs  tgt_3d  (units of your target)")
hdr = f"{'idx':>3} | {'pred_x':>10} {'pred_y':>10} {'pred_z':>10}  ||  {'tgt_x':>10} {'tgt_y':>10} {'tgt_z':>10}  ||  {'dx':>9} {'dy':>9} {'dz':>9} | {'|res|':>9}"
print(hdr)
print("-"*len(hdr))
for i, (p, g, r, rn) in enumerate(zip(pred, tgt_3d, res, res_n)):
    print(f"{i:3d} | {p[0]:10.6f} {p[1]:10.6f} {p[2]:10.6f}  ||  "
          f"{g[0]:10.6f} {g[1]:10.6f} {g[2]:10.6f}  ||  "
          f"{r[0]:9.6f} {r[1]:9.6f} {r[2]:9.6f} | {rn:9.6f}")

# Summary stats
rmse = np.sqrt(np.mean(np.sum(res**2, axis=1)))
mae  = np.mean(np.abs(res), axis=0)
maxe = np.max(np.abs(res), axis=0)
print("\n[Summary]")
print(f"RMSE (Euclidean): {rmse:.6f}")
print(f"MAE per-axis:     [{mae[0]:.6f}, {mae[1]:.6f}, {mae[2]:.6f}]")
print(f"Max |err| per-axis:[{maxe[0]:.6f}, {maxe[1]:.6f}, {maxe[2]:.6f}]")