#!/usr/bin/env python3
"""
High-precision I_h-symmetric polyhedron inradius maximizer using
LogSumExp smooth minimax homotopy (beta = 500 -> 50000) + L-BFGS-B
warm-started from optimal (A,B,C)-face barycentric warp.
Fejes Toth asymptotic ceiling for N vertices: r_in^2 <= 1 - 2.4184/(N-2).
"""
import math
import time
import numpy as np
from scipy.spatial import ConvexHull
from scipy.optimize import minimize

phi = (1.0 + math.sqrt(5.0)) / 2.0
ico_raw = []
for s1 in (-1.0, 1.0):
    for s2 in (-1.0, 1.0):
        ico_raw.append([0.0, s1, s2 * phi])
        ico_raw.append([s1, s2 * phi, 0.0])
        ico_raw.append([s2 * phi, 0.0, s1])
ico = np.array(ico_raw, dtype=np.float64)
ico /= np.linalg.norm(ico, axis=1, keepdims=True)
ico_hull = ConvexHull(ico)
ico_faces = ico_hull.simplices


def build_Ih():
    def rot_axis(axis, angle):
        u = axis / np.linalg.norm(axis)
        c, s = math.cos(angle), math.sin(angle)
        ux, uy, uz = u
        K = np.array([[0, -uz, uy], [uz, 0, -ux], [-uy, ux, 0]])
        return c * np.eye(3) + s * K + (1 - c) * np.outer(u, u)

    nbrs = [j for j in range(1, 12) if np.dot(ico[0], ico[j]) > 0.4]
    g5 = rot_axis(ico[0], 2 * math.pi / 5)
    g2 = rot_axis(ico[0] + ico[nbrs[0]], math.pi)
    mats = [np.eye(3)]
    q = [np.eye(3)]
    while q:
        cur = q.pop()
        for g in (g5, g2):
            nxt = g @ cur
            if all(np.linalg.norm(nxt - m) > 1e-6 for m in mats):
                mats.append(nxt)
                q.append(nxt)
    assert len(mats) == 60
    return np.array(mats + [-m for m in mats], dtype=np.float64)  # (120, 3, 3)


Ih = build_Ih()


def geodesic_warped(freq: int, power: float):
    pts = []
    for tri in ico_faces:
        A, B, C = ico[tri[0]], ico[tri[1]], ico[tri[2]]
        for a in range(freq + 1):
            for b in range(freq + 1 - a):
                c = freq - a - b
                wa = (a / freq) ** power if a > 0 else 0.0
                wb = (b / freq) ** power if b > 0 else 0.0
                wc = (c / freq) ** power if c > 0 else 0.0
                v = wa * A + wb * B + wc * C
                v /= np.linalg.norm(v)
                pts.append(v)
    pts = np.array(pts)
    keys = np.round(pts * 1e6).astype(np.int64)
    _, idx = np.unique(keys, axis=0, return_index=True)
    return pts[idx]


def extract_orbits_and_generators(pts_init: np.ndarray):
    """Identify I_h orbits and exact unique group indices per orbit (fast vectorized evaluation!)."""
    tri0 = ico_faces[0]
    A, B, C = ico[tri0[0]], ico[tri0[1]], ico[tri0[2]]
    V0 = A / np.linalg.norm(A)
    V1 = (A + B) / np.linalg.norm(A + B)
    V2 = (A + B + C) / np.linalg.norm(A + B + C)
    if np.linalg.det(np.vstack([V0, V1, V2])) < 0:
        V1, V2 = V2, V1
    Basis = np.vstack([V0, V1, V2]).T  # 3x3
    M_inv = np.linalg.inv(Basis)

    used = np.zeros(len(pts_init), dtype=bool)
    orbits = []
    for i in range(len(pts_init)):
        if used[i]:
            continue
        p0 = pts_init[i]
        orb_pts = np.einsum("gij,j->gi", Ih, p0)
        # Find representative inside fundamental cone
        cs = (M_inv @ orb_pts.T).T
        valid = np.where(np.all(cs >= -1e-6, axis=1))[0]
        # pick one with largest min(c)
        best_g = valid[np.argmax(np.min(cs[valid], axis=1))]
        rep = orb_pts[best_g]
        c_rep = np.maximum(M_inv @ rep, 0.0)
        c_rep /= np.sum(c_rep)

        # Unique group elements generating this orbit from rep
        orb_from_rep = np.einsum("gij,j->gi", Ih, rep)
        keys = np.round(orb_from_rep * 1e6).astype(np.int64)
        _, uniq_g = np.unique(keys, axis=0, return_index=True)
        uniq_mats = Ih[uniq_g]  # (sz, 3, 3)

        # Mark used in pts_init
        dots = orb_from_rep[uniq_g] @ pts_init.T
        matched = np.argmax(dots, axis=1)
        used[matched] = True

        zeros = [k for k in range(3) if c_rep[k] < 1e-6]
        orbits.append((c_rep, uniq_mats, zeros))
    return Basis, orbits


def eval_pts(params, Basis, orbits):
    chunks = []
    pi = 0
    for (c0, mats, zeros) in orbits:
        if len(zeros) == 2:
            c = c0
        elif len(zeros) == 1:
            z = zeros[0]
            act = [k for k in range(3) if k != z]
            t = params[pi]
            pi += 1
            c = np.zeros(3)
            c[act[0]] = t
            c[act[1]] = 1.0 - t
        else:
            u, v = params[pi], params[pi + 1]
            pi += 2
            c = np.array([u, v, 1.0 - u - v])
        p = Basis @ c
        p /= np.linalg.norm(p)
        chunks.append(np.einsum("gij,j->gi", mats, p))
    return np.vstack(chunks)


def optimize_freq(freq: int):
    t0 = time.time()
    # 1. Best 1-param warp on icosahedral face (A,B,C)
    best_pw, best_r = 1.0, 0.0
    for pw in np.linspace(0.75, 1.05, 31):
        pts = geodesic_warped(freq, pw)
        r = float(np.min(-ConvexHull(pts).equations[:, 3]))
        if r > best_r:
            best_r = r
            best_pw = pw
    pts_init = geodesic_warped(freq, best_pw)
    N = len(pts_init)
    ft_r2 = 1.0 - 2.418399 / (N - 2)
    print(f"\n=== f={freq} (N={N}, Fejes-Toth ceiling r^2={ft_r2:.7f}) ===", flush=True)
    print(f"  Best (A,B,C) warp p={best_pw:.3f}: r_in={best_r:.7f}, r^2={best_r*best_r:.7f}", flush=True)

    Basis, orbits = extract_orbits_and_generators(pts_init)
    p0 = []
    bounds = []
    for (c0, mats, zeros) in orbits:
        if len(zeros) == 1:
            act = [k for k in range(3) if k != zeros[0]]
            p0.append(c0[act[0]])
            bounds.append((0.002, 0.998))
        elif len(zeros) == 0:
            p0.extend([c0[0], c0[1]])
            bounds.extend([(0.002, 0.996), (0.002, 0.996)])
    p = np.array(p0, dtype=np.float64)
    print(f"  Orbits={len(orbits)}, free params={len(p)}", flush=True)

    # 2. Homotopy smooth LogSumExp minimization of max_F (-dist_F) = max_F (offset_F)
    # Note: we minimize (1/beta) * log(mean(exp(beta * (offset_F - m)))) + m
    for beta, maxiter in [(2000.0, 40), (10000.0, 40), (40000.0, 40), (150000.0, 50)]:
        def lse_obj(x):
            pts = eval_pts(x, Basis, orbits)
            hull = ConvexHull(pts)
            offs = hull.equations[:, 3]  # negative; we want max(offs) as negative as possible
            m = np.max(offs)
            return float(m + np.log(np.mean(np.exp(beta * (offs - m)))) / beta)

        res = minimize(
            lse_obj, p, method="L-BFGS-B", bounds=bounds,
            options={"maxiter": maxiter, "eps": 1e-6, "ftol": 1e-12, "gtol": 1e-10}
        )
        p = res.x
        pts_cur = eval_pts(p, Basis, orbits)
        r_cur = float(np.min(-ConvexHull(pts_cur).equations[:, 3]))
        print(f"    beta={beta:8.0f}: r_in={r_cur:.7f}, r^2={r_cur*r_cur:.7f} (gap to FT={ft_r2 - r_cur*r_cur:.7f})", flush=True)

    pts_final = eval_pts(p, Basis, orbits)
    r_final = float(np.min(-ConvexHull(pts_final).equations[:, 3]))
    # Check antipodal symmetry exactness
    np.save(f"lse_pts_f{freq}.npy", pts_final)
    print(f"  >>> FINAL LSE f={freq} ({time.time()-t0:.1f}s): r_in={r_final:.7f}, r^2={r_final*r_final:.7f} <<<", flush=True)
    return pts_final, r_final


if __name__ == "__main__":
    for freq in [8, 10, 12]:
        optimize_freq(freq)
