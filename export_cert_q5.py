#!/usr/bin/env python3
"""
Export a compact, self-contained EXACT Q(sqrt(5)) / integer certificate from
(poly_q5_<tag>.json, prob_q5_<tag>.bin, sol_q5_<tag>.bin) for independent
zero-float verification by verify_m16_zero_float.py.
"""
from fractions import Fraction
import gzip
import json
import math
import struct
import sys
import time
import numpy as np

from build_exact_q5_polyhedra import Q5, ZERO, ONE, PHI, PHI2, W0, W1, W2, Ih_exact, I60_exact, vec_dot, mat_vec


def export_certificate(tag: str, sol_bin: str, v_num: int, v_den: int, out_gz: str, D_W: int = 10**12, D_L: int = 10**9, D_U: int = 10**7):
    t0 = time.time()
    with open(f"poly_q5_{tag}.json", "r") as f:
        meta = json.load(f)
    n = meta["n"]
    K = meta["K"]

    with open(f"prob_q5_{tag}.bin", "rb") as f:
        n_b, K_b = struct.unpack("<ii", f.read(8))
        assert n_b == n and K_b == K
        orb_id = np.frombuffer(f.read(n * n * 4), dtype=np.int32).reshape(n, n)
        orb_sgn = np.frombuffer(f.read(n * n * 8), dtype=np.float64).reshape(n, n)
        orb_sizes = np.frombuffer(f.read(K * 8), dtype=np.float64)
        y_G = np.frombuffer(f.read(K * 8), dtype=np.float64)

    with open(sol_bin, "rb") as f:
        m_out, n_chk = struct.unpack("<ii", f.read(8))
        assert n_chk == n
        w_raw = np.frombuffer(f.read(m_out * 8), dtype=np.float64).copy()
        ab_raw = np.frombuffer(f.read(), dtype=np.int8).reshape(m_out, 2, n)

    # Quantize weights to strictly positive integers summing to EXACTLY D_W
    w_pos = np.maximum(0.0, w_raw)
    w_pos /= np.sum(w_pos)
    keep = np.where(w_pos * D_W >= 1.0)[0]
    w_keep = w_pos[keep]
    w_keep /= np.sum(w_keep)
    W_int = np.floor(w_keep * D_W).astype(np.int64)
    # Distribute remainder deterministically to largest fractional parts
    rem = int(D_W - np.sum(W_int))
    frac = w_keep * D_W - W_int
    top = np.argsort(-frac)[:rem]
    W_int[top] += 1
    assert int(np.sum(W_int)) == D_W and int(np.min(W_int)) >= 1
    ab_keep = ab_raw[keep]  # (m_keep, 2, n)
    m_keep = len(keep)

    # Compute exact I60-averaged LHV matrix P and residual E = (v_num/v_den)*G - P in float64
    # (for eigendecomposition only; verify_m16_zero_float.py recomputes E from scratch in exact Q(sqrt(5))!)
    valid = orb_id >= 0
    oid_f = orb_id[valid]
    osgn_f = orb_sgn[valid]
    inv_sqrt = 1.0 / np.sqrt(orb_sizes)
    v_float = v_num / v_den

    y_P = np.zeros(K, dtype=np.float64)
    w_q = W_int.astype(np.float64) / float(D_W)
    for idx in range(m_keep):
        a = ab_keep[idx, 0].astype(np.float64)
        b = ab_keep[idx, 1].astype(np.float64)
        D = np.outer(a, b)
        y_P += w_q[idx] * (np.bincount(oid_f, weights=D[valid] * osgn_f, minlength=K) * inv_sqrt)

    y_E = v_float * y_G - y_P
    M_E = np.zeros((n, n), dtype=np.float64)
    M_E[valid] = (y_E[oid_f] * inv_sqrt[oid_f]) * osgn_f
    assert np.max(np.abs(M_E - M_E.T)) < 1e-12

    evals, evecs = np.linalg.eigh(M_E)
    # Quantize eigenvalues & eigenvectors to exact integers (L_r / D_L, U_{r,i} / D_U)
    # Drop eigenvalues with |L_r| == 0 (already tiny)
    L_int = np.rint(evals * D_L).astype(np.int64)
    nz = np.where(L_int != 0)[0]
    L_nz = L_int[nz]
    U_nz = np.rint(evecs[:, nz].T * D_U).astype(np.int64)  # shape (r_nz, n)

    # Preview spectral + remainder bound in float64
    M_tilde = ((L_nz.astype(np.float64) / D_L)[:, None] * (U_nz.astype(np.float64) / D_U)).T @ (U_nz.astype(np.float64) / D_U)
    rem_l1 = float(np.sum(np.abs(M_E - M_tilde)))
    eps_spec = float(np.sum((np.abs(L_nz) / D_L) * (np.max(np.abs(U_nz), axis=1) / D_U) ** 2))
    eps_tot = eps_spec + rem_l1
    r2_exact = meta["r2_exact_bound_num"] / meta["r2_exact_bound_den"]
    kg_ub = (1.0 + eps_tot) / (r2_exact * v_float)
    print(
        f"Export preview [{tag}]: m_keep={m_keep}, r_nz={len(nz)}/{n}, "
        f"eps_spec={eps_spec:.6f}, rem_l1={rem_l1:.6f}, eps_tot={eps_tot:.6f} "
        f"==> EXACT PREVIEW K_G(3) <= {kg_ub:.7f} (v_W(2) >= {1.0/kg_ub:.7f})",
        flush=True,
    )

    # Pack atoms as compact hex strings (each vector of n signs in {+1,-1} -> ceil(n/8) bytes!)
    def pack_signs(vec):
        bits = 0
        for i, val in enumerate(vec):
            if int(val) > 0:
                bits |= (1 << i)
        nbytes = (n + 7) // 8
        return bits.to_bytes(nbytes, "little").hex()

    atoms_packed = [[int(W_int[k]), pack_signs(ab_keep[k, 0]), pack_signs(ab_keep[k, 1])] for k in range(m_keep)]

    cert = {
        "schema": "AIRR-M16-KG3-Q5-CERT-1.0",
        "tag": tag,
        "N": meta["N"],
        "n": n,
        "K": K,
        "v_num": v_num,
        "v_den": v_den,
        "r2_exact_bound_num": meta["r2_exact_bound_num"],
        "r2_exact_bound_den": meta["r2_exact_bound_den"],
        "orbit_specs": meta["orbit_specs"],
        "exact_facet_reps": meta["exact_facet_reps"],
        "D_W": D_W,
        "atoms": atoms_packed,
        "D_L": D_L,
        "D_U": D_U,
        "L_int": L_nz.tolist(),
        "U_int": U_nz.tolist(),
    }
    with gzip.open(out_gz, "wt", encoding="ascii", compresslevel=6) as f:
        json.dump(cert, f, separators=(",", ":"))
    import os
    sz_mb = os.path.getsize(out_gz) / (1024 * 1024)
    print(f"Wrote {out_gz} ({sz_mb:.2f} MB) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    tag = sys.argv[1]
    sol_bin = sys.argv[2]
    v_num = int(sys.argv[3])
    v_den = int(sys.argv[4])
    out_gz = sys.argv[5]
    export_certificate(tag, sol_bin, v_num, v_den, out_gz)
