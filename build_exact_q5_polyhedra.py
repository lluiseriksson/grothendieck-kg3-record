#!/usr/bin/env python3
"""
Convert LSE-optimized I_h polyhedra (f=8, f=10, f=12) into 100% EXACT Q(sqrt(5))^3
polyhedra with ||x_i||_2^2 <= 1, exact H_3 = I_h Coxeter symmetry, exact Q(sqrt(5)) inradius
certification, and binary input files for bpcg_kg3_v3!
Zero vertex-rounding gap between C++ solver and exact zero-float Q(sqrt(5)) verifier.
"""
from fractions import Fraction
import json
import math
import struct
import time
import numpy as np
from scipy.spatial import ConvexHull

SQRT5 = math.sqrt(5.0)


class Q5:
    """Exact element a + b*sqrt(5) in Q(sqrt(5))."""
    __slots__ = ("a", "b")

    def __init__(self, a, b=0):
        self.a = a if isinstance(a, Fraction) else Fraction(a)
        self.b = b if isinstance(b, Fraction) else Fraction(b)

    def __add__(self, o):
        if not isinstance(o, Q5):
            o = Q5(o)
        return Q5(self.a + o.a, self.b + o.b)

    def __sub__(self, o):
        if not isinstance(o, Q5):
            o = Q5(o)
        return Q5(self.a - o.a, self.b - o.b)

    def __neg__(self):
        return Q5(-self.a, -self.b)

    def __mul__(self, o):
        if not isinstance(o, Q5):
            o = Q5(o)
        return Q5(self.a * o.a + 5 * self.b * o.b, self.a * o.b + self.b * o.a)

    def inv(self):
        den = self.a * self.a - 5 * self.b * self.b
        return Q5(self.a / den, -self.b / den)

    def __truediv__(self, o):
        if not isinstance(o, Q5):
            o = Q5(o)
        return self * o.inv()

    def is_nonneg(self) -> bool:
        a, b = self.a, self.b
        if a >= 0 and b >= 0:
            return True
        if a <= 0 and b <= 0:
            return a == 0 and b == 0
        if a > 0 and b < 0:
            return a * a >= 5 * b * b
        # a < 0 and b > 0
        return 5 * b * b >= a * a

    def is_pos(self) -> bool:
        return (self.a != 0 or self.b != 0) and self.is_nonneg()

    def __eq__(self, o):
        if not isinstance(o, Q5):
            o = Q5(o)
        return self.a == o.a and self.b == o.b

    def __hash__(self):
        return hash((self.a, self.b))

    def to_float(self) -> float:
        return float(self.a) + float(self.b) * SQRT5

    def __repr__(self):
        return f"Q5({self.a}, {self.b})"


ZERO = Q5(0)
ONE = Q5(1)
PHI = Q5(Fraction(1, 2), Fraction(1, 2))
PHI_INV = Q5(Fraction(-1, 2), Fraction(1, 2))
PHI2 = Q5(Fraction(3, 2), Fraction(1, 2))


def vec_dot(u, v):
    return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]


def vec_cross(u, v):
    return (
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    )


def vec_sub(u, v):
    return (u[0] - v[0], u[1] - v[1], u[2] - v[2])


def mat_mul(A, B):
    return tuple(
        tuple(A[i][0] * B[0][j] + A[i][1] * B[1][j] + A[i][2] * B[2][j] for j in range(3))
        for i in range(3)
    )


def mat_vec(A, v):
    return tuple(A[i][0] * v[0] + A[i][1] * v[1] + A[i][2] * v[2] for i in range(3))


def mat_det(A):
    return (
        A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1])
        - A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0])
        + A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0])
    )


def refl_matrix(r):
    """Exact orthogonal reflection I - 2 r r^T for unit root r in Q(sqrt(5))^3."""
    assert vec_dot(r, r) == ONE
    two = Q5(2)
    return tuple(
        tuple((ONE if i == j else ZERO) - two * r[i] * r[j] for j in range(3))
        for i in range(3)
    )


def build_exact_Ih():
    """Exact 120-element Coxeter group H_3 = I_h in Q(sqrt(5))^{3x3}."""
    ra = (ONE, ZERO, ZERO)
    rb = (Q5(Fraction(-1, 2)), PHI_INV * Q5(Fraction(1, 2)), -PHI * Q5(Fraction(1, 2)))
    rc = (ZERO, ZERO, ONE)
    gens = [refl_matrix(ra), refl_matrix(rb), refl_matrix(rc)]
    I3 = ((ONE, ZERO, ZERO), (ZERO, ONE, ZERO), (ZERO, ZERO, ONE))
    seen = {I3}
    mats = [I3]
    q = [I3]
    while q:
        cur = q.pop()
        for g in gens:
            nxt = mat_mul(g, cur)
            if nxt not in seen:
                seen.add(nxt)
                mats.append(nxt)
                q.append(nxt)
    assert len(mats) == 120, f"Expected 120, got {len(mats)}"
    I60 = [M for M in mats if mat_det(M) == ONE]
    assert len(I60) == 60
    return mats, I60


Ih_exact, I60_exact = build_exact_Ih()
# Fundamental cone basis in Q(sqrt(5))^3: W0 = (1, phi, 0), W1 = (0, 1, 0), W2 = (0, phi^2, 1)
W0 = (ONE, PHI, ZERO)
W1 = (ZERO, ONE, ZERO)
W2 = (ZERO, PHI2, ONE)
W_float = np.array([[c.to_float() for c in W] for W in (W0, W1, W2)], dtype=np.float64).T  # 3x3
W_float_inv = np.linalg.inv(W_float)
Ih_float = np.array([[[M[i][j].to_float() for j in range(3)] for i in range(3)] for M in Ih_exact], dtype=np.float64)


def q5_vec_to_float(v):
    return np.array([v[0].to_float(), v[1].to_float(), v[2].to_float()], dtype=np.float64)


def convert_polyhedron_to_q5(npy_path: str, tag: str, denom: int = 2000000):
    t0 = time.time()
    pts_f = np.load(npy_path)
    N_orig = len(pts_f)
    # Extract distinct I_h orbits and map each into our exact Coxeter fundamental cone (W0, W1, W2)
    used = np.zeros(N_orig, dtype=bool)
    orbit_specs = []  # list of (c0_num, c1_num, c2_num, denom_c, scale_num, scale_den)
    all_q5_pts = []

    for i in range(N_orig):
        if used[i]:
            continue
        p0 = pts_f[i]
        orb_f = np.einsum("gij,j->gi", Ih_float, p0)
        # Mark all points in pts_f matching orb_f
        dots = orb_f @ pts_f.T
        matched = np.unique(np.argmax(dots, axis=1))
        used[matched] = True

        # Find representative inside W0,W1,W2 cone (c >= 0)
        cs = (W_float_inv @ orb_f.T).T
        valid = np.where(np.all(cs >= -1e-6, axis=1))[0]
        assert len(valid) > 0, f"No fundamental cone representative found for orbit {i}!"
        best_g = valid[np.argmax(np.min(cs[valid], axis=1))]
        c_rep = np.maximum(cs[best_g], 0.0)
        # Snap tiny boundary coords to exact 0 to preserve stabilizer size!
        c_rep = np.where(c_rep < 1e-6, 0.0, c_rep)
        c_rep /= np.sum(c_rep)

        # Rationalize barycentric weights cleanly
        nums = [int(round(c_rep[k] * denom)) for k in range(3)]
        c_frac = [Fraction(nums[k], denom) for k in range(3)]

        # Exact vector v = c0*W0 + c1*W1 + c2*W2 in Q(sqrt(5))^3
        v_raw = tuple(
            Q5(c_frac[0]) * W0[d] + Q5(c_frac[1]) * W1[d] + Q5(c_frac[2]) * W2[d]
            for d in range(3)
        )
        n2_raw = vec_dot(v_raw, v_raw)
        n_float = math.sqrt(n2_raw.to_float())
        # Choose exact rational scale s = s_num / s_den >= sqrt(n2_raw) strictly, so ||v_raw / s||^2 <= 1 in Q(sqrt(5))!
        s_den = 10_000_000
        s_num = int(math.ceil(n_float * s_den))
        while not (Q5(Fraction(s_num * s_num, s_den * s_den)) - n2_raw).is_nonneg():
            s_num += 1
        s_q5 = Q5(Fraction(s_num, s_den))
        v_unit = tuple(v_raw[d] / s_q5 for d in range(3))
        # Exact check ||v_unit||^2 <= 1 in Q(sqrt(5))!
        assert (ONE - vec_dot(v_unit, v_unit)).is_nonneg(), "Norm check failed!"

        # Generate exact I_h orbit
        orb_set = set()
        for M in Ih_exact:
            orb_set.add(mat_vec(M, v_unit))
        orbit_specs.append({
            "c_nums": nums,
            "c_den": denom,
            "s_num": s_num,
            "s_den": s_den,
            "orbit_size": len(orb_set),
        })
        all_q5_pts.extend(sorted(orb_set, key=lambda v: tuple((c.a, c.b) for c in v)))

    assert len(all_q5_pts) == N_orig, f"Orbit size mismatch: {len(all_q5_pts)} vs {N_orig}"

    # Split into antipodal pairs X (n = N/2 hemisphere reps) with canonical lexicographic sign in Q(sqrt(5))
    def canon_sign(v):
        for c in v:
            if c != ZERO:
                return v if c.is_pos() else (-v[0], -v[1], -v[2])
        raise ValueError("Zero vector")

    hemi_set = set()
    for v in all_q5_pts:
        hemi_set.add(canon_sign(v))
    X_q5 = sorted(hemi_set, key=lambda v: tuple((c.a, c.b) for c in v))
    n = len(X_q5)
    assert 2 * n == N_orig

    # Float64 coordinates for ConvexHull & BPCG input
    X_f = np.array([q5_vec_to_float(v) for v in X_q5], dtype=np.float64)
    all_f = np.vstack([X_f, -X_f])
    hull = ConvexHull(all_f)
    r_in_f = float(np.min(-hull.equations[:, 3]))

    # Exact Q(sqrt(5)) inradius verification on distinct facet orbits!
    # Map each all_f vertex back to Q(sqrt(5))
    all_q5 = X_q5 + [(-v[0], -v[1], -v[2]) for v in X_q5]
    # Group facets by rounded distance and check ALL facet orbits exactly in Q(sqrt(5))!
    # Since P is I_h-invariant, every facet orbit has a unique representative; we check all unique (n_F^2, d_F^2) by taking one facet per I_h orbit!
    # Quick exact check: verify every hull simplex's exact Q(sqrt(5)) distance^2 >= r2_bound!
    r2_bound_num = int(math.floor((r_in_f * r_in_f - 1e-8) * 10**9))
    r2_bound = Fraction(r2_bound_num, 10**9)
    # Find representatives of I_h facet orbits using float centroid
    idx_map = {v: idx for idx, v in enumerate(all_q5)}
    facet_seen = set()
    exact_facet_reps = []
    min_r2_f = 1.0
    for simp in hull.simplices:
        # Canonical sorted triple of vertex indices
        a, b, c = int(simp[0]), int(simp[1]), int(simp[2])
        key = tuple(sorted((a, b, c)))
        if key in facet_seen:
            continue
        # Mark entire I_h orbit of this facet
        va, vb, vc = all_q5[a], all_q5[b], all_q5[c]
        for M in Ih_exact:
            ia = idx_map[mat_vec(M, va)]
            ib = idx_map[mat_vec(M, vb)]
            ic = idx_map[mat_vec(M, vc)]
            facet_seen.add(tuple(sorted((ia, ib, ic))))
        # Exact normal n_F = (vb - va) x (vc - va) in Q(sqrt(5))^3
        nF = vec_cross(vec_sub(vb, va), vec_sub(vc, va))
        dF = vec_dot(nF, va)
        if not dF.is_pos():
            nF = (-nF[0], -nF[1], -nF[2])
            dF = -dF
        nF2 = vec_dot(nF, nF)
        dF2 = dF * dF
        # Verify exact distance^2 = dF^2 / nF^2 >= r2_bound in Q(sqrt(5)):
        # i.e. dF^2 - r2_bound * nF^2 >= 0!
        assert (dF2 - Q5(r2_bound) * nF2).is_nonneg(), f"Exact facet distance below bound!"
        # Also verify exact half-space nF . v <= dF for ALL 2n vertices!
        for v in all_q5:
            assert (dF - vec_dot(nF, v)).is_nonneg(), "Facet half-space violated!"
        r2_val = dF2.to_float() / nF2.to_float()
        if r2_val < min_r2_f:
            min_r2_f = r2_val
        exact_facet_reps.append((a, b, c))

    # Build exact I60 orbits on n x n directly from exact Q(sqrt(5)) group action!
    hemi_idx = {v: idx for idx, v in enumerate(X_q5)}
    perm = np.zeros((60, n), dtype=np.int32)
    sgn = np.zeros((60, n), dtype=np.float64)
    for gi, M in enumerate(I60_exact):
        for i, v in enumerate(X_q5):
            mv = mat_vec(M, v)
            if mv in hemi_idx:
                perm[gi, i] = hemi_idx[mv]
                sgn[gi, i] = 1.0
            else:
                nmv = (-mv[0], -mv[1], -mv[2])
                perm[gi, i] = hemi_idx[nmv]
                sgn[gi, i] = -1.0

    orb_id = -np.ones((n, n), dtype=np.int32)
    orb_sgn = np.zeros((n, n), dtype=np.float64)
    orb_sizes = []
    cur_id = 0
    for i in range(n):
        for j in range(i, n):
            if orb_id[i, j] != -1:
                continue
            entries = {}
            for gi in range(60):
                pi, pj = int(perm[gi, i]), int(perm[gi, j])
                s = float(sgn[gi, i] * sgn[gi, j])
                entries[(pi, pj)] = entries.get((pi, pj), 0.0) + s
                entries[(pj, pi)] = entries.get((pj, pi), 0.0) + s
            if max(abs(val) for val in entries.values()) < 1e-8:
                for (pi, pj) in entries:
                    orb_id[pi, pj] = -2
            else:
                for (pi, pj), val in entries.items():
                    orb_id[pi, pj] = cur_id
                    orb_sgn[pi, pj] = 1.0 if val > 0 else -1.0
                orb_sizes.append(len(entries))
                cur_id += 1
    K = cur_id
    orb_sizes = np.array(orb_sizes, dtype=np.float64)
    G = X_f @ X_f.T
    valid = orb_id >= 0
    oid_f = orb_id[valid]
    osgn_f = orb_sgn[valid]
    inv_sqrt = 1.0 / np.sqrt(orb_sizes)
    y_G = np.bincount(oid_f, weights=G[valid] * osgn_f, minlength=K) * inv_sqrt

    # Save binary problem for bpcg_kg3_v3
    bin_path = f"prob_q5_{tag}.bin"
    with open(bin_path, "wb") as f:
        f.write(struct.pack("<ii", n, K))
        f.write(orb_id.tobytes())
        f.write(orb_sgn.tobytes())
        f.write(orb_sizes.tobytes())
        f.write(y_G.tobytes())

    # Save compact exact Q(sqrt(5)) polyhedron specification (just ~19 orbits + exact facet reps!)
    meta = {
        "tag": tag,
        "N": N_orig,
        "n": n,
        "K": K,
        "r2_exact_bound_num": r2_bound_num,
        "r2_exact_bound_den": 10**9,
        "r_in_float": math.sqrt(min_r2_f),
        "r2_float": min_r2_f,
        "num_facet_orbits": len(exact_facet_reps),
        "orbit_specs": orbit_specs,
        "exact_facet_reps": exact_facet_reps,
    }
    with open(f"poly_q5_{tag}.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(
        f">>> EXACT Q(sqrt(5)) POLYHEDRON [{tag}] ({time.time()-t0:.1f}s): "
        f"N={N_orig} (n={n}), K={K} orbits, {len(exact_facet_reps)} facet orbits, "
        f"ALL ||x_i||^2 <= 1 & ALL half-spaces CERTIFIED EXACTLY in Q(sqrt(5))! "
        f"r_in^2 >= {r2_bound_num}/10^9 = {min_r2_f:.7f} <<<",
        flush=True,
    )


if __name__ == "__main__":
    convert_polyhedron_to_q5("lse_pts_f10.npy", "f10")
    convert_polyhedron_to_q5("lse_pts_f12.npy", "f12")
