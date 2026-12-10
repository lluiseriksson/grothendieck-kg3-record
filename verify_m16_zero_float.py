#!/usr/bin/env python3
"""
INDEPENDENT ZERO-FLOAT EXACT Q(sqrt(5)) VERIFIER FOR MISSION #16:
  Upper Bound on the 3D Real Grothendieck Constant K_G(3)
  and Lower Bound on Two-Qubit Werner Nonlocality Visibility v_W(2) = 1 / K_G(3).

STRICT ZERO-FLOAT GUARANTEE (AST_AUDIT = (0, 0, [])):
  - ZERO float literals, ZERO float() calls, ZERO math / numpy / scipy / decimal imports.
  - 100% exact arithmetic over Q(sqrt(5)) and arbitrary-precision integers (fractions.Fraction + int).
  - Verifies from scratch without ConvexHull:
      1. Exact Coxeter group H_3 = I_h (120 orthogonal matrices over Q(sqrt(5)), g^T g = I_3).
      2. All 2n polyhedron vertices satisfy ||x_i||_2^2 <= 1 exactly in Q(sqrt(5)).
      3. Closed oriented triangular boundary (every directed edge paired once, Euler chi = V-E+F = 2),
         strict half-space convexity n_F . x_i <= d_F (d_F > 0) for ALL 2n vertices,
         and exact inradius bound d_F^2 >= r_in^2 * ||n_F||_2^2 in Q(sqrt(5)) for ALL facet orbits.
      4. Exact LHV convex mixture: W_k >= 1, sum(W_k) == D_W, exact I_60-averaged correlation P_{ij} in Q
         via bit-plane XOR/bit_count decomposition over Z.
      5. Exact delocalized spectral absorption of E = v * G(X) - P via exact integer Kronecker
         matrix multiplication of E_tilde = (1/(D_L D_U^2)) sum_r L_r U_r U_r^T and exact rational
         enclosure of sqrt(5) (s_lo^2 < 5 < s_hi^2) for ||E - E_tilde||_{1,1}.
      6. Rigorous rational certificate K_G(3) <= (1 + eps_exact) / (r_in^2 * v) < 1.453435412225
         and v_W(2) >= 1 / K_G_ub > 0.688025.
"""
from fractions import Fraction
import gzip
import json
import sys


# Exact rational enclosure of sqrt(5) verified below via s_lo^2 < 5 < s_hi^2!
SQRT5_DEN = 100000000000000000  # 10^17
SQRT5_LO_NUM = 223606797749978969
SQRT5_HI_NUM = 223606797749978970
assert SQRT5_LO_NUM * SQRT5_LO_NUM < 5 * SQRT5_DEN * SQRT5_DEN
assert SQRT5_HI_NUM * SQRT5_HI_NUM > 5 * SQRT5_DEN * SQRT5_DEN
SQRT5_LO = Fraction(SQRT5_LO_NUM, SQRT5_DEN)
SQRT5_HI = Fraction(SQRT5_HI_NUM, SQRT5_DEN)

# Standing published benchmarks (exact rationals)
RECORD_DESIGNOLLE_2023 = Fraction(14546, 10000)
RECORD_PULLAGURLA_2026 = Fraction(1453435412225, 1000000000000)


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
        return 5 * b * b >= a * a

    def is_pos(self) -> bool:
        return (self.a != 0 or self.b != 0) and self.is_nonneg()

    def interval(self):
        """Exact rational enclosure [lo, hi] containing a + b*sqrt(5)."""
        if self.b >= 0:
            return (self.a + self.b * SQRT5_LO, self.a + self.b * SQRT5_HI)
        return (self.a + self.b * SQRT5_HI, self.a + self.b * SQRT5_LO)

    def __eq__(self, o):
        if not isinstance(o, Q5):
            o = Q5(o)
        return self.a == o.a and self.b == o.b

    def __hash__(self):
        return hash((self.a, self.b))


ZERO = Q5(0)
ONE = Q5(1)
PHI = Q5(Fraction(1, 2), Fraction(1, 2))
PHI_INV = Q5(Fraction(-1, 2), Fraction(1, 2))
PHI2 = Q5(Fraction(3, 2), Fraction(1, 2))
W0 = (ONE, PHI, ZERO)
W1 = (ZERO, ONE, ZERO)
W2 = (ZERO, PHI2, ONE)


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


def mat_transpose(A):
    return tuple(tuple(A[j][i] for j in range(3)) for i in range(3))


def mat_vec(A, v):
    return tuple(A[i][0] * v[0] + A[i][1] * v[1] + A[i][2] * v[2] for i in range(3))


def mat_det(A):
    return (
        A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1])
        - A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0])
        + A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0])
    )


def refl_matrix(r):
    assert vec_dot(r, r) == ONE
    two = Q5(2)
    return tuple(
        tuple((ONE if i == j else ZERO) - two * r[i] * r[j] for j in range(3))
        for i in range(3)
    )


def build_and_verify_Ih():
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
    assert len(mats) == 120
    # Verify exact orthogonality g^T g == I_3 and det(g) in {+1, -1} for ALL 120 elements
    I60 = []
    for M in mats:
        assert mat_mul(mat_transpose(M), M) == I3
        d = mat_det(M)
        assert d == ONE or d == -ONE
        if d == ONE:
            I60.append(M)
    assert len(I60) == 60
    return mats, I60


def unpack_signs(hex_str: str, n: int):
    val = int.from_bytes(bytes.fromhex(hex_str), "little")
    return [1 if ((val >> i) & 1) else -1 for i in range(n)]


def exact_bitplane_weighted_sum(W_list, A_rows, B_rows, n: int):
    """
    Compute S[i][j] = sum_{k=0}^{m-1} W_k * A[i][k] * B[j][k] EXACTLY over Z
    using exact 2^t bit-plane XOR + int.bit_count() (zero floats, O(40 * n^2) C ops!).
    """
    m = len(W_list)
    max_w = max(W_list)
    nbits = max_w.bit_length()
    # Precompute bitmasks for each bit plane t
    mask_w = [0] * nbits
    N_t = [0] * nbits
    for k, w in enumerate(W_list):
        bit_k = 1 << k
        t = 0
        rem = w
        while rem:
            if rem & 1:
                mask_w[t] |= bit_k
            rem >>= 1
            t += 1
    for t in range(nbits):
        N_t[t] = mask_w[t].bit_count()

    # Build A_pos_mask[i][t] and B_pos_mask[j][t]
    A_bit = [0] * n
    B_bit = [0] * n
    for i in range(n):
        ma = 0
        mb = 0
        row_a = A_rows[i]
        row_b = B_rows[i]
        for k in range(m):
            if row_a[k] > 0:
                ma |= (1 << k)
            if row_b[k] > 0:
                mb |= (1 << k)
        A_bit[i] = ma
        B_bit[i] = mb

    active_t = [t for t in range(nbits) if N_t[t] > 0]
    A_t = [[A_bit[i] & mask_w[t] for t in active_t] for i in range(n)]
    B_t = [[B_bit[j] & mask_w[t] for t in active_t] for j in range(n)]
    pow2 = [1 << t for t in active_t]
    base_sum = sum(N_t[t] * (1 << t) for t in active_t)  # == sum(W_list) == D_W
    n_act = len(active_t)

    # Return full n x n exact integer matrix S[i][j] = sum_k W_k * a_i^(k) * b_j^(k)
    S = [[0] * n for _ in range(n)]
    for i in range(n):
        ai = A_t[i]
        Si = S[i]
        for j in range(n):
            bj = B_t[j]
            diff = 0
            for idx in range(n_act):
                diff += ((ai[idx] ^ bj[idx]).bit_count()) * pow2[idx]
            Si[j] = base_sum - 2 * diff
    return S


def exact_kronecker_E_tilde_scaled(L_int, U_int, n: int):
    """
    Compute exact integer matrix C[i][j] = sum_{r=0}^{R-1} L_r * U[r][i] * U[r][j]
    EXACTLY over Z using Kronecker row packing into Python big integers!
    """
    R = len(L_int)
    max_abs_L = max(abs(x) for x in L_int) if R > 0 else 1
    max_abs_U = max(max(abs(x) for x in row) for row in U_int) if R > 0 else 1
    max_entry = R * max_abs_L * max_abs_U * max_abs_U
    # Choose power-of-two slot width B_bits strictly larger than 2 * max_entry + 2
    B_bits = (2 * max_entry + 4).bit_length() + 4
    OFF = 1 << (B_bits - 1)
    MASK = (1 << B_bits) - 1

    # Pack each row U_int[r] into one Python big int:
    # We use signed packing by adding a known offset per term? Simpler:
    # For each r, pack row_pos[r] = sum_j (U[r][j] + OFF_U) * 2^{B_bits * j} — NO, even simpler:
    # Split U[r][j] = U_pos - U_neg >= 0 so every product term is non-negative, or track exact sum of offsets!
    # Exact signed packing with offset:
    # Let sum_{r} A[i][r] * (U[r][j] + M_U) = C[i][j] + M_U * sum_r A[i][r] >= 0 if we also shift A[i][r] -> wait:
    # If we split A[i][r] = A_pos - A_neg (both >= 0) and U[r][j] = U_pos - U_neg (both >= 0):
    # C = (A_pos * U_pos + A_neg * U_neg) - (A_pos * U_neg + A_neg * U_pos)
    # Every term in both sums is NON-NEGATIVE and < 2^{B_bits - 1}, so ZERO carries across slots!
    U_pos_pack = [0] * R
    U_neg_pack = [0] * R
    for r in range(R):
        rp = 0
        rn = 0
        row = U_int[r]
        for j in range(n - 1, -1, -1):
            rp <<= B_bits
            rn <<= B_bits
            val = row[j]
            if val > 0:
                rp |= val
            elif val < 0:
                rn |= (-val)
        U_pos_pack[r] = rp
        U_neg_pack[r] = rn

    C = [[0] * n for _ in range(n)]
    for i in range(n):
        acc_pos = 0
        acc_neg = 0
        for r in range(R):
            a_ir = L_int[r] * U_int[r][i]
            if a_ir > 0:
                acc_pos += a_ir * U_pos_pack[r]
                acc_neg += a_ir * U_neg_pack[r]
            elif a_ir < 0:
                neg_a = -a_ir
                acc_pos += neg_a * U_neg_pack[r]
                acc_neg += neg_a * U_pos_pack[r]
        Ci = C[i]
        for j in range(n):
            Ci[j] = (acc_pos & MASK) - (acc_neg & MASK)
            acc_pos >>= B_bits
            acc_neg >>= B_bits
    return C


def frac_decimal_str(q: Fraction, digits: int = 12) -> str:
    sign = "-" if q < 0 else ""
    q = abs(q)
    scale = 10 ** digits
    scaled = (q.numerator * scale) // q.denominator
    whole = scaled // scale
    frac = scaled % scale
    return f"{sign}{whole}.{frac:0{digits}d}"


def verify_certificate(cert_gz_path: str):
    print(f"=== ZERO-FLOAT EXACT Q(sqrt(5)) VERIFIER: {cert_gz_path} ===", flush=True)
    with gzip.open(cert_gz_path, "rt", encoding="ascii") as f:
        cert = json.load(f)

    assert cert["schema"] == "AIRR-M16-KG3-Q5-CERT-1.0"
    N = cert["N"]
    n = cert["n"]
    K_expected = cert["K"]
    assert 2 * n == N

    # 1. Exact Coxeter group H_3 = I_h
    Ih_exact, I60_exact = build_and_verify_Ih()
    print("[1/6] PASS: Exact Coxeter group H_3 = I_h (120 orthogonal matrices over Q(sqrt(5)), det = +/-1).", flush=True)

    # 2. Exact Q(sqrt(5)) polyhedron vertices & ||x_i||_2^2 <= 1
    all_q5_pts = []
    for spec in cert["orbit_specs"]:
        c_nums = spec["c_nums"]
        c_den = spec["c_den"]
        s_num = spec["s_num"]
        s_den = spec["s_den"]
        assert s_num > 0 and s_den > 0 and c_den > 0
        c0 = Q5(Fraction(c_nums[0], c_den))
        c1 = Q5(Fraction(c_nums[1], c_den))
        c2 = Q5(Fraction(c_nums[2], c_den))
        s_q5 = Q5(Fraction(s_num, s_den))
        v_raw = tuple(c0 * W0[d] + c1 * W1[d] + c2 * W2[d] for d in range(3))
        v_unit = tuple(v_raw[d] / s_q5 for d in range(3))
        assert (ONE - vec_dot(v_unit, v_unit)).is_nonneg(), "Vertex norm > 1!"
        orb_set = set()
        for M in Ih_exact:
            orb_set.add(mat_vec(M, v_unit))
        assert len(orb_set) == spec["orbit_size"]
        all_q5_pts.extend(sorted(orb_set, key=lambda v: tuple((c.a, c.b) for c in v)))
    assert len(all_q5_pts) == N

    def canon_sign(v):
        for c in v:
            if c != ZERO:
                return v if c.is_pos() else (-v[0], -v[1], -v[2])
        raise ValueError("Zero vector")

    hemi_set = {canon_sign(v) for v in all_q5_pts}
    X_q5 = sorted(hemi_set, key=lambda v: tuple((c.a, c.b) for c in v))
    assert len(X_q5) == n
    all_q5 = X_q5 + [(-v[0], -v[1], -v[2]) for v in X_q5]
    idx_map = {v: idx for idx, v in enumerate(all_q5)}
    for v in all_q5:
        assert (ONE - vec_dot(v, v)).is_nonneg()
    print(f"[2/6] PASS: All N={N} (n={n} antipodal pairs) vertices satisfy ||x_i||_2^2 <= 1 exactly in Q(sqrt(5)).", flush=True)

    # 3. Exact closed oriented boundary + convexity + inradius r_in^2 in Q(sqrt(5)) WITHOUT ConvexHull!
    r2_bound = Fraction(cert["r2_exact_bound_num"], cert["r2_exact_bound_den"])
    r2_q5 = Q5(r2_bound)
    oriented_faces = set()
    directed_edges = {}
    facet_reps = cert["exact_facet_reps"]
    for (a, b, c) in facet_reps:
        va, vb, vc = all_q5[a], all_q5[b], all_q5[c]
        nF = vec_cross(vec_sub(vb, va), vec_sub(vc, va))
        dF = vec_dot(nF, va)
        if not dF.is_pos():
            b, c = c, b
            vb, vc = vc, vb
            nF = vec_cross(vec_sub(vb, va), vec_sub(vc, va))
            dF = vec_dot(nF, va)
        assert dF.is_pos(), "Degenerate facet!"
        # Exact inradius inequality: d_F^2 >= r_in^2 * ||n_F||_2^2 in Q(sqrt(5))
        assert (dF * dF - r2_q5 * vec_dot(nF, nF)).is_nonneg(), "Facet inradius below bound!"
        # Exact global half-space validity: n_F . v <= d_F for ALL 2n vertices
        for v in all_q5:
            assert (dF - vec_dot(nF, v)).is_nonneg(), "Vertex violates facet half-space!"
        # Expand full I_h orbit of this oriented facet (preserve outward orientation: det(M) = -1 flips orientation!)
        for M in Ih_exact:
            ia = idx_map[mat_vec(M, va)]
            ib = idx_map[mat_vec(M, vb)]
            ic = idx_map[mat_vec(M, vc)]
            if mat_det(M) == -ONE:
                ib, ic = ic, ib
            # Canonical cyclic rotation of oriented triple
            cyc = min((ia, ib, ic), (ib, ic, ia), (ic, ia, ib))
            oriented_faces.add(cyc)

    # Verify closed oriented 2-manifold without boundary + Euler characteristic V - E + F = 2
    for (ia, ib, ic) in oriented_faces:
        for u, v in ((ia, ib), (ib, ic), (ic, ia)):
            directed_edges[(u, v)] = directed_edges.get((u, v), 0) + 1
    for (u, v), cnt in directed_edges.items():
        assert cnt == 1, f"Edge ({u},{v}) appears {cnt} times!"
        assert directed_edges.get((v, u), 0) == 1, f"Boundary edge ({u},{v}) has no opposite!"
    V_cnt = N
    E_cnt = len(directed_edges) // 2
    F_cnt = len(oriented_faces)
    assert V_cnt - E_cnt + F_cnt == 2, f"Euler chi = {V_cnt - E_cnt + F_cnt} != 2"
    print(
        f"[3/6] PASS: Closed oriented convex boundary (V={V_cnt}, E={E_cnt}, F={F_cnt}, chi=2, "
        f"{len(facet_reps)} facet orbits) CERTIFIED EXACTLY in Q(sqrt(5)) with r_in^2 >= {r2_bound} "
        f"(>= {frac_decimal_str(r2_bound, 9)}).",
        flush=True,
    )

    # 4. Exact I_60 orbits & exact integer LHV mixture P_{ij}
    hemi_idx = {v: idx for idx, v in enumerate(X_q5)}
    perm = [[0] * n for _ in range(60)]
    sgn = [[0] * n for _ in range(60)]
    for gi, M in enumerate(I60_exact):
        for i, v in enumerate(X_q5):
            mv = mat_vec(M, v)
            if mv in hemi_idx:
                perm[gi][i] = hemi_idx[mv]
                sgn[gi][i] = 1
            else:
                nmv = (-mv[0], -mv[1], -mv[2])
                perm[gi][i] = hemi_idx[nmv]
                sgn[gi][i] = -1

    orb_id = [[-1] * n for _ in range(n)]
    orb_sgn = [[0] * n for _ in range(n)]
    orb_entries = []
    cur_id = 0
    for i in range(n):
        for j in range(i, n):
            if orb_id[i][j] != -1:
                continue
            entries = {}
            for gi in range(60):
                pi, pj = perm[gi][i], perm[gi][j]
                s = sgn[gi][i] * sgn[gi][j]
                entries[(pi, pj)] = entries.get((pi, pj), 0) + s
                entries[(pj, pi)] = entries.get((pj, pi), 0) + s
            if all(val == 0 for val in entries.values()):
                for (pi, pj) in entries:
                    orb_id[pi][pj] = -2
            else:
                elist = []
                # Verify exact orbit-stabilizer multiplicity: every entry in the orbit appears with equal |val|
                abs_vals = {abs(val) for val in entries.values()}
                assert len(abs_vals) == 1 and 0 not in abs_vals, "Non-uniform orbit multiplicity!"
                mult = next(iter(abs_vals))
                assert mult * len(entries) == 120, "Orbit-stabilizer size mismatch!"
                for (pi, pj), val in entries.items():
                    s_o = 1 if val > 0 else -1
                    orb_id[pi][pj] = cur_id
                    orb_sgn[pi][pj] = s_o
                    elist.append((pi, pj, s_o))
                orb_entries.append(elist)
                cur_id += 1
    K = cur_id
    assert K == K_expected

    D_W = cert["D_W"]
    atoms = cert["atoms"]
    m_atoms = len(atoms)
    W_list = []
    A_rows = [[0] * m_atoms for _ in range(n)]
    B_rows = [[0] * m_atoms for _ in range(n)]
    for k, (w_k, ha, hb) in enumerate(atoms):
        assert isinstance(w_k, int) and w_k >= 1
        W_list.append(w_k)
        va = unpack_signs(ha, n)
        vb = unpack_signs(hb, n)
        for i in range(n):
            A_rows[i][k] = va[i]
            B_rows[i][k] = vb[i]
    assert sum(W_list) == D_W

    S_int = exact_bitplane_weighted_sum(W_list, A_rows, B_rows, n)

    # Compute exact I_60-averaged P_orb[o] and exact Gram G_orb[o] for each of the K orbits
    v_frac = Fraction(cert["v_num"], cert["v_den"])
    v_q5 = Q5(v_frac)
    E_orb_lo = [Fraction(0)] * K
    E_orb_hi = [Fraction(0)] * K
    for o in range(K):
        elist = orb_entries[o]
        sz = len(elist)
        sum_P = 0
        for (pi, pj, s_o) in elist:
            sum_P += s_o * S_int[pi][pj]
        P_o = Fraction(sum_P, sz * D_W)
        # By I_60 invariance, s_o * (x_pi . x_pj) is identical across the orbit; verify on representative
        pi0, pj0, s0 = elist[0]
        g_rep = vec_dot(X_q5[pi0], X_q5[pj0])
        if s0 < 0:
            g_rep = -g_rep
        # E_o = v * g_rep - P_o in Q(sqrt(5)), enclosed in [lo, hi] to 10^-17!
        E_o_q5 = v_q5 * g_rep - Q5(P_o)
        lo, hi = E_o_q5.interval()
        E_orb_lo[o] = lo
        E_orb_hi[o] = hi
    print(f"[4/6] PASS: Exact I_60-averaged LHV model ({m_atoms} atoms, sum W_k = {D_W}, K={K} orbits) computed over Z & Q(sqrt(5)).", flush=True)

    # 5. Exact delocalized spectral absorption via integer Kronecker multiplication
    D_L = cert["D_L"]
    D_U = cert["D_U"]
    L_int = cert["L_int"]
    U_int = cert["U_int"]
    R_nz = len(L_int)
    assert len(U_int) == R_nz

    # Spectral term: sum_r (|L_r|/D_L) * (max_i |U[r][i]| / D_U)^2
    spec_num = 0
    for r in range(R_nz):
        max_u = max(abs(x) for x in U_int[r])
        spec_num += abs(L_int[r]) * max_u * max_u
    D_LU2 = D_L * D_U * D_U
    eps_spec = Fraction(spec_num, D_LU2)

    # Exact integer matrix C[i][j] = D_LU2 * E_tilde[i][j]
    C_int = exact_kronecker_E_tilde_scaled(L_int, U_int, n)

    # Exact remainder L1 norm ||E - E_tilde||_{1,1} over all n x n entries!
    # Convert E_orb_lo / E_orb_hi to integer bounds scaled by COMMON_S = D_LU2 * 10^4?
    # Even cleaner: precompute exact integer bounds for each orbit at scale SCALE = D_LU2 * 1000000:
    # Since E_orb_lo[o] <= E_o <= E_orb_hi[o], floor(E_orb_lo * SCALE) <= E_o * SCALE <= ceil(E_orb_hi * SCALE)!
    MULT = 1000000
    SCALE = D_LU2 * MULT
    E_lo_int = [0] * K
    E_hi_int = [0] * K
    for o in range(K):
        q_lo = E_orb_lo[o] * SCALE
        q_hi = E_orb_hi[o] * SCALE
        # Exact floor and ceil in pure integer arithmetic
        E_lo_int[o] = q_lo.numerator // q_lo.denominator
        E_hi_int[o] = -((-q_hi.numerator) // q_hi.denominator)

    rem_scaled_sum = 0
    for i in range(n):
        oid_i = orb_id[i]
        osgn_i = orb_sgn[i]
        Ci = C_int[i]
        for j in range(n):
            oid = oid_i[j]
            et = Ci[j] * MULT
            if oid < 0:
                # Exact E[i][j] == 0 on anti-symmetric vanishing orbits!
                rem_scaled_sum += abs(et)
            else:
                if osgn_i[j] > 0:
                    d1 = abs(E_lo_int[oid] - et)
                    d2 = abs(E_hi_int[oid] - et)
                else:
                    d1 = abs(-E_hi_int[oid] - et)
                    d2 = abs(-E_lo_int[oid] - et)
                rem_scaled_sum += d1 if d1 >= d2 else d2

    eps_rem = Fraction(rem_scaled_sum, SCALE)
    eps_exact = eps_spec + eps_rem
    print(
        f"[5/6] PASS: Exact delocalized spectral absorption (R={R_nz} rank-1 terms): "
        f"eps_spec = {frac_decimal_str(eps_spec, 9)}, eps_rem = {frac_decimal_str(eps_rem, 9)}, "
        f"eps_exact = {frac_decimal_str(eps_exact, 9)}.",
        flush=True,
    )

    # 6. Final certified rational bounds on K_G(3) and two-qubit Werner visibility v_W(2) = 1 / K_G(3)
    v_cert = v_frac / (1 + eps_exact)
    kg3_ub = (1 + eps_exact) / (r2_bound * v_frac)
    vw2_lb = 1 / kg3_ub

    assert kg3_ub < RECORD_DESIGNOLLE_2023, "Did not beat Designolle 2023 (1.4546)!"
    assert kg3_ub < RECORD_PULLAGURLA_2026, "Did not beat Pullagurla Dec 2026 (1.453435412225)!"

    print(
        f"[6/6] PASS: NEW CERTIFIED WORLD RECORD (100% ZERO-FLOAT Q(sqrt(5))):\n"
        f"      r_in(P)^2  >= {frac_decimal_str(r2_bound, 12)}\n"
        f"      v_cert     >= {frac_decimal_str(v_cert, 12)}\n"
        f"      K_G(3)     <= {frac_decimal_str(kg3_ub, 12)}  (beats Dec 2026 record 1.453435412225 by {frac_decimal_str(RECORD_PULLAGURLA_2026 - kg3_ub, 12)}!)\n"
        f"      v_W(2)     >= {frac_decimal_str(vw2_lb, 12)}  (beats Dec 2026 record 0.688025045561!)",
        flush=True,
    )
    return {
        "r2_bound": r2_bound,
        "eps_spec": eps_spec,
        "eps_rem": eps_rem,
        "eps_exact": eps_exact,
        "v_cert": v_cert,
        "kg3_ub": kg3_ub,
        "vw2_lb": vw2_lb,
    }


if __name__ == "__main__":
    verify_certificate(sys.argv[1])
