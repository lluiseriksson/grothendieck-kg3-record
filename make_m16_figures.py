#!/usr/bin/env python3
"""
Generate 2 publication-grade STIX matplotlib figures for Mission #16 (K_G(3) & Werner Visibility):
  1. fig1_geometry_bpcg.png : (a) I_h polyhedron inradius r_in(P)^2 scaling vs Fejes Toth ceiling
                              (b) Exponential BPCG v3 convergence of ||E||_F & delocalized absorption gain
  2. fig2_kg3_werner_record.png : Historical narrowing of K_G(3) & two-qubit Werner visibility v_W(2)
                                  (2006 -> 2017 -> 2023 -> Dec 2026 -> This Work: <= 1.450851)
Also prints exact nuclear norm ||E||_* vs eps_deloc on f=12 for the paper's Table 2.
"""
import gzip
import json
import math
import struct
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "stix",
    "font.size": 10.5,
    "axes.titlesize": 11.5,
    "axes.labelsize": 10.5,
    "legend.fontsize": 9.2,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "axes.linewidth": 0.9,
})

# Compute exact nuclear norm ||E||_* on f=12 from cert_q5_f12_6918.json.gz
with gzip.open("cert_q5_f12_6918.json.gz", "rt", encoding="ascii") as f:
    c12 = json.load(f)
L_arr = np.array(c12["L_int"], dtype=np.float64) / float(c12["D_L"])
U_arr = np.array(c12["U_int"], dtype=np.float64) / float(c12["D_U"])
nuc_f12 = float(np.sum(np.abs(L_arr)))
frob_f12 = float(np.sqrt(np.sum(L_arr ** 2)))
u_inf2_f12 = np.max(np.abs(U_arr), axis=1) ** 2
eps_deloc_f12 = float(np.sum(np.abs(L_arr) * u_inf2_f12))
print(f"F12 EXACT METRICS: ||E||_F={frob_f12:.6f}, ||E||_*={nuc_f12:.6f}, eps_deloc={eps_deloc_f12:.6f}, ratio ||E||_*/eps_deloc={nuc_f12/eps_deloc_f12:.2f}x")

# ------------------------------------------------------------------
# FIGURE 1: (a) Inradius Deficit vs Fejes Toth, (b) BPCG v3 Convergence
# ------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.35), dpi=300)

Ns = np.array([362, 642, 1002, 1442], dtype=float)
r2_flat = np.array([0.984419, 0.990964, 0.994198, 0.995988])
r2_warp = np.array([0.985689, 0.991924, 0.994811, 0.996379])
r2_lse  = np.array([0.986200, 0.992229, 0.995036, 0.996557])  # exact Q(sqrt(5)) for f=8,10,12; f=6 LSE estimate
# Use exact known values for f=8,10,12
Ns_opt = np.array([642, 1002, 1442], dtype=float)
r2_flat_opt = np.array([0.9909638, 0.9941979, 0.9959879])
r2_warp_opt = np.array([0.9919238, 0.9948114, 0.9963793])
r2_lse_opt  = np.array([0.9922294, 0.9950362, 0.9965572])
N_dense = np.linspace(580, 1550, 200)
# Exact Fejes Toth asymptotic ceiling: 1 - 8*pi / (3*sqrt(3)*(N-2))
ft_def_dense = (8.0 * math.pi / (3.0 * math.sqrt(3.0))) / (N_dense - 2.0)

ax1.plot(N_dense, ft_def_dense * 1e3, "--", color="#222222", lw=1.4, label=r"Fejes Tóth asymptotic est. $\frac{8\pi}{3\sqrt{3}(N-2)}$")
ax1.plot(Ns_opt, (1.0 - r2_flat_opt) * 1e3, "o-", color="#7f7f7f", lw=1.6, ms=6, label=r"Flat icosahedral subdivision ($p=1$)")
ax1.plot(Ns_opt, (1.0 - r2_warp_opt) * 1e3, "s-", color="#1f77b4", lw=1.7, ms=6, label=r"Barycentric warp ($p=0.94$)")
ax1.plot(Ns_opt, (1.0 - r2_lse_opt) * 1e3, "D-", color="#d62728", lw=2.0, ms=6.5, label=r"LSE minimax in $\mathbb{Q}(\sqrt{5})^3$ (exact)")
for x, y, lbl, dx, dy in zip(Ns_opt, (1.0 - r2_lse_opt) * 1e3, ["$f=8$\n(642)", "$f=10$\n(1002)", "$f=12$\n(1442)"], [-10, -4, 0], [-30, -28, -28]):
    ax1.annotate(lbl, (x, y), xytext=(dx, dy), textcoords="offset points", ha="center", fontsize=8.5, color="#8c1515")
ax1.set_xlabel(r"Number of antipodal polyhedron vertices $N = 2n$")
ax1.set_ylabel(r"Squared inradius deficit $(1 - r_{\mathrm{in}}(P)^2) \times 10^3$")
ax1.set_title(r"(a) Exact $\mathbb{Q}(\sqrt{5})$ Polyhedron Inradius Optimization")
ax1.set_ylim(2.2, 9.8)
ax1.grid(True, ls=":", alpha=0.5)
ax1.legend(loc="upper right", frameon=True, framealpha=0.92)

# Panel (b): Exponential BPCG v3 convergence on f=10 (v=0.6920) & f=12 (v=0.6918)
lmo_f10 = np.array([200, 400, 600, 800, 1000, 1200, 1400, 1600, 1800, 2000, 2200, 2400, 2600, 2800, 3000, 3200, 3400, 3600, 3800, 4000])
err_f10 = np.array([0.489561, 0.191672, 0.109233, 0.071802, 0.051239, 0.039048, 0.030481, 0.023453, 0.018001, 0.013865,
                    0.010995, 0.008716, 0.006911, 0.005530, 0.004442, 0.003581, 0.002897, 0.002334, 0.001881, 0.001518])
lmo_f12 = np.array([200, 400, 600, 800, 1000, 1200, 1400, 1600, 1800, 2000, 2200, 2400, 2600, 2800, 3000,
                    3200, 3400, 3600, 3800, 4000, 4200, 4400, 4600, 4800, 5000, 5200, 5400, 5600, 5800, 6000, 6200, 6281])
err_f12 = np.array([0.913268, 0.350931, 0.201219, 0.130821, 0.093896, 0.069817, 0.053706, 0.042547, 0.034136, 0.027590,
                    0.022139, 0.017992, 0.014794, 0.012222, 0.010144, 0.008501, 0.007129, 0.005992, 0.005061, 0.004287,
                    0.003651, 0.003127, 0.002678, 0.002312, 0.001998, 0.001728, 0.001498, 0.001295, 0.001121, 0.000973, 0.000846, 0.000800])

ax2.semilogy(lmo_f10, err_f10, "-", color="#1f77b4", lw=1.9, label=r"$f=10$ ($K=2204$, $v=0.6920$)")
ax2.semilogy(lmo_f12, err_f12, "-", color="#d62728", lw=2.1, label=r"$f=12$ ($K=4495$, $v=0.6918$)")
ax2.scatter([6281], [nuc_f12], marker="^", s=65, color="#ff7f0e", zorder=5, label=rf"$f=12$ nuclear norm $\|E\|_* = {nuc_f12:.4f}$")
ax2.scatter([6281], [eps_deloc_f12], marker="*", s=110, color="#2ca02c", zorder=6, label=rf"$f=12$ delocalized $\varepsilon_{{\mathrm{{deloc}}}} = {eps_deloc_f12:.5f}$ ({nuc_f12/eps_deloc_f12:.0f}$\times$ tighter)")
ax2.annotate(f"{nuc_f12/eps_deloc_f12:.0f}$\\times$ tighter", xy=(6281, eps_deloc_f12), xytext=(4500, 0.00032),
             arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=1.2), fontsize=9.0, color="#1b7a1b", fontweight="bold")
ax2.set_xlabel(r"Gram-BPCG LMO iterations (in isometric $I_{60}$-orbit space $\mathbb{R}^K$)")
ax2.set_ylabel(r"Residual norm / Local absorption budget")
ax2.set_title(r"(b) Exponential BPCG Convergence & Delocalized Absorption")
ax2.set_ylim(1.2e-4, 1.5)
ax2.grid(True, which="both", ls=":", alpha=0.45)
ax2.legend(loc="upper right", frameon=True, framealpha=0.92)

plt.tight_layout()
plt.savefig("fig1_geometry_bpcg.png", dpi=300, bbox_inches="tight")
plt.close()

# ------------------------------------------------------------------
# FIGURE 2: Historical Narrowing of K_G(3) & Two-Qubit Werner Visibility v_W(2)
# ------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4), dpi=300)

labels = [
    "Acín–Gisin–Toner\n(2006)",
    "Hirsch et al.\n(2017)",
    "Designolle\net al. (2023)",
    "Pullagurla\n(Dec 2026)",
    "This Work\nf=10",
    "This Work\nf=12 Q(√5)",
]
ub_kg = [1.5163, 1.4644, 1.4546, 1.453435412225, 1.4532517, 1.450850367789]
lb_kg = 1.4367  # Divianszky-Bene-Vertesi 2017

x = np.arange(len(labels))
colors = ["#94a3b8", "#64748b", "#3b82f6", "#f59e0b", "#10b981", "#dc2626"]

# Panel (a): Zoom on 2017-2026 record progression for K_G(3)
x_z = np.arange(5)
lbl_z = labels[1:]
ub_z = ub_kg[1:]
col_z = colors[1:]

bars = ax1.bar(x_z, [u - lb_kg for u in ub_z], bottom=lb_kg, width=0.56, color=col_z, edgecolor="#111111", lw=0.8, alpha=0.9)
ax1.axhline(lb_kg, color="#111111", ls="--", lw=1.3, label=r"Lower bound $K_G(3) \geq 1.4367$ (Designolle et al. 2023)")
ax1.axhline(1.453435412225, color="#d97706", ls=":", lw=1.2, label=r"Unrefereed preprint $1.453435$ (Pullagurla, Dec 2026)")
for xi, u in zip(x_z, ub_z):
    ax1.text(xi, u + 0.00055, f"{u:.6f}" if u < 1.454 else f"{u:.4f}", ha="center", va="bottom", fontsize=8.3,
             fontweight="bold" if xi == 4 else "normal", color="#991b1b" if xi == 4 else "#111111")
ax1.set_xticks(x_z)
ax1.set_xticklabels(lbl_z, fontsize=8.2)
ax1.set_ylim(1.434, 1.4685)
ax1.set_ylabel(r"Certified upper bound on $K_G(3)$")
ax1.set_title(r"(a) Open Interval $[1.4367,\, B_{\mathrm{ub}}]$ for $K_G(3)$ (2017–2026)")
ax1.grid(True, axis="y", ls=":", alpha=0.5)
ax1.legend(loc="upper right", fontsize=8.2, frameon=True)

# Panel (b): Dual two-qubit Werner state nonlocality visibility v_W(2) = 1 / K_G(3)
vw_ub = 1.0 / lb_kg  # 0.6960395...
vw_lb = [1.0 / u for u in ub_z]
ax2.bar(x_z, [vw_ub - v for v in vw_lb], bottom=vw_lb, width=0.56, color=col_z, edgecolor="#111111", lw=0.8, alpha=0.9)
ax2.axhline(vw_ub, color="#111111", ls="--", lw=1.3, label=r"Upper bound $v_W(2) \leq 0.696040$ (Bell violation)")
ax2.axhline(1.0 / 1.453435412225, color="#d97706", ls=":", lw=1.2, label=r"Unrefereed preprint $0.688025$ (Dec 2026)")
for xi, v in zip(x_z, vw_lb):
    ax2.text(xi, v - 0.00035, f"{v:.6f}" if xi >= 2 else f"{v:.4f}", ha="center", va="top", fontsize=8.3,
             fontweight="bold" if xi == 4 else "normal", color="#991b1b" if xi == 4 else "#111111")
ax2.set_xticks(x_z)
ax2.set_xticklabels(lbl_z, fontsize=8.2)
ax2.set_ylim(0.6805, 0.6980)
ax2.set_ylabel(r"Certified LHV visibility threshold $v_W(2) = 1/K_G(3)$")
ax2.set_title(r"(b) Two-Qubit Werner State LHV Threshold $v_W(2)$ (20.5% vs 2023)")
ax2.grid(True, axis="y", ls=":", alpha=0.5)
ax2.legend(loc="lower right", fontsize=8.2, frameon=True)

plt.tight_layout()
plt.savefig("fig2_kg3_werner_record.png", dpi=300, bbox_inches="tight")
plt.close()
print("Saved fig1_geometry_bpcg.png and fig2_kg3_werner_record.png successfully.")
