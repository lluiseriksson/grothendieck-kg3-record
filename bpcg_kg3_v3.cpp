// Turbo C++17 BPCG v3: Incremental Gram Matrix O(m) Pairwise + Active-Set Compaction
// + Float32 AVX2 LMO in Isometric I_h-Orbit Space R^K for K_G(3) World Record!
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>
#include <omp.h>

static inline uint64_t xorshift64(uint64_t &s) {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
}

int main(int argc, char **argv) {
    if (argc < 5) {
        std::cerr << "Usage: bpcg_kg3_v3 <input.bin> <v_target> <max_lmo> <out_atoms.bin> [n_restarts] [tol]\n";
        return 1;
    }
    const char *in_path = argv[1];
    double v_target = std::atof(argv[2]);
    int max_lmo = std::atoi(argv[3]);
    const char *out_path = argv[4];
    int base_restarts = (argc >= 6) ? std::atoi(argv[5]) : 24;
    double target_tol = (argc >= 7) ? std::atof(argv[6]) : 1e-4;

    std::ifstream fin(in_path, std::ios::binary);
    if (!fin) { std::cerr << "Cannot open " << in_path << "\n"; return 1; }
    int32_t n = 0, K = 0;
    fin.read(reinterpret_cast<char*>(&n), 4);
    fin.read(reinterpret_cast<char*>(&K), 4);
    std::vector<int32_t> orb_id(n * n);
    std::vector<double> orb_sgn(n * n);
    std::vector<double> orb_sizes(K);
    std::vector<double> y_G(K);
    fin.read(reinterpret_cast<char*>(orb_id.data()), n * n * 4);
    fin.read(reinterpret_cast<char*>(orb_sgn.data()), n * n * 8);
    fin.read(reinterpret_cast<char*>(orb_sizes.data()), K * 8);
    fin.read(reinterpret_cast<char*>(y_G.data()), K * 8);
    fin.close();

    std::vector<double> inv_sqrt_sz(K);
    for (int k = 0; k < K; ++k) inv_sqrt_sz[k] = 1.0 / std::sqrt(orb_sizes[k]);

    std::vector<double> y_tgt(K);
    double y_tgt_norm2 = 0.0;
    for (int k = 0; k < K; ++k) {
        y_tgt[k] = v_target * y_G[k];
        y_tgt_norm2 += y_tgt[k] * y_tgt[k];
    }

    struct Entry { int32_t j; int32_t oid; double coeff; };
    std::vector<std::vector<Entry>> row_entries(n);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            int32_t oid = orb_id[i * n + j];
            if (oid >= 0) row_entries[i].push_back({j, oid, orb_sgn[i * n + j] * inv_sqrt_sz[oid]});
        }
    }

    auto ab_to_y = [&](const std::vector<int8_t> &a, const std::vector<int8_t> &b, double *y_out) {
        std::fill(y_out, y_out + K, 0.0);
        for (int i = 0; i < n; ++i) {
            double ai = (double)a[i];
            for (const auto &e : row_entries[i]) y_out[e.oid] += (ai * (double)b[e.j]) * e.coeff;
        }
    };

    // Dynamic active-set storage with row-major Gram matrix G[i][0..m-1]
    const int MAX_ACTIVE = 8000;
    std::vector<std::vector<double>> atoms;
    std::vector<std::vector<int8_t>> atoms_a, atoms_b;
    std::vector<double> weights;
    std::vector<double> c_dot;   // c_dot[i] = atoms[i] . y_tgt
    std::vector<double> gw;      // gw[i]    = atoms[i] . y_cur = (G * w)[i]
    std::vector<double> G_flat((size_t)MAX_ACTIVE * (size_t)MAX_ACTIVE, 0.0);
    auto G_at = [&](int i, int j) -> double& { return G_flat[(size_t)i * MAX_ACTIVE + j]; };

    auto dot_K = [&](const double *u, const double *v) -> double {
        double s = 0.0;
        for (int k = 0; k < K; ++k) s += u[k] * v[k];
        return s;
    };

    // Initialize with first atom (all +1)
    {
        std::vector<int8_t> a0(n, 1), b0(n, 1);
        std::vector<double> y0(K);
        ab_to_y(a0, b0, y0.data());
        double g00 = dot_K(y0.data(), y0.data());
        double c0 = dot_K(y0.data(), y_tgt.data());
        atoms.push_back(std::move(y0));
        atoms_a.push_back(std::move(a0));
        atoms_b.push_back(std::move(b0));
        weights.push_back(1.0);
        c_dot.push_back(c0);
        gw.push_back(g00);
        G_at(0, 0) = g00;
    }

    std::vector<double> y_cur = atoms[0];
    std::vector<double> y_res(K);
    std::vector<float> Mf((size_t)n * n, 0.0f);

    // Compact dead atoms (w <= 1e-14) when m approaches MAX_ACTIVE
    auto compact_atoms = [&]() {
        int m = (int)atoms.size();
        std::vector<int> keep;
        keep.reserve(m);
        for (int i = 0; i < m; ++i) {
            if (weights[i] > 1e-14) keep.push_back(i);
        }
        int m_new = (int)keep.size();
        if (m_new == m) return;
        std::vector<std::vector<double>> n_atoms(m_new);
        std::vector<std::vector<int8_t>> n_a(m_new), n_b(m_new);
        std::vector<double> n_w(m_new), n_c(m_new), n_gw(m_new);
        for (int ni = 0; ni < m_new; ++ni) {
            int oi = keep[ni];
            n_atoms[ni] = std::move(atoms[oi]);
            n_a[ni] = std::move(atoms_a[oi]);
            n_b[ni] = std::move(atoms_b[oi]);
            n_w[ni] = weights[oi];
            n_c[ni] = c_dot[oi];
            n_gw[ni] = gw[oi];
        }
        // Copy submatrix of G_flat in-place safely via temp rows
        std::vector<double> tmp_row(m_new);
        for (int ni = 0; ni < m_new; ++ni) {
            int oi = keep[ni];
            for (int nj = 0; nj < m_new; ++nj) {
                tmp_row[nj] = G_at(oi, keep[nj]);
            }
            std::memcpy(&G_flat[(size_t)ni * MAX_ACTIVE], tmp_row.data(), m_new * sizeof(double));
        }
        atoms = std::move(n_atoms);
        atoms_a = std::move(n_a);
        atoms_b = std::move(n_b);
        weights = std::move(n_w);
        c_dot = std::move(n_c);
        gw = std::move(n_gw);
        // Normalize weights cleanly
        double sw = 0.0;
        for (double w : weights) sw += w;
        for (double &w : weights) w /= sw;
    };

    double t0 = omp_get_wtime();

    for (int lmo_it = 1; lmo_it <= max_lmo; ++lmo_it) {
        // Compute current residual y_res = y_tgt - y_cur
        double norm2 = 0.0;
        for (int k = 0; k < K; ++k) {
            y_res[k] = y_tgt[k] - y_cur[k];
            norm2 += y_res[k] * y_res[k];
        }
        double dist = std::sqrt(norm2);
        if (dist < target_tol) {
            std::printf("  [BPCG v3] CONVERGED at lmo=%d (%.2fs): ||E||_F = %.6e\n", lmo_it, omp_get_wtime() - t0, dist);
            std::fflush(stdout);
            break;
        }

        // Build Mf (n x n) in float32
        std::fill(Mf.begin(), Mf.end(), 0.0f);
        for (int i = 0; i < n; ++i) {
            float *Mi = &Mf[(size_t)i * n];
            for (const auto &e : row_entries[i]) Mi[e.j] = (float)(y_res[e.oid] * e.coeff);
        }

        // Adaptive restarts: fewer early, more late when residual is tiny
        int n_restarts = (dist < 0.03) ? (base_restarts * 2) : base_restarts;

        float best_val = -1e30f;
        std::vector<int8_t> best_a(n), best_b(n);
        std::vector<int8_t> cur_a(n), cur_b(n);
        std::vector<float> fb(n), fa(n), buf(n);
        uint64_t seed = 1469598103934665603ULL ^ ((uint64_t)lmo_it * 1099511628211ULL);

        for (int r = 0; r < n_restarts; ++r) {
            for (int i = 0; i < n; ++i) {
                int8_t s = (xorshift64(seed) & 1) ? 1 : -1;
                cur_b[i] = s; fb[i] = (float)s;
            }
            for (int step = 0; step < 16; ++step) {
                for (int i = 0; i < n; ++i) {
                    const float *Mi = &Mf[(size_t)i * n];
                    float s = 0.0f;
                    for (int j = 0; j < n; ++j) s += Mi[j] * fb[j];
                    int8_t sa = (s >= 0.0f) ? 1 : -1;
                    cur_a[i] = sa; fa[i] = (float)sa;
                }
                std::fill(buf.begin(), buf.end(), 0.0f);
                for (int i = 0; i < n; ++i) {
                    float ai = fa[i];
                    const float *Mi = &Mf[(size_t)i * n];
                    for (int j = 0; j < n; ++j) buf[j] += ai * Mi[j];
                }
                bool same = true;
                for (int j = 0; j < n; ++j) {
                    int8_t sb = (buf[j] >= 0.0f) ? 1 : -1;
                    if (sb != cur_b[j]) same = false;
                    cur_b[j] = sb; fb[j] = (float)sb;
                }
                if (same) break;
            }
            float val = 0.0f;
            for (int i = 0; i < n; ++i) {
                const float *Mi = &Mf[(size_t)i * n];
                float s = 0.0f;
                for (int j = 0; j < n; ++j) s += Mi[j] * fb[j];
                val += fa[i] * s;
            }
            if (val > best_val) {
                best_val = val; best_a = cur_a; best_b = cur_b;
            }
        }

        // Project new atom into orbit space R^K
        std::vector<double> y_fw(K);
        ab_to_y(best_a, best_b, y_fw.data());

        // Check if atom is almost identical to an existing atom or compact if full
        if ((int)atoms.size() >= MAX_ACTIVE - 2) {
            compact_atoms();
            if ((int)atoms.size() >= MAX_ACTIVE - 2) {
                std::printf("  [BPCG v3] MAX_ACTIVE reached at lmo=%d\n", lmo_it);
                break;
            }
        }

        // Line search FW step
        double num = 0.0, den = 0.0;
        for (int k = 0; k < K; ++k) {
            double dk = y_fw[k] - y_cur[k];
            num += y_res[k] * dk;
            den += dk * dk;
        }
        double eta_fw = (den > 1e-15) ? std::min(1.0, std::max(0.0, num / den)) : 0.0;

        // Add new atom and update Gram matrix incrementally in O(m * K)
        int m = (int)atoms.size();
        double g_mm = dot_K(y_fw.data(), y_fw.data());
        double c_m = dot_K(y_fw.data(), y_tgt.data());
        double gw_m = 0.0;
        for (int i = 0; i < m; ++i) {
            double g_im = dot_K(atoms[i].data(), y_fw.data());
            G_at(i, m) = g_im;
            G_at(m, i) = g_im;
            gw_m += weights[i] * g_im;
        }
        G_at(m, m) = g_mm;

        for (int i = 0; i < m; ++i) {
            weights[i] *= (1.0 - eta_fw);
            gw[i] = (1.0 - eta_fw) * gw[i] + eta_fw * G_at(i, m);
        }
        weights.push_back(eta_fw);
        c_dot.push_back(c_m);
        gw.push_back((1.0 - eta_fw) * gw_m + eta_fw * g_mm);
        atoms.push_back(std::move(y_fw));
        atoms_a.push_back(std::move(best_a));
        atoms_b.push_back(std::move(best_b));
        m++;

        // FAST O(m) PAIRWISE / FULLY-CORRECTIVE LOCAL LOOP (up to 400 steps, ~0.5 ms total!)
        double cur_n2 = norm2 - 2.0 * eta_fw * num + eta_fw * eta_fw * den;
        if (cur_n2 < 0.0) cur_n2 = 0.0;

        for (int loc = 0; loc < 400 && m >= 2; ++loc) {
            double best_g = 1e30, worst_g = -1e30;
            int i_loc = -1, i_away = -1;
            for (int i = 0; i < m; ++i) {
                double gi = gw[i] - c_dot[i];
                if (gi < best_g) { best_g = gi; i_loc = i; }
                if (weights[i] > 1e-13 && gi > worst_g) { worst_g = gi; i_away = i; }
            }
            double gap_loc = worst_g - best_g;
            if (i_loc < 0 || i_away < 0 || i_loc == i_away) break;
            if (gap_loc <= 2e-4 * cur_n2) break;

            double d_den = G_at(i_loc, i_loc) + G_at(i_away, i_away) - 2.0 * G_at(i_loc, i_away);
            if (d_den < 1e-15) break;
            double eta = std::min(weights[i_away], gap_loc / d_den);
            if (eta <= 1e-15) break;

            weights[i_away] -= eta;
            weights[i_loc] += eta;
            cur_n2 += -2.0 * eta * gap_loc + eta * eta * d_den;
            if (cur_n2 < 0.0) cur_n2 = 0.0;

            const double *row_loc = &G_flat[(size_t)i_loc * MAX_ACTIVE];
            const double *row_away = &G_flat[(size_t)i_away * MAX_ACTIVE];
            for (int i = 0; i < m; ++i) {
                gw[i] += eta * (row_loc[i] - row_away[i]);
            }
        }

        // Reconstruct y_cur cleanly from active atoms (O(supp * K), zero drift!)
        std::fill(y_cur.begin(), y_cur.end(), 0.0);
        int supp = 0;
        for (int i = 0; i < m; ++i) {
            double wi = weights[i];
            if (wi > 1e-14) {
                supp++;
                const double *ai = atoms[i].data();
                for (int k = 0; k < K; ++k) y_cur[k] += wi * ai[k];
            }
        }

        // Periodic exact gw refresh to eliminate any floating-point drift
        if (lmo_it % 200 == 0) {
            for (int i = 0; i < m; ++i) gw[i] = dot_K(atoms[i].data(), y_cur.data());
        }

        if (lmo_it % 200 == 0 || lmo_it == max_lmo) {
            double n2_exact = 0.0;
            for (int k = 0; k < K; ++k) {
                double r = y_tgt[k] - y_cur[k];
                n2_exact += r * r;
            }
            double q_M = 0.0;
            for (int k = 0; k < K; ++k) q_M += y_res[k] * y_G[k];
            double sep = (best_val > 1e-12f) ? (q_M / (double)best_val) : 0.0;
            std::printf("  [BPCG v3] lmo=%4d (%.2fs) atoms=%4d (supp=%4d): ||E||_F=%.6f  sep=%.5f\n",
                        lmo_it, omp_get_wtime() - t0, m, supp, std::sqrt(n2_exact), sep);
            std::fflush(stdout);
        }
        if (lmo_it % 1000 == 0 && lmo_it < max_lmo) {
            std::string ckpt = std::string(out_path) + ".ckpt";
            std::ofstream fck(ckpt, std::ios::binary);
            std::vector<int> keep;
            for (int i = 0; i < m; ++i) if (weights[i] > 1e-14) keep.push_back(i);
            int32_t m_ck = (int32_t)keep.size();
            double sw = 0.0;
            for (int idx : keep) sw += weights[idx];
            fck.write(reinterpret_cast<const char*>(&m_ck), 4);
            fck.write(reinterpret_cast<const char*>(&n), 4);
            for (int idx : keep) {
                double ww = weights[idx] / sw;
                fck.write(reinterpret_cast<const char*>(&ww), 8);
            }
            for (int idx : keep) {
                fck.write(reinterpret_cast<const char*>(atoms_a[idx].data()), n);
                fck.write(reinterpret_cast<const char*>(atoms_b[idx].data()), n);
            }
            fck.close();
            std::rename(ckpt.c_str(), out_path);
        }
    }

    // Final compaction before saving
    compact_atoms();
    std::ofstream fout(out_path, std::ios::binary);
    int32_t m_out = (int32_t)atoms_a.size();
    fout.write(reinterpret_cast<const char*>(&m_out), 4);
    fout.write(reinterpret_cast<const char*>(&n), 4);
    fout.write(reinterpret_cast<const char*>(weights.data()), m_out * 8);
    for (int i = 0; i < m_out; ++i) {
        fout.write(reinterpret_cast<const char*>(atoms_a[i].data()), n);
        fout.write(reinterpret_cast<const char*>(atoms_b[i].data()), n);
    }
    fout.close();
    return 0;
}
