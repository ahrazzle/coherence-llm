// Native C++17 accelerator for Coherence LLM Living Reasoning coupling laws.
// Pure math/physics kernels (zero ML dependencies, zero external headers).
//
// Exports:
//   - living_phase1_scan: vectorized L_q-step causal EMA + Q2 sharpness^4 Hill
//     gate + Q3 hysteresis + turn-handoff Unicity fusion (exact parity with
//     living_coherence_reasoning_v1 audited F1_UnicityHandoff).
//   - living_delta_of_coupling: regularized log-confinement biases delta_b <= 0.
//   - living_gen_q3_update: generation-time Q3 plasticity (dK/dt != 0).
//   - living_clr_step: literal Foundation/Rung0_Substrate/CLR.lean von Mises
//     Bessel ratio R0(K) = I1(K)/I0(K) coupling update.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {

inline double sharpness_vec(const std::vector<double> & vec, int32_t pad) {
    const int32_t n = static_cast<int32_t>(vec.size());
    if (n <= 1) {
        return 0.0;
    }
    double top = vec[0];
    for (int32_t i = 1; i < n; ++i) {
        if (vec[i] > top) {
            top = vec[i];
        }
    }
    if (top <= 1e-12) {
        return 0.0;
    }
    int32_t p_star = 0;
    for (int32_t i = 0; i < n; ++i) {
        if (top - vec[i] <= 1e-12) {
            p_star = i;
            break;
        }
    }
    double second = 0.0;
    bool found = false;
    for (int32_t j = 0; j < n; ++j) {
        if (std::abs(j - p_star) > pad) {
            if (!found || vec[j] > second) {
                second = vec[j];
                found = true;
            }
        }
    }
    if (!found) {
        second = 0.0;
    }
    const double s = (top - second) / (top + 1e-12);
    return std::max(0.0, std::min(1.0, s));
}

inline double margin_vec(const std::vector<double> & vec) {
    const size_t n = vec.size();
    if (n <= 1) {
        return 0.0;
    }
    double top1 = -1e300;
    double top2 = -1e300;
    for (double v : vec) {
        if (v > top1) {
            top2 = top1;
            top1 = v;
        } else if (v > top2) {
            top2 = v;
        }
    }
    if (top1 < 0.05) {
        return 0.0;
    }
    const double m = (top1 - top2) / (top1 + 1e-6);
    return std::max(0.0, std::min(1.0, m));
}

inline double hill_gate_val(double x, double tau, double p) {
    if (x <= 0.0) {
        return 0.0;
    }
    const double xp = std::pow(x, p);
    const double tp = std::pow(tau, p);
    return xp / (xp + tp);
}

inline double bessel_r0(double k) {
    if (k <= 0.0) {
        return 0.0;
    }
    if (k < 15.0) {
        const double half_k = 0.5 * k;
        const double hk2 = half_k * half_k;
        double i0 = 1.0;
        double t0 = 1.0;
        double i1 = half_k;
        double t1 = half_k;
        for (int m = 1; m < 50; ++m) {
            t0 *= hk2 / static_cast<double>(m * m);
            i0 += t0;
            t1 *= hk2 / static_cast<double>(m * (m + 1));
            i1 += t1;
            if (t0 < 1e-16 * i0 && t1 < 1e-16 * i1) {
                break;
            }
        }
        return i1 / i0;
    }
    const double inv = 1.0 / k;
    const double val = 1.0 - 0.5 * inv - 0.125 * inv * inv - 0.125 * inv * inv * inv;
    return std::max(0.0, std::min(1.0, val));
}

}  // namespace

extern "C" {

// Runs the exact L_q-step Phase-1 causal EMA + Q2/Q3 listening + Unicity fusion.
//
// Input layouts (contiguous float32):
//   obs_q2: [n_q2, B, H_q, L_q, nb]
//   obs_q3: [n_q3, B, H_q, L_q, nb]
//
// Output buffers (preallocated float64, contiguous):
//   k2_out:      [B, nb]
//   k3_out:      [B, nb]
//   q2_acc_out:  [B, nb]
//   ho3_ev_out:  [B, nb]
//   ho3_norm_out:[B, nb]
//   k_fused_out: [B, nb]
//   u2_out:      [B]
//   w2_out:      [B]
//   b3_end_out:  [n_q3, B, H_q, nb] (float32, optional; may be nullptr)
void living_phase1_scan(
    const float * obs_q2,
    const float * obs_q3,
    int32_t n_q2,
    int32_t n_q3,
    int32_t B,
    int32_t H_q,
    int32_t L_q,
    int32_t nb,
    double unicity_tau,
    double unicity_p,
    double * k2_out,
    double * k3_out,
    double * q2_acc_out,
    double * ho3_ev_out,
    double * ho3_norm_out,
    double * k_fused_out,
    double * u2_out,
    double * w2_out,
    float * b3_end_out
) {
    if (B <= 0 || H_q <= 0 || L_q <= 0 || nb <= 0) {
        return;
    }

    const size_t stride_q_nb = static_cast<size_t>(nb);
    const size_t stride_q_u  = static_cast<size_t>(L_q) * stride_q_nb;
    const size_t stride_q_h  = static_cast<size_t>(H_q) * stride_q_u;
    const size_t stride_q_b  = static_cast<size_t>(B) * stride_q_h;

    std::vector<float> b2(static_cast<size_t>(n_q2) * B * H_q * nb, 0.0f);
    std::vector<float> b3(static_cast<size_t>(n_q3) * B * H_q * nb, 0.0f);

    std::vector<double> k2(static_cast<size_t>(B) * nb, 0.0);
    std::vector<double> k3(static_cast<size_t>(B) * nb, 0.0);
    std::vector<double> q2_acc(static_cast<size_t>(B) * nb, 0.0);
    std::vector<double> ho3_ev(static_cast<size_t>(B) * nb, 0.0);

    std::vector<double> ev2(static_cast<size_t>(nb), 0.0);
    std::vector<double> ev3(static_cast<size_t>(nb), 0.0);
    std::vector<double> c2(static_cast<size_t>(nb), 0.0);
    std::vector<double> c3(static_cast<size_t>(nb), 0.0);

    const double inv_hq = 1.0 / static_cast<double>(H_q);
    const double inv_nq2 = n_q2 > 0 ? (1.0 / static_cast<double>(n_q2)) : 0.0;
    const double inv_nq3 = n_q3 > 0 ? (1.0 / static_cast<double>(n_q3)) : 0.0;

    for (int32_t u = 0; u < L_q; ++u) {
        for (int32_t b = 0; b < B; ++b) {
            std::fill(ev2.begin(), ev2.end(), 0.0);
            std::fill(ev3.begin(), ev3.end(), 0.0);

            // Q2 layers EMA + excess
            for (int32_t l = 0; l < n_q2; ++l) {
                for (int32_t h = 0; h < H_q; ++h) {
                    const size_t obs_off = static_cast<size_t>(l) * stride_q_b
                                         + static_cast<size_t>(b) * stride_q_h
                                         + static_cast<size_t>(h) * stride_q_u
                                         + static_cast<size_t>(u) * stride_q_nb;
                    const size_t base_off = (((static_cast<size_t>(l) * B + b) * H_q + h) * nb);
                    const float * m_ptr = obs_q2 + obs_off;
                    float * b_ptr = b2.data() + base_off;
                    if (u == 0) {
                        for (int32_t bi = 0; bi < nb; ++bi) {
                            b_ptr[bi] = m_ptr[bi];
                        }
                    } else {
                        for (int32_t bi = 0; bi < nb; ++bi) {
                            const float diff = m_ptr[bi] - b_ptr[bi];
                            if (diff > 0.0f) {
                                ev2[bi] += static_cast<double>(diff) * inv_hq;
                            }
                            b_ptr[bi] = 0.98f * b_ptr[bi] + 0.02f * m_ptr[bi];
                        }
                    }
                }
            }

            // Q3 layers EMA + excess
            for (int32_t l = 0; l < n_q3; ++l) {
                for (int32_t h = 0; h < H_q; ++h) {
                    const size_t obs_off = static_cast<size_t>(l) * stride_q_b
                                         + static_cast<size_t>(b) * stride_q_h
                                         + static_cast<size_t>(h) * stride_q_u
                                         + static_cast<size_t>(u) * stride_q_nb;
                    const size_t base_off = (((static_cast<size_t>(l) * B + b) * H_q + h) * nb);
                    const float * m_ptr = obs_q3 + obs_off;
                    float * b_ptr = b3.data() + base_off;
                    if (u == 0) {
                        for (int32_t bi = 0; bi < nb; ++bi) {
                            b_ptr[bi] = m_ptr[bi];
                        }
                    } else {
                        for (int32_t bi = 0; bi < nb; ++bi) {
                            const float diff = m_ptr[bi] - b_ptr[bi];
                            if (diff > 0.0f) {
                                ev3[bi] += static_cast<double>(diff) * inv_hq;
                            }
                            b_ptr[bi] = 0.98f * b_ptr[bi] + 0.02f * m_ptr[bi];
                        }
                    }
                }
            }

            for (int32_t bi = 0; bi < nb; ++bi) {
                ev2[bi] *= inv_nq2;
                ev3[bi] *= inv_nq3;
            }

            // Q2 coupling update
            double mn2 = ev2[0];
            for (int32_t bi = 1; bi < nb; ++bi) {
                if (ev2[bi] < mn2) mn2 = ev2[bi];
            }
            double m2 = 0.0;
            for (int32_t bi = 0; bi < nb; ++bi) {
                const double cv = std::max(0.0, ev2[bi] - mn2);
                c2[bi] = cv;
                if (cv > m2) m2 = cv;
            }
            const double sh2 = sharpness_vec(c2, 0);
            const double g2 = sh2 * sh2 * sh2 * sh2;
            const double ef2 = m2 * g2;
            const double a2 = (ef2 > 0.0) ? ((ef2 * ef2) / (ef2 * ef2 + 0.015 * 0.015)) : 0.0;
            double * k2_row = k2.data() + static_cast<size_t>(b) * nb;
            double * acc_row = q2_acc.data() + static_cast<size_t>(b) * nb;
            for (int32_t bi = 0; bi < nb; ++bi) {
                const double nk = (1.0 - 0.50 * a2) * k2_row[bi] + 1500.0 * a2 * g2 * c2[bi];
                k2_row[bi] = std::max(0.0, std::min(100.0, nk));
                acc_row[bi] += c2[bi];
            }

            // Q3 coupling update + terminal handoff snapshot
            double mn3 = ev3[0];
            for (int32_t bi = 1; bi < nb; ++bi) {
                if (ev3[bi] < mn3) mn3 = ev3[bi];
            }
            double m3 = 0.0;
            for (int32_t bi = 0; bi < nb; ++bi) {
                const double cv = std::max(0.0, ev3[bi] - mn3);
                c3[bi] = cv;
                if (cv > m3) m3 = cv;
            }
            const double a3 = (m3 > 0.0) ? ((m3 * m3) / (m3 * m3 + 0.005 * 0.005)) : 0.0;
            double * k3_row = k3.data() + static_cast<size_t>(b) * nb;
            double * ho_row = ho3_ev.data() + static_cast<size_t>(b) * nb;
            for (int32_t bi = 0; bi < nb; ++bi) {
                const double nk = (1.0 - 0.70 * a3) * k3_row[bi] + 2000.0 * c3[bi];
                k3_row[bi] = std::max(0.0, std::min(100.0, nk));
                ho_row[bi] = ev3[bi];
            }
        }
    }

    if (b3_end_out != nullptr && !b3.empty()) {
        std::copy(b3.begin(), b3.end(), b3_end_out);
    }

    // Final Unicity-Handoff fusion per batch element
    std::vector<double> tmp_acc(static_cast<size_t>(nb), 0.0);
    std::vector<double> tmp_ho(static_cast<size_t>(nb), 0.0);
    for (int32_t b = 0; b < B; ++b) {
        const size_t off = static_cast<size_t>(b) * nb;
        for (int32_t bi = 0; bi < nb; ++bi) {
            k2_out[off + bi] = k2[off + bi];
            k3_out[off + bi] = k3[off + bi];
            q2_acc_out[off + bi] = q2_acc[off + bi];
            ho3_ev_out[off + bi] = ho3_ev[off + bi];
            tmp_acc[bi] = q2_acc[off + bi];
            tmp_ho[bi] = ho3_ev[off + bi];
        }
        const double u2 = margin_vec(tmp_acc);
        const double w2 = hill_gate_val(u2, unicity_tau, unicity_p);
        u2_out[b] = u2;
        w2_out[b] = w2;

        double mn = tmp_ho[0];
        for (int32_t bi = 1; bi < nb; ++bi) {
            if (tmp_ho[bi] < mn) mn = tmp_ho[bi];
        }
        double mx = 0.0;
        for (int32_t bi = 0; bi < nb; ++bi) {
            const double cv = std::max(0.0, tmp_ho[bi] - mn);
            tmp_ho[bi] = cv;
            if (cv > mx) mx = cv;
        }
        for (int32_t bi = 0; bi < nb; ++bi) {
            const double hn = (mx > 1e-12) ? (100.0 * tmp_ho[bi] / mx) : 0.0;
            ho3_norm_out[off + bi] = hn;
            k_fused_out[off + bi] = std::min(100.0, (1.0 - w2) * hn + w2 * k2[off + bi]);
        }
    }
}

// Computes exact regularized log-confinement biases delta_b <= 0 for [B, nb].
void living_delta_of_coupling(
    const double * k_mat,
    int32_t B,
    int32_t nb,
    double cap_log,
    double * delta_out
) {
    for (int32_t b = 0; b < B; ++b) {
        const size_t off = static_cast<size_t>(b) * nb;
        if (nb <= 1) {
            for (int32_t bi = 0; bi < nb; ++bi) delta_out[off + bi] = 0.0;
            continue;
        }
        double mx = k_mat[off];
        for (int32_t bi = 1; bi < nb; ++bi) {
            if (k_mat[off + bi] > mx) mx = k_mat[off + bi];
        }
        if (mx < 0.05) {
            for (int32_t bi = 0; bi < nb; ++bi) delta_out[off + bi] = 0.0;
            continue;
        }
        const double eps = 0.05 * mx + 0.02;
        const double denom = mx + eps;
        for (int32_t bi = 0; bi < nb; ++bi) {
            const double dv = 2.0 * std::log((k_mat[off + bi] + eps) / denom);
            delta_out[off + bi] = std::max(-cap_log, std::min(0.0, dv));
        }
    }
}

// Exact generation-time Q3 plasticity step (U candidate law). Returns total L1 displacement.
double living_gen_q3_update(
    const double * k_cur,
    const double * ev3,
    int32_t nb,
    double * k_out
) {
    if (nb <= 0) {
        return 0.0;
    }
    double mn = ev3[0];
    for (int32_t i = 1; i < nb; ++i) {
        if (ev3[i] < mn) mn = ev3[i];
    }
    std::vector<double> c3(static_cast<size_t>(nb), 0.0);
    double m3 = 0.0;
    for (int32_t i = 0; i < nb; ++i) {
        const double cv = std::max(0.0, ev3[i] - mn);
        c3[i] = cv;
        if (cv > m3) m3 = cv;
    }
    const double mg = margin_vec(c3);
    const double g3 = mg * mg * mg;
    const double ef3 = m3 * g3;
    const double a3 = (ef3 > 0.0) ? ((ef3 * ef3) / (ef3 * ef3 + 0.005 * 0.005)) : 0.0;
    if (a3 <= 0.0) {
        for (int32_t i = 0; i < nb; ++i) k_out[i] = k_cur[i];
        return 0.0;
    }
    double disp = 0.0;
    for (int32_t i = 0; i < nb; ++i) {
        const double nk = std::max(0.0, std::min(100.0, (1.0 - 0.05 * a3) * k_cur[i] + 300.0 * a3 * g3 * c3[i]));
        disp += std::abs(k_cur[i] - nk);
        k_out[i] = nk;
    }
    return disp;
}

// Exact discrete Euler step of literal Foundation/Rung0_Substrate/CLR.lean.
void living_clr_step(
    const double * k_cur,
    const double * c_vec,
    int32_t nb,
    double eta,
    double r,
    double k_max,
    double * k_out
) {
    for (int32_t i = 0; i < nb; ++i) {
        const double kb = std::max(0.0, k_cur[i]);
        const double cb = std::max(0.0, std::min(1.0, c_vec[i]));
        const double drift = cb * bessel_r0(kb) - (2.0 * kb / r);
        k_out[i] = std::max(0.0, std::min(k_max, kb + eta * drift));
    }
}

}  // extern "C"
