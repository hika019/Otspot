//! Predictor-Corrector-Gondzio 共通ループ部品。

use super::common::fraction_to_boundary_masked;
use super::{ALPHA_IMPROVE_THRESHOLD, BETA_GONDZIO, GAMMA_L, GAMMA_U, TAU};
use crate::tolerances::any_nonfinite;
use otspot_num::linalg::{
    kkt_solver::{residual::verify, KktError, KktFactor},
    verification::DIRECT_REL_TOL,
};
use otspot_num::sparse::CscMatrix;

/// f64 IR の反復上限。3 を超えると LDL 精度限界で利得が出ないため。
pub(crate) const IR_MAX_ITERS: usize = 3;

/// f64 IR の残差収束判定: resid_inf ≤ rhs_inf × この係数 で早期終了。
pub(crate) const IR_RESID_SKIP_REL: f64 = 1e-13;

/// μ が実質 0 と判定する境界: これ未満のとき centering sigma を 0 に落とす。
pub(crate) const CENTERING_MU_FLOOR: f64 = 1e-15;

/// aug_mat は fac に factorize された対称上三角 CSC である必要がある。
pub(crate) fn solve_with_iterative_refinement(
    fac: &KktFactor,
    aug_mat: &CscMatrix,
    rhs: &[f64],
    sol: &mut [f64],
    max_iters: usize,
    deadline: Option<std::time::Instant>,
) -> Result<(), KktError> {
    // aug_dim = augmented KKT 次元 = n_vars + m_ext (呼び出し側で sol/rhs を
    // total = n + m_ext で確保するため sol.len() がそのまま拡大系の次元)。
    let aug_dim = sol.len();
    debug_assert_eq!(rhs.len(), aug_dim);
    debug_assert_eq!(aug_mat.nrows(), aug_dim);
    debug_assert_eq!(aug_mat.ncols(), aug_dim);

    fac.solve_with_deadline(rhs, sol, deadline)?;
    // The primary solve already verified its final residual. MINRES handles its own IR.
    const IR_SKIP_LARGE_THRESHOLD: usize = 100_000;
    if max_iters == 0 || fac.is_iterative() || aug_dim > IR_SKIP_LARGE_THRESHOLD {
        return Ok(());
    }

    let rhs_inf = rhs.iter().map(|v| v.abs()).fold(0.0_f64, f64::max).max(1.0);
    let resid_skip_threshold = rhs_inf * IR_RESID_SKIP_REL;
    let mut residual = vec![0.0_f64; aug_dim];
    let mut correction = vec![0.0_f64; aug_dim];
    let mut remaining = max_iters;
    loop {
        let checked = verify(aug_mat, rhs, sol, DIRECT_REL_TOL, &mut residual);
        if deadline.is_some_and(|d| std::time::Instant::now() >= d) {
            return Err(KktError::DeadlineExceeded);
        }
        let resid_inf = residual.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        if remaining == 0 || resid_inf <= resid_skip_threshold {
            return checked;
        }
        correction.fill(0.);
        // Reject a failed correction without discarding a verified primary direction.
        match fac.solve_with_deadline(&residual, &mut correction, deadline) {
            Err(KktError::DidNotConverge) => return checked,
            other => other?,
        }
        if any_nonfinite(&correction) {
            return Err(KktError::DidNotConverge);
        }
        // correction が sol を超える = LDL 精度限界の虚偽補正 → IR を打ち切る。
        let correction_inf = correction.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        let sol_inf = sol.iter().map(|v| v.abs()).fold(0.0_f64, f64::max).max(1.0);
        if correction_inf > sol_inf {
            return checked;
        }
        for i in 0..aug_dim {
            sol[i] += correction[i];
        }
        remaining -= 1;
    }
}

pub(crate) struct PredictorResult {
    pub dy_pred: Vec<f64>,
    pub ds_pred: Vec<f64>,
    pub sigma_center: f64,
}

/// Σ = diag(s_i / y_i)。等式行は 0、nan/inf は sigma_max でクランプ。
pub(crate) fn compute_sigma_vec(
    s: &[f64],
    y: &[f64],
    is_eq_ext: &[bool],
    sigma_max: f64,
) -> Vec<f64> {
    s.iter()
        .zip(y.iter())
        .enumerate()
        .map(|(i, (&si, &yi))| {
            if is_eq_ext[i] {
                0.0
            } else {
                let v = si / yi;
                if v.is_finite() {
                    v
                } else {
                    sigma_max
                }
            }
        })
        .collect()
}

/// Schur 経由で KKT step を解く: S·dx = r_d + AᵀD⁻¹r_p、続いて dy = D⁻¹(A·dx − r_p)。
/// active constraints で |D⁻¹| 増幅による cancellation が df を発散させるため、
/// dy の back-substitution は TwoFloat (DD ≈106 bit) で計算する。
pub(crate) fn solve_kkt_via_schur(
    s_fac: &KktFactor,
    d_inv: &[f64],
    aug_mat: &CscMatrix,
    a_ext: &CscMatrix,
    r_d: &[f64],
    r_p_mod: &[f64],
    dx_out: &mut [f64],
    dy_out: &mut [f64],
    deadline: Option<std::time::Instant>,
) -> Result<(), KktError> {
    use super::kkt::spmtv;
    use twofloat::TwoFloat;

    let n = r_d.len();
    let m_ext = r_p_mod.len();

    let mut work = vec![0.; n + m_ext];
    let (rhs_s, d_inv_rp) = work.split_at_mut(n);
    for i in 0..m_ext {
        d_inv_rp[i] = d_inv[i] * r_p_mod[i];
    }
    spmtv(a_ext, d_inv_rp, rhs_s);
    for (v, r) in rhs_s.iter_mut().zip(r_d) {
        *v += r;
    }
    if let Err(error) = s_fac.solve_with_deadline(rhs_s, dx_out, deadline) {
        for v in dx_out.iter_mut() {
            *v = 0.0;
        }
        for v in dy_out.iter_mut() {
            *v = 0.0;
        }
        return Err(error);
    }

    let zero_dd = TwoFloat::from(0.0);
    let mut a_dx_dd: Vec<TwoFloat> = vec![zero_dd; m_ext];
    for col in 0..n {
        let cs = a_ext.col_ptr()[col];
        let ce = a_ext.col_ptr()[col + 1];
        let dx_col = dx_out[col];
        for k in cs..ce {
            let row = a_ext.row_ind()[k];
            let v = a_ext.values()[k];
            a_dx_dd[row] += TwoFloat::new_mul(v, dx_col);
        }
    }
    for i in 0..m_ext {
        let diff_dd = a_dx_dd[i] - TwoFloat::from(r_p_mod[i]);
        let scaled = diff_dd * TwoFloat::from(d_inv[i]);
        dy_out[i] = f64::from(scaled);
    }
    // A small Schur residual does not bound the recovered dual direction.
    let rhs = [r_d, r_p_mod].concat();
    let sol = [&*dx_out, &*dy_out].concat();
    let checked = verify(aug_mat, &rhs, &sol, DIRECT_REL_TOL, &mut work);
    if deadline.is_some_and(|d| std::time::Instant::now() >= d) {
        return Err(KktError::DeadlineExceeded);
    }
    checked
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn predictor_step_schur(
    s: &[f64],
    y: &[f64],
    is_eq_ext: &[bool],
    m_ineq: usize,
    r_dual: &[f64],
    r_primal: &[f64],
    sigma_vec: &[f64],
    s_fac: &KktFactor,
    d_inv: &[f64],
    aug_mat: &CscMatrix,
    a_ext: &CscMatrix,
    m_ext: usize,
    mu: f64,
    deadline: Option<std::time::Instant>,
) -> Result<PredictorResult, KktError> {
    let r_c_pred: Vec<f64> = s
        .iter()
        .zip(y.iter())
        .enumerate()
        .map(|(i, (&si, &yi))| if is_eq_ext[i] { 0.0 } else { -si * yi })
        .collect();

    let r_p_mod_pred: Vec<f64> = r_primal
        .iter()
        .zip(r_c_pred.iter())
        .zip(y.iter())
        .enumerate()
        .map(
            |(i, ((&rpi, &rci), &yi))| {
                if is_eq_ext[i] {
                    rpi
                } else {
                    rpi - rci / yi
                }
            },
        )
        .collect();

    let mut dx = vec![0.0_f64; r_dual.len()];
    let mut dy_pred = vec![0.0_f64; m_ext];
    solve_kkt_via_schur(
        s_fac,
        d_inv,
        aug_mat,
        a_ext,
        r_dual,
        &r_p_mod_pred,
        &mut dx,
        &mut dy_pred,
        deadline,
    )?;

    let mut ds_pred = vec![0.0_f64; m_ext];
    for i in 0..m_ext {
        if is_eq_ext[i] {
            ds_pred[i] = 0.0;
        } else {
            ds_pred[i] = r_c_pred[i] / y[i] - sigma_vec[i] * dy_pred[i];
        }
    }

    let alpha_s_pred = fraction_to_boundary_masked(s, &ds_pred, TAU, is_eq_ext);
    let alpha_y_pred = fraction_to_boundary_masked(y, &dy_pred, TAU, is_eq_ext);
    let alpha_pred = alpha_s_pred.min(alpha_y_pred);

    let mu_aff: f64 = if m_ineq > 0 {
        s.iter()
            .zip(y.iter())
            .zip(ds_pred.iter())
            .zip(dy_pred.iter())
            .enumerate()
            .filter(|&(i, _)| !is_eq_ext[i])
            .map(|(_, (((&si, &yi), &dsi), &dyi))| {
                (si + alpha_pred * dsi) * (yi + alpha_pred * dyi)
            })
            .sum::<f64>()
            / m_ineq as f64
    } else {
        0.0
    };

    let sigma_center = if mu > CENTERING_MU_FLOOR {
        (mu_aff / mu).powi(3).min(1.0)
    } else {
        0.0
    };

    Ok(PredictorResult {
        dy_pred,
        ds_pred,
        sigma_center,
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn corrector_step_schur(
    s: &[f64],
    y: &[f64],
    is_eq_ext: &[bool],
    pred: &PredictorResult,
    mu: f64,
    r_dual: &[f64],
    r_primal: &[f64],
    sigma_vec: &[f64],
    s_fac: &KktFactor,
    d_inv: &[f64],
    aug_mat: &CscMatrix,
    a_ext: &CscMatrix,
    m_ext: usize,
    dx: &mut [f64],
    dy: &mut [f64],
    ds: &mut [f64],
    deadline: Option<std::time::Instant>,
) -> Result<(f64, Vec<f64>), KktError> {
    let r_c_corr: Vec<f64> = s
        .iter()
        .zip(y.iter())
        .zip(pred.ds_pred.iter())
        .zip(pred.dy_pred.iter())
        .enumerate()
        .map(|(i, (((&si, &yi), &dsi), &dyi))| {
            if is_eq_ext[i] {
                0.0
            } else {
                pred.sigma_center * mu - si * yi - dsi * dyi
            }
        })
        .collect();

    let r_p_mod_corr: Vec<f64> = r_primal
        .iter()
        .zip(r_c_corr.iter())
        .zip(y.iter())
        .enumerate()
        .map(
            |(i, ((&rpi, &rci), &yi))| {
                if is_eq_ext[i] {
                    rpi
                } else {
                    rpi - rci / yi
                }
            },
        )
        .collect();

    solve_kkt_via_schur(
        s_fac,
        d_inv,
        aug_mat,
        a_ext,
        r_dual,
        &r_p_mod_corr,
        dx,
        dy,
        deadline,
    )?;

    for i in 0..m_ext {
        if is_eq_ext[i] {
            ds[i] = 0.0;
        } else {
            ds[i] = r_c_corr[i] / y[i] - sigma_vec[i] * dy[i];
        }
    }

    let alpha_s = fraction_to_boundary_masked(s, ds, TAU, is_eq_ext);
    let alpha_y = fraction_to_boundary_masked(y, dy, TAU, is_eq_ext);
    let alpha = alpha_s.min(alpha_y);

    Ok((alpha, r_c_corr))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn gondzio_correctors_schur(
    s: &[f64],
    y: &[f64],
    is_eq_ext: &[bool],
    m_ineq: usize,
    r_dual: &[f64],
    r_primal: &[f64],
    r_c_corr: &[f64],
    sigma_vec: &[f64],
    s_fac: &KktFactor,
    d_inv: &[f64],
    aug_mat: &CscMatrix,
    a_ext: &CscMatrix,
    m_ext: usize,
    max_correctors: usize,
    alpha_init: f64,
    dx: &mut [f64],
    dy: &mut [f64],
    ds: &mut [f64],
    deadline: Option<std::time::Instant>,
) -> Result<f64, KktError> {
    let mut alpha_prev = alpha_init;
    for _k in 0..max_correctors {
        if deadline.is_some_and(|d| std::time::Instant::now() >= d) {
            return Err(KktError::DeadlineExceeded);
        }
        let alpha_target = (alpha_prev + BETA_GONDZIO * (1.0 - alpha_prev)).min(1.0);
        let mu_target: f64 = if m_ineq > 0 {
            s.iter()
                .zip(y.iter())
                .zip(ds.iter().zip(dy.iter()))
                .enumerate()
                .filter(|&(i, _)| !is_eq_ext[i])
                .map(|(_, ((&si, &yi), (&dsi, &dyi)))| {
                    (si + alpha_target * dsi) * (yi + alpha_target * dyi)
                })
                .sum::<f64>()
                / m_ineq as f64
        } else {
            0.0
        };
        let mu_target = mu_target.max(0.0);

        let target_lo = GAMMA_L * mu_target;
        let target_hi = GAMMA_U * mu_target;

        let mut r_c_gondzio = vec![0.0_f64; m_ext];
        for i in 0..m_ext {
            if is_eq_ext[i] {
                r_c_gondzio[i] = 0.0;
                continue;
            }
            let si_new = s[i] + alpha_prev * ds[i];
            let yi_new = y[i] + alpha_prev * dy[i];
            let v_i = si_new * yi_new;
            let v_target = if v_i < target_lo {
                target_lo - v_i
            } else if v_i > target_hi {
                target_hi - v_i
            } else {
                0.0
            };
            r_c_gondzio[i] = r_c_corr[i] + v_target;
        }

        let r_p_mod_gondzio: Vec<f64> = r_primal
            .iter()
            .zip(r_c_gondzio.iter())
            .zip(y.iter())
            .enumerate()
            .map(
                |(i, ((&rpi, &rci), &yi))| {
                    if is_eq_ext[i] {
                        rpi
                    } else {
                        rpi - rci / yi
                    }
                },
            )
            .collect();

        let mut dx_new = vec![0.0_f64; r_dual.len()];
        let mut dy_new = vec![0.0_f64; m_ext];
        solve_kkt_via_schur(
            s_fac,
            d_inv,
            aug_mat,
            a_ext,
            r_dual,
            &r_p_mod_gondzio,
            &mut dx_new,
            &mut dy_new,
            deadline,
        )?;

        let ds_new: Vec<f64> = (0..m_ext)
            .map(|i| {
                if is_eq_ext[i] {
                    0.0
                } else {
                    r_c_gondzio[i] / y[i] - sigma_vec[i] * dy_new[i]
                }
            })
            .collect();

        let alpha_s_new = fraction_to_boundary_masked(s, &ds_new, TAU, is_eq_ext);
        let alpha_y_new = fraction_to_boundary_masked(y, &dy_new, TAU, is_eq_ext);
        let alpha_new = alpha_s_new.min(alpha_y_new);

        if alpha_new < alpha_prev + ALPHA_IMPROVE_THRESHOLD {
            break;
        }
        dx.copy_from_slice(&dx_new);
        dy.copy_from_slice(&dy_new);
        ds.copy_from_slice(&ds_new);
        alpha_prev = alpha_new;
    }
    Ok(alpha_prev)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn predictor_step(
    s: &[f64],
    y: &[f64],
    is_eq_ext: &[bool],
    m_ineq: usize,
    r_dual: &[f64],
    r_primal: &[f64],
    sigma_vec: &[f64],
    fac: &KktFactor,
    aug_mat: &CscMatrix,
    n: usize,
    m_ext: usize,
    mu: f64,
    deadline: Option<std::time::Instant>,
) -> Result<PredictorResult, KktError> {
    let total = n + m_ext;
    let mut rhs = vec![0.0f64; total];
    let mut sol = vec![0.0f64; total];

    let r_c_pred: Vec<f64> = s
        .iter()
        .zip(y.iter())
        .enumerate()
        .map(|(i, (&si, &yi))| if is_eq_ext[i] { 0.0 } else { -si * yi })
        .collect();

    let r_p_mod_pred: Vec<f64> = r_primal
        .iter()
        .zip(r_c_pred.iter())
        .zip(y.iter())
        .enumerate()
        .map(
            |(i, ((&rpi, &rci), &yi))| {
                if is_eq_ext[i] {
                    rpi
                } else {
                    rpi - rci / yi
                }
            },
        )
        .collect();

    rhs[..n].copy_from_slice(r_dual);
    rhs[n..].copy_from_slice(&r_p_mod_pred);
    solve_with_iterative_refinement(fac, aug_mat, &rhs, &mut sol, IR_MAX_ITERS, deadline)?;

    let dy_pred = sol[n..].to_vec();

    let mut ds_pred = vec![0.0f64; m_ext];
    for i in 0..m_ext {
        if is_eq_ext[i] {
            ds_pred[i] = 0.0;
        } else {
            ds_pred[i] = r_c_pred[i] / y[i] - sigma_vec[i] * dy_pred[i];
        }
    }

    let alpha_s_pred = fraction_to_boundary_masked(s, &ds_pred, TAU, is_eq_ext);
    let alpha_y_pred = fraction_to_boundary_masked(y, &dy_pred, TAU, is_eq_ext);
    let alpha_pred = alpha_s_pred.min(alpha_y_pred);

    let mu_aff: f64 = if m_ineq > 0 {
        s.iter()
            .zip(y.iter())
            .zip(ds_pred.iter())
            .zip(dy_pred.iter())
            .enumerate()
            .filter(|&(i, _)| !is_eq_ext[i])
            .map(|(_, (((&si, &yi), &dsi), &dyi))| {
                (si + alpha_pred * dsi) * (yi + alpha_pred * dyi)
            })
            .sum::<f64>()
            / m_ineq as f64
    } else {
        0.0
    };

    let sigma_center = if mu > CENTERING_MU_FLOOR {
        (mu_aff / mu).powi(3).min(1.0)
    } else {
        0.0
    };

    Ok(PredictorResult {
        dy_pred,
        ds_pred,
        sigma_center,
    })
}

/// 戻り値 r_c_corr は続く Gondzio correctors に渡す。
#[allow(clippy::too_many_arguments)]
pub(crate) fn corrector_step(
    s: &[f64],
    y: &[f64],
    is_eq_ext: &[bool],
    pred: &PredictorResult,
    mu: f64,
    r_dual: &[f64],
    r_primal: &[f64],
    sigma_vec: &[f64],
    fac: &KktFactor,
    aug_mat: &CscMatrix,
    n: usize,
    m_ext: usize,
    dx: &mut [f64],
    dy: &mut [f64],
    ds: &mut [f64],
    deadline: Option<std::time::Instant>,
) -> Result<(f64, Vec<f64>), KktError> {
    let total = n + m_ext;
    let mut rhs = vec![0.0f64; total];
    let mut sol = vec![0.0f64; total];

    let r_c_corr: Vec<f64> = s
        .iter()
        .zip(y.iter())
        .zip(pred.ds_pred.iter())
        .zip(pred.dy_pred.iter())
        .enumerate()
        .map(|(i, (((&si, &yi), &dsi), &dyi))| {
            if is_eq_ext[i] {
                0.0
            } else {
                pred.sigma_center * mu - si * yi - dsi * dyi
            }
        })
        .collect();

    let r_p_mod_corr: Vec<f64> = r_primal
        .iter()
        .zip(r_c_corr.iter())
        .zip(y.iter())
        .enumerate()
        .map(
            |(i, ((&rpi, &rci), &yi))| {
                if is_eq_ext[i] {
                    rpi
                } else {
                    rpi - rci / yi
                }
            },
        )
        .collect();

    rhs[..n].copy_from_slice(r_dual);
    rhs[n..].copy_from_slice(&r_p_mod_corr);
    solve_with_iterative_refinement(fac, aug_mat, &rhs, &mut sol, IR_MAX_ITERS, deadline)?;

    dx.copy_from_slice(&sol[..n]);
    dy.copy_from_slice(&sol[n..]);

    for i in 0..m_ext {
        if is_eq_ext[i] {
            ds[i] = 0.0;
        } else {
            ds[i] = r_c_corr[i] / y[i] - sigma_vec[i] * dy[i];
        }
    }

    let alpha_s = fraction_to_boundary_masked(s, ds, TAU, is_eq_ext);
    let alpha_y = fraction_to_boundary_masked(y, dy, TAU, is_eq_ext);
    let alpha = alpha_s.min(alpha_y);

    Ok((alpha, r_c_corr))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn gondzio_correctors(
    s: &[f64],
    y: &[f64],
    is_eq_ext: &[bool],
    m_ineq: usize,
    r_dual: &[f64],
    r_primal: &[f64],
    r_c_corr: &[f64],
    sigma_vec: &[f64],
    fac: &KktFactor,
    aug_mat: &CscMatrix,
    n: usize,
    m_ext: usize,
    max_correctors: usize,
    alpha_init: f64,
    dx: &mut [f64],
    dy: &mut [f64],
    ds: &mut [f64],
    deadline: Option<std::time::Instant>,
) -> Result<f64, KktError> {
    let total = n + m_ext;
    let mut rhs = vec![0.0f64; total];
    let mut sol = vec![0.0f64; total];

    let mut alpha_prev = alpha_init;
    for _k in 0..max_correctors {
        if deadline.is_some_and(|d| std::time::Instant::now() >= d) {
            return Err(KktError::DeadlineExceeded);
        }
        let alpha_target = (alpha_prev + BETA_GONDZIO * (1.0 - alpha_prev)).min(1.0);
        let mu_target: f64 = if m_ineq > 0 {
            s.iter()
                .zip(y.iter())
                .zip(ds.iter().zip(dy.iter()))
                .enumerate()
                .filter(|&(i, _)| !is_eq_ext[i])
                .map(|(_, ((&si, &yi), (&dsi, &dyi)))| {
                    (si + alpha_target * dsi) * (yi + alpha_target * dyi)
                })
                .sum::<f64>()
                / m_ineq as f64
        } else {
            0.0
        };
        let mu_target = mu_target.max(0.0);

        let target_lo = GAMMA_L * mu_target;
        let target_hi = GAMMA_U * mu_target;

        let mut r_c_gondzio = vec![0.0f64; m_ext];
        for i in 0..m_ext {
            if is_eq_ext[i] {
                r_c_gondzio[i] = 0.0;
                continue;
            }
            let si_new = s[i] + alpha_prev * ds[i];
            let yi_new = y[i] + alpha_prev * dy[i];
            let v_i = si_new * yi_new;
            let v_target = if v_i < target_lo {
                target_lo - v_i
            } else if v_i > target_hi {
                target_hi - v_i
            } else {
                0.0
            };
            r_c_gondzio[i] = r_c_corr[i] + v_target;
        }

        let r_p_mod_gondzio: Vec<f64> = r_primal
            .iter()
            .zip(r_c_gondzio.iter())
            .zip(y.iter())
            .enumerate()
            .map(
                |(i, ((&rpi, &rci), &yi))| {
                    if is_eq_ext[i] {
                        rpi
                    } else {
                        rpi - rci / yi
                    }
                },
            )
            .collect();

        rhs[..n].copy_from_slice(r_dual);
        rhs[n..].copy_from_slice(&r_p_mod_gondzio);
        solve_with_iterative_refinement(fac, aug_mat, &rhs, &mut sol, IR_MAX_ITERS, deadline)?;

        let dx_new = sol[..n].to_vec();
        let dy_new = sol[n..].to_vec();
        let ds_new: Vec<f64> = (0..m_ext)
            .map(|i| {
                if is_eq_ext[i] {
                    0.0
                } else {
                    r_c_gondzio[i] / y[i] - sigma_vec[i] * dy_new[i]
                }
            })
            .collect();

        let alpha_s_new = fraction_to_boundary_masked(s, &ds_new, TAU, is_eq_ext);
        let alpha_y_new = fraction_to_boundary_masked(y, &dy_new, TAU, is_eq_ext);
        let alpha_new = alpha_s_new.min(alpha_y_new);

        if alpha_new < alpha_prev + ALPHA_IMPROVE_THRESHOLD {
            break;
        }

        dx.copy_from_slice(&dx_new);
        dy.copy_from_slice(&dy_new);
        ds.copy_from_slice(&ds_new);
        alpha_prev = alpha_new;
    }
    Ok(alpha_prev)
}

/// 等式行は s=0 維持で y のみ更新、不等式行は s,y 両方を 1e-12 floor で更新。
#[allow(clippy::too_many_arguments)]
pub(crate) fn update_variables(
    x: &mut [f64],
    s: &mut [f64],
    y: &mut [f64],
    dx: &[f64],
    ds: &[f64],
    dy: &[f64],
    alpha: f64,
    is_eq_ext: &[bool],
) {
    for i in 0..x.len() {
        x[i] += alpha * dx[i];
    }
    let m_ext = s.len();
    for i in 0..m_ext {
        if is_eq_ext[i] {
            y[i] += alpha * dy[i];
        } else {
            s[i] += alpha * ds[i];
            y[i] += alpha * dy[i];
            if s[i] <= 0.0 {
                s[i] = 1e-12;
            }
            if y[i] <= 0.0 {
                y[i] = 1e-12;
            }
        }
    }
}

#[cfg(test)]
#[allow(clippy::print_stdout, clippy::print_stderr)]
mod tests {
    use super::{
        compute_sigma_vec, gondzio_correctors_schur, solve_kkt_via_schur, update_variables,
    };
    use crate::qp::ipm_core::kkt::{build_augmented_system, build_schur_system};
    use crate::qp::ipm_core::ALPHA_IMPROVE_THRESHOLD;
    use otspot_num::linalg::amd::amd_with_deadline;
    use otspot_num::sparse::CscMatrix;

    #[test]
    fn rejected_correction_keeps_verified_direction() {
        use otspot_num::linalg::kkt_solver::{
            factorize_kkt_with_cached_perm_par, KktConfig, KktError,
        };
        // Clamping the second pivot only affects a tiny component of the original RHS.
        // The correction RHS, however, lies entirely in that component.
        let k = CscMatrix::from_triplets(&[0, 1], &[0, 1], &[1., 1e-20], 2, 2).unwrap();
        let fac = factorize_kkt_with_cached_perm_par(
            &k,
            &[0, 1],
            None,
            &KktConfig::default(),
            Some(2),
            faer::Par::Seq,
        )
        .unwrap();
        let b = [1., 1e-8];
        let mut primary = [0.; 2];
        fac.solve(&b, &mut primary).unwrap();
        let residual = [1. - primary[0], 1e-8 - 1e-20 * primary[1]];
        assert!(residual[0].hypot(residual[1]) <= 1e-8);
        assert!(matches!(
            fac.solve(&residual, &mut [0.; 2]),
            Err(KktError::DidNotConverge)
        ));
        let mut x = [0.; 2];
        super::solve_with_iterative_refinement(&fac, &k, &b, &mut x, 1, None).unwrap();
        assert_eq!(x, primary);
    }

    #[test]
    fn refinement_rejects_nonconverged_last_correction_and_expired_primary() {
        use otspot_num::linalg::kkt_solver::{
            factorize_kkt_with_cached_perm_par, KktConfig, KktError,
        };
        let unit = CscMatrix::from_triplets(&[0], &[0], &[1.], 1, 1).unwrap();
        let fac = factorize_kkt_with_cached_perm_par(
            &unit,
            &[0],
            None,
            &KktConfig::default(),
            Some(1),
            faer::Par::Seq,
        )
        .unwrap();
        // Simulate a stale factor: x0=1, dx=1-1.5=-0.5, so x1=0.5 has residual 0.25.
        let changed = CscMatrix::from_triplets(&[0], &[0], &[1.5], 1, 1).unwrap();
        let mut x = [0.];
        let result = super::solve_with_iterative_refinement(&fac, &changed, &[1.], &mut x, 1, None);
        assert!(matches!(result, Err(KktError::DidNotConverge)));
        assert_eq!(x, [0.5]);
        let expired = super::solve_with_iterative_refinement(
            &fac,
            &unit,
            &[1.],
            &mut x,
            1,
            Some(std::time::Instant::now()),
        );
        assert!(matches!(expired, Err(KktError::DeadlineExceeded)));
    }

    #[test]
    fn schur_rejects_exact_reduced_solve_with_wrong_recovered_direction() {
        use otspot_num::linalg::kkt_solver::{
            factorize_kkt_with_cached_perm_par, KktConfig, KktError,
        };
        // S = 1 + 2^54 rounds to 2^54. The reduced solution is exactly 1,
        // but dy = 0 leaves the first augmented equation off by 1.
        let unit = CscMatrix::from_triplets(&[0], &[0], &[1.], 1, 1).unwrap();
        let delta = 2_f64.powi(-54);
        let aug = build_augmented_system(&unit, &unit, &[0.], 0., delta);
        let (schur, inverse) = build_schur_system(&unit, &unit, &[0.], 0., delta);
        let fac = factorize_kkt_with_cached_perm_par(
            &schur,
            &[0],
            None,
            &KktConfig::default(),
            Some(1),
            faer::Par::Seq,
        )
        .unwrap();
        let (mut dx, mut dy) = ([0.], [0.]);
        let result = solve_kkt_via_schur(
            &fac,
            &inverse,
            &aug,
            &unit,
            &[0.],
            &[1.],
            &mut dx,
            &mut dy,
            None,
        );
        assert_eq!((dx, dy), ([1.], [0.]));
        assert!(matches!(result, Err(KktError::DidNotConverge)));
    }

    /// 多制約・等式・不等式混在で σ 幅広い range の下、Schur が augmented と数値一致すること。
    #[test]
    fn test_schur_matches_augmented_realistic() {
        let n = 4;
        let m_ext = 6;

        let q = CscMatrix::from_triplets(&[0, 1, 2, 3], &[0, 1, 2, 3], &[2.0, 4.0, 0.5, 1.0], n, n)
            .unwrap();

        // A_ext: 6×4 にいくつかの非ゼロ
        // 行 0: x0 + x1 (eq)
        // 行 1: x2 + x3 (eq)
        // 行 2: x0 (lb)
        // 行 3: x1 (lb)
        // 行 4: -x2 (ub)
        // 行 5: x0 + x3 (mixed)
        let rows = vec![0, 0, 1, 1, 2, 3, 4, 5, 5];
        let cols = vec![0, 1, 2, 3, 0, 1, 2, 0, 3];
        let vals = vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 1.0];
        let a_ext = CscMatrix::from_triplets(&rows, &cols, &vals, m_ext, n).unwrap();

        // sigma: equality は 0、inequality は様々な値 (LISWET 風 dynamic range)
        let sigma_vec = vec![0.0, 0.0, 1e-3, 1e1, 1e3, 5e-2];
        let rho_p = 0.05_f64;
        let delta_d = 0.02_f64;

        let aug_mat = build_augmented_system(&q, &a_ext, &sigma_vec, rho_p, delta_d);
        let aug_perm =
            amd_with_deadline(aug_mat.nrows(), aug_mat.col_ptr(), aug_mat.row_ind(), None);
        let aug_fac = otspot_num::linalg::kkt_solver::KktFactor::Direct(
            otspot_num::linalg::ldl::factorize_quasidefinite_with_cached_perm_budget_par(
                &aug_mat,
                &aug_perm,
                None,
                None,
                faer::Par::Seq,
            )
            .unwrap(),
        );

        let (s_mat, d_inv) = build_schur_system(&q, &a_ext, &sigma_vec, rho_p, delta_d);
        let s_perm = amd_with_deadline(s_mat.nrows(), s_mat.col_ptr(), s_mat.row_ind(), None);
        let s_fac = otspot_num::linalg::kkt_solver::KktFactor::Direct(
            otspot_num::linalg::ldl::factorize_quasidefinite_with_cached_perm_budget_par(
                &s_mat,
                &s_perm,
                None,
                None,
                faer::Par::Seq,
            )
            .unwrap(),
        );

        let r_d = vec![0.5, -1.0, 0.2, 0.8];
        let r_p_mod = vec![0.1, 0.2, -0.3, 0.4, -0.5, 0.6];

        let mut rhs_aug = vec![0.0_f64; n + m_ext];
        let mut sol_aug = vec![0.0_f64; n + m_ext];
        rhs_aug[..n].copy_from_slice(&r_d);
        rhs_aug[n..].copy_from_slice(&r_p_mod);
        aug_fac.solve(&rhs_aug, &mut sol_aug).unwrap();
        let dx_aug = sol_aug[..n].to_vec();
        let dy_aug = sol_aug[n..].to_vec();

        let mut dx_schur = vec![0.0_f64; n];
        let mut dy_schur = vec![0.0_f64; m_ext];
        solve_kkt_via_schur(
            &s_fac,
            &d_inv,
            &aug_mat,
            &a_ext,
            &r_d,
            &r_p_mod,
            &mut dx_schur,
            &mut dy_schur,
            None,
        )
        .unwrap();

        eprintln!("dx_aug   = {:?}", dx_aug);
        eprintln!("dx_schur = {:?}", dx_schur);
        eprintln!("dy_aug   = {:?}", dy_aug);
        eprintln!("dy_schur = {:?}", dy_schur);
        for i in 0..n {
            let diff = (dx_aug[i] - dx_schur[i]).abs();
            let scale = dx_aug[i].abs().max(dx_schur[i].abs()).max(1e-12);
            assert!(
                diff / scale < 1e-6,
                "dx[{}]: aug={}, schur={}, rel_diff={}",
                i,
                dx_aug[i],
                dx_schur[i],
                diff / scale
            );
        }
        for i in 0..m_ext {
            let diff = (dy_aug[i] - dy_schur[i]).abs();
            let scale = dy_aug[i].abs().max(dy_schur[i].abs()).max(1e-12);
            assert!(
                diff / scale < 1e-6,
                "dy[{}]: aug={}, schur={}, rel_diff={}",
                i,
                dy_aug[i],
                dy_schur[i],
                diff / scale
            );
        }
    }

    /// 2 変数 1 制約で Schur と augmented LDL が同じ (dx, dy) を出すこと。
    #[test]
    fn test_schur_matches_augmented() {
        let n = 2;
        let m_ext = 1;

        let q = CscMatrix::from_triplets(&[0, 1], &[0, 1], &[2.0, 4.0], n, n).unwrap();

        let a_ext = CscMatrix::from_triplets(&[0, 0], &[0, 1], &[1.0, 1.0], m_ext, n).unwrap();

        let sigma_vec = vec![0.5_f64];
        let rho_p = 0.1_f64;
        let delta_d = 0.05_f64;

        let aug_mat = build_augmented_system(&q, &a_ext, &sigma_vec, rho_p, delta_d);
        let perm: Vec<usize> = (0..aug_mat.nrows()).collect();
        let aug_fac = otspot_num::linalg::kkt_solver::KktFactor::Direct(
            otspot_num::linalg::ldl::factorize_quasidefinite_with_cached_perm_budget_par(
                &aug_mat,
                &perm,
                None,
                None,
                faer::Par::Seq,
            )
            .unwrap(),
        );

        let (s_mat, d_inv) = build_schur_system(&q, &a_ext, &sigma_vec, rho_p, delta_d);
        let s_perm: Vec<usize> =
            amd_with_deadline(s_mat.nrows(), s_mat.col_ptr(), s_mat.row_ind(), None);
        let s_fac = otspot_num::linalg::kkt_solver::KktFactor::Direct(
            otspot_num::linalg::ldl::factorize_quasidefinite_with_cached_perm_budget_par(
                &s_mat,
                &s_perm,
                None,
                None,
                faer::Par::Seq,
            )
            .unwrap(),
        );

        let r_d = vec![1.0, 2.0];
        let r_p_mod = vec![3.0];

        let mut rhs_aug = vec![0.0_f64; n + m_ext];
        let mut sol_aug = vec![0.0_f64; n + m_ext];
        rhs_aug[..n].copy_from_slice(&r_d);
        rhs_aug[n..].copy_from_slice(&r_p_mod);
        aug_fac.solve(&rhs_aug, &mut sol_aug).unwrap();
        let dx_aug = sol_aug[..n].to_vec();
        let dy_aug = sol_aug[n..].to_vec();

        let mut dx_schur = vec![0.0_f64; n];
        let mut dy_schur = vec![0.0_f64; m_ext];
        solve_kkt_via_schur(
            &s_fac,
            &d_inv,
            &aug_mat,
            &a_ext,
            &r_d,
            &r_p_mod,
            &mut dx_schur,
            &mut dy_schur,
            None,
        )
        .unwrap();

        eprintln!("dx_aug = {:?}", dx_aug);
        eprintln!("dx_schur = {:?}", dx_schur);
        eprintln!("dy_aug = {:?}", dy_aug);
        eprintln!("dy_schur = {:?}", dy_schur);
        for i in 0..n {
            assert!(
                (dx_aug[i] - dx_schur[i]).abs() < 1e-9,
                "dx[{}]: aug={}, schur={}",
                i,
                dx_aug[i],
                dx_schur[i]
            );
        }
        for i in 0..m_ext {
            assert!(
                (dy_aug[i] - dy_schur[i]).abs() < 1e-9,
                "dy[{}]: aug={}, schur={}",
                i,
                dy_aug[i],
                dy_schur[i]
            );
        }
    }

    /// Schur path must forward deadline into `solve_with_deadline`.
    ///
    /// Load-bearing for timeout propagation on iteration-0 / Schur paths:
    /// with an iterative backend and an already-expired deadline, the inner solve
    /// must fail immediately and this helper must zero the direction buffers.
    /// If deadline were dropped (`None`), the same call would return non-zero
    /// directions on this tiny 1x1 system.
    #[test]
    fn schur_solve_honors_expired_deadline() {
        let s_mat = CscMatrix::from_triplets(&[0], &[0], &[1.0], 1, 1).unwrap();
        let s_fac = otspot_num::linalg::kkt_solver::KktFactor::Iterative(
            otspot_num::linalg::kkt_solver::PreconditionedMinres::new(s_mat),
        );
        let a_ext = CscMatrix::from_triplets(&[0], &[0], &[1.0], 1, 1).unwrap();
        let d_inv = vec![1.0];
        let aug_mat = build_augmented_system(&CscMatrix::new(1, 1), &a_ext, &[0.], 0., 1.);
        let r_d = vec![1.0];
        let r_p_mod = vec![0.0];

        // no-op proof: live deadline yields non-zero direction on this system.
        let mut dx_live = vec![0.0];
        let mut dy_live = vec![0.0];
        solve_kkt_via_schur(
            &s_fac,
            &d_inv,
            &aug_mat,
            &a_ext,
            &r_d,
            &r_p_mod,
            &mut dx_live,
            &mut dy_live,
            Some(std::time::Instant::now() + std::time::Duration::from_secs(1)),
        )
        .unwrap();
        assert!(
            dx_live[0].abs() > 1e-12,
            "live deadline should solve: dx={dx_live:?}"
        );

        // sentinel: expired deadline must force zeroed directions.
        let mut dx_expired = vec![3.0];
        let mut dy_expired = vec![-2.0];
        solve_kkt_via_schur(
            &s_fac,
            &d_inv,
            &aug_mat,
            &a_ext,
            &r_d,
            &r_p_mod,
            &mut dx_expired,
            &mut dy_expired,
            Some(std::time::Instant::now() - std::time::Duration::from_millis(1)),
        )
        .unwrap_err();
        assert!(
            dx_expired.iter().all(|v| v.abs() < 1e-15)
                && dy_expired.iter().all(|v| v.abs() < 1e-15),
            "expired deadline must short-circuit Schur solve: dx={dx_expired:?} dy={dy_expired:?}",
        );
    }

    #[test]
    fn test_compute_sigma_vec_eq_row_is_zero() {
        let s = vec![2.0, 4.0];
        let y = vec![1.0, 2.0];
        let is_eq_ext = vec![true, false];
        let sigma_max = 1e6_f64;
        let result = compute_sigma_vec(&s, &y, &is_eq_ext, sigma_max);
        assert_eq!(result[0], 0.0);
        assert!((result[1] - 2.0).abs() < 1e-12, "got {}", result[1]);
    }

    #[test]
    fn test_update_variables_alpha_one() {
        let mut x = vec![1.0, 2.0];
        let mut s = vec![0.5, 0.5];
        let mut y = vec![1.0, 1.0];
        let dx = vec![0.1, 0.2];
        let ds = vec![0.3, -0.6];
        let dy = vec![0.1, 0.1];
        let is_eq_ext = vec![false, false];
        update_variables(&mut x, &mut s, &mut y, &dx, &ds, &dy, 1.0, &is_eq_ext);
        assert!((x[0] - 1.1).abs() < 1e-12);
        assert!((x[1] - 2.2).abs() < 1e-12);
        assert!((s[0] - 0.8).abs() < 1e-12);
        assert_eq!(s[1], 1e-12);
        assert!((y[0] - 1.1).abs() < 1e-12);
        assert!((y[1] - 1.1).abs() < 1e-12);
    }

    /// Regression sentinel for audit 166 P1-A: Schur gondzio path used multiplicative stop
    /// condition (`alpha_new <= alpha_prev * threshold`) instead of the correct additive form
    /// (`alpha_new < alpha_prev + threshold`).
    ///
    /// With all-equality constraints, `fraction_to_boundary_masked` skips every row, so
    /// `alpha_new = 1.0` regardless of the correction direction.
    /// Setting `alpha_init = 0.9999`:
    ///   - additive (correct): `1.0 < 0.9999 + 0.001` → true → early stop → returns 0.9999
    ///   - multiplicative (drift): `1.0 <= 0.9999 * 0.001` → false → loop runs to completion → returns 1.0
    #[test]
    fn test_gondzio_schur_stop_additive_sentinel() {
        let n = 2;
        let m_ext = 1;

        let q = CscMatrix::from_triplets(&[0, 1], &[0, 1], &[2.0, 2.0], n, n).unwrap();
        // Single equality constraint: x0 + x1 = 1
        let a_ext = CscMatrix::from_triplets(&[0, 0], &[0, 1], &[1.0, 1.0], m_ext, n).unwrap();

        let is_eq_ext = vec![true]; // all equality
        let sigma_vec = vec![0.0_f64];
        let rho_p = 0.1_f64;
        let delta_d = 0.05_f64;

        let (s_mat, d_inv) = build_schur_system(&q, &a_ext, &sigma_vec, rho_p, delta_d);
        let s_perm = amd_with_deadline(s_mat.nrows(), s_mat.col_ptr(), s_mat.row_ind(), None);
        let s_fac = otspot_num::linalg::kkt_solver::KktFactor::Direct(
            otspot_num::linalg::ldl::factorize_quasidefinite_with_cached_perm_budget_par(
                &s_mat,
                &s_perm,
                None,
                None,
                faer::Par::Seq,
            )
            .unwrap(),
        );

        // alpha_init just below 1.0: improvement = 1.0 - 0.9999 = 0.0001 < ALPHA_IMPROVE_THRESHOLD
        // so the additive check fires on the first iteration and the loop returns alpha_init.
        let alpha_init = 0.9999_f64;
        let s = vec![0.0_f64; m_ext];
        let y = vec![1.0_f64; m_ext];
        let r_dual = vec![0.0_f64; n];
        let r_primal = vec![0.0_f64; m_ext];
        let r_c_corr = vec![0.0_f64; m_ext];
        let sigma_vec_loop = vec![0.0_f64; m_ext];
        let mut dx = vec![0.0_f64; n];
        let mut dy = vec![0.0_f64; m_ext];
        let mut ds = vec![0.0_f64; m_ext];

        let aug_mat = build_augmented_system(&q, &a_ext, &sigma_vec, rho_p, delta_d);
        let result = gondzio_correctors_schur(
            &s,
            &y,
            &is_eq_ext,
            0,
            &r_dual,
            &r_primal,
            &r_c_corr,
            &sigma_vec_loop,
            &s_fac,
            &d_inv,
            &aug_mat,
            &a_ext,
            m_ext,
            /*max_correctors=*/ 5,
            alpha_init,
            &mut dx,
            &mut dy,
            &mut ds,
            None,
        )
        .unwrap();

        // With the fix (additive): loop breaks on first iteration → returns alpha_init.
        // Under drift (multiplicative): 1.0 <= 0.9999 * 0.001 = false → loop continues
        // → alpha_prev updated to 1.0 → returns 1.0.
        assert!(
            (result - alpha_init).abs() < 1e-12,
            "expected early stop (additive criterion), got result={} (drift would return 1.0); \
             ALPHA_IMPROVE_THRESHOLD={}",
            result,
            ALPHA_IMPROVE_THRESHOLD,
        );
    }
}
