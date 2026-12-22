//! Predictor-Corrector-Gondzio 共通ループ部品。

use super::common::fraction_to_boundary_masked;
use super::{ALPHA_IMPROVE_THRESHOLD, BETA_GONDZIO, GAMMA_L, GAMMA_U, TAU};
use crate::tolerances::any_nonfinite;
use otspot_num::linalg::kkt_solver::{KktError, KktFactor};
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

    let primary = fac.solve_with_deadline(rhs, sol, deadline);
    const IR_SKIP_LARGE_THRESHOLD: usize = 100_000;
    if max_iters == 0 || aug_dim > IR_SKIP_LARGE_THRESHOLD {
        return primary;
    }
    // LDL writes a candidate before checking its residual. Only that check
    // may fail recoverably; a stop or allocation error can leave sol untouched.
    let primary_ok = match primary {
        Ok(()) => true,
        Err(KktError::DidNotConverge) if !any_nonfinite(rhs) && !any_nonfinite(sol) => false,
        Err(error) => return Err(error),
    };

    let rhs_inf = rhs.iter().map(|v| v.abs()).fold(0.0_f64, f64::max).max(1.0);
    let resid_skip_threshold = rhs_inf * IR_RESID_SKIP_REL;
    let len = aug_dim.checked_mul(2).ok_or(KktError::WouldExceedMemory)?;
    let mut work = fac.workspace(len, deadline)?;
    let (residual, correction) = work.as_mut_slice().split_at_mut(aug_dim);
    let validate = |candidate: &[f64], work: &mut [f64]| match fac
        .verify_direction(aug_mat, rhs, candidate, work, deadline)
    {
        Ok(()) => Ok(true),
        Err(KktError::DidNotConverge) => Ok(false),
        Err(error) => Err(error),
    };
    let mut verified = validate(sol, residual)?;
    if !primary_ok && verified {
        // A stale augmented matrix must not certify the rejected primary.
        return Err(KktError::DidNotConverge);
    }
    for _ in 0..max_iters {
        let resid_inf = residual.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        if verified && resid_inf <= resid_skip_threshold {
            break;
        }
        correction.fill(0.);
        // A direct solve can miss the relative tolerance for a tiny correction
        // RHS. Only the combined direction is eligible for acceptance.
        match fac.solve_with_deadline(residual, correction, deadline) {
            Ok(()) | Err(KktError::DidNotConverge) => {}
            Err(error) => return Err(error),
        }
        // correction が sol を超える = LDL 精度限界の虚偽補正 → IR を打ち切る。
        let correction_inf = correction.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        let sol_inf = sol.iter().map(|v| v.abs()).fold(0.0_f64, f64::max).max(1.0);
        if correction_inf > sol_inf {
            break;
        }
        for i in 0..aug_dim {
            correction[i] += sol[i];
        }
        if any_nonfinite(correction) {
            break;
        }
        let trial_ok = validate(correction, residual)?;
        if verified && !trial_ok {
            break;
        }
        sol.copy_from_slice(correction);
        verified = trial_ok;
    }
    if verified {
        Ok(())
    } else {
        Err(KktError::DidNotConverge)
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
    s_fac.verify_direction(aug_mat, &rhs, &sol, &mut work, deadline)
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
        // A failed trial leaves the last verified direction intact.
        match solve_kkt_via_schur(
            s_fac,
            d_inv,
            aug_mat,
            a_ext,
            r_dual,
            &r_p_mod_gondzio,
            &mut dx_new,
            &mut dy_new,
            deadline,
        ) {
            Err(KktError::DidNotConverge) => break,
            other => other?,
        }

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
        // A failed trial leaves the last verified direction intact.
        match solve_with_iterative_refinement(fac, aug_mat, &rhs, &mut sol, IR_MAX_ITERS, deadline)
        {
            Err(KktError::DidNotConverge) => break,
            other => other?,
        }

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
    use otspot_num::linalg::kkt_solver::{KktError, KktFactor};
    use otspot_num::sparse::CscMatrix;

    fn optional_step(
        schur: bool,
        factor: &KktFactor,
        aug: &CscMatrix,
        a: &CscMatrix,
        steps: usize,
        direction: &mut [f64; 3],
        deadline: Option<std::time::Instant>,
    ) -> Result<f64, KktError> {
        let [dx, dy, ds] = direction;
        let (dx, dy, ds) = (
            std::slice::from_mut(dx),
            std::slice::from_mut(dy),
            std::slice::from_mut(ds),
        );
        if schur {
            gondzio_correctors_schur(
                &[1.],
                &[1.],
                &[false],
                1,
                &[-2.],
                &[-2.],
                &[-4.],
                &[1.],
                factor,
                &[1.],
                aug,
                a,
                1,
                steps,
                0.1,
                dx,
                dy,
                ds,
                deadline,
            )
        } else {
            super::gondzio_correctors(
                &[1.],
                &[1.],
                &[false],
                1,
                &[-2.],
                &[-2.],
                &[-4.],
                &[1.],
                factor,
                aug,
                1,
                1,
                steps,
                0.1,
                dx,
                dy,
                ds,
                deadline,
            )
        }
    }

    fn check_rejected_gondzio_step(schur: bool) -> ([f64; 3], [f64; 3]) {
        // K=[-1 1;1 -1]. The first RHS (-2,2) is consistent. Changing
        // complementarity in the next round moves it outside range(K).
        let q = CscMatrix::from_triplets(&[0], &[0], &[-1.], 1, 1).unwrap();
        let a = CscMatrix::from_triplets(&[0], &[0], &[1.], 1, 1).unwrap();
        let aug = build_augmented_system(&q, &a, &[1.], 0., 0.);
        let factor = if schur {
            // Keep the structural diagonal of the zero Schur complement.
            let zero = CscMatrix::from_raw_parts(1, 1, vec![0, 1], vec![0], vec![0.]);
            checked_factor(&zero, &[0])
        } else {
            checked_factor(&aug, &[0, 1])
        };
        let initial = [0., -2., -2.];
        let mut accepted = initial;
        let alpha = optional_step(schur, &factor, &aug, &a, 1, &mut accepted, None).unwrap();
        let [dx, dy, ds] = accepted;
        assert!(alpha > 0.1);
        assert!((-dx + dy + 2.).abs() < 1e-12 && (ds + dy + 4.).abs() < 1e-12);
        let mut result = initial;
        let final_alpha = optional_step(schur, &factor, &aug, &a, 2, &mut result, None).unwrap();
        assert_eq!(final_alpha, alpha);
        (result, accepted)
    }

    #[test]
    fn augmented_ldl_gondzio_preserves_last_accepted_direction() {
        let (result, accepted) = check_rejected_gondzio_step(false);
        assert_eq!(result, accepted);
    }

    #[test]
    fn schur_ldl_gondzio_preserves_last_accepted_direction() {
        let (result, accepted) = check_rejected_gondzio_step(true);
        assert_eq!(result, accepted);
    }

    #[test]
    fn ldl_gondzio_propagates_budget_and_deadline_failures_without_publishing_trials() {
        use otspot_num::linalg::kkt_solver::{
            factorize_kkt_pre_permuted_cached_par_with_context, KktConfig,
        };
        use otspot_num::{ScopeBudget, SolveContext};
        let unit = CscMatrix::from_triplets(&[0], &[0], &[1.], 1, 1).unwrap();
        let aug = build_augmented_system(&unit, &unit, &[1.], 0., 0.);
        let reduced = build_schur_system(&unit, &unit, &[1.], 0., 0.).0;
        for schur in [false, true] {
            let ctx = SolveContext::root(ScopeBudget::new().with_memory_limit_bytes(1 << 20));
            let k = if schur { &reduced } else { &aug };
            let perm: Vec<_> = (0..k.nrows()).collect();
            let factor = factorize_kkt_pre_permuted_cached_par_with_context(
                k,
                k,
                &perm,
                None,
                &KktConfig::default(),
                None,
                faer::Par::Seq,
                &ctx,
            )
            .unwrap();
            let _busy = ctx
                .try_reserve_memory(ctx.remaining_memory_bytes().unwrap())
                .unwrap();
            let mut direction = [0., -2., -2.];
            let mut run =
                |deadline| optional_step(schur, &factor, &aug, &unit, 1, &mut direction, deadline);
            assert!(matches!(run(None), Err(KktError::WouldExceedMemory)));
            assert!(matches!(
                run(Some(std::time::Instant::now())),
                Err(KktError::DeadlineExceeded)
            ));
            assert_eq!(direction, [0., -2., -2.]);
            assert_eq!(ctx.stop_reason(), None);
        }
    }

    #[test]
    fn refinement_reserves_two_vectors_and_releases_on_return() {
        use otspot_num::linalg::kkt_solver::{
            factorize_kkt_with_cached_perm_par_with_context, KktConfig,
        };
        use otspot_num::{ScopeBudget, SolveContext};
        let k = CscMatrix::from_triplets(&[0, 1], &[0, 1], &[2., -4.], 2, 2).unwrap();
        let bytes = 2 * size_of::<[f64; 2]>();
        for dd_ldl in [false, true] {
            let ctx = SolveContext::root(ScopeBudget::new().with_memory_limit_bytes(1 << 20));
            let fac = factorize_kkt_with_cached_perm_par_with_context(
                &k,
                &[0, 1],
                None,
                &KktConfig {
                    dd_ldl,
                    ..Default::default()
                },
                faer::Par::Seq,
                &ctx,
            )
            .unwrap();
            let run = |steps, deadline| {
                let mut sol = [0.; 2];
                super::solve_with_iterative_refinement(
                    &fac,
                    &k,
                    &[2., 8.],
                    &mut sol,
                    steps,
                    deadline,
                )?;
                assert_eq!(sol, [1., -2.]);
                Ok::<_, KktError>(())
            };
            let mut busy = ctx
                .try_reserve_memory(ctx.remaining_memory_bytes().unwrap() - bytes + 1)
                .unwrap();
            run(0, None).unwrap();
            assert!(matches!(run(1, None), Err(KktError::WouldExceedMemory)));
            assert_eq!(ctx.remaining_memory_bytes(), Some(bytes - 1));
            assert!(matches!(
                run(1, Some(std::time::Instant::now())),
                Err(KktError::DeadlineExceeded)
            ));
            busy.shrink(busy.bytes() - 1);
            run(1, None).unwrap();
            assert_eq!(ctx.remaining_memory_bytes(), Some(bytes));
            assert_eq!(ctx.memory_peak_bytes(), 1 << 20);
            drop((busy, fac));
            assert_eq!(ctx.memory_used_bytes(), 0);
            assert_eq!(ctx.stop_reason(), None);
        }
    }

    #[test]
    fn refinement_recovers_rejected_primary_on_nearly_singular_ldl() {
        let d = 1. + 2_f64.powi(-43);
        let k = CscMatrix::from_triplets(&[0, 0, 1], &[0, 1, 1], &[1., 1., d], 2, 2).unwrap();
        let fac = checked_factor(&k, &[0, 1]);
        // Scaling by a power of two preserves the relative error, even when
        // the absolute residual falls below the ordinary IR skip threshold.
        for scale in [1., 2_f64.powi(-40)] {
            let b = [-1.99_f64 * scale, 0.11 * scale];
            let relative_error =
                |[x, y]: [f64; 2]| (b[0] - (x + y)).hypot(b[1] - (x + d * y)) / b[0].hypot(b[1]);
            let mut sol = [f64::NAN; 2];
            let primary = super::solve_with_iterative_refinement(&fac, &k, &b, &mut sol, 0, None);
            assert!(matches!(primary, Err(KktError::DidNotConverge)));
            let initial = relative_error(sol);
            assert!(initial > 1e-3, "primary residual {initial}");
            sol.fill(f64::NAN);
            super::solve_with_iterative_refinement(&fac, &k, &b, &mut sol, 1, None).unwrap();
            let refined = relative_error(sol);
            assert!(refined <= 1e-3, "refined residual {refined}");
        }
    }

    #[test]
    fn refinement_does_not_accept_unmodified_rejected_primary() {
        // The original tiny pivot is regularized to 1e-8. A stale matrix
        // containing that replacement would falsely certify the primary solve.
        let k = CscMatrix::from_raw_parts(1, 1, vec![0, 1], vec![0], vec![1e-20]);
        let stale = CscMatrix::from_triplets(&[0], &[0], &[1e-8], 1, 1).unwrap();
        let fac = checked_factor(&k, &[0]);
        let mut sol = [1.];
        let result =
            super::solve_with_iterative_refinement(&fac, &stale, &[1e-8], &mut sol, 1, None);
        assert!(matches!(result, Err(KktError::DidNotConverge)));
    }

    #[test]
    fn refinement_validates_combined_direction_against_original_rhs() {
        // The second pivot is replaced by 1e-8. The correction misses almost
        // all of its tiny RHS but reduces the original residual.
        // Construct the exact diagonal without the triplet drop tolerance.
        let k = CscMatrix::from_raw_parts(2, 2, vec![0, 1, 2], vec![0, 1], vec![1., 1e-20]);
        let fac = checked_factor(&k, &[0, 1]);
        let b = [1., 1e-8];
        let mut primary = [0.; 2];
        fac.solve(&b, &mut primary).unwrap();
        let residual = [1. - primary[0], 1e-8 - 1e-20 * primary[1]];
        assert!(matches!(
            fac.solve(&residual, &mut [0.; 2]),
            Err(KktError::DidNotConverge)
        ));
        let mut x = [0.; 2];
        super::solve_with_iterative_refinement(&fac, &k, &b, &mut x, 1, None).unwrap();
        let error = (1. - x[0]).hypot(1e-8 - 1e-20 * x[1]);
        assert!(error < residual[0].hypot(residual[1]) && error <= 1e-8);
        assert!((x[1] - (1. + residual[1] / 1e-8)).abs() < 1e-14);
    }

    #[test]
    fn refinement_preserves_verified_direction_when_combined_residual_fails() {
        // The trailing block [1 1; 1 1-1e-8] has a negative Schur pivot
        // replaced by +1e-8. Each correction doubles the last-row error:
        // 8e-4 passes the original RHS check, 1.6e-3 fails it.
        let k = CscMatrix::from_triplets(
            &[0, 1, 1, 2],
            &[0, 1, 2, 2],
            &[1e-12, 1., 1., 1. - 1e-8],
            3,
            3,
        )
        .unwrap();
        let fac = checked_factor(&k, &[0, 1, 2]);
        let b = [1., 0., 4e-4];
        let mut primary = [0.; 3];
        fac.solve(&b, &mut primary).unwrap();
        let residual = |x: [f64; 3]| {
            [
                1. - 1e-12 * x[0],
                -x[1] - x[2],
                4e-4 - (x[1] + (1. - 1e-8) * x[2]),
            ]
        };
        let r = residual(primary);
        assert!((r[2] - 8e-4).abs() < 1e-10);
        let mut correction = [0.; 3];
        assert!(matches!(
            fac.solve(&r, &mut correction),
            Err(KktError::DidNotConverge)
        ));
        let trial = std::array::from_fn(|i| primary[i] + correction[i]);
        assert!((residual(trial)[2] - 1.6e-3).abs() < 1e-10);
        let mut x = [0.; 3];
        super::solve_with_iterative_refinement(&fac, &k, &b, &mut x, 1, None).unwrap();
        assert_eq!(x, primary);
    }

    #[test]
    fn ldl_refinement_rejects_nonconverged_last_correction_and_expired_primary() {
        let unit = CscMatrix::from_triplets(&[0], &[0], &[1.], 1, 1).unwrap();
        let fac = checked_factor(&unit, &[0]);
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
    fn schur_ldl_rejects_exact_reduced_solve_with_wrong_recovered_direction() {
        // S = 1 + 2^54 rounds to 2^54. The reduced solution is exactly 1,
        // but dy = 0 leaves the first augmented equation off by 1.
        let unit = CscMatrix::from_triplets(&[0], &[0], &[1.], 1, 1).unwrap();
        let delta = 2_f64.powi(-54);
        let aug = build_augmented_system(&unit, &unit, &[0.], 0., delta);
        let (schur, inverse) = build_schur_system(&unit, &unit, &[0.], 0., delta);
        let fac = checked_factor(&schur, &[0]);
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

    fn checked_factor(k: &CscMatrix, perm: &[usize]) -> KktFactor {
        use otspot_num::linalg::kkt_solver::{factorize_kkt_with_cached_perm_par, KktConfig};
        factorize_kkt_with_cached_perm_par(k, perm, None, &KktConfig::default(), faer::Par::Seq)
            .unwrap()
    }

    fn checked_schur_and_augmented(
        q: &CscMatrix,
        a: &CscMatrix,
        sigma: &[f64],
        rho: f64,
        delta: f64,
        rd: &[f64],
        rp: &[f64],
        natural_order: bool,
    ) -> (Vec<f64>, Vec<f64>) {
        let aug = build_augmented_system(q, a, sigma, rho, delta);
        let perm = if natural_order {
            (0..aug.nrows()).collect()
        } else {
            amd_with_deadline(aug.nrows(), aug.col_ptr(), aug.row_ind(), None)
        };
        let mut direct = vec![0.; aug.nrows()];
        checked_factor(&aug, &perm)
            .solve(&[rd, rp].concat(), &mut direct)
            .unwrap();

        let (reduced, inverse) = build_schur_system(q, a, sigma, rho, delta);
        let order = amd_with_deadline(reduced.nrows(), reduced.col_ptr(), reduced.row_ind(), None);
        let mut recovered = vec![0.; aug.nrows()];
        let (dx, dy) = recovered.split_at_mut(rd.len());
        solve_kkt_via_schur(
            &checked_factor(&reduced, &order),
            &inverse,
            &aug,
            a,
            rd,
            rp,
            dx,
            dy,
            None,
        )
        .unwrap();
        (direct, recovered)
    }

    #[test]
    fn checked_schur_and_augmented_satisfy_mixed_rows_at_multiple_scales() {
        let q = CscMatrix::from_triplets(&[0, 1, 2, 3], &[0, 1, 2, 3], &[2., 4., 0.5, 1.], 4, 4)
            .unwrap();
        let a = CscMatrix::from_triplets(
            &[0, 0, 1, 1, 2, 3, 4, 5, 5],
            &[0, 1, 2, 3, 0, 1, 2, 0, 3],
            &[1., 1., 1., 1., 1., 1., -1., 1., 1.],
            6,
            4,
        )
        .unwrap();
        let rd = [0.5, -1., 0.2, 0.8];
        let rp = [0.1, 0.2, -0.3, 0.4, -0.5, 0.6];
        let (direct, recovered) = checked_schur_and_augmented(
            &q,
            &a,
            &[0., 0., 1e-3, 10., 1e3, 0.05],
            0.05,
            0.02,
            &rd,
            &rp,
            false,
        );
        for (&d, &r) in direct.iter().zip(&recovered) {
            assert!((d - r).abs() < 1e-6 * d.abs().max(r.abs()).max(1e-12));
        }
        // Evaluate the two regularized blocks independently of CSC assembly.
        for sol in [&direct, &recovered] {
            let (x, y) = sol.split_at(4);
            let lhs = [
                2.05 * x[0] + y[0] + y[2] + y[5],
                4.05 * x[1] + y[0] + y[3],
                0.55 * x[2] + y[1] - y[4],
                1.05 * x[3] + y[1] + y[5],
                x[0] + x[1] - 0.02 * y[0],
                x[2] + x[3] - 0.02 * y[1],
                x[0] - 0.021 * y[2],
                x[1] - 10.02 * y[3],
                -x[2] - 1000.02 * y[4],
                x[0] + x[3] - 0.07 * y[5],
            ];
            for (v, b) in lhs.into_iter().zip(rd.into_iter().chain(rp)) {
                assert!((v - b).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn checked_schur_recovers_exact_two_variable_kkt_solution() {
        let q = CscMatrix::from_triplets(&[0, 1], &[0, 1], &[2., 4.], 2, 2).unwrap();
        let a = CscMatrix::from_triplets(&[0, 0], &[0, 1], &[1., 1.], 1, 2).unwrap();
        let (direct, recovered) =
            checked_schur_and_augmented(&q, &a, &[0.5], 0.1, 0.05, &[1., 2.], &[3.], true);
        // Eliminate x from 2.1 x0+y=1, 4.1 x1+y=2, x0+x1-0.55 y=3.
        for ((&d, &r), num) in direct.iter().zip(&recovered).zip([27110., 19220., -35060.]) {
            assert!((r - d).abs() < 1e-9);
            assert!((r - num / 21871.).abs() < 1e-12);
        }
    }

    #[test]
    fn checked_schur_ldl_solves_live_and_clears_buffers_on_deadline_error() {
        let unit = CscMatrix::from_triplets(&[0], &[0], &[1.], 1, 1).unwrap();
        let factor = checked_factor(&unit, &[0]);
        let aug = build_augmented_system(&CscMatrix::new(1, 1), &unit, &[0.], 0., 1.);
        let (mut dx, mut dy) = ([3.], [-2.]);
        let now = std::time::Instant::now();
        let run = |deadline, x: &mut [f64], y: &mut [f64]| {
            solve_kkt_via_schur(
                &factor,
                &[1.],
                &aug,
                &unit,
                &[1.],
                &[0.],
                x,
                y,
                Some(deadline),
            )
        };
        run(now + std::time::Duration::from_secs(1), &mut dx, &mut dy).unwrap();
        assert_eq!((dx, dy), ([1.], [1.]));
        assert!(matches!(
            run(now, &mut dx, &mut dy),
            Err(KktError::DeadlineExceeded)
        ));
        assert_eq!((dx, dy), ([0.], [0.]));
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

    #[test]
    fn checked_schur_gondzio_requires_additive_improvement_before_publishing() {
        let q = CscMatrix::from_triplets(&[0, 1], &[0, 1], &[2., 2.], 2, 2).unwrap();
        let a = CscMatrix::from_triplets(&[0, 0], &[0, 1], &[1., 1.], 1, 2).unwrap();
        let aug = build_augmented_system(&q, &a, &[0.], 0.1, 0.05);
        let (schur, inv) = build_schur_system(&q, &a, &[0.], 0.1, 0.05);
        let perm = amd_with_deadline(2, schur.col_ptr(), schur.row_ind(), None);
        let fac = checked_factor(&schur, &perm);
        // Equality-only steps reach alpha=1. The exact zero trial may
        // replace the previous direction only if the gain is large enough.
        for (start, accept) in [(0.9999, false), (1. - 2. * ALPHA_IMPROVE_THRESHOLD, true)] {
            let (mut dx, mut dy, mut ds) = ([1., -1.], [2.], [0.]);
            let alpha = gondzio_correctors_schur(
                &[0.],
                &[1.],
                &[true],
                0,
                &[0., 0.],
                &[0.],
                &[0.],
                &[0.],
                &fac,
                &inv,
                &aug,
                &a,
                1,
                5,
                start,
                &mut dx,
                &mut dy,
                &mut ds,
                None,
            )
            .unwrap();
            if accept {
                assert_eq!(alpha, 1.);
                assert_eq!((dx, dy, ds), ([0., 0.], [0.], [0.]));
            } else {
                assert_eq!(alpha, start);
                assert_eq!((dx, dy, ds), ([1., -1.], [2.], [0.]));
            }
        }
    }
}
