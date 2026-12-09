//! Shared `pub(crate)` guarded RestFrames kinematic kernels used by both
//! Layer 1 ([`crate::engine`]) and Layer 2 ([`crate::isr`]).
//!
//! Centralizing these kernels guarantees identical floating-point operation order
//! and identical degenerate-kinematics guards (`is_finite()` + subluminal boost
//! checks) across both layers.

use core::f64::consts::PI;

use crate::lorentz::{clamp_nonneg, get_p, FourVector, Vec3};
use crate::math;

/// Minimum visible energy threshold for `SetRapidityInvJigsaw` (`SetRapidityInvJigsaw.cc:62`).
pub(crate) const VISIBLE_ENERGY_FLOOR: f64 = 1e-8;

/// Minimum visible energy per slot for `MinMassesSqInvJigsaw` non-empty check
/// (`MinMassesSqInvJigsaw.cc:118`).
pub(crate) const EMPTY_SIDE_ENERGY: f64 = 1e-6;

/// Returns `true` iff `beta` has finite components and strictly subluminal norm (`|beta| < 1`).
#[inline]
pub(crate) fn is_valid_boost(beta: Vec3) -> bool {
    let bmag = beta.mag();
    bmag.is_finite() && bmag < 1.0
}

/// Two-body minimum invisible mass (`MinMassesSqInvJigsaw::GetMinimumMass`,
/// `MinMassesSqInvJigsaw.cc:56-94`, `n_pairs = 2`):
/// evaluates `sum_i sqrt(|p_i(V)|^2 + m_inv_i^2)` in the rest frame of `va + vb`,
/// falling back to `clamp_nonneg(minv_a) + clamp_nonneg(minv_b)` when the CM boost
/// is superluminal or non-finite.
#[inline]
pub(crate) fn minimum_mass_2body(va: FourVector, vb: FourVector, minv_a: f64, minv_b: f64) -> f64 {
    let ma = clamp_nonneg(minv_a);
    let mb = clamp_nonneg(minv_b);
    let vis_tot = va + vb;
    let boost = vis_tot.boost_vector();
    let bmag = boost.mag();
    if bmag >= 1.0 || !bmag.is_finite() {
        return ma + mb;
    }
    let va_r = va.boost(-boost);
    let vb_r = vb.boost(-boost);
    let pa = va_r.p();
    let pb = vb_r.p();
    let ecm = (pa * pa + ma * ma).sqrt() + (pb * pb + mb * mb).sqrt();
    clamp_nonneg(ecm)
}

/// Specialized massless-child two-body minimum invisible mass (used by Layer 2 ISR solvers).
#[allow(dead_code)]
#[inline]
pub(crate) fn minimum_mass_2body_massless(va: FourVector, vb: FourVector) -> f64 {
    minimum_mass_2body(va, vb, 0.0, 0.0)
}

/// General `N`-body minimum invisible mass (`MinMassesSqInvJigsaw::GetMinimumMass`,
/// `MinMassDiffInvJigsaw::GetMinimumMass`, `MaxProbBreitWignerInvJigsaw::GetMinimumMass`):
/// evaluates `sum_i sqrt(|p_i(V)|^2 + m_inv_i^2)` in the rest frame of `sum_i p_vis[i]`,
/// falling back to `sum_i clamp_nonneg(m_inv[i])` when the boost is superluminal or non-finite.
pub(crate) fn minimum_mass_nbody(p_vis: &[FourVector], m_inv: &[f64]) -> f64 {
    let n = p_vis.len();
    if n == 0 {
        return 0.0;
    }
    if n == 1 {
        return clamp_nonneg(m_inv[0]);
    }
    if n == 2 {
        return minimum_mass_2body(p_vis[0], p_vis[1], m_inv[0], m_inv[1]);
    }
    let mut vis_tot = FourVector::ZERO;
    for &v in p_vis {
        vis_tot += v;
    }
    let boost = vis_tot.boost_vector();
    let bmag = boost.mag();
    if bmag >= 1.0 || !bmag.is_finite() {
        return m_inv.iter().map(|&m| clamp_nonneg(m)).sum();
    }
    let mut ecm = 0.0;
    for (&v, &m) in p_vis.iter().zip(m_inv) {
        let vr = v.boost(-boost);
        let p = vr.p();
        let mi = clamp_nonneg(m);
        ecm += (p * p + mi * mi).sqrt();
    }
    clamp_nonneg(ecm)
}

/// `SetMassInvJigsaw::AnalyzeEvent` (`SetMassInvJigsaw.cc:53-64`):
/// attaches `clamp_nonneg(m_i)` to `p_vect` and applies exact `State::SetFourVector` clamping.
#[inline]
pub(crate) fn set_mass_inv(p_vect: Vec3, m_i: f64) -> FourVector {
    let m = clamp_nonneg(m_i);
    FourVector::from_vect_m(p_vect, m).state_clamped()
}

/// `SetRapidityInvJigsaw::AnalyzeEvent` (`SetRapidityInvJigsaw.cc:51-72`) along an
/// arbitrary non-zero longitudinal `axis`: strips momentum parallel to `axis`, boosts
/// along `axis` to match `vis_p`'s longitudinal velocity when `vis_p.e > 1e-8` and
/// `|beta_axis| < 1` (finite), and applies `State::SetFourVector` clamping.
#[inline]
pub(crate) fn set_rapidity_inv_axis(
    inv_p: FourVector,
    vis_p: FourVector,
    axis: Vec3,
) -> FourVector {
    let axis_u = axis.unit();
    let v_inv = inv_p.vect() - axis_u.scale(inv_p.vect().dot(axis_u));
    let mut p = FourVector::from_vect_m(v_inv, inv_p.m());

    if vis_p.e > VISIBLE_ENERGY_FLOOR {
        let boost_z = axis_u.scale(vis_p.boost_vector().dot(axis_u));
        let bz = boost_z.mag();
        // Unified finite subluminal guard (matches both Layer 1 and Layer 2).
        if bz < 1.0 && bz.is_finite() {
            p.boost_in_place(boost_z);
        }
    }

    p.state_clamped()
}

/// `SetRapidityInvJigsaw::AnalyzeEvent` along the default beam (`+z`) axis.
#[allow(dead_code)]
#[inline]
pub(crate) fn set_rapidity_inv(inv_p: FourVector, vis_p: FourVector) -> FourVector {
    set_rapidity_inv_axis(inv_p, vis_p, Vec3::Z_AXIS)
}

/// Execution branch classification for [`split_invisible_2body`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MinMassesSq2BodyBranch {
    /// Branch A: `|BoostCM| >= 1` (or non-finite) or an empty visible slot (`E <= 1e-6`).
    DegenerateCmOrEmpty,
    /// Branch B: `|BoostINV| >= 1` or `|BoostVIS| >= 1` (or non-finite).
    DegenerateInvOrVis,
    /// Branch C: normal closed-form two-body split in the invisible rest frame.
    TwoBody,
}

/// Detailed outputs of [`split_invisible_2body`], carrying the already-clamped
/// child four-vectors and all intermediate boosts for Layer 2 tracing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct SplitInvisible2BodyResult {
    pub inv_a: FourVector,
    pub inv_b: FourVector,
    pub branch: MinMassesSq2BodyBranch,
    #[allow(dead_code)]
    pub beta_cm: Vec3,
    #[allow(dead_code)]
    pub beta_inv: Vec3,
    #[allow(dead_code)]
    pub beta_vis: Vec3,
    #[allow(dead_code)]
    pub split_axis_u: Vec3,
    #[allow(dead_code)]
    pub p_inv_star: f64,
}

/// Two-body `MinMassesSqInvJigsaw::AnalyzeEvent` (`MinMassesSqInvJigsaw.cc:96-187`),
/// with unified `is_finite()` and subluminal guards on `BoostCM`, `BoostINV`, and `BoostVIS`.
///
/// Returned `inv_a` and `inv_b` have already had `State::SetFourVector` (`state_clamped`)
/// applied once.
#[inline]
pub(crate) fn split_invisible_2body(
    inv: FourVector,
    va: FourVector,
    vb: FourVector,
    minv_a: f64,
    minv_b: f64,
) -> SplitInvisible2BodyResult {
    let minv = inv.m();
    let ma = clamp_nonneg(minv_a);
    let mb = clamp_nonneg(minv_b);
    let vis = va + vb;
    let n_nonzero = usize::from(va.e > EMPTY_SIDE_ENERGY) + usize::from(vb.e > EMPTY_SIDE_ENERGY);
    let boost_cm = (vis + inv).boost_vector();
    let bcm_mag = boost_cm.mag();

    // Branch A: |BoostCM| >= 1 (or non-finite) or empty visible slot.
    if bcm_mag >= 1.0 || !bcm_mag.is_finite() || n_nonzero < 2 {
        let inv_a = FourVector::from_vect_m(inv.vect(), ma).state_clamped();
        let inv_b = FourVector::from_vect_m(Vec3::ZERO, mb).state_clamped();
        return SplitInvisible2BodyResult {
            inv_a,
            inv_b,
            branch: MinMassesSq2BodyBranch::DegenerateCmOrEmpty,
            beta_cm: boost_cm,
            beta_inv: Vec3::ZERO,
            beta_vis: Vec3::ZERO,
            split_axis_u: Vec3::ZERO,
            p_inv_star: 0.0,
        };
    }

    // RestFrames boosts the aggregate INV and aggregate VIS four-vectors directly.
    let inv_cm = inv.boost(-boost_cm);
    let vis_cm = vis.boost(-boost_cm);
    let va_cm = va.boost(-boost_cm);
    let vb_cm = vb.boost(-boost_cm);

    let boost_inv = inv_cm.boost_vector();
    let boost_vis = vis_cm.boost_vector();
    let binv_mag = boost_inv.mag();
    let bvis_mag = boost_vis.mag();

    // Branch B: |BoostINV| >= 1 or |BoostVIS| >= 1 (or non-finite).
    if binv_mag >= 1.0 || bvis_mag >= 1.0 || !binv_mag.is_finite() || !bvis_mag.is_finite() {
        let inv_a = FourVector::from_vect_m(inv_cm.vect(), ma)
            .boost(boost_cm)
            .state_clamped();
        let inv_b = FourVector::from_vect_m(Vec3::ZERO, mb).state_clamped();
        return SplitInvisible2BodyResult {
            inv_a,
            inv_b,
            branch: MinMassesSq2BodyBranch::DegenerateInvOrVis,
            beta_cm: boost_cm,
            beta_inv: boost_inv,
            beta_vis: boost_vis,
            split_axis_u: Vec3::ZERO,
            p_inv_star: 0.0,
        };
    }

    // Branch C: normal 2-body split.
    let va_i = va_cm.boost(-boost_inv);
    let vb_i = vb_cm.boost(-boost_inv);
    let vdiff = (va_i.vect() - vb_i.vect()).unit();
    let pinv = get_p(minv, ma, mb);

    let inv_a = FourVector::from_vect_m(vdiff.scale(pinv), ma)
        .boost(boost_inv)
        .boost(boost_cm)
        .state_clamped();
    let inv_b = FourVector::from_vect_m(vdiff.scale(-pinv), mb)
        .boost(boost_inv)
        .boost(boost_cm)
        .state_clamped();

    SplitInvisible2BodyResult {
        inv_a,
        inv_b,
        branch: MinMassesSq2BodyBranch::TwoBody,
        beta_cm: boost_cm,
        beta_inv: boost_inv,
        beta_vis: boost_vis,
        split_axis_u: vdiff,
        p_inv_star: pinv,
    }
}

/// `ContraBoostInvJigsaw::GetMinimumMass` / `CombinedCBInvJigsaw::GetCBMinimumMass`,
/// with one deliberate difference from upstream `RestFrames` v1.0.0:
/// when the lighter visible system is massless (`mvismin <= 0`) and both invisible
/// minimum masses are zero (`minv1 == minv2 == 0`), upstream falls through and
/// evaluates `M12 * (1 + 0 / 0)` (`NaN`). This returns `M12`, the continuous limit
/// of the massive case.
pub(crate) fn cb_pair_minimum_mass(
    mut minv1: f64,
    mut minv2: f64,
    pvis1: FourVector,
    pvis2: FourVector,
) -> f64 {
    let mvis1 = clamp_nonneg(pvis1.m());
    let mvis2 = clamp_nonneg(pvis2.m());
    let m12 = (pvis1 + pvis2).m();

    if minv1 < -0.5 && minv2 < -0.5 {
        return 2.0 * get_p(m12, mvis1, mvis2);
    }

    minv1 = clamp_nonneg(minv1);
    minv2 = clamp_nonneg(minv2);
    let minvmax = clamp_nonneg(minv1.max(minv2));
    let mvismin = mvis1.min(mvis2);
    let mvismax = mvis1.max(mvis2);

    if minv1 < mvis2 && minv2 < mvis1 {
        if minvmax <= mvismin {
            return clamp_nonneg(m12 * m12 + 4.0 * (minvmax - mvismin) * (minvmax + mvismax))
                .sqrt();
        }
        return m12;
    }

    // Both upstream's `(mvismin <= 0 && minvmax > 0)` and the continuous massless limit
    // `(mvismin <= 0 && minvmax == 0)` yield `m12` instead of `0 / 0 -> NaN`.
    if mvismin <= 0.0 {
        return m12;
    }

    let num = (minv1 * minv1 - mvis2 * mvis2).max(minv2 * minv2 - mvis1 * mvis1);
    m12 * (1.0 + clamp_nonneg(num).sqrt() / mvismin)
}

/// Transverse `MinMassesSqCombJigsaw::EvaluateMetric` (`MinMassesSqCombJigsaw.cc:51-65`)
/// for the collapsed 3-state `CombSplit_ISR` objective:
/// `M_T^2({ISR}) + M_T^2({jets_S, leps_total, I})`.
#[allow(dead_code)]
#[inline]
pub(crate) fn outer_transverse_metric(
    isr: FourVector,
    jets_s: FourVector,
    leps_total: FourVector,
    inv: FourVector,
) -> f64 {
    let m2_isr = isr.transverse_projected(Vec3::Z_AXIS).m2();
    let s_cm = jets_s.transverse_projected(Vec3::Z_AXIS)
        + leps_total.transverse_projected(Vec3::Z_AXIS)
        + inv.transverse_projected(Vec3::Z_AXIS);
    m2_isr + s_cm.m2()
}

/// Newton-Raphson momentum scale solver (`MinMassesSqInvJigsaw::GetPScale`,
/// `MinMassesSqInvJigsaw.cc:190-220`), shared by multi-body `MinMassesSqInv`,
/// `MinMassDiffInv`, and `MaxProbBreitWignerInv`.
pub(crate) fn get_p_scale(minv: f64, p_inv: &[FourVector], m_inv: &[f64]) -> f64 {
    let n = p_inv.len();
    let mut p_inv2 = Vec::with_capacity(n);
    let mut ek = 0.0;
    let mut fk = 0.0;
    for i in 0..n {
        let p = p_inv[i].p();
        let p2 = p * p;
        p_inv2.push(p2);
        ek += (m_inv[i] * m_inv[i] + p2).sqrt();
        fk += m_inv[i];
    }
    if fk > minv || ek <= 0.0 || !minv.is_finite() {
        return 0.0;
    }

    let mut k2 = minv / ek;
    k2 *= k2;
    let mut dk2 = k2;
    let mut count = 0usize;
    while dk2.abs() >= 1e-10 && count < 100 {
        let mut f = -minv;
        let mut df = 0.0;
        for i in 0..n {
            let e = clamp_nonneg(m_inv[i] * m_inv[i] + k2 * p_inv2[i]).sqrt();
            f += e;
            if e > 0.0 {
                df += p_inv2[i] / e;
            }
        }
        if df == 0.0 || !df.is_finite() {
            break;
        }
        dk2 = 2.0 * f / df;
        k2 -= dk2;
        count += 1;
    }
    clamp_nonneg(k2).sqrt()
}

/// Rodrigues right-handed rotation of `v` by `angle` radians around `axis`,
/// matching ROOT `TVector3::Rotate(Double_t angle, const TVector3& axis)`.
pub(crate) fn rotate_around(v: Vec3, angle: f64, axis: Vec3) -> Vec3 {
    let mag = axis.mag();
    if mag <= 0.0 || !mag.is_finite() {
        return v;
    }
    let u = axis.scale(1.0 / mag);
    let (s, c) = math::sincos(angle);
    let one_minus_c = 1.0 - c;
    let u_dot_v = u.dot(v);
    let u_cross_v = u.cross(v);
    v.scale(c) + u.scale(one_minus_c * u_dot_v) + u_cross_v.scale(s)
}

/// Optimal 2D/3D Kabsch rotation aligning `p_inv` onto `p_vis`
/// (`MinMassesSqInvJigsaw::ApplyOptimalRotation`, `MinMassesSqInvJigsaw.cc:223-306`).
pub(crate) fn apply_optimal_rotation(p_vis: &[FourVector], p_inv: &mut [FourVector]) {
    let n = p_inv.len();
    let mut z = Vec3::ZERO;
    let mut index = 0usize;
    while z.mag() <= 0.0 && index < n {
        z = p_inv[index].vect().cross(p_vis[index].vect());
        index += 1;
    }
    if z.mag() <= 0.0 || !z.is_finite() {
        return; // already aligned or degenerate
    }
    z = z.unit();

    let mut is_2d = true;
    for i in 0..n {
        if z.dot(p_vis[i].vect().unit()) > 1e-8 {
            is_2d = false;
            break;
        }
        if z.dot(p_inv[i].vect().unit()) > 1e-8 {
            is_2d = false;
            break;
        }
    }

    if is_2d {
        let mut x = Vec3::ZERO;
        for i in 0..n {
            x += p_vis[i].vect() - p_inv[i].vect();
        }
        if x.mag() <= 0.0 || !x.is_finite() {
            return;
        }
        x = x.unit();
        let y = z.cross(x).unit();

        let mut num = 0.0;
        let mut den = 0.0;
        for i in 0..n {
            let pv = p_vis[i].vect();
            let pi = p_inv[i].vect();
            num += pv.dot(y) * (pv.dot(x) - pi.dot(x));
            den += pv.dot(pi);
        }

        let theta = math::atan2(num, den);
        for pi in p_inv.iter_mut() {
            let rot = rotate_around(pi.vect(), theta, -z);
            *pi = FourVector::new(rot.x, rot.y, rot.z, pi.e);
        }
        return;
    }

    // 3D Kabsch alignment via 3x3 SVD of H(i, j) = sum_p p_vis[p]_i * p_inv[p]_j
    // (MinMassesSqInvJigsaw.cc:273-303).
    let mut h = [[0.0_f64; 3]; 3];
    for p in 0..n {
        let inv_a = [p_inv[p].px, p_inv[p].py, p_inv[p].pz];
        let vis_a = [p_vis[p].px, p_vis[p].py, p_vis[p].pz];
        for (row, &vi) in h.iter_mut().zip(&vis_a) {
            for (cell, &ij) in row.iter_mut().zip(&inv_a) {
                *cell += ij * vi;
            }
        }
    }

    let (u, _s, v) = svd_3x3(h);
    // R = V * U^T, applied as R^T * p_inv = U * V^T * p_inv
    let mut r = [[0.0_f64; 3]; 3];
    for (r_row, v_row) in r.iter_mut().zip(&v) {
        for (cell, u_row) in r_row.iter_mut().zip(&u) {
            *cell = v_row[0] * u_row[0] + v_row[1] * u_row[1] + v_row[2] * u_row[2];
        }
    }

    for pi in p_inv.iter_mut() {
        let vx = pi.px;
        let vy = pi.py;
        let vz = pi.pz;
        let rot = Vec3::new(
            r[0][0] * vx + r[1][0] * vy + r[2][0] * vz,
            r[0][1] * vx + r[1][1] * vy + r[2][1] * vz,
            r[0][2] * vx + r[1][2] * vy + r[2][2] * vz,
        );
        *pi = FourVector::from_vect_m(rot, pi.m());
    }
}

/// Pure-safe 3x3 Singular Value Decomposition `H = U * diag(S) * V^T` using
/// cyclic Jacobi eigendecomposition of `H^T H`.
pub(crate) fn svd_3x3(h: [[f64; 3]; 3]) -> ([[f64; 3]; 3], [f64; 3], [[f64; 3]; 3]) {
    let mut a = [[0.0_f64; 3]; 3];
    for (i, a_row) in a.iter_mut().enumerate() {
        for (j, cell) in a_row.iter_mut().enumerate() {
            *cell = h[0][i] * h[0][j] + h[1][i] * h[1][j] + h[2][i] * h[2][j];
        }
    }

    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _sweep in 0..32 {
        let mut max_off = 0.0_f64;
        for &(p, q) in &[(0usize, 1usize), (0, 2), (1, 2)] {
            let apq = a[p][q];
            if apq.abs() > max_off {
                max_off = apq.abs();
            }
            if apq.abs() <= 1e-18 {
                continue;
            }
            let tau = (a[q][q] - a[p][p]) / (2.0 * apq);
            let t = if tau >= 0.0 {
                1.0 / (tau + (1.0 + tau * tau).sqrt())
            } else {
                -1.0 / (-tau + (1.0 + tau * tau).sqrt())
            };
            let c = 1.0 / (1.0 + t * t).sqrt();
            let s = t * c;

            let app = a[p][p];
            let aqq = a[q][q];
            a[p][p] = app - t * apq;
            a[q][q] = aqq + t * apq;
            a[p][q] = 0.0;
            a[q][p] = 0.0;

            let r = 3 - p - q;
            let arp = a[r][p];
            let arq = a[r][q];
            a[r][p] = c * arp - s * arq;
            a[p][r] = a[r][p];
            a[r][q] = s * arp + c * arq;
            a[q][r] = a[r][q];

            for row in &mut v {
                let vp = row[p];
                let vq = row[q];
                row[p] = c * vp - s * vq;
                row[q] = s * vp + c * vq;
            }
        }
        if max_off <= 1e-15 {
            break;
        }
    }

    let mut order = [0usize, 1, 2];
    let lambdas = [a[0][0], a[1][1], a[2][2]];
    order.sort_by(|&i, &j| {
        lambdas[j]
            .partial_cmp(&lambdas[i])
            .unwrap_or(core::cmp::Ordering::Equal)
    });

    let mut s = [0.0_f64; 3];
    let mut v_sorted = [[0.0_f64; 3]; 3];
    for col in 0..3 {
        let src = order[col];
        s[col] = clamp_nonneg(lambdas[src]).sqrt();
        for row in 0..3 {
            v_sorted[row][col] = v[row][src];
        }
    }

    let tol = (s[0] * 1e-12).max(1e-15);
    let mut u_cols = [Vec3::ZERO; 3];
    let mut rank = 0usize;
    for col in 0..3 {
        if s[col] > tol {
            let vc = Vec3::new(v_sorted[0][col], v_sorted[1][col], v_sorted[2][col]);
            let hv = Vec3::new(
                h[0][0] * vc.x + h[0][1] * vc.y + h[0][2] * vc.z,
                h[1][0] * vc.x + h[1][1] * vc.y + h[1][2] * vc.z,
                h[2][0] * vc.x + h[2][1] * vc.y + h[2][2] * vc.z,
            );
            u_cols[col] = hv.scale(1.0 / s[col]).unit();
            rank += 1;
        }
    }

    if rank == 0 {
        u_cols = [Vec3::X_AXIS, Vec3::Y_AXIS, Vec3::Z_AXIS];
    } else if rank == 1 {
        let u0 = u_cols[0];
        let trial = if u0.x.abs() < 0.9 {
            Vec3::X_AXIS
        } else {
            Vec3::Y_AXIS
        };
        let u1 = u0.cross(trial).unit();
        let u2 = u0.cross(u1).unit();
        u_cols[1] = u1;
        u_cols[2] = u2;
    } else if rank == 2 {
        let u2_raw = u_cols[0].cross(u_cols[1]).unit();
        let det_v = det_3x3(v_sorted);
        let u_cand = [u_cols[0], u_cols[1], u2_raw];
        let u_mat = cols_to_mat(u_cand);
        let det_u = det_3x3(u_mat);
        u_cols[2] = if det_u * det_v < 0.0 { -u2_raw } else { u2_raw };
    }

    let u = cols_to_mat(u_cols);
    (u, s, v_sorted)
}

fn cols_to_mat(cols: [Vec3; 3]) -> [[f64; 3]; 3] {
    [
        [cols[0].x, cols[1].x, cols[2].x],
        [cols[0].y, cols[1].y, cols[2].y],
        [cols[0].z, cols[1].z, cols[2].z],
    ]
}

fn det_3x3(m: [[f64; 3]; 3]) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

/// Deterministic 1D global minimization over `[-pi, pi]` using a coarse 64-point
/// scan followed by golden-section refinement around the best bracket.
pub(crate) fn optimize_angle_1d<F: Fn(f64) -> f64>(f: F) -> f64 {
    const N_GRID: usize = 64;
    let step = (2.0 * PI) / (N_GRID as f64);
    let mut best_idx = 0usize;
    let mut best_val = f64::INFINITY;
    for k in 0..N_GRID {
        let theta = -PI + (k as f64) * step;
        let v = f(theta);
        if v.is_finite() && v < best_val {
            best_val = v;
            best_idx = k;
        }
    }
    let center = -PI + (best_idx as f64) * step;
    golden_section_min(&f, center - step, center + step, 1e-12, 80)
}

/// Golden-section minimization of `f` on `[lo, hi]`.
fn golden_section_min<F: Fn(f64) -> f64>(
    f: &F,
    mut a: f64,
    mut b: f64,
    tol: f64,
    max_iter: usize,
) -> f64 {
    const INV_PHI: f64 = 0.618_033_988_749_894_9; // (sqrt(5) - 1) / 2
    let mut c = b - INV_PHI * (b - a);
    let mut d = a + INV_PHI * (b - a);
    let mut fc = f(c);
    let mut fd = f(d);
    for _ in 0..max_iter {
        if (b - a).abs() <= tol {
            break;
        }
        if fc <= fd {
            b = d;
            d = c;
            fd = fc;
            c = b - INV_PHI * (b - a);
            fc = f(c);
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + INV_PHI * (b - a);
            fd = f(d);
        }
    }
    if fc <= fd {
        c
    } else {
        d
    }
}

/// Deterministic 3D rotation-angle optimization over `(phi_z, phi_y, phi_x)` using
/// cyclic 1D global coordinate descent followed by Nelder-Mead simplex polishing.
pub(crate) fn optimize_angles_3d<F: Fn(f64, f64, f64) -> f64>(f: F) -> [f64; 3] {
    let mut p = [0.0_f64; 3];
    // 2 sweeps of global 1D coordinate minimization to locate the global basin.
    for _ in 0..2 {
        p[0] = optimize_angle_1d(|a| f(a, p[1], p[2]));
        p[1] = optimize_angle_1d(|b| f(p[0], b, p[2]));
        p[2] = optimize_angle_1d(|c| f(p[0], p[1], c));
    }
    // Nelder-Mead simplex polish around `p` for coupled 3D precision.
    let step = 0.25_f64;
    let mut simplex = [
        p,
        [p[0] + step, p[1], p[2]],
        [p[0], p[1] + step, p[2]],
        [p[0], p[1], p[2] + step],
    ];
    let mut vals = [
        f(simplex[0][0], simplex[0][1], simplex[0][2]),
        f(simplex[1][0], simplex[1][1], simplex[1][2]),
        f(simplex[2][0], simplex[2][1], simplex[2][2]),
        f(simplex[3][0], simplex[3][1], simplex[3][2]),
    ];

    for _ in 0..250 {
        let mut order = [0usize, 1, 2, 3];
        order.sort_by(|&i, &j| {
            vals[i]
                .partial_cmp(&vals[j])
                .unwrap_or(core::cmp::Ordering::Equal)
        });
        let best = order[0];
        let second_worst = order[2];
        let worst = order[3];

        let spread = (vals[worst] - vals[best]).abs();
        let mut max_dx = 0.0_f64;
        let best_pt = simplex[best];
        for &idx in &order[1..] {
            for (&xi, &xb) in simplex[idx].iter().zip(&best_pt) {
                max_dx = max_dx.max((xi - xb).abs());
            }
        }
        if spread < 1e-13 && max_dx < 1e-10 {
            break;
        }

        let mut centroid = [0.0_f64; 3];
        for &idx in &order[0..3] {
            for (c, &s) in centroid.iter_mut().zip(&simplex[idx]) {
                *c += s / 3.0;
            }
        }

        let mut xr = [0.0_f64; 3];
        for d in 0..3 {
            xr[d] = centroid[d] + (centroid[d] - simplex[worst][d]);
        }
        let fr = f(xr[0], xr[1], xr[2]);

        if fr < vals[best] {
            let mut xe = [0.0_f64; 3];
            for d in 0..3 {
                xe[d] = centroid[d] + 2.0 * (xr[d] - centroid[d]);
            }
            let fe = f(xe[0], xe[1], xe[2]);
            if fe < fr {
                simplex[worst] = xe;
                vals[worst] = fe;
            } else {
                simplex[worst] = xr;
                vals[worst] = fr;
            }
        } else if fr < vals[second_worst] {
            simplex[worst] = xr;
            vals[worst] = fr;
        } else {
            let mut xc = [0.0_f64; 3];
            let outside = fr < vals[worst];
            for d in 0..3 {
                xc[d] = if outside {
                    centroid[d] + 0.5 * (xr[d] - centroid[d])
                } else {
                    centroid[d] + 0.5 * (simplex[worst][d] - centroid[d])
                };
            }
            let fc = f(xc[0], xc[1], xc[2]);
            if fc < vals[worst].min(fr) {
                simplex[worst] = xc;
                vals[worst] = fc;
            } else {
                let best_pt = simplex[best];
                for &idx in &order[1..] {
                    for (xi, &xb) in simplex[idx].iter_mut().zip(&best_pt) {
                        *xi = xb + 0.5 * (*xi - xb);
                    }
                    vals[idx] = f(simplex[idx][0], simplex[idx][1], simplex[idx][2]);
                }
            }
        }
    }

    let mut best_i = 0usize;
    for i in 1..4 {
        if vals[i] < vals[best_i] {
            best_i = i;
        }
    }
    simplex[best_i]
}
