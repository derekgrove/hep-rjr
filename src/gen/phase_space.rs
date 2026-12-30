//! Exact two-body and `N`-body Raubold-Lynch Lorentz-invariant phase-space
//! decay generators using [`crate::lorentz::get_p`] and [`crate::math`].

use core::f64::consts::PI;

use crate::error::RjrError;
use crate::gen::rng::SeededRng;
use crate::kernels::is_valid_boost;
use crate::lorentz::{get_p, FourVector, Vec3};
use crate::math;

/// Kinematic slack allowed for rounding where a mass equals the sum of its daughters'.
pub(super) const MASS_THRESHOLD_EPS: f64 = 1e-11;

/// Maximum rejection-sampling attempts for Raubold-Lynch phase-space weighting.
const MAX_RAUBOLD_LYNCH_ATTEMPTS: usize = 200_000;

/// Constructs a right-handed orthonormal triad `(e_x, e_y, e_z)` whose third
/// axis aligns with `z_axis` (falling back to [`Vec3::Z_AXIS`] when `z_axis` is
/// degenerate).
pub(crate) fn helicity_basis(z_axis: Vec3) -> (Vec3, Vec3, Vec3) {
    let ez = if z_axis.mag2() > 0.0 {
        z_axis.unit()
    } else {
        Vec3::Z_AXIS
    };
    let ref_v = if ez.x.abs() < 0.9 {
        Vec3::X_AXIS
    } else {
        Vec3::Y_AXIS
    };
    let ey = ez.cross(ref_v).unit();
    let ex = ey.cross(ez);
    (ex, ey, ez)
}

/// Generates an exact two-body decay in the parent's rest frame using
/// [`crate::lorentz::get_p`] and the helicity basis defined by `z_axis`.
///
/// Child 0 is emitted along `(cos_theta, phi)` relative to `z_axis` and child 1
/// is emitted back-to-back, conserving 4-momentum exactly:
/// `p1 + p2 == (0, 0, 0, parent_mass)`.
pub(crate) fn decay_2body(
    parent_mass: f64,
    m1: f64,
    m2: f64,
    cos_theta: f64,
    phi: f64,
    z_axis: Vec3,
) -> Result<[FourVector; 2], RjrError> {
    if !(parent_mass.is_finite() && m1.is_finite() && m2.is_finite()) {
        return Err(RjrError::InvalidInput {
            message: format!(
                "non-finite masses in 2-body decay: parent={parent_mass}, children=({m1}, {m2})"
            ),
        });
    }
    if parent_mass < 0.0 || m1 < 0.0 || m2 < 0.0 {
        return Err(RjrError::InvalidInput {
            message: format!(
                "negative mass in 2-body decay: parent={parent_mass}, children=({m1}, {m2})"
            ),
        });
    }
    if parent_mass + MASS_THRESHOLD_EPS < m1 + m2 {
        return Err(RjrError::InvalidInput {
            message: format!(
                "kinematically forbidden 2-body decay: parent mass {parent_mass} < child mass sum {}",
                m1 + m2
            ),
        });
    }

    let p_mag = get_p(parent_mass, m1, m2);
    let cos_t = cos_theta.clamp(-1.0, 1.0);
    let sin_t = (1.0 - cos_t * cos_t).max(0.0).sqrt();
    let (sin_p, cos_p) = math::sincos(phi);

    let (ex, ey, ez) = helicity_basis(z_axis);
    let dir = ex.scale(sin_t * cos_p) + ey.scale(sin_t * sin_p) + ez.scale(cos_t);
    let q = dir.scale(p_mag);

    Ok([
        FourVector::from_vect_m(q, m1),
        FourVector::from_vect_m(-q, m2),
    ])
}

/// Generates an exact unweighted `N`-body (`N >= 2`) Lorentz-invariant
/// phase-space decay in the parent's rest frame via the **Raubold-Lynch**
/// algorithm (F. James, CERN 68-15; matching ROOT `TGenPhaseSpace`), using
/// exclusively [`crate::math`] for transcendentals.
pub(crate) fn decay_nbody(
    parent_mass: f64,
    child_masses: &[f64],
    rng: &mut SeededRng,
) -> Result<Vec<FourVector>, RjrError> {
    let n = child_masses.len();
    if n < 2 {
        return Err(RjrError::InvalidTopology {
            message: format!("phase-space decay requires >= 2 children, got {n}"),
        });
    }
    if !parent_mass.is_finite() || parent_mass < 0.0 {
        return Err(RjrError::InvalidInput {
            message: format!("invalid parent mass {parent_mass} in {n}-body decay"),
        });
    }

    let mut cum_min = Vec::with_capacity(n);
    let mut sum_m = 0.0;
    for &m in child_masses {
        if !m.is_finite() || m < 0.0 {
            return Err(RjrError::InvalidInput {
                message: format!("invalid child mass {m} in {n}-body decay"),
            });
        }
        sum_m += m;
        cum_min.push(sum_m);
    }

    if parent_mass + MASS_THRESHOLD_EPS < sum_m {
        return Err(RjrError::InvalidInput {
            message: format!(
                "kinematically forbidden {n}-body decay: parent mass {parent_mass} < child mass sum {sum_m}"
            ),
        });
    }

    let excess = (parent_mass - sum_m).max(0.0);
    if excess <= 0.0 {
        return Ok(child_masses
            .iter()
            .map(|&m| FourVector::from_vect_m(Vec3::ZERO, m))
            .collect());
    }

    if n == 2 {
        let cos_t = rng.uniform(-1.0, 1.0);
        let phi = rng.uniform(-PI, PI);
        let pair = decay_2body(
            parent_mass,
            child_masses[0],
            child_masses[1],
            cos_t,
            phi,
            Vec3::Z_AXIS,
        )?;
        return Ok(pair.to_vec());
    }

    // Exact Raubold-Lynch upper bound on phase-space weight:
    // W_max = prod_{k=1}^{n-1} get_p(S_k + T, S_{k-1}, m_k).
    let mut w_max = 1.0;
    for k in 1..n {
        w_max *= get_p(cum_min[k] + excess, cum_min[k - 1], child_masses[k]);
    }

    let mut r = vec![0.0; n];
    r[n - 1] = 1.0;
    let mut inv_mass = vec![0.0; n];
    let mut p_breakup = vec![0.0; n];

    let mut accepted = false;
    for _ in 0..MAX_RAUBOLD_LYNCH_ATTEMPTS {
        for slot in &mut r[1..(n - 1)] {
            *slot = rng.uniform_open01();
        }
        r[1..(n - 1)].sort_unstable_by(f64::total_cmp);

        for k in 0..n {
            inv_mass[k] = cum_min[k] + r[k] * excess;
        }
        // Pin exact endpoints against floating-point drift.
        inv_mass[0] = child_masses[0];
        inv_mass[n - 1] = parent_mass;

        let mut w = 1.0;
        for k in 1..n {
            let pk = get_p(inv_mass[k], inv_mass[k - 1], child_masses[k]);
            p_breakup[k] = pk;
            w *= pk;
        }

        if w_max <= 0.0 || rng.uniform01() * w_max <= w {
            accepted = true;
            break;
        }
    }

    if !accepted {
        return Err(RjrError::InvalidInput {
            message: format!(
                "Raubold-Lynch phase-space rejection sampling did not accept within {MAX_RAUBOLD_LYNCH_ATTEMPTS} attempts (n={n}, M={parent_mass})"
            ),
        });
    }

    // Sequential cascade reconstruction from M_1 -> (m_0, m_1) up to M_{n-1} = parent_mass.
    let mut out = vec![FourVector::ZERO; n];

    // Step k = 1: initialize particles 0 and 1 back-to-back in M_1's rest frame
    // (avoids luminal boost when m_0 == 0).
    {
        let p1 = p_breakup[1];
        let cos_t = rng.uniform(-1.0, 1.0);
        let sin_t = (1.0 - cos_t * cos_t).max(0.0).sqrt();
        let phi = rng.uniform(-PI, PI);
        let (sin_p, cos_p) = math::sincos(phi);
        let q1 = Vec3::new(p1 * sin_t * cos_p, p1 * sin_t * sin_p, p1 * cos_t);
        out[0] = FourVector::from_vect_m(-q1, child_masses[0]);
        out[1] = FourVector::from_vect_m(q1, child_masses[1]);
    }

    // Steps k = 2..n: emit child k in M_k's rest frame and boost subsystem 0..k
    // from M_{k-1}'s rest frame into M_k's rest frame.
    for k in 2..n {
        let pk = p_breakup[k];
        let cos_t = rng.uniform(-1.0, 1.0);
        let sin_t = (1.0 - cos_t * cos_t).max(0.0).sqrt();
        let phi = rng.uniform(-PI, PI);
        let (sin_p, cos_p) = math::sincos(phi);
        let qk = Vec3::new(pk * sin_t * cos_p, pk * sin_t * sin_p, pk * cos_t);

        out[k] = FourVector::from_vect_m(qk, child_masses[k]);

        let e_sub = (pk * pk + inv_mass[k - 1] * inv_mass[k - 1]).sqrt();
        if e_sub > 0.0 {
            let beta = (-qk).scale(1.0 / e_sub);
            if is_valid_boost(beta) {
                for p in &mut out[..k] {
                    p.boost_in_place(beta);
                }
            }
        }
    }

    Ok(out)
}
