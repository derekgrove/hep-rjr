//! Exact Lorentz four-vector and Euclidean three-vector primitives matching
//! ROOT `TLorentzVector` / `TVector3` and `RestFrames` numerical conventions.
//!
//! All transcendental calls use vendored IEEE-754 `libm` kernels (`crate::math`)
//! so results are bit-for-bit identical across Linux and macOS.

use core::f64::consts::PI;
use core::ops::{Add, AddAssign, Mul, Neg, Sub, SubAssign};

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::math;

/// Euclidean three-vector `(x, y, z)` matching ROOT `TVector3` operation order.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct Vec3 {
    /// Cartesian `x` component.
    pub x: f64,
    /// Cartesian `y` component.
    pub y: f64,
    /// Cartesian `z` component.
    pub z: f64,
}

impl Vec3 {
    /// The zero vector `(0, 0, 0)`.
    pub const ZERO: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };
    /// Unit vector along `+x`.
    pub const X_AXIS: Self = Self {
        x: 1.0,
        y: 0.0,
        z: 0.0,
    };
    /// Unit vector along `+y`.
    pub const Y_AXIS: Self = Self {
        x: 0.0,
        y: 1.0,
        z: 0.0,
    };
    /// Unit vector along `+z` (beam axis).
    pub const Z_AXIS: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 1.0,
    };

    /// Constructs a new `Vec3` from Cartesian components.
    #[inline]
    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }

    /// Constructs a `Vec3` from `[x, y, z]`.
    #[inline]
    pub const fn from_array(a: [f64; 3]) -> Self {
        Self {
            x: a[0],
            y: a[1],
            z: a[2],
        }
    }

    /// Converts to `[x, y, z]`.
    #[inline]
    pub const fn to_array(self) -> [f64; 3] {
        [self.x, self.y, self.z]
    }

    /// Constructs a transverse vector `(pt * cos(phi), pt * sin(phi), 0.0)`.
    #[inline]
    pub fn from_pt_phi(pt: f64, phi: f64) -> Self {
        Self {
            x: pt * math::cos(phi),
            y: pt * math::sin(phi),
            z: 0.0,
        }
    }

    /// Squared Euclidean norm `x*x + y*y + z*z` (left-associated, matching ROOT).
    #[inline]
    pub fn mag2(self) -> f64 {
        (self.x * self.x + self.y * self.y) + self.z * self.z
    }

    /// Euclidean norm `sqrt(mag2())`.
    #[inline]
    pub fn mag(self) -> f64 {
        self.mag2().sqrt()
    }

    /// Squared transverse component `x*x + y*y`.
    #[inline]
    pub fn perp2(self) -> f64 {
        self.x * self.x + self.y * self.y
    }

    /// Transverse magnitude `sqrt(x*x + y*y)`.
    #[inline]
    pub fn perp(self) -> f64 {
        self.perp2().sqrt()
    }

    /// Azimuthal angle in `(-pi, pi]` matching ROOT `TVector3::Phi()`.
    #[inline]
    pub fn phi(self) -> f64 {
        if self.x == 0.0 && self.y == 0.0 {
            0.0
        } else {
            math::atan2(self.y, self.x)
        }
    }

    /// Polar angle in `[0, pi]` matching ROOT `TVector3::Theta()`.
    #[inline]
    pub fn theta(self) -> f64 {
        if self.x == 0.0 && self.y == 0.0 && self.z == 0.0 {
            0.0
        } else {
            math::atan2(self.perp(), self.z)
        }
    }

    /// Pseudorapidity matching ROOT `TVector3::PseudoRapidity()`.
    #[inline]
    pub fn eta(self) -> f64 {
        let mag = self.mag();
        if mag == 0.0 {
            return 0.0;
        }
        let cos_theta = self.z / mag;
        if cos_theta * cos_theta < 1.0 {
            -0.5 * math::log((1.0 - cos_theta) / (1.0 + cos_theta))
        } else if self.z == 0.0 {
            0.0
        } else if self.z > 0.0 {
            10e10
        } else {
            -10e10
        }
    }

    /// Euclidean dot product `(x*ox + y*oy) + z*oz`.
    #[inline]
    pub fn dot(self, other: Self) -> f64 {
        (self.x * other.x + self.y * other.y) + self.z * other.z
    }

    /// Euclidean cross product `self × other`.
    #[inline]
    pub fn cross(self, other: Self) -> Self {
        Self {
            x: self.y * other.z - self.z * other.y,
            y: self.z * other.x - self.x * other.z,
            z: self.x * other.y - self.y * other.x,
        }
    }

    /// Unit vector matching ROOT `TVector3::Unit()` disassembly:
    /// computes `inv = 1.0 / sqrt(mag2())` once and multiplies each component.
    /// Returns `*self` unchanged when `mag2() <= 0.0` (or NaN).
    #[inline]
    pub fn unit(self) -> Self {
        let tot = self.mag2();
        if tot > 0.0 {
            let inv = 1.0 / tot.sqrt();
            Self {
                x: self.x * inv,
                y: self.y * inv,
                z: self.z * inv,
            }
        } else {
            self
        }
    }

    /// Azimuthal difference `Phi_mpi_pi(self.phi() - other.phi())` matching ROOT `TVector3::DeltaPhi`.
    #[inline]
    pub fn delta_phi(self, other: Self) -> f64 {
        phi_mpi_pi(self.phi() - other.phi())
    }

    /// Opening angle in `[0, pi]` matching ROOT `TVector3::Angle`.
    #[inline]
    pub fn angle(self, other: Self) -> f64 {
        let ptot2 = self.mag2() * other.mag2();
        if ptot2 <= 0.0 {
            0.0
        } else {
            let arg = (self.dot(other) / ptot2.sqrt()).clamp(-1.0, 1.0);
            math::acos(arg)
        }
    }

    /// Scales every component by `s`.
    #[inline]
    pub fn scale(self, s: f64) -> Self {
        Self {
            x: self.x * s,
            y: self.y * s,
            z: self.z * s,
        }
    }

    /// Returns `true` if all three components are finite.
    #[inline]
    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite() && self.z.is_finite()
    }
}

impl Add for Vec3 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self {
            x: self.x + rhs.x,
            y: self.y + rhs.y,
            z: self.z + rhs.z,
        }
    }
}

impl AddAssign for Vec3 {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

impl Sub for Vec3 {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self {
            x: self.x - rhs.x,
            y: self.y - rhs.y,
            z: self.z - rhs.z,
        }
    }
}

impl SubAssign for Vec3 {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}

impl Neg for Vec3 {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self {
            x: -self.x,
            y: -self.y,
            z: -self.z,
        }
    }
}

impl Mul<f64> for Vec3 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: f64) -> Self {
        self.scale(rhs)
    }
}

impl Mul<Vec3> for f64 {
    type Output = Vec3;
    #[inline]
    fn mul(self, rhs: Vec3) -> Vec3 {
        rhs.scale(self)
    }
}

/// Relativistic four-momentum `(px, py, pz, e)` with metric `(+,-,-,-)`,
/// matching ROOT `TLorentzVector` operation order bit-for-bit.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct FourVector {
    /// Momentum `x` component.
    pub px: f64,
    /// Momentum `y` component.
    pub py: f64,
    /// Momentum `z` component.
    pub pz: f64,
    /// Energy `E`.
    pub e: f64,
}

impl FourVector {
    /// The zero four-vector `(0, 0, 0, 0)`.
    pub const ZERO: Self = Self {
        px: 0.0,
        py: 0.0,
        pz: 0.0,
        e: 0.0,
    };

    /// Constructs a four-vector directly from `(px, py, pz, e)`.
    #[inline]
    pub const fn new(px: f64, py: f64, pz: f64, e: f64) -> Self {
        Self { px, py, pz, e }
    }

    /// Constructs a four-vector from `[px, py, pz, e]`.
    #[inline]
    pub const fn from_array(a: [f64; 4]) -> Self {
        Self {
            px: a[0],
            py: a[1],
            pz: a[2],
            e: a[3],
        }
    }

    /// Converts to `[px, py, pz, e]`.
    #[inline]
    pub const fn to_array(self) -> [f64; 4] {
        [self.px, self.py, self.pz, self.e]
    }

    /// Constructs a four-vector from spatial momentum `p` and mass `m`,
    /// matching ROOT `TLorentzVector::SetVectM` / `SetXYZM` exactly
    /// (including left-associated `((x*x + y*y) + z*z) + m*m` and signed-mass spacelike branch).
    #[inline]
    pub fn from_vect_m(p: Vec3, m: f64) -> Self {
        let e = if m >= 0.0 {
            (((p.x * p.x + p.y * p.y) + p.z * p.z) + m * m).sqrt()
        } else {
            let arg = ((p.x * p.x + p.y * p.y) + p.z * p.z) - m * m;
            (if arg > 0.0 { arg } else { 0.0 }).sqrt()
        };
        Self {
            px: p.x,
            py: p.y,
            pz: p.z,
            e,
        }
    }

    /// Constructs a four-vector from `(pt, eta, phi, m)` matching ROOT `TLorentzVector::SetPtEtaPhiM`.
    ///
    /// Unlike in ROOT, where a mass of NaN or minus infinity gives a finite vector with `e = 0`,
    /// the energy is NaN for these masses, so that the solvers reject them as non-finite input.
    #[inline]
    pub fn from_pt_eta_phi_m(pt: f64, eta: f64, phi: f64, m: f64) -> Self {
        let pt = pt.abs();
        let p = Vec3::new(
            pt * math::cos(phi),
            pt * math::sin(phi),
            pt * math::sinh(eta),
        );
        let mut v = Self::from_vect_m(p, m);
        if m.is_nan() || m == f64::NEG_INFINITY {
            v.e = f64::NAN;
        }
        v
    }

    /// Constructs a four-vector from `(pt, eta, phi, e)` matching ROOT `TLorentzVector::SetPtEtaPhiE`.
    #[inline]
    pub fn from_pt_eta_phi_e(pt: f64, eta: f64, phi: f64, e: f64) -> Self {
        let pt = pt.abs();
        Self {
            px: pt * math::cos(phi),
            py: pt * math::sin(phi),
            pz: pt * math::sinh(eta),
            e,
        }
    }

    /// Returns the spatial three-momentum `(px, py, pz)`.
    #[inline]
    pub const fn vect(self) -> Vec3 {
        Vec3 {
            x: self.px,
            y: self.py,
            z: self.pz,
        }
    }

    /// Squared spatial momentum `px*px + py*py + pz*pz`.
    #[inline]
    pub fn p2(self) -> f64 {
        (self.px * self.px + self.py * self.py) + self.pz * self.pz
    }

    /// Magnitude of the spatial three-momentum `|p|`.
    #[inline]
    pub fn p(self) -> f64 {
        self.p2().sqrt()
    }

    /// Squared transverse momentum `px*px + py*py`.
    #[inline]
    pub fn pt2(self) -> f64 {
        self.px * self.px + self.py * self.py
    }

    /// Transverse momentum `sqrt(px*px + py*py)`.
    #[inline]
    pub fn pt(self) -> f64 {
        self.pt2().sqrt()
    }

    /// Invariant mass squared `E*E - (px*px + py*py + pz*pz)` matching ROOT `TLorentzVector::M2()`.
    #[inline]
    pub fn m2(self) -> f64 {
        self.e * self.e - self.p2()
    }

    /// Signed invariant mass matching ROOT `TLorentzVector::M()`:
    /// returns `-sqrt(-m2)` when `m2 < 0`, else `sqrt(m2)`.
    #[inline]
    pub fn m(self) -> f64 {
        let mm = self.m2();
        if mm < 0.0 {
            -(-mm).sqrt()
        } else {
            mm.sqrt()
        }
    }

    /// Transverse mass squared `E*E - pz*pz` matching ROOT `TLorentzVector::Mt2()`.
    #[inline]
    pub fn mt2(self) -> f64 {
        self.e * self.e - self.pz * self.pz
    }

    /// Signed transverse mass matching ROOT `TLorentzVector::Mt()`.
    #[inline]
    pub fn mt(self) -> f64 {
        let mm = self.mt2();
        if mm < 0.0 {
            -(-mm).sqrt()
        } else {
            mm.sqrt()
        }
    }

    /// Azimuthal angle in `(-pi, pi]`.
    #[inline]
    pub fn phi(self) -> f64 {
        self.vect().phi()
    }

    /// Polar angle in `[0, pi]`.
    #[inline]
    pub fn theta(self) -> f64 {
        self.vect().theta()
    }

    /// Pseudorapidity `eta`.
    #[inline]
    pub fn eta(self) -> f64 {
        self.vect().eta()
    }

    /// Rapidity `0.5 * ln((E + pz) / (E - pz))`.
    #[inline]
    pub fn rapidity(self) -> f64 {
        0.5 * math::log((self.e + self.pz) / (self.e - self.pz))
    }

    /// Speed `|p| / E`.
    #[inline]
    pub fn beta(self) -> f64 {
        self.p() / self.e
    }

    /// Boost vector `(px/E, py/E, pz/E)` using per-component division, matching ROOT `TLorentzVector::BoostVector()`.
    #[inline]
    pub fn boost_vector(self) -> Vec3 {
        Vec3 {
            x: self.px / self.e,
            y: self.py / self.e,
            z: self.pz / self.e,
        }
    }

    /// Minkowski dot product `E*oE - pz*opz - py*opy - px*opx`, matching ROOT `TLorentzVector::Dot`.
    #[inline]
    pub fn dot(self, other: Self) -> f64 {
        self.e * other.e - self.pz * other.pz - self.py * other.py - self.px * other.px
    }

    /// Lorentz boost by velocity vector `b = (bx, by, bz)`, matching ROOT `TLorentzVector::Boost`
    /// disassembly order (no FMA, exact grouping).
    #[inline]
    pub fn boost(self, b: Vec3) -> Self {
        let b2 = (b.x * b.x + b.y * b.y) + b.z * b.z;
        let gamma = 1.0 / (1.0 - b2).sqrt();
        let bp = (b.x * self.px + b.y * self.py) + b.z * self.pz;
        let gamma2 = if b2 > 0.0 { (gamma - 1.0) / b2 } else { 0.0 };
        let g2_bp = gamma2 * bp;
        let nx = (self.px + g2_bp * b.x) + (gamma * b.x) * self.e;
        let ny = (self.py + g2_bp * b.y) + (gamma * b.y) * self.e;
        let nz = (self.pz + g2_bp * b.z) + (gamma * b.z) * self.e;
        let ne = gamma * (self.e + bp);
        Self {
            px: nx,
            py: ny,
            pz: nz,
            e: ne,
        }
    }

    /// In-place Lorentz boost by `b`.
    #[inline]
    pub fn boost_in_place(&mut self, b: Vec3) {
        *self = self.boost(b);
    }

    /// RestFrames `State::SetFourVector` boundary normalization:
    /// clamps mass to `max(0.0, self.m())` (with NaN -> 0.0, matching C++ `std::max(0., V.M())`)
    /// and reconstructs energy via `from_vect_m`.
    #[inline]
    pub fn state_clamped(self) -> Self {
        let m = self.m();
        let clamped_m = if m > 0.0 { m } else { 0.0 };
        Self::from_vect_m(self.vect(), clamped_m)
    }

    /// Projects the spatial momentum perpendicular to unit axis `axis_unit` while
    /// preserving the **signed** invariant mass via `from_vect_m`.
    /// Matches `MinMassesSqCombJigsaw::EvaluateMetric` (transverse mode) and
    /// `RestFrame::GetTransverseFourVector`.
    #[inline]
    pub fn transverse_projected(self, axis_unit: Vec3) -> Self {
        let p = self.vect();
        let p_perp = p - axis_unit.scale(p.dot(axis_unit));
        Self::from_vect_m(p_perp, self.m())
    }

    /// Returns `true` if all four components are finite.
    #[inline]
    pub fn is_finite(self) -> bool {
        self.px.is_finite() && self.py.is_finite() && self.pz.is_finite() && self.e.is_finite()
    }
}

impl Add for FourVector {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self {
            px: self.px + rhs.px,
            py: self.py + rhs.py,
            pz: self.pz + rhs.pz,
            e: self.e + rhs.e,
        }
    }
}

impl AddAssign for FourVector {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

impl Sub for FourVector {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self {
            px: self.px - rhs.px,
            py: self.py - rhs.py,
            pz: self.pz - rhs.pz,
            e: self.e - rhs.e,
        }
    }
}

impl SubAssign for FourVector {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}

impl Neg for FourVector {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self {
            px: -self.px,
            py: -self.py,
            pz: -self.pz,
            e: -self.e,
        }
    }
}

/// Two-body rest-frame decay momentum matching `RestFrames::RFBase::GetP(Mp, Mc1, Mc2)`:
/// `sqrt(max(0, (Mp^2 - c1^2 - c2^2)^2 - 4 c1^2 c2^2)) / 2.0 / Mp`, preserving exact
/// left-associated division rounding even when child masses are zero.
#[inline]
pub fn get_p(mp: f64, mc1: f64, mc2: f64) -> f64 {
    if mp <= 0.0 {
        return 0.0;
    }
    let c1 = if mc1 > 0.0 { mc1 } else { 0.0 };
    let c2 = if mc2 > 0.0 { mc2 } else { 0.0 };
    let d = mp * mp - c1 * c1 - c2 * c2;
    let rad = d * d - 4.0 * c1 * c1 * c2 * c2;
    (if rad > 0.0 { rad } else { 0.0 }).sqrt() / 2.0 / mp
}

/// Wraps an angle in radians into `[-pi, pi)`, matching ROOT `TVector2::Phi_mpi_pi`.
/// Non-finite angles are returned unchanged.
#[inline]
pub fn phi_mpi_pi(mut x: f64) -> f64 {
    const TWO_PI: f64 = 2.0 * PI;
    // Stepping by 2*pi, as ROOT does, becomes slow for large angles and never terminates once
    // 2*pi falls below the ULP spacing between neighboring floating-point values.
    const MAX_STEPPED: f64 = 1e4;

    if !x.is_finite() {
        return x;
    }
    if x.abs() > MAX_STEPPED {
        x %= TWO_PI;
    }
    while x >= PI {
        x -= TWO_PI;
    }
    while x < -PI {
        x += TWO_PI;
    }
    x
}

/// Computes the Lorentz factor `gamma = 1 / sqrt(1 - |beta|^2)` for a velocity `beta`.
/// Returns `f64::INFINITY` when `|beta| >= 1.0`.
#[inline]
pub fn gamma_from_beta(beta: Vec3) -> f64 {
    let b2 = beta.mag2();
    if b2 < 1.0 {
        1.0 / (1.0 - b2).sqrt()
    } else {
        f64::INFINITY
    }
}

/// Deterministic `std::max(0.0, x)` where NaN yields `0.0` (matching C++ `std::max(0., x)`).
#[inline]
pub fn clamp_nonneg(x: f64) -> f64 {
    if x > 0.0 {
        x
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn boost_round_trip_and_invariant_mass() {
        let p = FourVector::from_pt_eta_phi_m(123.4, -0.75, 1.9, 12.5);
        assert!((p.m() - 12.5).abs() < 1e-12);
        let b = p.boost_vector();
        let rest = p.boost(-b);
        assert!(rest.p() < 1e-11);
        assert!((rest.e - 12.5).abs() < 1e-12);
        let back = rest.boost(b);
        assert!((back.px - p.px).abs() < 1e-11);
        assert!((back.py - p.py).abs() < 1e-11);
        assert!((back.pz - p.pz).abs() < 1e-11);
        assert!((back.e - p.e).abs() < 1e-11);
    }

    #[test]
    fn unit_reciprocal_and_zero_vector() {
        assert_eq!(Vec3::ZERO.unit(), Vec3::ZERO);
        let v = Vec3::new(3.0, -4.0, 12.0);
        let u = v.unit();
        assert!((u.mag() - 1.0).abs() < 1e-15);
        assert_eq!(u.x, 3.0 * (1.0 / 13.0));
    }

    #[test]
    fn get_p_exact_formula() {
        assert_eq!(get_p(0.0, 0.0, 0.0), 0.0);
        assert_eq!(get_p(-5.0, 0.0, 0.0), 0.0);
        assert_eq!(get_p(100.0, 0.0, 0.0), 50.0);
        let p = get_p(100.0, 30.0, 40.0);
        let e1 = (p * p + 900.0).sqrt();
        let e2 = (p * p + 1600.0).sqrt();
        assert!((e1 + e2 - 100.0).abs() < 1e-12);
    }

    #[test]
    fn state_clamped_handles_nan_and_spacelike() {
        let spacelike = FourVector::new(10.0, 0.0, 0.0, 5.0);
        assert!(spacelike.m() < 0.0);
        let clamped = spacelike.state_clamped();
        assert_eq!(clamped.e, 10.0);
        assert_eq!(clamped.m(), 0.0);
    }
}
