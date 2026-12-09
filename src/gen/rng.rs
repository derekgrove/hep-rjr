//! Deterministic, zero-dependency PRNG (`Xoshiro256++` seeded via `SplitMix64`)
//! and kinematic distribution samplers backed exclusively by `crate::math`.

use core::f64::consts::{FRAC_PI_2, PI};

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::error::RjrError;
use crate::math;

/// 2^-53 exact IEEE-754 factor mapping 53-bit integers to `[0.0, 1.0)`.
const INV_2_53: f64 = f64::from_bits(0x3ca0_0000_0000_0000);

/// Golden-ratio Weyl increment for `SplitMix64`.
const SPLITMIX_GAMMA: u64 = 0x9e37_79b9_7f4a_7c15;

#[inline]
const fn splitmix64_step(state: &mut u64) -> u64 {
    *state = state.wrapping_add(SPLITMIX_GAMMA);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Deterministic, cross-platform bit-exact pseudo-random number generator
/// implementing `Xoshiro256++` seeded via `SplitMix64`.
///
/// All continuous samplers (`normal`, `exponential`, `breit_wigner`) use the
/// vendored `crate::math` IEEE-754 kernels rather than platform `libm`, so a
/// given seed yields bit-identical streams across operating systems and CPUs.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct SeededRng {
    state: [u64; 4],
    /// Cached spare standard normal variate from Box-Muller stored as raw bits
    /// to preserve `Eq` and bit-exact cloning/serialization.
    spare_normal_bits: Option<u64>,
}

impl SeededRng {
    /// Creates a new `SeededRng` initialized from an explicit `u64` seed using
    /// `SplitMix64` expansion.
    #[inline]
    pub const fn new(seed: u64) -> Self {
        let mut s = seed;
        let s0 = splitmix64_step(&mut s);
        let s1 = splitmix64_step(&mut s);
        let s2 = splitmix64_step(&mut s);
        let s3 = splitmix64_step(&mut s);
        Self {
            state: [s0, s1, s2, s3],
            spare_normal_bits: None,
        }
    }

    /// Derives a deterministic, statistically independent sub-generator for
    /// event `event_index` from a batch `base_seed`.
    ///
    /// Used by both serial and parallel batch generators so they produce
    /// bit-for-bit identical event sequences.
    #[inline]
    pub const fn for_event(base_seed: u64, event_index: usize) -> Self {
        let mut mixed = base_seed ^ (event_index as u64).wrapping_mul(SPLITMIX_GAMMA);
        let sub_seed = splitmix64_step(&mut mixed);
        Self::new(sub_seed)
    }

    /// Generates the next uniform 64-bit unsigned integer (`Xoshiro256++`).
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.state[0]
            .wrapping_add(self.state[3])
            .rotate_left(23)
            .wrapping_add(self.state[0]);

        let t = self.state[1] << 17;
        self.state[2] ^= self.state[0];
        self.state[3] ^= self.state[1];
        self.state[1] ^= self.state[2];
        self.state[0] ^= self.state[3];
        self.state[2] ^= t;
        self.state[3] = self.state[3].rotate_left(45);

        result
    }

    /// Generates a uniform `f64` in `[0.0, 1.0)` with full 53-bit precision.
    #[inline]
    pub fn uniform01(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * INV_2_53
    }

    /// Generates a uniform `f64` strictly in the open interval `(0.0, 1.0)`.
    ///
    /// Suitable for inverse-CDF transforms (`log`, `tan`) that have singularities
    /// at the endpoints `0.0` or `1.0`.
    #[inline]
    pub fn uniform_open01(&mut self) -> f64 {
        (((self.next_u64() >> 11) as f64) + 0.5) * INV_2_53
    }

    /// Generates a uniform `f64` in `[lo, hi)`.
    #[inline]
    pub fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.uniform01()
    }

    /// Generates a normal (Gaussian) variate `N(mean, sigma^2)` via the
    /// Box-Muller transform using `crate::math::log` and `crate::math::sincos`.
    pub fn normal(&mut self, mean: f64, sigma: f64) -> f64 {
        if let Some(bits) = self.spare_normal_bits.take() {
            return mean + sigma * f64::from_bits(bits);
        }
        let u1 = self.uniform_open01();
        let u2 = self.uniform01();
        let radius = (-2.0 * math::log(u1)).sqrt();
        let theta = 2.0 * PI * u2;
        let (s, c) = math::sincos(theta);
        self.spare_normal_bits = Some((radius * s).to_bits());
        mean + sigma * (radius * c)
    }

    /// Generates an exponential variate with mean `scale` (`>= 0`) using
    /// `crate::math::log`. Returns `0.0` when `scale <= 0.0`.
    #[inline]
    pub fn exponential(&mut self, scale: f64) -> f64 {
        if scale <= 0.0 {
            0.0
        } else {
            -scale * math::log(self.uniform_open01())
        }
    }

    /// Samples a mass `m` from a relativistic Breit-Wigner density
    /// `f(s) ∝ 1 / ((s - m0^2)^2 + m0^2 * gamma^2)` (where `s = m^2`) restricted
    /// to `[m_min, m_max]` using the exact inverse CDF via `crate::math::atan2`
    /// and `crate::math::sincos`.
    pub fn breit_wigner(
        &mut self,
        pole_mass: f64,
        width: f64,
        m_min: f64,
        m_max: Option<f64>,
    ) -> Result<f64, RjrError> {
        if !(pole_mass.is_finite() && pole_mass > 0.0) {
            return Err(RjrError::InvalidConfiguration {
                message: format!("Breit-Wigner pole_mass must be finite and > 0, got {pole_mass}"),
            });
        }
        if !(width.is_finite() && width > 0.0) {
            return Err(RjrError::InvalidConfiguration {
                message: format!("Breit-Wigner width must be finite and > 0, got {width}"),
            });
        }
        if !(m_min.is_finite() && m_min >= 0.0) {
            return Err(RjrError::InvalidConfiguration {
                message: format!("Breit-Wigner m_min must be finite and >= 0, got {m_min}"),
            });
        }
        if let Some(hi) = m_max {
            if hi.is_nan() || hi < m_min {
                return Err(RjrError::InvalidInput {
                    message: format!("Breit-Wigner mass range [{m_min}, {hi}] is empty or invalid"),
                });
            }
            if hi == m_min {
                return Ok(m_min);
            }
        }

        let m0_sq = pole_mass * pole_mass;
        let mg = pole_mass * width;
        let s_min = m_min * m_min;
        let theta_lo = math::atan2(s_min - m0_sq, mg);
        let theta_hi = match m_max {
            Some(hi) if hi.is_finite() => math::atan2(hi * hi - m0_sq, mg),
            _ => FRAC_PI_2,
        };

        if theta_hi <= theta_lo {
            return Ok(m_min);
        }

        let u = self.uniform_open01();
        let theta = theta_lo + u * (theta_hi - theta_lo);
        let (sin_t, cos_t) = math::sincos(theta);
        let s_raw = if cos_t > 1e-15 {
            m0_sq + mg * (sin_t / cos_t)
        } else {
            match m_max {
                Some(hi) if hi.is_finite() => hi * hi,
                _ => m0_sq + mg * 1e15,
            }
        };

        let s_clamped = match m_max {
            Some(hi) if hi.is_finite() => s_raw.clamp(s_min, hi * hi),
            _ => s_raw.max(s_min),
        };
        Ok(s_clamped.sqrt())
    }
}

/// Parametric scalar distribution used to configure generator frame kinematics
/// (lab `pT`, `pz`, collider rapidity / Feynman-`x` / invariant mass, and
/// two-body decay angles).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum MomentumSpec {
    /// Deterministic fixed value.
    Fixed(f64),
    /// Exponential distribution with mean `mean >= 0`.
    Exponential {
        /// Distribution mean / scale parameter (`>= 0`).
        mean: f64,
    },
    /// Uniform distribution over `[min, max]`.
    Uniform {
        /// Inclusive lower bound.
        min: f64,
        /// Upper bound (`>= min`).
        max: f64,
    },
    /// Normal (Gaussian) distribution with given `mean` and `sigma >= 0`.
    Gaussian {
        /// Distribution mean.
        mean: f64,
        /// Standard deviation (`>= 0`).
        sigma: f64,
    },
}

impl MomentumSpec {
    /// Validates finiteness and parameter bounds for this specification.
    pub fn validate(&self, require_nonneg: bool, label: &str) -> Result<(), RjrError> {
        match *self {
            Self::Fixed(v) => {
                if !v.is_finite() {
                    return Err(RjrError::InvalidConfiguration {
                        message: format!("{label} Fixed value must be finite, got {v}"),
                    });
                }
                if require_nonneg && v < 0.0 {
                    return Err(RjrError::InvalidConfiguration {
                        message: format!("{label} Fixed value must be >= 0, got {v}"),
                    });
                }
            }
            Self::Exponential { mean } => {
                if !(mean.is_finite() && mean >= 0.0) {
                    return Err(RjrError::InvalidConfiguration {
                        message: format!(
                            "{label} Exponential mean must be finite and >= 0, got {mean}"
                        ),
                    });
                }
            }
            Self::Uniform { min, max } => {
                if !(min.is_finite() && max.is_finite() && max >= min) {
                    return Err(RjrError::InvalidConfiguration {
                        message: format!(
                            "{label} Uniform range [{min}, {max}] must be finite with max >= min"
                        ),
                    });
                }
                if require_nonneg && min < 0.0 {
                    return Err(RjrError::InvalidConfiguration {
                        message: format!("{label} Uniform min must be >= 0, got {min}"),
                    });
                }
            }
            Self::Gaussian { mean, sigma } => {
                if !(mean.is_finite() && sigma.is_finite() && sigma >= 0.0) {
                    return Err(RjrError::InvalidConfiguration {
                        message: format!(
                            "{label} Gaussian parameters (mean={mean}, sigma={sigma}) must be finite with sigma >= 0"
                        ),
                    });
                }
            }
        }
        Ok(())
    }

    /// Samples a value from this specification using `rng`.
    #[inline]
    pub fn sample(&self, rng: &mut SeededRng) -> f64 {
        match *self {
            Self::Fixed(v) => v,
            Self::Exponential { mean } => rng.exponential(mean),
            Self::Uniform { min, max } => rng.uniform(min, max),
            Self::Gaussian { mean, sigma } => {
                if sigma == 0.0 {
                    mean
                } else {
                    rng.normal(mean, sigma)
                }
            }
        }
    }

    /// Samples a non-negative value (clamping negative Gaussian tails at `0.0`).
    #[inline]
    pub fn sample_nonneg(&self, rng: &mut SeededRng) -> f64 {
        let v = self.sample(rng);
        if v > 0.0 {
            v
        } else {
            0.0
        }
    }
}
