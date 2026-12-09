//! Vendored pure-safe IEEE-754 `f64` transcendental kernels from `libm 0.2.16`.
//!
//! Keeping these kernels in-tree gives `hep-rjr` zero default dependencies,
//! bit-for-bit identical results across operating systems and libm releases,
//! and no crates.io exact-pinning conflicts for downstream crates.
//!
//! # License and Attribution
//!
//! Derived from `rust-lang/libm` v0.2.16 (MIT license), which ports routines from
//! musl libc and FreeBSD `msun` / SunPro `fdlibm` (see `THIRD-PARTY-NOTICES` at
//! the repository root for full copyright and license texts):
//!
//! - `rust-lang/libm`: Copyright (c) 2018 Jorge Aparicio (MIT)
//! - musl libc: Copyright (c) 2005-2020 Rich Felker, et al. (MIT)
//! - FreeBSD `msun` / SunPro `fdlibm`: Copyright (C) 1993, 2004 by Sun Microsystems, Inc.
//!   (permission to use, copy, modify, and distribute freely granted provided notice is preserved)
//! - Argument reduction optimizations by Bruce D. Evans.
//!
//! Adapted to pure safe Rust (`#![forbid(unsafe_code)]`) for `f64` only.

#![allow(
    clippy::approx_constant,
    clippy::assign_op_pattern,
    clippy::eq_op,
    clippy::excessive_precision,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::mixed_case_hex_literals,
    clippy::needless_late_init,
    clippy::unreadable_literal,
    clippy::zero_divided_by_zero
)]

macro_rules! force_eval {
    ($e:expr) => {
        core::hint::black_box($e)
    };
}

mod acos;
#[allow(dead_code)]
// Retained for hyperbolic kinematics / generator frames; verified in unit tests.
mod asinh;
mod atan;
mod atan2;
mod cos;
#[allow(dead_code)]
// Retained for hyperbolic kinematics / generator frames; verified in unit tests.
mod cosh;
mod exp;
mod expm1;
mod k_cos;
mod k_expo2;
mod k_sin;
mod log;
#[allow(dead_code)]
// Helper for `asinh` and retained for hyperbolic/log kinematics; verified in unit tests.
mod log1p;
mod rem_pio2;
mod rem_pio2_large;
mod sin;
mod sincos;
mod sinh;

use self::atan::atan;
use self::expm1::expm1;
use self::k_cos::k_cos;
use self::k_expo2::k_expo2;
use self::k_sin::k_sin;
#[allow(dead_code)]
use self::log1p::log1p;
use self::rem_pio2::rem_pio2;
use self::rem_pio2_large::rem_pio2_large;

pub(crate) use self::acos::acos;
#[allow(dead_code, unused_imports)]
pub(crate) use self::asinh::asinh;
pub(crate) use self::atan2::atan2;
pub(crate) use self::cos::cos;
#[allow(dead_code, unused_imports)]
pub(crate) use self::cosh::cosh;
pub(crate) use self::exp::exp;
pub(crate) use self::log::log;
pub(crate) use self::sin::sin;
pub(crate) use self::sincos::sincos;
pub(crate) use self::sinh::sinh;

#[inline]
fn get_high_word(x: f64) -> u32 {
    (x.to_bits() >> 32) as u32
}

#[inline]
fn fabs(x: f64) -> f64 {
    f64::from_bits(x.to_bits() & 0x7fff_ffff_ffff_ffff)
}

#[inline]
fn sqrt(x: f64) -> f64 {
    x.sqrt()
}

/// Pure-safe IEEE-754 `f64` floor (ported from `libm 0.2.16` `generic::floor`).
#[inline]
fn floor(x: f64) -> f64 {
    let mut ix = x.to_bits();
    let e = (((ix >> 52) & 0x7ff) as i32) - 1023;

    if e >= 52 {
        return x;
    }

    if e >= 0 {
        let m = 0x000f_ffff_ffff_ffff_u64 >> (e as u32);
        if ix & m == 0 {
            return x;
        }
        if x.is_sign_negative() {
            ix += m;
        }
        ix &= !m;
        f64::from_bits(ix)
    } else if x.is_sign_positive() {
        0.0
    } else if ix << 1 != 0 {
        -1.0
    } else {
        x
    }
}

/// Pure-safe IEEE-754 `f64` `scalbn` (ported from `libm 0.2.16` `generic::scalbn`).
#[inline]
fn scalbn(mut x: f64, mut n: i32) -> f64 {
    const EXP_MAX: i32 = 1023;
    const EXP_MIN: i32 = -1022;
    const EXP_BIAS: i32 = 1023;
    const F_EXP_MAX: f64 = f64::from_bits(0x7fe0_0000_0000_0000); // 2^1023
    const F_MUL_DOWN: f64 = f64::from_bits(0x0360_0000_0000_0000); // 2^-969
    const ADD_DOWN: i32 = 969;

    if n > EXP_MAX {
        x *= F_EXP_MAX;
        n -= EXP_MAX;
        if n > EXP_MAX {
            x *= F_EXP_MAX;
            n -= EXP_MAX;
            if n > EXP_MAX {
                n = EXP_MAX;
            }
        }
    } else if n < EXP_MIN {
        x *= F_MUL_DOWN;
        n += ADD_DOWN;
        if n < EXP_MIN {
            x *= F_MUL_DOWN;
            n += ADD_DOWN;
            if n < EXP_MIN {
                n = EXP_MIN;
            }
        }
    }

    let scale = f64::from_bits(((EXP_BIAS + n) as u64) << 52);
    x * scale
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::f64::consts::{FRAC_PI_2, FRAC_PI_4, LN_2, PI, SQRT_2};

    /// Deterministic SplitMix64 PRNG so tests are 100% reproducible without extra deps.
    struct SplitMix64(u64);

    impl SplitMix64 {
        const fn new(seed: u64) -> Self {
            Self(seed)
        }

        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }

        /// Uniform in `[0, 1)`.
        fn next_unit(&mut self) -> f64 {
            ((self.next_u64() >> 11) as f64) * f64::from_bits(0x3ca0_0000_0000_0000)
        }

        /// Uniform in `[lo, hi)`.
        fn next_range(&mut self, lo: f64, hi: f64) -> f64 {
            lo + (hi - lo) * self.next_unit()
        }
    }

    fn assert_bit_exact(name: &str, input: impl core::fmt::Debug, got: f64, want: f64) {
        if got.is_nan() && want.is_nan() {
            return;
        }
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "{name}({input:?}): got={got:.17e} (0x{:016x}), libm={want:.17e} (0x{:016x})",
            got.to_bits(),
            want.to_bits(),
        );
    }

    fn special_values() -> Vec<f64> {
        let mut xs = vec![
            0.0,
            -0.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            -f64::NAN,
            f64::from_bits(0x7ff8_0000_0000_0001),
            f64::from_bits(1),                     // smallest positive subnormal
            f64::from_bits(0x8000_0000_0000_0001), // smallest negative subnormal
            f64::from_bits(0x000f_ffff_ffff_ffff), // largest positive subnormal
            f64::from_bits(0x800f_ffff_ffff_ffff), // largest negative subnormal
            f64::MIN_POSITIVE,
            -f64::MIN_POSITIVE,
            f64::MAX,
            f64::MIN,
            f64::EPSILON,
            -f64::EPSILON,
        ];

        // Domain boundaries, branch cutoffs, trig quadrants, exp overflow/underflow, and huge args.
        let anchors = [
            f64::from_bits(0x3870_0000_0000_0000), // 2^-120
            f64::from_bits(0x3ca0_0000_0000_0000), // 2^-53
            f64::from_bits(0x3e40_0000_0000_0000), // 2^-27
            f64::from_bits(0x3e50_0000_0000_0000), // 2^-26
            1e-16,
            1e-8,
            SQRT_2 * 0.5 - 1.0,
            SQRT_2 - 1.0,
            7.0 / 16.0,
            0.5,
            11.0 / 16.0,
            LN_2 * 0.5,
            LN_2,
            FRAC_PI_4,
            1.0,
            19.0 / 16.0,
            1.5,
            FRAC_PI_2,
            2.0,
            39.0 / 16.0,
            3.0 * FRAC_PI_4,
            PI,
            2.0 * PI,
            22.0,
            709.782_712_893_384,
            710.475_860_073_943_9,
            745.133_219_101_941_2,
            1000.0,
            524_288.0 * FRAC_PI_2, // 2^19 * pi/2 (rem_pio2 medium/large crossover)
            16_777_216.0,          // 2^24
            67_108_864.0,          // 2^26 (asinh large cutoff)
            4_503_599_627_370_496.0, // 2^52 (floor integer cutoff)
            9_007_199_254_740_992.0, // 2^53
            1e20,
            1e100,
            1e300,
        ];

        for &a in &anchors {
            for v in [a, -a] {
                let bits = v.to_bits();
                xs.push(v);
                if v.is_finite() {
                    // Immediate IEEE-754 neighbors catch off-by-1 ULP threshold bugs.
                    if let Some(prev) = bits.checked_sub(1) {
                        xs.push(f64::from_bits(prev));
                    }
                    if let Some(next) = bits.checked_add(1) {
                        xs.push(f64::from_bits(next));
                    }
                }
            }
        }
        xs
    }

    fn seeded_unary_corpus() -> Vec<f64> {
        let mut rng = SplitMix64::new(0x517c_c1b7_2722_0a95);
        let mut xs = special_values();
        xs.reserve(16_384);

        // Stratum A: raw IEEE-754 bit patterns across all exponents (subnormals to 1e308, inf/NaN).
        for _ in 0..4_096 {
            xs.push(f64::from_bits(rng.next_u64()));
        }
        // Stratum B: typical physics kinematics range [-10, 10].
        for _ in 0..4_096 {
            xs.push(rng.next_range(-10.0, 10.0));
        }
        // Stratum C: dense around [-1.5, 1.5] (acos, atan, log1p near -1).
        for _ in 0..2_048 {
            xs.push(rng.next_range(-1.5, 1.5));
        }
        // Stratum D: log-uniform magnitudes in [2^-100, 2^100] with random sign.
        for _ in 0..2_048 {
            let exp_bias = rng.next_range(-100.0, 100.0);
            let sign = if (rng.next_u64() & 1) == 0 { 1.0 } else { -1.0 };
            xs.push(sign * exp(exp_bias * LN_2));
        }
        // Stratum E: exponential overflow/underflow transition range [-750, 750].
        for _ in 0..2_048 {
            xs.push(rng.next_range(-750.0, 750.0));
        }
        // Stratum F: near multiples of pi/2 across small and huge k (rem_pio2 / rem_pio2_large).
        for i in 0..2_048 {
            let scale = match i % 4 {
                0 => (rng.next_u64() % 64) as f64,
                1 => (rng.next_u64() % 1_048_576) as f64,
                2 => ((rng.next_u64() & 0x000f_ffff_ffff_ffff) as f64) * 1e-3,
                _ => f64::from_bits((0x430 + (rng.next_u64() % 500)) << 52),
            };
            let sign = if (rng.next_u64() & 1) == 0 { 1.0 } else { -1.0 };
            let jitter = rng.next_range(-1e-6, 1e-6);
            xs.push(sign * (scale * FRAC_PI_2 + jitter));
        }
        xs
    }

    #[test]
    fn special_values_and_domain_boundaries() {
        // Trig
        assert_eq!(sin(0.0).to_bits(), 0.0_f64.to_bits());
        assert_eq!(sin(-0.0).to_bits(), (-0.0_f64).to_bits());
        assert_eq!(cos(0.0).to_bits(), 1.0_f64.to_bits());
        assert_eq!(cos(-0.0).to_bits(), 1.0_f64.to_bits());
        assert_eq!(sincos(0.0).0.to_bits(), 0.0_f64.to_bits());
        assert_eq!(sincos(0.0).1.to_bits(), 1.0_f64.to_bits());
        assert_eq!(sincos(-0.0).0.to_bits(), (-0.0_f64).to_bits());
        assert_eq!(sincos(-0.0).1.to_bits(), 1.0_f64.to_bits());
        assert!(sin(f64::INFINITY).is_nan());
        assert!(sin(f64::NEG_INFINITY).is_nan());
        assert!(cos(f64::INFINITY).is_nan());
        assert!(cos(f64::NEG_INFINITY).is_nan());
        assert!(sincos(f64::INFINITY).0.is_nan());
        assert!(sincos(f64::INFINITY).1.is_nan());
        assert!(sin(f64::NAN).is_nan());
        assert!(cos(f64::NAN).is_nan());

        // Inverse trig
        assert_eq!(acos(1.0).to_bits(), 0.0_f64.to_bits());
        assert_eq!(acos(-1.0).to_bits(), PI.to_bits());
        assert_eq!(acos(0.0).to_bits(), FRAC_PI_2.to_bits());
        assert!(acos(1.0 + f64::EPSILON).is_nan());
        assert!(acos(-1.0 - f64::EPSILON).is_nan());
        assert!(acos(2.0).is_nan());
        assert!(acos(f64::INFINITY).is_nan());
        assert!(acos(f64::NAN).is_nan());

        assert_eq!(atan(0.0).to_bits(), 0.0_f64.to_bits());
        assert_eq!(atan(-0.0).to_bits(), (-0.0_f64).to_bits());
        assert_eq!(atan(f64::INFINITY).to_bits(), FRAC_PI_2.to_bits());
        assert_eq!(atan(f64::NEG_INFINITY).to_bits(), (-FRAC_PI_2).to_bits());
        assert!(atan(f64::NAN).is_nan());

        assert_eq!(atan2(0.0, 0.0).to_bits(), 0.0_f64.to_bits());
        assert_eq!(atan2(-0.0, 0.0).to_bits(), (-0.0_f64).to_bits());
        assert_eq!(atan2(0.0, -0.0).to_bits(), PI.to_bits());
        assert_eq!(atan2(-0.0, -0.0).to_bits(), (-PI).to_bits());
        assert_eq!(atan2(0.0, 1.0).to_bits(), 0.0_f64.to_bits());
        assert_eq!(atan2(0.0, -1.0).to_bits(), PI.to_bits());
        assert_eq!(atan2(1.0, 0.0).to_bits(), FRAC_PI_2.to_bits());
        assert_eq!(atan2(-1.0, 0.0).to_bits(), (-FRAC_PI_2).to_bits());
        assert_eq!(
            atan2(f64::INFINITY, f64::INFINITY).to_bits(),
            FRAC_PI_4.to_bits()
        );
        assert_eq!(
            atan2(f64::INFINITY, f64::NEG_INFINITY).to_bits(),
            (3.0 * FRAC_PI_4).to_bits()
        );
        assert!(atan2(f64::NAN, 1.0).is_nan());
        assert!(atan2(1.0, f64::NAN).is_nan());

        // Exp / log
        assert_eq!(exp(0.0).to_bits(), 1.0_f64.to_bits());
        assert_eq!(exp(-0.0).to_bits(), 1.0_f64.to_bits());
        assert_eq!(exp(f64::INFINITY), f64::INFINITY);
        assert_eq!(exp(f64::NEG_INFINITY).to_bits(), 0.0_f64.to_bits());
        assert_eq!(exp(1000.0), f64::INFINITY);
        assert_eq!(exp(-1000.0).to_bits(), 0.0_f64.to_bits());
        assert!(exp(f64::NAN).is_nan());

        assert_eq!(expm1(0.0).to_bits(), 0.0_f64.to_bits());
        assert_eq!(expm1(-0.0).to_bits(), (-0.0_f64).to_bits());
        assert_eq!(expm1(f64::INFINITY), f64::INFINITY);
        assert_eq!(expm1(f64::NEG_INFINITY), -1.0);
        assert!(expm1(f64::NAN).is_nan());

        assert_eq!(log(1.0).to_bits(), 0.0_f64.to_bits());
        assert_eq!(log(0.0), f64::NEG_INFINITY);
        assert_eq!(log(-0.0), f64::NEG_INFINITY);
        assert_eq!(log(f64::INFINITY), f64::INFINITY);
        assert!(log(-1.0).is_nan());
        assert!(log(f64::NEG_INFINITY).is_nan());
        assert!(log(f64::NAN).is_nan());

        assert_eq!(log1p(0.0).to_bits(), 0.0_f64.to_bits());
        assert_eq!(log1p(-0.0).to_bits(), (-0.0_f64).to_bits());
        assert_eq!(log1p(-1.0), f64::NEG_INFINITY);
        assert_eq!(log1p(f64::INFINITY), f64::INFINITY);
        assert!(log1p(-1.0 - f64::EPSILON).is_nan());
        assert!(log1p(f64::NEG_INFINITY).is_nan());
        assert!(log1p(f64::NAN).is_nan());

        // Hyperbolic
        assert_eq!(sinh(0.0).to_bits(), 0.0_f64.to_bits());
        assert_eq!(sinh(-0.0).to_bits(), (-0.0_f64).to_bits());
        assert_eq!(sinh(f64::INFINITY), f64::INFINITY);
        assert_eq!(sinh(f64::NEG_INFINITY), f64::NEG_INFINITY);
        assert!(sinh(f64::NAN).is_nan());

        assert_eq!(cosh(0.0).to_bits(), 1.0_f64.to_bits());
        assert_eq!(cosh(-0.0).to_bits(), 1.0_f64.to_bits());
        assert_eq!(cosh(f64::INFINITY), f64::INFINITY);
        assert_eq!(cosh(f64::NEG_INFINITY), f64::INFINITY);
        assert!(cosh(f64::NAN).is_nan());

        assert_eq!(asinh(0.0).to_bits(), 0.0_f64.to_bits());
        assert_eq!(asinh(-0.0).to_bits(), (-0.0_f64).to_bits());
        assert_eq!(asinh(f64::INFINITY), f64::INFINITY);
        assert_eq!(asinh(f64::NEG_INFINITY), f64::NEG_INFINITY);
        assert!(asinh(f64::NAN).is_nan());

        // Subnormals preserve sign and avoid spurious NaN/overflow
        let tiny = f64::from_bits(1);
        assert_eq!(sin(tiny).to_bits(), tiny.to_bits());
        assert_eq!(sin(-tiny).to_bits(), (-tiny).to_bits());
        assert_eq!(cos(tiny).to_bits(), 1.0_f64.to_bits());
        assert_eq!(sinh(tiny).to_bits(), tiny.to_bits());
        assert_eq!(asinh(tiny).to_bits(), tiny.to_bits());
        assert_eq!(expm1(tiny).to_bits(), tiny.to_bits());
        assert_eq!(log1p(tiny).to_bits(), tiny.to_bits());
        assert!(log(tiny).is_finite());

        // Helpers: floor & scalbn
        assert_eq!(floor(0.0).to_bits(), 0.0_f64.to_bits());
        assert_eq!(floor(-0.0).to_bits(), (-0.0_f64).to_bits());
        assert_eq!(floor(1.5), 1.0);
        assert_eq!(floor(-1.5), -2.0);
        assert_eq!(floor(f64::INFINITY), f64::INFINITY);
        assert_eq!(floor(f64::NEG_INFINITY), f64::NEG_INFINITY);
        assert!(floor(f64::NAN).is_nan());

        assert_eq!(scalbn(1.5, 3), 12.0);
        assert_eq!(scalbn(1.5, -2), 0.375);
        assert_eq!(scalbn(-0.0, 100).to_bits(), (-0.0_f64).to_bits());
        assert_eq!(scalbn(1.0, 2000), f64::INFINITY);
        assert_eq!(scalbn(1.0, -2000).to_bits(), 0.0_f64.to_bits());
    }

    #[test]
    fn identities_and_round_trips() {
        let mut rng = SplitMix64::new(0x1234_5678_9abc_def0);

        // Trig identities including large arguments exercising rem_pio2_large
        let mut trig_xs: Vec<f64> = (0..1_000).map(|_| rng.next_range(-1e4, 1e4)).collect();
        trig_xs.extend([1e8, -1e8, 1e15, -1e15, 1e50, 1e100, -1e200, 1e300]);
        for &x in &trig_xs {
            let s = sin(x);
            let c = cos(x);
            let (sc_s, sc_c) = sincos(x);
            assert_eq!(sc_s.to_bits(), s.to_bits(), "sincos.0 != sin for {x}");
            assert_eq!(sc_c.to_bits(), c.to_bits(), "sincos.1 != cos for {x}");
            assert!((s * s + c * c - 1.0).abs() <= 2e-15, "sin^2+cos^2 for {x}");
            // Exact odd/even parity
            assert_eq!(sin(-x).to_bits(), (-s).to_bits(), "sin odd parity for {x}");
            assert_eq!(cos(-x).to_bits(), c.to_bits(), "cos even parity for {x}");
        }

        // atan2(sin(theta), cos(theta)) round-trip on (-pi, pi)
        for i in -500..=500 {
            let theta = (i as f64) * (PI / 501.0);
            let got = atan2(sin(theta), cos(theta));
            assert!(
                (got - theta).abs() <= 1e-15,
                "atan2 round-trip at {theta}: got {got}"
            );
        }

        // acos / cos round-trip
        for i in 0..=500 {
            let x = -1.0 + 2.0 * (i as f64) / 500.0;
            let a = acos(x);
            assert!((0.0..=PI).contains(&a));
            assert!((cos(a) - x).abs() <= 2e-15, "cos(acos({x})) = {}", cos(a));
            let theta = (i as f64) * (PI / 500.0);
            assert!(
                (acos(cos(theta)) - theta).abs() <= 2e-14,
                "acos(cos({theta})) = {}",
                acos(cos(theta))
            );
        }

        // atan odd parity and reciprocal identity atan(x) + atan(1/x) == pi/2 for x > 0
        for _ in 0..500 {
            let x = exp(rng.next_range(-20.0, 20.0));
            assert_eq!(atan(-x).to_bits(), (-atan(x)).to_bits());
            assert!(
                (atan(x) + atan(1.0 / x) - FRAC_PI_2).abs() <= 2e-15,
                "atan reciprocal failed for {x}"
            );
        }

        // exp / log round-trip
        for _ in 0..500 {
            let x = rng.next_range(-700.0, 700.0);
            let ex = exp(x);
            assert!(
                (log(ex) - x).abs() <= 1e-12 * x.abs().max(1.0),
                "log(exp({x})) = {}",
                log(ex)
            );
        }

        // expm1 / log1p round-trip (especially accurate for tiny |x|)
        for &x in &[
            -0.9, -0.5, -1e-3, -1e-8, -1e-14, 1e-14, 1e-8, 1e-3, 0.5, 5.0, 20.0,
        ] {
            let rt = log1p(expm1(x));
            assert!(
                (rt - x).abs() <= 4e-15 * x.abs().max(1e-16),
                "log1p(expm1({x})) = {rt}"
            );
            if x > -0.95 {
                let rt2 = expm1(log1p(x));
                assert!(
                    (rt2 - x).abs() <= 4e-15 * x.abs().max(1e-16),
                    "expm1(log1p({x})) = {rt2}"
                );
            }
        }

        // sinh / cosh / asinh identities and round-trips
        for _ in 0..500 {
            let x = rng.next_range(-10.0, 10.0);
            let sh = sinh(x);
            let ch = cosh(x);
            assert_eq!(sinh(-x).to_bits(), (-sh).to_bits());
            assert_eq!(cosh(-x).to_bits(), ch.to_bits());
            assert_eq!(asinh(-x).to_bits(), (-asinh(x)).to_bits());
            assert!(
                (ch * ch - sh * sh - 1.0).abs() <= 1e-12 * ch * ch,
                "cosh^2 - sinh^2 at {x}"
            );
            assert!(
                (asinh(sh) - x).abs() <= 2e-14 * x.abs().max(1.0),
                "asinh(sinh({x}))"
            );
            assert!(
                (sinh(asinh(x)) - x).abs() <= 2e-14 * x.abs().max(1.0),
                "sinh(asinh({x}))"
            );
        }
    }

    #[test]
    fn differential_bit_exact_against_libm_unary() {
        let corpus = seeded_unary_corpus();
        assert!(
            corpus.len() >= 16_000,
            "expected >= 16,000 test inputs, got {}",
            corpus.len()
        );

        for &x in &corpus {
            assert_bit_exact("sin", x, sin(x), libm::sin(x));
            assert_bit_exact("cos", x, cos(x), libm::cos(x));
            let (gs, gc) = sincos(x);
            let (ws, wc) = libm::sincos(x);
            assert_bit_exact("sincos.0", x, gs, ws);
            assert_bit_exact("sincos.1", x, gc, wc);
            assert_bit_exact("acos", x, acos(x), libm::acos(x));
            assert_bit_exact("atan", x, atan(x), libm::atan(x));
            assert_bit_exact("exp", x, exp(x), libm::exp(x));
            assert_bit_exact("expm1", x, expm1(x), libm::expm1(x));
            assert_bit_exact("log", x, log(x), libm::log(x));
            assert_bit_exact("log1p", x, log1p(x), libm::log1p(x));
            assert_bit_exact("sinh", x, sinh(x), libm::sinh(x));
            assert_bit_exact("cosh", x, cosh(x), libm::cosh(x));
            assert_bit_exact("asinh", x, asinh(x), libm::asinh(x));
            assert_bit_exact("floor", x, floor(x), libm::floor(x));
        }
    }

    #[test]
    fn differential_bit_exact_against_libm_binary() {
        // Exhaustive special-value Cartesian product for atan2(y, x).
        let specials = [
            0.0,
            -0.0,
            f64::from_bits(1),
            -f64::from_bits(1),
            f64::MIN_POSITIVE,
            -f64::MIN_POSITIVE,
            0.5,
            -0.5,
            1.0,
            -1.0,
            2.0,
            -2.0,
            f64::MAX,
            f64::MIN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ];
        for &y in &specials {
            for &x in &specials {
                assert_bit_exact("atan2", (y, x), atan2(y, x), libm::atan2(y, x));
            }
        }

        // 16,384 seeded pairs for atan2 across raw bits, quadrants, and extreme ratios.
        let mut rng = SplitMix64::new(0xdead_beef_cafe_babe);
        for i in 0..16_384 {
            let (y, x) = match i % 4 {
                0 => (
                    f64::from_bits(rng.next_u64()),
                    f64::from_bits(rng.next_u64()),
                ),
                1 => (rng.next_range(-100.0, 100.0), rng.next_range(-100.0, 100.0)),
                2 => {
                    let s = exp(rng.next_range(-300.0, 300.0));
                    let sy = if (rng.next_u64() & 1) == 0 { 1.0 } else { -1.0 };
                    let sx = if (rng.next_u64() & 1) == 0 { 1.0 } else { -1.0 };
                    (sy * s * rng.next_unit(), sx * s * rng.next_unit())
                }
                _ => {
                    let y = rng.next_range(-1.0, 1.0) * 1e-18;
                    let x = rng.next_range(-1.0, 1.0);
                    if (i & 4) == 0 {
                        (y, x)
                    } else {
                        (x, y)
                    }
                }
            };
            assert_bit_exact("atan2", (y, x), atan2(y, x), libm::atan2(y, x));
        }

        // Exhaustive special values + 16,384 seeded pairs for scalbn(x, n).
        let special_exps = [
            i32::MIN,
            -3000,
            -2048,
            -1075,
            -1023,
            -1022,
            -969,
            -53,
            -1,
            0,
            1,
            53,
            1023,
            1024,
            2047,
            3000,
            i32::MAX,
        ];
        for &x in &specials {
            for &n in &special_exps {
                assert_bit_exact("scalbn", (x, n), scalbn(x, n), libm::scalbn(x, n));
            }
        }
        for _ in 0..16_384 {
            let x = f64::from_bits(rng.next_u64());
            let n = ((rng.next_u64() % 4_200) as i32) - 2_100;
            assert_bit_exact("scalbn", (x, n), scalbn(x, n), libm::scalbn(x, n));
        }
    }
}
