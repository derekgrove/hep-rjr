#![forbid(unsafe_code)]
#![allow(clippy::type_complexity)]
//! Native PyO3 extension module `_hep_rjr` for the Python `hep-rjr` package.
//!
//! All computational kernels release the Python GIL (`py.detach(...)`) so `hep-rjr`
//! and `rayon` parallelism run unblocked. `f32` and `f64` NumPy buffers are borrowed
//! zero-copy when C-contiguous and widened to `f64` in registers without copying.

mod batch;
mod convert;
mod engine;
mod gen;
mod outputs;
mod single;
mod topologies;

use pyo3::prelude::*;

#[pymodule]
fn _hep_rjr(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    convert::register(m)?;
    topologies::register(m)?;
    batch::register(m)?;
    single::register(m)?;
    engine::register(m)?;
    gen::register(m)?;
    Ok(())
}
