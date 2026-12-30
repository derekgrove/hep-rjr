use std::fmt::Display;

use hep_rjr::{Charge, FourVector, RjrError, Vec3};
use numpy::ndarray::Dimension;
use numpy::{
    dtype, Element, Ix1, Ix2, PyArrayDescrMethods, PyArrayMethods, PyReadonlyArray,
    PyReadonlyArray1, PyUntypedArray, PyUntypedArrayMethods,
};
use pyo3::basic::CompareOp;
use pyo3::exceptions::{PyIndexError, PyKeyError, PyOSError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{
    PyBool, PyDict, PyFloat, PyIterator, PyList, PyMapping, PyString, PyTuple, PyType,
};
use pyo3::IntoPyObjectExt;

// ============================================================================
// Typed Python exception hierarchy (100% safe, zero unsafe_code)
// ============================================================================

static RJR_VALUE_ERROR: PyOnceLock<Py<PyType>> = PyOnceLock::new();
static UNKNOWN_ID_ERROR: PyOnceLock<Py<PyType>> = PyOnceLock::new();

/// Returns the `hep_rjr._hep_rjr.RjrValueError(ValueError)` exception type.
pub fn rjr_value_error_type(py: Python<'_>) -> &Py<PyType> {
    RJR_VALUE_ERROR.get_or_init(py, || {
        PyErr::new_type(
            py,
            c"hep_rjr._hep_rjr.RjrValueError",
            Some(c"Base ValueError raised by hep-rjr for invalid topology, configuration, or physics inputs."),
            Some(&py.get_type::<PyValueError>()),
            None,
        )
        .expect("failed to initialize RjrValueError")
    })
}

/// Returns the `hep_rjr._hep_rjr.UnknownIdError(RjrValueError, KeyError)` exception type.
pub fn unknown_id_error_type(py: Python<'_>) -> &Py<PyType> {
    UNKNOWN_ID_ERROR.get_or_init(py, || {
        new_unknown_id_error_type(py).expect("failed to initialize UnknownIdError")
    })
}

fn new_unknown_id_error_type(py: Python<'_>) -> PyResult<Py<PyType>> {
    let bases = (rjr_value_error_type(py), py.get_type::<PyKeyError>());
    let namespace = PyDict::new(py);
    namespace.set_item("__module__", "hep_rjr._hep_rjr")?;
    namespace.set_item(
        "__doc__",
        "Raised when a frame, group, or jigsaw ID or name does not exist in the tree.",
    )?;
    // Use ValueError.__str__ (BaseException.__str__) rather than KeyError.__str__
    // so error messages are not wrapped in extra quotes.
    let value_error_str = py.get_type::<PyValueError>().getattr("__str__")?;
    namespace.set_item("__str__", value_error_str)?;
    let class = py
        .get_type::<PyType>()
        .call1(("UnknownIdError", bases, namespace))?;
    Ok(class.cast_into::<PyType>()?.unbind())
}

/// Constructs an `RjrValueError` with the given message.
#[inline]
pub fn rjr_value_err(msg: impl Into<String>) -> PyErr {
    let s = msg.into();
    Python::attach(|py| PyErr::from_type(rjr_value_error_type(py).bind(py).clone(), s))
}

/// Constructs an `UnknownIdError` with the given message.
#[inline]
pub fn unknown_id_err(msg: impl Into<String>) -> PyErr {
    let s = msg.into();
    Python::attach(|py| PyErr::from_type(unknown_id_error_type(py).bind(py).clone(), s))
}

/// Converts an `hep_rjr::RjrError` to the appropriate typed Python exception:
/// - `UnknownFrame | UnknownGroup | UnknownJigsaw` -> `UnknownIdError(RjrValueError, KeyError)`
/// - `Io` -> `OSError`
/// - all other variants -> `RjrValueError(ValueError)`
#[inline]
pub fn rjr_err_to_py(err: RjrError) -> PyErr {
    let msg = err.to_string();
    match err {
        RjrError::UnknownFrame { .. }
        | RjrError::UnknownGroup { .. }
        | RjrError::UnknownJigsaw { .. } => unknown_id_err(msg),
        RjrError::Io { .. } => PyOSError::new_err(msg),
        _ => rjr_value_err(msg),
    }
}

/// Converts a JSON serialization failure to an `RjrValueError`.
pub fn json_error(err: serde_json::Error) -> PyErr {
    rjr_value_err(format!("JSON serialization failed: {err}"))
}

/// Parses a JSON string into native Python `dict`/`list`/scalar objects using stdlib `json.loads`.
pub fn json_str_to_py(py: Python<'_>, json_str: &str) -> PyResult<Py<PyAny>> {
    let parsed = py.import("json")?.call_method1("loads", (json_str,))?;
    Ok(parsed.unbind())
}

// ============================================================================
// Exact rational electric Charge (RestFrames::RFCharge)
// ============================================================================

/// Exact reduced rational electric charge `num / den` (`RestFrames::RFCharge`).
#[pyclass(module = "hep_rjr._hep_rjr", name = "Charge", frozen)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PyCharge {
    pub inner: Charge,
}

impl From<Charge> for PyCharge {
    #[inline]
    fn from(inner: Charge) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyCharge {
    #[new]
    #[pyo3(signature = (num = 0, den = 1))]
    fn new(num: i64, den: i64) -> PyResult<Self> {
        if den == 0 {
            return Err(rjr_value_err(
                "electric charge denominator must be non-zero",
            ));
        }
        let (num, den) = if den < 0 {
            let num = num
                .checked_neg()
                .ok_or_else(|| rjr_value_err("electric charge numerator overflow"))?;
            let den = den
                .checked_neg()
                .ok_or_else(|| rjr_value_err("electric charge denominator overflow"))?;
            (num, den)
        } else {
            (num, den)
        };
        let num = i32::try_from(num)
            .map_err(|_| rjr_value_err(format!("charge numerator {num} out of i32 range")))?;
        let den = u32::try_from(den)
            .map_err(|_| rjr_value_err(format!("charge denominator {den} out of u32 range")))?;
        Ok(Charge::try_new(num, den).map_err(rjr_err_to_py)?.into())
    }

    #[staticmethod]
    fn from_int(value: i32) -> Self {
        Charge::from_int(value).into()
    }

    #[getter]
    fn num(&self) -> i32 {
        self.inner.numerator()
    }

    #[getter]
    fn den(&self) -> u32 {
        self.inner.denominator()
    }

    fn as_f64(&self) -> f64 {
        self.inner.as_f64()
    }

    fn __float__(&self) -> f64 {
        self.inner.as_f64()
    }

    fn __neg__(&self) -> Self {
        Self { inner: -self.inner }
    }

    fn __add__(&self, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        with_charge(other, |q| Self::from(self.inner + q))
    }

    fn __radd__(&self, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.__add__(other)
    }

    fn __sub__(&self, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        with_charge(other, |q| Self::from(self.inner - q))
    }

    fn __rsub__(&self, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        with_charge(other, |q| Self::from(q - self.inner))
    }

    fn __richcmp__(&self, other: &Bound<'_, PyAny>, op: CompareOp) -> PyResult<Py<PyAny>> {
        with_charge(other, |q| op.matches(self.inner.cmp(&q)))
    }

    fn __str__(&self) -> String {
        self.inner.to_string()
    }

    fn __repr__(&self) -> String {
        format!(
            "Charge({}, {})",
            self.inner.numerator(),
            self.inner.denominator()
        )
    }
}

/// Applies a binary operator to a `Charge` or `int` operand, or returns `NotImplemented`.
fn with_charge<'py, T: IntoPyObjectExt<'py>>(
    other: &Bound<'py, PyAny>,
    op: impl FnOnce(Charge) -> T,
) -> PyResult<Py<PyAny>> {
    match try_extract_charge(other) {
        Some(q) => op(q).into_py_any(other.py()),
        None => Ok(other.py().NotImplemented()),
    }
}

fn try_extract_charge(obj: &Bound<'_, PyAny>) -> Option<Charge> {
    if let Ok(q) = obj.cast::<PyCharge>() {
        return Some(q.get().inner);
    }
    if obj.is_instance_of::<PyBool>() {
        return None;
    }
    obj.extract::<i32>().ok().map(Charge::from_int)
}

/// Extracts a `Charge` from a Python `Charge` instance or integer (`int`).
pub fn extract_charge(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Charge> {
    try_extract_charge(obj).ok_or_else(|| {
        let got = if obj.is_instance_of::<PyBool>() {
            ", got bool"
        } else {
            ""
        };
        PyTypeError::new_err(format!("{name}: expected int or Charge{got}"))
    })
}

// ============================================================================
// PyVec3 and PyFourVector value types
// ============================================================================

/// Euclidean 3-vector `(x, y, z)` matching ROOT `TVector3` conventions.
#[pyclass(module = "hep_rjr._hep_rjr", name = "Vec3", frozen)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PyVec3 {
    pub inner: Vec3,
}

impl From<Vec3> for PyVec3 {
    #[inline]
    fn from(inner: Vec3) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyVec3 {
    #[new]
    #[pyo3(signature = (x = 0.0, y = 0.0, z = 0.0))]
    fn new(x: f64, y: f64, z: f64) -> Self {
        Vec3::new(x, y, z).into()
    }

    #[staticmethod]
    fn from_pt_phi(pt: f64, phi: f64) -> Self {
        Vec3::from_pt_phi(pt, phi).into()
    }

    #[getter]
    fn x(&self) -> f64 {
        self.inner.x
    }

    #[getter]
    fn y(&self) -> f64 {
        self.inner.y
    }

    #[getter]
    fn z(&self) -> f64 {
        self.inner.z
    }

    #[getter]
    fn mag(&self) -> f64 {
        self.inner.mag()
    }

    #[getter]
    fn mag2(&self) -> f64 {
        self.inner.mag2()
    }

    #[getter]
    fn perp(&self) -> f64 {
        self.inner.perp()
    }

    #[getter]
    fn perp2(&self) -> f64 {
        self.inner.perp2()
    }

    #[getter]
    fn phi(&self) -> f64 {
        self.inner.phi()
    }

    #[getter]
    fn theta(&self) -> f64 {
        self.inner.theta()
    }

    #[getter]
    fn eta(&self) -> f64 {
        self.inner.eta()
    }

    #[getter]
    fn is_finite(&self) -> bool {
        self.inner.is_finite()
    }

    fn unit(&self) -> Self {
        self.inner.unit().into()
    }

    fn dot(&self, other: &Bound<'_, PyAny>) -> PyResult<f64> {
        let other = extract_vec3_cartesian(other, "other")?;
        Ok(self.inner.dot(other))
    }

    fn cross(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        let other = extract_vec3_cartesian(other, "other")?;
        Ok(self.inner.cross(other).into())
    }

    fn angle(&self, other: &Bound<'_, PyAny>) -> PyResult<f64> {
        let other = extract_vec3_cartesian(other, "other")?;
        Ok(self.inner.angle(other))
    }

    fn delta_phi(&self, other: &Bound<'_, PyAny>) -> PyResult<f64> {
        let other = extract_vec3_cartesian(other, "other")?;
        Ok(self.inner.delta_phi(other))
    }

    #[allow(clippy::wrong_self_convention)]
    fn to_tuple(&self) -> (f64, f64, f64) {
        (self.inner.x, self.inner.y, self.inner.z)
    }

    fn __len__(&self) -> usize {
        3
    }

    fn __getitem__(&self, idx: isize) -> PyResult<f64> {
        let Vec3 { x, y, z } = self.inner;
        component([x, y, z], idx, "Vec3")
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyIterator>> {
        self.to_tuple().into_bound_py_any(py)?.try_iter()
    }

    fn __add__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok((self.inner + extract_vec3_cartesian(other, "other")?).into())
    }

    fn __sub__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok((self.inner - extract_vec3_cartesian(other, "other")?).into())
    }

    fn __neg__(&self) -> Self {
        Self { inner: -self.inner }
    }

    fn __mul__(&self, scale: f64) -> Self {
        self.inner.scale(scale).into()
    }

    fn __rmul__(&self, scale: f64) -> Self {
        self.__mul__(scale)
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let py = other.py();
        if let Ok(v) = other.cast::<Self>() {
            return (self.inner == v.get().inner).into_py_any(py);
        }
        if let Ok((x, y, z)) = other.extract::<(f64, f64, f64)>() {
            return (self.inner == Vec3::new(x, y, z)).into_py_any(py);
        }
        Ok(py.NotImplemented())
    }

    fn __repr__(&self) -> String {
        format!(
            "Vec3(x={:.6}, y={:.6}, z={:.6})",
            self.inner.x, self.inner.y, self.inner.z
        )
    }
}

/// Indexes vector components like a Python tuple (negative indices count from the end).
fn component<const N: usize>(components: [f64; N], idx: isize, class: &str) -> PyResult<f64> {
    let position = if idx < 0 { idx + N as isize } else { idx };
    usize::try_from(position)
        .ok()
        .and_then(|i| components.get(i).copied())
        .ok_or_else(|| PyIndexError::new_err(format!("{class} index {idx} out of range")))
}

/// Relativistic four-momentum `(px, py, pz, e)` with metric `(+,-,-,-)`,
/// matching ROOT `TLorentzVector` operation order bit-for-bit.
#[pyclass(module = "hep_rjr._hep_rjr", name = "FourVector", frozen)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PyFourVector {
    pub inner: FourVector,
}

impl From<FourVector> for PyFourVector {
    #[inline]
    fn from(inner: FourVector) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyFourVector {
    #[new]
    #[pyo3(signature = (px = 0.0, py = 0.0, pz = 0.0, e = 0.0))]
    fn new(px: f64, py: f64, pz: f64, e: f64) -> Self {
        FourVector::new(px, py, pz, e).into()
    }

    #[staticmethod]
    fn from_pt_eta_phi_m(pt: f64, eta: f64, phi: f64, m: f64) -> Self {
        FourVector::from_pt_eta_phi_m(pt, eta, phi, m).into()
    }

    #[staticmethod]
    fn from_pt_eta_phi_e(pt: f64, eta: f64, phi: f64, e: f64) -> Self {
        FourVector::from_pt_eta_phi_e(pt, eta, phi, e).into()
    }

    #[staticmethod]
    fn from_vect_m(p: &Bound<'_, PyAny>, m: f64) -> PyResult<Self> {
        Ok(FourVector::from_vect_m(extract_vec3_cartesian(p, "p")?, m).into())
    }

    #[getter]
    fn px(&self) -> f64 {
        self.inner.px
    }

    #[getter]
    fn py(&self) -> f64 {
        self.inner.py
    }

    #[getter]
    fn pz(&self) -> f64 {
        self.inner.pz
    }

    #[getter]
    fn e(&self) -> f64 {
        self.inner.e
    }

    #[getter]
    fn p(&self) -> f64 {
        self.inner.p()
    }

    #[getter]
    fn p2(&self) -> f64 {
        self.inner.p2()
    }

    #[getter]
    fn pt(&self) -> f64 {
        self.inner.pt()
    }

    #[getter]
    fn pt2(&self) -> f64 {
        self.inner.pt2()
    }

    #[getter]
    fn m(&self) -> f64 {
        self.inner.m()
    }

    #[getter]
    fn mass(&self) -> f64 {
        self.inner.m()
    }

    #[getter]
    fn m2(&self) -> f64 {
        self.inner.m2()
    }

    #[getter]
    fn mt(&self) -> f64 {
        self.inner.mt()
    }

    #[getter]
    fn eta(&self) -> f64 {
        self.inner.eta()
    }

    #[getter]
    fn phi(&self) -> f64 {
        self.inner.phi()
    }

    #[getter]
    fn theta(&self) -> f64 {
        self.inner.theta()
    }

    #[getter]
    fn rapidity(&self) -> f64 {
        self.inner.rapidity()
    }

    #[getter]
    fn beta(&self) -> f64 {
        self.inner.beta()
    }

    #[getter]
    fn is_finite(&self) -> bool {
        self.inner.is_finite()
    }

    fn vect(&self) -> PyVec3 {
        self.inner.vect().into()
    }

    fn boost_vector(&self) -> PyVec3 {
        self.inner.boost_vector().into()
    }

    fn boost(&self, beta: &Bound<'_, PyAny>) -> PyResult<Self> {
        let beta = extract_vec3_cartesian(beta, "beta")?;
        Ok(self.inner.boost(beta).into())
    }

    fn dot(&self, other: &Bound<'_, PyAny>) -> PyResult<f64> {
        let other = extract_four_vector(other, true, "other")?;
        Ok(self.inner.dot(other))
    }

    #[allow(clippy::wrong_self_convention)]
    fn to_tuple(&self) -> (f64, f64, f64, f64) {
        (self.inner.px, self.inner.py, self.inner.pz, self.inner.e)
    }

    fn __len__(&self) -> usize {
        4
    }

    fn __getitem__(&self, idx: isize) -> PyResult<f64> {
        let FourVector { px, py, pz, e } = self.inner;
        component([px, py, pz, e], idx, "FourVector")
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyIterator>> {
        self.to_tuple().into_bound_py_any(py)?.try_iter()
    }

    fn __add__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok((self.inner + extract_four_vector(other, true, "other")?).into())
    }

    fn __sub__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok((self.inner - extract_four_vector(other, true, "other")?).into())
    }

    fn __neg__(&self) -> Self {
        Self { inner: -self.inner }
    }

    fn __mul__(&self, scale: f64) -> Self {
        let FourVector { px, py, pz, e } = self.inner;
        FourVector::new(px * scale, py * scale, pz * scale, e * scale).into()
    }

    fn __rmul__(&self, scale: f64) -> Self {
        self.__mul__(scale)
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let py = other.py();
        if let Ok(v) = other.cast::<Self>() {
            return (self.inner == v.get().inner).into_py_any(py);
        }
        if let Ok((px, py_c, pz, e)) = other.extract::<(f64, f64, f64, f64)>() {
            return (self.inner == FourVector::new(px, py_c, pz, e)).into_py_any(py);
        }
        Ok(py.NotImplemented())
    }

    fn __repr__(&self) -> String {
        format!(
            "FourVector(px={:.6}, py={:.6}, pz={:.6}, e={:.6})",
            self.inner.px, self.inner.py, self.inner.pz, self.inner.e
        )
    }
}

// ============================================================================
// Zero-copy NumPy buffer extractors (following hep-columns conventions)
// ============================================================================

/// Borrows an array of element type `T`, or a copy of it if its elements are misaligned.
///
/// Fields of packed structured arrays are misaligned; `ndarray` views would misread them because
/// they need strides that are multiples of the element size.
fn borrow_aligned<'py, T: Element, D: Dimension>(
    obj: &Bound<'py, PyAny>,
) -> PyResult<PyReadonlyArray<'py, T, D>> {
    let array = obj.extract::<PyReadonlyArray<'py, T, D>>()?;
    let element_size = size_of::<T>() as isize;
    if array.data().is_aligned() && array.strides().iter().all(|s| s % element_size == 0) {
        return Ok(array);
    }
    obj.call_method0("copy")?.extract()
}

/// A 1D NumPy buffer borrowed zero-copy when C-contiguous, or an owned copy of its elements.
pub enum Slice1<'py, T: Element> {
    Borrowed(PyReadonlyArray1<'py, T>),
    Owned(Vec<T>),
}

impl<'py, T: Element + Copy> Slice1<'py, T> {
    /// Borrows a 1D array of element type `T`, copying it when strided.
    fn borrow(array: &Bound<'py, PyAny>) -> PyResult<Self> {
        let array = borrow_aligned::<T, _>(array)?;
        Ok(if array.as_slice().is_ok() {
            Self::Borrowed(array)
        } else {
            Self::Owned(array.as_array().iter().copied().collect())
        })
    }

    /// Copies a 1D array of element type `S`, converting every element.
    fn convert<S: Element + Copy>(
        array: &Bound<'py, PyAny>,
        element: impl Fn(S) -> T,
    ) -> PyResult<Self> {
        let array = borrow_aligned::<S, Ix1>(array)?;
        let values = array.as_array().iter().map(|&v| element(v)).collect();
        Ok(Self::Owned(values))
    }

    #[inline]
    pub fn as_slice(&self) -> &[T] {
        match self {
            Self::Borrowed(array) => array.as_slice().expect("verified contiguous"),
            Self::Owned(values) => values,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.as_slice().len()
    }
}

/// Returns `true` if the elements of `array` are native `T` values.
fn has_dtype<T: Element>(array: &Bound<'_, PyUntypedArray>) -> bool {
    array.dtype().is_equiv_to(&dtype::<T>(array.py()))
}

/// Rejects a `numpy.ma.MaskedArray` if it contains any masked entries.
/// Fast-paths exact `numpy.ndarray` instances in O(1) without Python calls.
fn reject_masked_numpy(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<()> {
    if obj.is_exact_instance_of::<PyUntypedArray>() {
        return Ok(());
    }
    let modules = obj.py().import("sys")?.getattr("modules")?;
    let Ok(numpy_ma) = modules.get_item("numpy.ma") else {
        return Ok(());
    };
    if numpy_ma
        .call_method1("isMaskedArray", (obj,))?
        .is_truthy()?
        && numpy_ma.call_method1("is_masked", (obj,))?.is_truthy()?
    {
        return Err(rjr_value_err(format!(
            "{name}: masked NumPy arrays containing masked entries are not supported"
        )));
    }
    Ok(())
}

/// Checks that `obj` is a 1D NumPy array without masked entries.
fn array_1d<'a, 'py>(
    obj: &'a Bound<'py, PyAny>,
    name: &str,
    elements: &str,
    shape: &str,
) -> PyResult<&'a Bound<'py, PyUntypedArray>> {
    reject_masked_numpy(obj, name)?;
    let array = obj.cast::<PyUntypedArray>().map_err(|_| {
        PyTypeError::new_err(format!("{name}: expected a 1D {elements} NumPy array"))
    })?;
    if array.ndim() != 1 {
        return Err(PyValueError::new_err(format!(
            "{name}: expected {shape}, got {}D",
            array.ndim()
        )));
    }
    Ok(array)
}

/// Converts jagged offsets to `usize`, checking that they are non-negative and non-decreasing.
fn convert_offsets<'py, I>(array: &Bound<'py, PyAny>, name: &str) -> PyResult<Slice1<'py, usize>>
where
    I: Element + Copy + TryInto<usize> + Display,
{
    let input = Slice1::<I>::borrow(array)?;
    if input.len() == 0 {
        return Err(PyValueError::new_err(format!(
            "{name}: offsets array must have at least 1 entry"
        )));
    }
    let mut offsets: Vec<usize> = Vec::with_capacity(input.len());
    for (position, &value) in input.as_slice().iter().enumerate() {
        let end = value.try_into().map_err(|_| {
            PyValueError::new_err(format!(
                "{name}: offset at position {position} ({value}) is negative or out of range"
            ))
        })?;
        if let Some(&start) = offsets.last() {
            if start > end {
                return Err(PyValueError::new_err(format!(
                    "{name}: non-monotonic offsets at event {}: start {start} > end {end}",
                    position - 1
                )));
            }
        }
        offsets.push(end);
    }
    Ok(Slice1::Owned(offsets))
}

/// Extracts a 1D integer NumPy array of jagged offsets: at least one entry, non-negative and
/// non-decreasing. Borrows zero-copy when contiguous `usize`.
pub fn extract_offsets<'py>(obj: &Bound<'py, PyAny>, name: &str) -> PyResult<Slice1<'py, usize>> {
    let array = array_1d(obj, name, "integer", "1D offsets array")?;
    if has_dtype::<usize>(array) {
        let offsets = Slice1::<usize>::borrow(obj)?;
        if offsets.len() > 0 && offsets.as_slice().is_sorted() {
            return Ok(offsets);
        }
        // Invalid offsets: the checked conversion below reports the first bad entry.
    }
    if has_dtype::<i64>(array) {
        convert_offsets::<i64>(obj, name)
    } else if has_dtype::<i32>(array) {
        convert_offsets::<i32>(obj, name)
    } else if has_dtype::<u64>(array) {
        convert_offsets::<u64>(obj, name)
    } else if has_dtype::<u32>(array) {
        convert_offsets::<u32>(obj, name)
    } else {
        Err(PyTypeError::new_err(format!(
            "{name}: unsupported offsets dtype (expected int64, int32, uint64, or uint32)"
        )))
    }
}

/// Validates that `offsets`'s final element does not exceed `values_len`.
pub fn validate_offsets_bound(offsets: &[usize], values_len: usize, context: &str) -> PyResult<()> {
    let last = offsets.last().copied().unwrap_or(0);
    if last > values_len {
        return Err(PyValueError::new_err(format!(
            "{context}: final offset ({last}) exceeds values length ({values_len})"
        )));
    }
    Ok(())
}

/// Floating-point 1D NumPy input (`f64` or `f32`, zero-copy when C-contiguous).
pub enum FloatInput<'py> {
    F64(Slice1<'py, f64>),
    F32(Slice1<'py, f32>),
}

/// Copyable, `Sync` zero-copy borrow of a `FloatInput` for GIL-released Rayon kernels.
#[derive(Clone, Copy)]
pub enum FloatSlice<'a> {
    F64(&'a [f64]),
    F32(&'a [f32]),
}

impl FloatSlice<'_> {
    #[inline]
    pub fn get(self, idx: usize) -> f64 {
        match self {
            Self::F64(s) => s[idx],
            Self::F32(s) => s[idx] as f64,
        }
    }
}

impl<'py> FloatInput<'py> {
    pub fn extract(obj: &Bound<'py, PyAny>, name: &str) -> PyResult<Self> {
        let array = array_1d(obj, name, "numeric", "1D array")?;
        if has_dtype::<f64>(array) {
            Slice1::borrow(obj).map(Self::F64)
        } else if has_dtype::<f32>(array) {
            Slice1::borrow(obj).map(Self::F32)
        } else if has_dtype::<i64>(array) {
            Slice1::convert(obj, |v: i64| v as f64).map(Self::F64)
        } else if has_dtype::<i32>(array) {
            Slice1::convert(obj, |v: i32| v as f64).map(Self::F64)
        } else {
            Err(PyTypeError::new_err(format!(
                "{name}: expected float32, float64, int32, or int64 1D NumPy array"
            )))
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::F64(s) => s.len(),
            Self::F32(s) => s.len(),
        }
    }

    #[inline]
    pub fn as_float_slice(&self) -> FloatSlice<'_> {
        match self {
            Self::F64(s) => FloatSlice::F64(s.as_slice()),
            Self::F32(s) => FloatSlice::F32(s.as_slice()),
        }
    }
}

/// Extracts a 1D boolean NumPy array (borrowing `bool` zero-copy, converting integer masks).
pub fn extract_bool_1d<'py>(obj: &Bound<'py, PyAny>, name: &str) -> PyResult<Slice1<'py, bool>> {
    let array = array_1d(obj, name, "boolean", "1D array")?;
    if array.len() == 0 {
        // An empty Python list arrives as a float64 array.
        return Ok(Slice1::Owned(Vec::new()));
    }
    if has_dtype::<bool>(array) {
        Slice1::borrow(obj)
    } else if has_dtype::<u8>(array) {
        Slice1::convert(obj, |v: u8| v != 0)
    } else if has_dtype::<i8>(array) {
        Slice1::convert(obj, |v: i8| v != 0)
    } else if has_dtype::<i16>(array) {
        Slice1::convert(obj, |v: i16| v != 0)
    } else if has_dtype::<i32>(array) {
        Slice1::convert(obj, |v: i32| v != 0)
    } else if has_dtype::<i64>(array) {
        Slice1::convert(obj, |v: i64| v != 0)
    } else if has_dtype::<u16>(array) {
        Slice1::convert(obj, |v: u16| v != 0)
    } else if has_dtype::<u32>(array) {
        Slice1::convert(obj, |v: u32| v != 0)
    } else if has_dtype::<u64>(array) {
        Slice1::convert(obj, |v: u64| v != 0)
    } else {
        Err(PyTypeError::new_err(format!(
            "{name}: expected bool or integer 1D NumPy array"
        )))
    }
}

/// Checks that two lengths match, returning `ValueError` otherwise.
pub fn check_same_len(a: usize, b: usize, context: &str, left: &str, right: &str) -> PyResult<()> {
    if a != b {
        return Err(PyValueError::new_err(format!(
            "{context}: {left} length ({a}) does not match {right} length ({b})"
        )));
    }
    Ok(())
}

/// Builds a four-vector from `(px, py, pz, E)` if `cartesian`, else from `(pt, eta, phi, m)`.
#[inline]
fn four_vector([a, b, c, d]: [f64; 4], cartesian: bool) -> FourVector {
    if cartesian {
        FourVector::new(a, b, c, d)
    } else {
        FourVector::from_pt_eta_phi_m(a, b, c, d)
    }
}

/// Builds a transverse MET vector from `(MET_x, MET_y)` if `cartesian`, else from `(MET, phi)`.
#[inline]
pub fn transverse_met(a: f64, b: f64, cartesian: bool) -> Vec3 {
    if cartesian {
        Vec3::new(a, b, 0.0)
    } else {
        Vec3::from_pt_phi(a, b)
    }
}

/// Four component columns of four-vectors: `(pt, eta, phi, m)` or Cartesian `(px, py, pz, E)`.
pub struct FourVectorColumns<'py>([FloatInput<'py>; 4]);

/// Copyable, `Sync` borrow of [`FourVectorColumns`] together with their interpretation.
#[derive(Clone, Copy)]
pub struct FourVectorSlices<'a> {
    components: [FloatSlice<'a>; 4],
    cartesian: bool,
}

impl<'py> FourVectorColumns<'py> {
    pub fn extract(columns: [&Bound<'py, PyAny>; 4], names: [&str; 4]) -> PyResult<Self> {
        let [a, b, c, d] = columns;
        Ok(Self([
            FloatInput::extract(a, names[0])?,
            FloatInput::extract(b, names[1])?,
            FloatInput::extract(c, names[2])?,
            FloatInput::extract(d, names[3])?,
        ]))
    }

    /// Lengths of the four component columns.
    pub fn lengths(&self) -> [usize; 4] {
        let [a, b, c, d] = &self.0;
        [a.len(), b.len(), c.len(), d.len()]
    }

    pub fn as_slices(&self, cartesian: bool) -> FourVectorSlices<'_> {
        let [a, b, c, d] = &self.0;
        let components = [a, b, c, d].map(FloatInput::as_float_slice);
        FourVectorSlices {
            components,
            cartesian,
        }
    }
}

impl FourVectorSlices<'_> {
    #[inline]
    pub fn get(&self, idx: usize) -> FourVector {
        let [a, b, c, d] = self.components;
        four_vector(
            [a.get(idx), b.get(idx), c.get(idx), d.get(idx)],
            self.cartesian,
        )
    }
}

// ============================================================================
// Single-event / Engine Python object extractors
// ============================================================================

/// Accepted spellings of one component name, the canonical one first.
type Keys = &'static [&'static str];

const PT_ETA_PHI_M_KEYS: [Keys; 4] = [
    &["pt", "PT", "pT"],
    &["eta", "Eta"],
    &["phi", "Phi"],
    &["mass", "m", "M"],
];
const PX_PY_PZ_E_KEYS: [Keys; 4] = [
    &["px", "Px", "x"],
    &["py", "Py", "y"],
    &["pz", "Pz", "z"],
    &["e", "E", "energy", "t"],
];
const MET_PT_PHI_KEYS: [Keys; 2] = [
    &["pt", "PT", "pT", "MET", "met_pt"],
    &["phi", "Phi", "MET_phi", "met_phi"],
];
const MET_X_Y_KEYS: [Keys; 2] = [&["x", "px", "Px", "met_x"], &["y", "py", "Py", "met_y"]];
const MET_Z_KEYS: Keys = &["z", "pz", "Pz", "met_z"];

const fn four_vector_keys(cartesian: bool) -> [Keys; 4] {
    if cartesian {
        PX_PY_PZ_E_KEYS
    } else {
        PT_ETA_PHI_M_KEYS
    }
}

/// A frame, group, or jigsaw argument: its `str` name or its `int` ID.
#[derive(Debug, Clone, FromPyObject)]
pub enum NameOrId {
    Name(String),
    Id(usize),
}

impl NameOrId {
    /// Extracts argument `arg_name`; `kind` names what it identifies (e.g. `"frame"`).
    pub fn extract_arg(obj: &Bound<'_, PyAny>, arg_name: &str, kind: &str) -> PyResult<Self> {
        obj.extract().map_err(|_| {
            PyTypeError::new_err(format!(
                "{arg_name}: expected int {kind} ID or str {kind} name"
            ))
        })
    }

    /// Looks up a name; an ID is not checked.
    pub fn resolve<I>(
        &self,
        kind: &str,
        from_index: impl FnOnce(usize) -> I,
        by_name: impl FnOnce(&str) -> Option<I>,
    ) -> PyResult<I> {
        match self {
            Self::Name(name) => {
                by_name(name).ok_or_else(|| unknown_id_err(format!("unknown {kind} name {name:?}")))
            }
            Self::Id(id) => Ok(from_index(*id)),
        }
    }
}

/// Extracts and resolves a frame, group, or jigsaw argument, naming it in errors.
pub fn resolve_id<I>(
    obj: &Bound<'_, PyAny>,
    arg_name: &str,
    kind: &str,
    from_index: impl FnOnce(usize) -> I,
    by_name: impl FnOnce(&str) -> Option<I>,
) -> PyResult<I> {
    match NameOrId::extract_arg(obj, arg_name, kind)? {
        NameOrId::Name(name) => by_name(&name)
            .ok_or_else(|| unknown_id_err(format!("{arg_name}: unknown {kind} name {name:?}"))),
        NameOrId::Id(id) => Ok(from_index(id)),
    }
}

/// Returns `true` for a plain `tuple` or `list`, which has neither keys nor component attributes.
fn is_plain_sequence(obj: &Bound<'_, PyAny>) -> bool {
    obj.is_exact_instance_of::<PyTuple>() || obj.is_exact_instance_of::<PyList>()
}

/// Returns `true` if `obj` is a `dict` or any `collections.abc.Mapping`.
pub fn is_mapping(obj: &Bound<'_, PyAny>) -> bool {
    obj.cast::<PyMapping>().is_ok()
}

/// Lists the `(key, value)` pairs of any `dict` or `collections.abc.Mapping`.
pub fn iter_mapping_items<'py>(
    obj: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<Vec<(Bound<'py, PyAny>, Bound<'py, PyAny>)>> {
    if let Ok(dict) = obj.cast::<PyDict>() {
        return Ok(dict.iter().collect());
    }
    if !is_mapping(obj) {
        return Err(PyTypeError::new_err(format!(
            "{name}: expected a Mapping (e.g. dict)"
        )));
    }
    let items = obj.call_method0("items")?;
    items.try_iter()?.map(|pair| pair?.extract()).collect()
}

fn mapping_get_any<'py>(
    mapping: &Bound<'py, PyAny>,
    keys: Keys,
    name: &str,
) -> PyResult<Bound<'py, PyAny>> {
    if let Ok(dict) = mapping.cast::<PyDict>() {
        for &key in keys {
            if let Some(value) = dict.get_item(key)? {
                return Ok(value);
            }
        }
    } else if let Some(value) = keys.iter().find_map(|&key| mapping.get_item(key).ok()) {
        return Ok(value);
    }
    Err(PyValueError::new_err(format!(
        "{name}: mapping missing expected key (one of {keys:?})"
    )))
}

fn mapping_get_f64(mapping: &Bound<'_, PyAny>, keys: Keys, name: &str) -> PyResult<f64> {
    mapping_get_any(mapping, keys, name)?.extract()
}

fn try_attr_any<'py>(obj: &Bound<'py, PyAny>, keys: Keys) -> Option<Bound<'py, PyAny>> {
    keys.iter().find_map(|&key| obj.getattr(key).ok())
}

fn try_attr_scalar_f64(obj: &Bound<'_, PyAny>, keys: Keys) -> Option<f64> {
    keys.iter()
        .find_map(|&key| scalar_f64(&obj.getattr(key).ok()?))
}

/// Reads a float from a scalar. Arrays are not scalars, even if they convert to `float`.
fn scalar_f64(value: &Bound<'_, PyAny>) -> Option<f64> {
    if let Ok(float) = value.cast::<PyFloat>() {
        return Some(float.value());
    }
    let is_array = match value.cast::<PyUntypedArray>() {
        Ok(array) => array.ndim() > 0,
        Err(_) => is_awkward_array(value).unwrap_or(false),
    };
    if is_array {
        return None;
    }
    value.extract().ok()
}

fn is_awkward_array(obj: &Bound<'_, PyAny>) -> PyResult<bool> {
    let modules = obj.py().import("sys")?.getattr("modules")?;
    obj.is_instance(&modules.get_item("awkward")?.getattr("Array")?)
}

/// Reads the floats of an iterable of at most `max` entries.
fn extract_components(
    obj: &Bound<'_, PyAny>,
    max: usize,
    name: &str,
    expected: &str,
    expected_len: &str,
) -> PyResult<Vec<f64>> {
    let items = obj
        .try_iter()
        .map_err(|_| PyTypeError::new_err(format!("{name}: expected {expected}")))?;
    let mut components = Vec::with_capacity(max);
    for item in items {
        components.push(item?.extract()?);
        if components.len() > max {
            return Err(PyValueError::new_err(format!(
                "{name}: expected {expected_len}, got more"
            )));
        }
    }
    Ok(components)
}

/// Extracts a `FourVector` from a `PyFourVector`, a `dict`, an attribute-based object
/// (e.g. Awkward `Record`, `vector`, dataclass, `SimpleNamespace`), or a 4-element sequence.
///
/// If the object is already a `FourVector`, its Cartesian `(px, py, pz, e)` is used directly
/// regardless of `cartesian`. Otherwise `cartesian=false` interprets `(pt, eta, phi, m)` and
/// `cartesian=true` interprets `(px, py, pz, e)`.
pub fn extract_four_vector(
    obj: &Bound<'_, PyAny>,
    cartesian: bool,
    name: &str,
) -> PyResult<FourVector> {
    if let Ok(v) = obj.cast::<PyFourVector>() {
        return Ok(v.get().inner);
    }
    if !is_plain_sequence(obj) {
        let keys = four_vector_keys(cartesian);
        if is_mapping(obj) {
            let [a, b, c, d] = keys.map(|k| mapping_get_f64(obj, k, name));
            return Ok(four_vector([a?, b?, c?, d?], cartesian));
        }
        // Attribute-based objects: Awkward Record (events.Jet[0][i]), vector, dataclass, SimpleNamespace.
        if let [Some(a), Some(b), Some(c), Some(d)] = keys.map(|k| try_attr_scalar_f64(obj, k)) {
            return Ok(four_vector([a, b, c, d], cartesian));
        }
    }
    let components = extract_components(
        obj,
        4,
        name,
        "FourVector, 4-tuple of floats, dict, or object with pt/eta/phi/mass (or px/py/pz/e) attributes",
        "exactly 4 components",
    )?;
    let components = <[f64; 4]>::try_from(components).map_err(|components| {
        PyValueError::new_err(format!(
            "{name}: expected exactly 4 components, got {}",
            components.len()
        ))
    })?;
    Ok(four_vector(components, cartesian))
}

fn extract_1d_f64_vec(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<f64>> {
    if obj.cast::<PyUntypedArray>().is_ok() {
        let input = FloatInput::extract(obj, name)?;
        let values = input.as_float_slice();
        return Ok((0..input.len()).map(|i| values.get(i)).collect());
    }
    if obj.cast::<PyString>().is_ok() {
        return Err(PyTypeError::new_err(format!(
            "{name}: expected 1D sequence of floats, got str"
        )));
    }
    obj.try_iter()
        .map_err(|_| PyTypeError::new_err(format!("{name}: expected 1D sequence of floats")))?
        .map(|item| item?.extract())
        .collect()
}

/// Builds four-vectors from component columns given as 1D arrays or sequences of floats.
fn four_vectors_from_columns(
    columns: [Bound<'_, PyAny>; 4],
    cartesian: bool,
    name: &str,
) -> PyResult<Vec<FourVector>> {
    let [ka, kb, kc, kd] = four_vector_keys(cartesian);
    let column =
        |i: usize, keys: Keys| extract_1d_f64_vec(&columns[i], &format!("{name}.{}", keys[0]));
    let (a, b, c, d) = (
        column(0, ka)?,
        column(1, kb)?,
        column(2, kc)?,
        column(3, kd)?,
    );
    let n = a.len();
    if b.len() != n || c.len() != n || d.len() != n {
        return Err(PyValueError::new_err(format!(
            "{name}: component lengths mismatch ({n}, {}, {}, {})",
            b.len(),
            c.len(),
            d.len()
        )));
    }
    Ok((0..n)
        .map(|i| four_vector([a[i], b[i], c[i], d[i]], cartesian))
        .collect())
}

/// Reads the rows of an `(N, 4)` array of element type `T`.
fn four_vectors_from_rows<T: Element + Copy + Into<f64>>(
    array: &Bound<'_, PyAny>,
    cartesian: bool,
) -> PyResult<Vec<FourVector>> {
    let array = borrow_aligned::<T, Ix2>(array)?;
    let rows = array.as_array();
    Ok((0..array.shape()[0])
        .map(|i| four_vector([0, 1, 2, 3].map(|j| rows[[i, j]].into()), cartesian))
        .collect())
}

/// Extracts a list of `FourVector`s from:
/// - a 2D `(N, 4)` NumPy array (`f64`/`f32`),
/// - a `Mapping` of 1D arrays (`{"pt": [...], "eta": [...], "phi": [...], "mass": [...]}`),
/// - a single-event Awkward 1D record `Array` (`events.Jet[0]`) or columnar attribute object,
/// - any Python sequence of 4-tuples / `FourVector`s / dicts / attribute objects (`ak.Record`, `SimpleNamespace`, etc.).
pub fn extract_four_vectors(
    obj: &Bound<'_, PyAny>,
    cartesian: bool,
    name: &str,
) -> PyResult<Vec<FourVector>> {
    if !is_plain_sequence(obj) {
        reject_masked_numpy(obj, name)?;
        if let Ok(array) = obj.cast::<PyUntypedArray>() {
            if array.ndim() != 2 {
                return Err(PyValueError::new_err(format!(
                    "{name}: expected 2D NumPy array of shape (N, 4), got {}D",
                    array.ndim()
                )));
            }
            let shape = array.shape();
            if shape[1] != 4 {
                return Err(PyValueError::new_err(format!(
                    "{name}: expected shape (N, 4), got ({}, {})",
                    shape[0], shape[1]
                )));
            }
            if has_dtype::<f64>(array) {
                return four_vectors_from_rows::<f64>(obj, cartesian);
            }
            if has_dtype::<f32>(array) {
                return four_vectors_from_rows::<f32>(obj, cartesian);
            }
        }

        let keys = four_vector_keys(cartesian);
        // Mapping of 1D arrays: {"pt": [...], "eta": [...], "phi": [...], "mass": [...]} (or Cartesian).
        if is_mapping(obj) {
            let [a, b, c, d] = keys.map(|k| mapping_get_any(obj, k, name));
            return four_vectors_from_columns([a?, b?, c?, d?], cartesian, name);
        }
        // Columnar attribute object: e.g. single-event Awkward 1D record array (events.Jet[0])
        // or SimpleNamespace(pt=[...], eta=[...], phi=[...], mass=[...]).
        if let [Some(a), Some(b), Some(c), Some(d)] = keys.map(|k| try_attr_any(obj, k)) {
            if a.cast::<PyString>().is_err() && a.try_iter().is_ok() {
                return four_vectors_from_columns([a, b, c, d], cartesian, name);
            }
        }
    }

    obj.try_iter()
        .map_err(|_| {
            PyTypeError::new_err(format!(
                "{name}: expected a sequence of 4-vectors, a 1D Awkward record array, a dict of 1D arrays, or an (N, 4) NumPy array"
            ))
        })?
        .enumerate()
        .map(|(idx, item)| extract_four_vector(&item?, cartesian, &format!("{name}[{idx}]")))
        .collect()
}

/// Extracts a Cartesian 3-vector `Vec3` from a `PyVec3` or 3-tuple `(x, y, z)`.
pub fn extract_vec3_cartesian(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec3> {
    if let Ok(v) = obj.cast::<PyVec3>() {
        return Ok(v.get().inner);
    }
    if let Ok((x, y, z)) = obj.extract() {
        return Ok(Vec3::new(x, y, z));
    }
    let components = extract_components(obj, 3, name, "Vec3 or 3-tuple (x, y, z)", "3 components")?;
    match components[..] {
        [x, y, z] => Ok(Vec3::new(x, y, z)),
        _ => Err(PyValueError::new_err(format!(
            "{name}: expected 3 components, got {}",
            components.len()
        ))),
    }
}

/// Extracts a MET 3-vector:
/// - `PyVec3`: always Cartesian `(x, y, z)`.
/// - `cartesian=false`: `(met_pt, met_phi)`, dict, or attribute object (e.g. `events.PuppiMET[0]`) with `pt`/`phi`.
/// - `cartesian=true`: `(met_x, met_y[, met_z])`, dict, or attribute object with `px`/`x`, `py`/`y`, optional `pz`/`z`.
pub fn extract_met(obj: &Bound<'_, PyAny>, cartesian: bool, name: &str) -> PyResult<Vec3> {
    if let Ok(v) = obj.cast::<PyVec3>() {
        return Ok(v.get().inner);
    }
    if !is_plain_sequence(obj) {
        let keys = if cartesian {
            MET_X_Y_KEYS
        } else {
            MET_PT_PHI_KEYS
        };
        if is_mapping(obj) {
            let [a, b] = keys.map(|k| mapping_get_f64(obj, k, name));
            let mut met = transverse_met(a?, b?, cartesian);
            if cartesian {
                met.z = mapping_get_f64(obj, MET_Z_KEYS, name).unwrap_or(0.0);
            }
            return Ok(met);
        }
        // Attribute-based objects: Awkward Record (events.PuppiMET[0], events.MET[0]), SimpleNamespace, etc.
        if let [Some(a), Some(b)] = keys.map(|k| try_attr_scalar_f64(obj, k)) {
            let mut met = transverse_met(a, b, cartesian);
            if cartesian {
                met.z = try_attr_scalar_f64(obj, MET_Z_KEYS).unwrap_or(0.0);
            }
            return Ok(met);
        }
    }
    let components = extract_components(
        obj,
        3,
        name,
        "Vec3, (met_pt, met_phi) tuple, Cartesian (x, y[, z]) tuple, dict, or object with pt/phi (or px/py) attributes",
        "2 or 3 MET components",
    )?;
    match components[..] {
        [a, b] => Ok(transverse_met(a, b, cartesian)),
        [x, y, z] if cartesian => Ok(Vec3::new(x, y, z)),
        _ => {
            let expected = if cartesian {
                "2 or 3 Cartesian MET components"
            } else {
                "2 cylindrical MET components (pt, phi)"
            };
            Err(PyValueError::new_err(format!(
                "{name}: expected {expected}, got {}",
                components.len()
            )))
        }
    }
}

/// Extracts optional per-jet b-tag flags from a Python sequence, 1D NumPy array,
/// or single-event Awkward 1D bool/int array.
pub fn extract_btag_flags(
    obj: Option<&Bound<'_, PyAny>>,
    expected_len: usize,
) -> PyResult<Vec<bool>> {
    let Some(btags) = obj else {
        return Ok(Vec::new());
    };
    reject_masked_numpy(btags, "jet_is_btag")?;
    let flags: Vec<bool> = match btags.cast::<PyUntypedArray>() {
        Ok(_) => extract_bool_1d(btags, "jet_is_btag")?.as_slice().to_vec(),
        Err(_) => btags
            .try_iter()
            .map_err(|_| PyTypeError::new_err("jet_is_btag: expected sequence of bools"))?
            .map(|item| item?.is_truthy())
            .collect::<PyResult<_>>()?,
    };
    if !flags.is_empty() && flags.len() != expected_len {
        return Err(PyValueError::new_err(format!(
            "jet_is_btag length ({}) does not match jets length ({expected_len})",
            flags.len()
        )));
    }
    Ok(flags)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    m.add("RjrValueError", rjr_value_error_type(py))?;
    m.add("UnknownIdError", unknown_id_error_type(py))?;
    m.add_class::<PyCharge>()?;
    m.add_class::<PyVec3>()?;
    m.add_class::<PyFourVector>()?;
    Ok(())
}
