use hep_rjr::{Charge, FourVector, RjrError, Vec3};
use numpy::{
    dtype, Element, PyArrayDescrMethods, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArray,
    PyUntypedArrayMethods,
};
use pyo3::basic::CompareOp;
use pyo3::exceptions::{PyIndexError, PyKeyError, PyOSError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBool, PyDict, PyIterator, PyString, PyTuple, PyType};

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
        let builtins = py.import("builtins").expect("import builtins");
        let type_fn = builtins.getattr("type").expect("builtins.type");
        let base_rjr = rjr_value_error_type(py).bind(py);
        let base_key = py.get_type::<PyKeyError>();
        let bases = PyTuple::new(py, [base_rjr.as_any(), base_key.as_any()]).expect("bases tuple");
        let ns = PyDict::new(py);
        ns.set_item("__module__", "hep_rjr._hep_rjr")
            .expect("set __module__");
        ns.set_item(
            "__doc__",
            "Raised when a frame, group, or jigsaw ID or name does not exist in the tree.",
        )
        .expect("set __doc__");
        // Use ValueError.__str__ (BaseException.__str__) rather than KeyError.__str__
        // so error messages are not wrapped in extra quotes.
        let base_str = py
            .get_type::<PyValueError>()
            .getattr("__str__")
            .expect("ValueError.__str__");
        ns.set_item("__str__", base_str).expect("set __str__");
        let cls = type_fn
            .call1(("UnknownIdError", bases, ns))
            .expect("create UnknownIdError");
        cls.cast_into::<PyType>()
            .expect("UnknownIdError is PyType")
            .unbind()
    })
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

/// Parses a JSON string into native Python `dict`/`list`/scalar objects using stdlib `json.loads`.
pub fn json_str_to_py(py: Python<'_>, json_str: &str) -> PyResult<Py<PyAny>> {
    let json_mod = py.import("json")?;
    let parsed = json_mod.call_method1("loads", (json_str,))?;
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
        let (signed_num, pos_den) = if den < 0 {
            let n = num
                .checked_neg()
                .ok_or_else(|| rjr_value_err("electric charge numerator overflow"))?;
            let d = den
                .checked_neg()
                .ok_or_else(|| rjr_value_err("electric charge denominator overflow"))?;
            (n, d)
        } else {
            (num, den)
        };
        let n32 = i32::try_from(signed_num).map_err(|_| {
            rjr_value_err(format!("charge numerator {signed_num} out of i32 range"))
        })?;
        let d32 = u32::try_from(pos_den)
            .map_err(|_| rjr_value_err(format!("charge denominator {pos_den} out of u32 range")))?;
        let inner = Charge::try_new(n32, d32).map_err(rjr_err_to_py)?;
        Ok(Self { inner })
    }

    #[staticmethod]
    fn from_int(value: i32) -> Self {
        Self {
            inner: Charge::from_int(value),
        }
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

    fn __add__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        if let Some(q) = try_extract_charge(other)? {
            return Ok(Py::new(
                py,
                Self {
                    inner: self.inner + q,
                },
            )?
            .into_any());
        }
        Ok(py.NotImplemented())
    }

    fn __radd__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.__add__(py, other)
    }

    fn __sub__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        if let Some(q) = try_extract_charge(other)? {
            return Ok(Py::new(
                py,
                Self {
                    inner: self.inner - q,
                },
            )?
            .into_any());
        }
        Ok(py.NotImplemented())
    }

    fn __rsub__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        if let Some(q) = try_extract_charge(other)? {
            return Ok(Py::new(
                py,
                Self {
                    inner: q - self.inner,
                },
            )?
            .into_any());
        }
        Ok(py.NotImplemented())
    }

    fn __richcmp__(
        &self,
        py: Python<'_>,
        other: &Bound<'_, PyAny>,
        op: CompareOp,
    ) -> PyResult<Py<PyAny>> {
        let Some(q) = try_extract_charge(other)? else {
            return Ok(py.NotImplemented());
        };
        let res = match op {
            CompareOp::Eq => self.inner == q,
            CompareOp::Ne => self.inner != q,
            CompareOp::Lt => self.inner < q,
            CompareOp::Le => self.inner <= q,
            CompareOp::Gt => self.inner > q,
            CompareOp::Ge => self.inner >= q,
        };
        Ok(res.into_pyobject(py)?.to_owned().into_any().unbind())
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

fn try_extract_charge(obj: &Bound<'_, PyAny>) -> PyResult<Option<Charge>> {
    if let Ok(c) = obj.extract::<PyRef<'_, PyCharge>>() {
        return Ok(Some(c.inner));
    }
    if obj.is_instance_of::<PyBool>() {
        return Ok(None);
    }
    if let Ok(i) = obj.extract::<i32>() {
        return Ok(Some(Charge::from_int(i)));
    }
    Ok(None)
}

/// Extracts a `Charge` from a Python `Charge` instance or integer (`int`).
pub fn extract_charge(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Charge> {
    if let Ok(c) = obj.extract::<PyRef<'_, PyCharge>>() {
        return Ok(c.inner);
    }
    if obj.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(format!(
            "{name}: expected int or Charge, got bool"
        )));
    }
    if let Ok(i) = obj.extract::<i32>() {
        return Ok(Charge::from_int(i));
    }
    Err(PyTypeError::new_err(format!(
        "{name}: expected int or Charge"
    )))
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
        Self {
            inner: Vec3::new(x, y, z),
        }
    }

    #[staticmethod]
    fn from_pt_phi(pt: f64, phi: f64) -> Self {
        Self {
            inner: Vec3::from_pt_phi(pt, phi),
        }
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
        Self {
            inner: self.inner.unit(),
        }
    }

    fn dot(&self, other: &Bound<'_, PyAny>) -> PyResult<f64> {
        let o = extract_vec3_cartesian(other, "other")?;
        Ok(self.inner.dot(o))
    }

    fn cross(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        let o = extract_vec3_cartesian(other, "other")?;
        Ok(Self {
            inner: self.inner.cross(o),
        })
    }

    fn angle(&self, other: &Bound<'_, PyAny>) -> PyResult<f64> {
        let o = extract_vec3_cartesian(other, "other")?;
        Ok(self.inner.angle(o))
    }

    fn delta_phi(&self, other: &Bound<'_, PyAny>) -> PyResult<f64> {
        let o = extract_vec3_cartesian(other, "other")?;
        Ok(self.inner.delta_phi(o))
    }

    #[allow(clippy::wrong_self_convention)]
    fn to_tuple(&self) -> (f64, f64, f64) {
        (self.inner.x, self.inner.y, self.inner.z)
    }

    fn __len__(&self) -> usize {
        3
    }

    fn __getitem__(&self, idx: isize) -> PyResult<f64> {
        let i = if idx < 0 { 3 + idx } else { idx };
        match i {
            0 => Ok(self.inner.x),
            1 => Ok(self.inner.y),
            2 => Ok(self.inner.z),
            _ => Err(PyIndexError::new_err(format!(
                "Vec3 index {idx} out of range"
            ))),
        }
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyIterator>> {
        PyTuple::new(py, [self.inner.x, self.inner.y, self.inner.z])?.try_iter()
    }

    fn __add__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        let o = extract_vec3_cartesian(other, "other")?;
        Ok(Self {
            inner: self.inner + o,
        })
    }

    fn __sub__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        let o = extract_vec3_cartesian(other, "other")?;
        Ok(Self {
            inner: self.inner - o,
        })
    }

    fn __neg__(&self) -> Self {
        Self { inner: -self.inner }
    }

    fn __mul__(&self, scale: f64) -> Self {
        Self {
            inner: self.inner.scale(scale),
        }
    }

    fn __rmul__(&self, scale: f64) -> Self {
        Self {
            inner: self.inner.scale(scale),
        }
    }

    fn __eq__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        if let Ok(o) = other.extract::<PyRef<'_, PyVec3>>() {
            return Ok((self.inner == o.inner)
                .into_pyobject(py)?
                .to_owned()
                .into_any()
                .unbind());
        }
        if let Ok((x, y, z)) = other.extract::<(f64, f64, f64)>() {
            return Ok((self.inner == Vec3::new(x, y, z))
                .into_pyobject(py)?
                .to_owned()
                .into_any()
                .unbind());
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
        Self {
            inner: FourVector::new(px, py, pz, e),
        }
    }

    #[staticmethod]
    fn from_pt_eta_phi_m(pt: f64, eta: f64, phi: f64, m: f64) -> Self {
        Self {
            inner: FourVector::from_pt_eta_phi_m(pt, eta, phi, m),
        }
    }

    #[staticmethod]
    fn from_pt_eta_phi_e(pt: f64, eta: f64, phi: f64, e: f64) -> Self {
        Self {
            inner: FourVector::from_pt_eta_phi_e(pt, eta, phi, e),
        }
    }

    #[staticmethod]
    fn from_vect_m(p: &Bound<'_, PyAny>, m: f64) -> PyResult<Self> {
        let v = extract_vec3_cartesian(p, "p")?;
        Ok(Self {
            inner: FourVector::from_vect_m(v, m),
        })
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
        let b = extract_vec3_cartesian(beta, "beta")?;
        Ok(Self {
            inner: self.inner.boost(b),
        })
    }

    fn dot(&self, other: &Bound<'_, PyAny>) -> PyResult<f64> {
        let o = extract_four_vector(other, true, "other")?;
        Ok(self.inner.dot(o))
    }

    #[allow(clippy::wrong_self_convention)]
    fn to_tuple(&self) -> (f64, f64, f64, f64) {
        (self.inner.px, self.inner.py, self.inner.pz, self.inner.e)
    }

    fn __len__(&self) -> usize {
        4
    }

    fn __getitem__(&self, idx: isize) -> PyResult<f64> {
        let i = if idx < 0 { 4 + idx } else { idx };
        match i {
            0 => Ok(self.inner.px),
            1 => Ok(self.inner.py),
            2 => Ok(self.inner.pz),
            3 => Ok(self.inner.e),
            _ => Err(PyIndexError::new_err(format!(
                "FourVector index {idx} out of range"
            ))),
        }
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyIterator>> {
        PyTuple::new(
            py,
            [self.inner.px, self.inner.py, self.inner.pz, self.inner.e],
        )?
        .try_iter()
    }

    fn __add__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        let o = extract_four_vector(other, true, "other")?;
        Ok(Self {
            inner: self.inner + o,
        })
    }

    fn __sub__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        let o = extract_four_vector(other, true, "other")?;
        Ok(Self {
            inner: self.inner - o,
        })
    }

    fn __neg__(&self) -> Self {
        Self { inner: -self.inner }
    }

    fn __mul__(&self, scale: f64) -> Self {
        Self {
            inner: FourVector::new(
                self.inner.px * scale,
                self.inner.py * scale,
                self.inner.pz * scale,
                self.inner.e * scale,
            ),
        }
    }

    fn __rmul__(&self, scale: f64) -> Self {
        self.__mul__(scale)
    }

    fn __eq__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        if let Ok(o) = other.extract::<PyRef<'_, PyFourVector>>() {
            return Ok((self.inner == o.inner)
                .into_pyobject(py)?
                .to_owned()
                .into_any()
                .unbind());
        }
        if let Ok((px, py_c, pz, e)) = other.extract::<(f64, f64, f64, f64)>() {
            return Ok((self.inner == FourVector::new(px, py_c, pz, e))
                .into_pyobject(py)?
                .to_owned()
                .into_any()
                .unbind());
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

/// A 1D NumPy buffer borrowed zero-copy when C-contiguous, or copied when strided.
pub enum Slice1<'py, T: Element> {
    Borrowed(PyReadonlyArray1<'py, T>),
    Owned(Vec<T>),
}

impl<'py, T: Element + Copy> Slice1<'py, T> {
    pub fn from_readonly(arr: PyReadonlyArray1<'py, T>) -> Self {
        if arr.as_slice().is_ok() {
            Self::Borrowed(arr)
        } else {
            Self::Owned(arr.as_array().iter().copied().collect())
        }
    }

    #[inline]
    pub fn as_slice(&self) -> &[T] {
        match self {
            Self::Borrowed(arr) => arr.as_slice().expect("verified contiguous"),
            Self::Owned(vec) => vec.as_slice(),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.as_slice().len()
    }
}

/// Validated non-negative, monotonically non-decreasing jagged offsets.
pub enum Offsets<'py> {
    Borrowed(PyReadonlyArray1<'py, usize>),
    Owned(Vec<usize>),
}

impl<'py> Offsets<'py> {
    #[inline]
    pub fn as_slice(&self) -> &[usize] {
        match self {
            Self::Borrowed(arr) => arr.as_slice().expect("verified contiguous"),
            Self::Owned(vec) => vec.as_slice(),
        }
    }

    #[inline]
    pub fn events(&self) -> usize {
        self.as_slice().len().saturating_sub(1)
    }
}

fn check_monotonic_usize(slice: &[usize], name: &str) -> PyResult<()> {
    if slice.is_empty() {
        return Err(PyValueError::new_err(format!(
            "{name}: offsets array must have at least 1 entry"
        )));
    }
    for (event, pair) in slice.windows(2).enumerate() {
        if pair[0] > pair[1] {
            return Err(PyValueError::new_err(format!(
                "{name}: non-monotonic offsets at event {event}: start {} > end {}",
                pair[0], pair[1]
            )));
        }
    }
    Ok(())
}

fn convert_int_offsets<I: Copy + PartialOrd + TryInto<usize> + std::fmt::Display>(
    iter: impl ExactSizeIterator<Item = I>,
    name: &str,
) -> PyResult<Vec<usize>> {
    if iter.len() == 0 {
        return Err(PyValueError::new_err(format!(
            "{name}: offsets array must have at least 1 entry"
        )));
    }
    let mut out = Vec::with_capacity(iter.len());
    let mut prev = 0usize;
    for (idx, val) in iter.enumerate() {
        let u = val.try_into().map_err(|_| {
            PyValueError::new_err(format!(
                "{name}: offset at position {idx} ({val}) is negative or out of range"
            ))
        })?;
        if idx > 0 && u < prev {
            return Err(PyValueError::new_err(format!(
                "{name}: non-monotonic offsets at event {}: start {prev} > end {u}",
                idx - 1
            )));
        }
        prev = u;
        out.push(u);
    }
    Ok(out)
}

/// Rejects a `numpy.ma.MaskedArray` if it contains any masked entries.
/// Fast-paths exact `numpy.ndarray` instances in O(1) without Python calls.
pub fn reject_masked_numpy(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<()> {
    if obj.is_exact_instance_of::<PyUntypedArray>() {
        return Ok(());
    }
    let py = obj.py();
    let sys = py.import("sys")?;
    let modules = sys.getattr("modules")?;
    if let Ok(ma_mod) = modules.get_item("numpy.ma") {
        let is_masked = ma_mod.call_method1("isMaskedArray", (obj,))?.is_truthy()?;
        if is_masked {
            let mask = ma_mod.call_method1("getmaskarray", (obj,))?;
            let np_mod = py.import("numpy")?;
            let any_masked = np_mod.call_method1("any", (mask,))?.is_truthy()?;
            if any_masked {
                return Err(rjr_value_err(format!(
                    "{name}: masked NumPy arrays containing masked entries are not supported"
                )));
            }
        }
    }
    Ok(())
}

/// Returns `true` if `obj` is a `dict` or any `collections.abc.Mapping`.
pub fn is_mapping(obj: &Bound<'_, PyAny>) -> PyResult<bool> {
    if obj.cast::<PyDict>().is_ok() {
        return Ok(true);
    }
    let abc = obj.py().import("collections.abc")?;
    let mapping_cls = abc.getattr("Mapping")?;
    obj.is_instance(&mapping_cls)
}

/// Iterates `(key, value)` pairs from any `dict` or `collections.abc.Mapping`.
pub fn iter_mapping_items<'py>(
    obj: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<Vec<(Bound<'py, PyAny>, Bound<'py, PyAny>)>> {
    if let Ok(dict) = obj.cast::<PyDict>() {
        return Ok(dict.iter().collect());
    }
    if !is_mapping(obj)? {
        return Err(PyTypeError::new_err(format!(
            "{name}: expected a Mapping (e.g. dict)"
        )));
    }
    let items = obj.call_method0("items")?;
    let mut out = Vec::new();
    for pair in items.try_iter()? {
        let pair = pair?;
        let (k, v): (Bound<'py, PyAny>, Bound<'py, PyAny>) = pair.extract()?;
        out.push((k, v));
    }
    Ok(out)
}

/// Extracts and validates a 1D integer NumPy array of jagged offsets (`i64`, `i32`, `u64`, `u32`,
/// `usize`, `isize`). Borrows zero-copy when contiguous `usize`.
pub fn extract_offsets<'py>(obj: &Bound<'py, PyAny>, name: &str) -> PyResult<Offsets<'py>> {
    let py = obj.py();
    reject_masked_numpy(obj, name)?;
    let untyped = obj
        .cast::<PyUntypedArray>()
        .map_err(|_| PyTypeError::new_err(format!("{name}: expected a 1D integer NumPy array")))?;
    if untyped.ndim() != 1 {
        return Err(PyValueError::new_err(format!(
            "{name}: expected 1D offsets array, got {}D",
            untyped.ndim()
        )));
    }
    let dt = untyped.dtype();
    if dt.is_equiv_to(&dtype::<i64>(py)) {
        let arr = obj.extract::<PyReadonlyArray1<'py, i64>>()?;
        let out = if let Ok(s) = arr.as_slice() {
            convert_int_offsets(s.iter().copied(), name)?
        } else {
            convert_int_offsets(arr.as_array().iter().copied(), name)?
        };
        Ok(Offsets::Owned(out))
    } else if dt.is_equiv_to(&dtype::<i32>(py)) {
        let arr = obj.extract::<PyReadonlyArray1<'py, i32>>()?;
        let out = if let Ok(s) = arr.as_slice() {
            convert_int_offsets(s.iter().copied(), name)?
        } else {
            convert_int_offsets(arr.as_array().iter().copied(), name)?
        };
        Ok(Offsets::Owned(out))
    } else if dt.is_equiv_to(&dtype::<usize>(py)) {
        let arr = obj.extract::<PyReadonlyArray1<'py, usize>>()?;
        if let Ok(s) = arr.as_slice() {
            check_monotonic_usize(s, name)?;
            Ok(Offsets::Borrowed(arr))
        } else {
            let out: Vec<usize> = arr.as_array().iter().copied().collect();
            check_monotonic_usize(&out, name)?;
            Ok(Offsets::Owned(out))
        }
    } else if dt.is_equiv_to(&dtype::<u64>(py)) {
        let arr = obj.extract::<PyReadonlyArray1<'py, u64>>()?;
        let out = if let Ok(s) = arr.as_slice() {
            convert_int_offsets(s.iter().copied(), name)?
        } else {
            convert_int_offsets(arr.as_array().iter().copied(), name)?
        };
        Ok(Offsets::Owned(out))
    } else if dt.is_equiv_to(&dtype::<u32>(py)) {
        let arr = obj.extract::<PyReadonlyArray1<'py, u32>>()?;
        let out = if let Ok(s) = arr.as_slice() {
            convert_int_offsets(s.iter().copied(), name)?
        } else {
            convert_int_offsets(arr.as_array().iter().copied(), name)?
        };
        Ok(Offsets::Owned(out))
    } else if dt.is_equiv_to(&dtype::<isize>(py)) {
        let arr = obj.extract::<PyReadonlyArray1<'py, isize>>()?;
        let out = if let Ok(s) = arr.as_slice() {
            convert_int_offsets(s.iter().copied(), name)?
        } else {
            convert_int_offsets(arr.as_array().iter().copied(), name)?
        };
        Ok(Offsets::Owned(out))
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

impl<'a> FloatSlice<'a> {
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
        let py = obj.py();
        reject_masked_numpy(obj, name)?;
        let untyped = obj.cast::<PyUntypedArray>().map_err(|_| {
            PyTypeError::new_err(format!("{name}: expected a 1D numeric NumPy array"))
        })?;
        if untyped.ndim() != 1 {
            return Err(PyValueError::new_err(format!(
                "{name}: expected 1D array, got {}D",
                untyped.ndim()
            )));
        }
        let dt = untyped.dtype();
        if dt.is_equiv_to(&dtype::<f64>(py)) {
            Ok(Self::F64(Slice1::from_readonly(
                obj.extract::<PyReadonlyArray1<'py, f64>>()?,
            )))
        } else if dt.is_equiv_to(&dtype::<f32>(py)) {
            Ok(Self::F32(Slice1::from_readonly(
                obj.extract::<PyReadonlyArray1<'py, f32>>()?,
            )))
        } else if dt.is_equiv_to(&dtype::<i64>(py)) {
            let a = obj.extract::<PyReadonlyArray1<'py, i64>>()?;
            Ok(Self::F64(Slice1::Owned(
                a.as_array().iter().map(|&v| v as f64).collect(),
            )))
        } else if dt.is_equiv_to(&dtype::<i32>(py)) {
            let a = obj.extract::<PyReadonlyArray1<'py, i32>>()?;
            Ok(Self::F64(Slice1::Owned(
                a.as_array().iter().map(|&v| v as f64).collect(),
            )))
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
    let py = obj.py();
    reject_masked_numpy(obj, name)?;
    let untyped = obj
        .cast::<PyUntypedArray>()
        .map_err(|_| PyTypeError::new_err(format!("{name}: expected a 1D boolean NumPy array")))?;
    if untyped.ndim() != 1 {
        return Err(PyValueError::new_err(format!(
            "{name}: expected 1D array, got {}D",
            untyped.ndim()
        )));
    }
    let dt = untyped.dtype();
    if dt.is_equiv_to(&dtype::<bool>(py)) {
        Ok(Slice1::from_readonly(
            obj.extract::<PyReadonlyArray1<'py, bool>>()?,
        ))
    } else if dt.is_equiv_to(&dtype::<u8>(py)) {
        let a = obj.extract::<PyReadonlyArray1<'py, u8>>()?;
        Ok(Slice1::Owned(
            a.as_array().iter().map(|&v| v != 0).collect(),
        ))
    } else if dt.is_equiv_to(&dtype::<i8>(py)) {
        let a = obj.extract::<PyReadonlyArray1<'py, i8>>()?;
        Ok(Slice1::Owned(
            a.as_array().iter().map(|&v| v != 0).collect(),
        ))
    } else if dt.is_equiv_to(&dtype::<i16>(py)) {
        let a = obj.extract::<PyReadonlyArray1<'py, i16>>()?;
        Ok(Slice1::Owned(
            a.as_array().iter().map(|&v| v != 0).collect(),
        ))
    } else if dt.is_equiv_to(&dtype::<i32>(py)) {
        let a = obj.extract::<PyReadonlyArray1<'py, i32>>()?;
        Ok(Slice1::Owned(
            a.as_array().iter().map(|&v| v != 0).collect(),
        ))
    } else if dt.is_equiv_to(&dtype::<i64>(py)) {
        let a = obj.extract::<PyReadonlyArray1<'py, i64>>()?;
        Ok(Slice1::Owned(
            a.as_array().iter().map(|&v| v != 0).collect(),
        ))
    } else if dt.is_equiv_to(&dtype::<u16>(py)) {
        let a = obj.extract::<PyReadonlyArray1<'py, u16>>()?;
        Ok(Slice1::Owned(
            a.as_array().iter().map(|&v| v != 0).collect(),
        ))
    } else if dt.is_equiv_to(&dtype::<u32>(py)) {
        let a = obj.extract::<PyReadonlyArray1<'py, u32>>()?;
        Ok(Slice1::Owned(
            a.as_array().iter().map(|&v| v != 0).collect(),
        ))
    } else if dt.is_equiv_to(&dtype::<u64>(py)) {
        let a = obj.extract::<PyReadonlyArray1<'py, u64>>()?;
        Ok(Slice1::Owned(
            a.as_array().iter().map(|&v| v != 0).collect(),
        ))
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

// ============================================================================
// Single-event / Engine Python object extractors
// ============================================================================

const CYL_PT_KEYS: &[&str] = &["pt", "PT", "pT"];
const CYL_ETA_KEYS: &[&str] = &["eta", "Eta"];
const CYL_PHI_KEYS: &[&str] = &["phi", "Phi"];
const CYL_M_KEYS: &[&str] = &["mass", "m", "M"];

const CART_PX_KEYS: &[&str] = &["px", "Px", "x"];
const CART_PY_KEYS: &[&str] = &["py", "Py", "y"];
const CART_PZ_KEYS: &[&str] = &["pz", "Pz", "z"];
const CART_E_KEYS: &[&str] = &["e", "E", "energy", "t"];

const MET_PT_KEYS: &[&str] = &["pt", "PT", "pT", "MET", "met_pt"];
const MET_PHI_KEYS: &[&str] = &["phi", "Phi", "MET_phi", "met_phi"];
const MET_X_KEYS: &[&str] = &["x", "px", "Px", "met_x"];
const MET_Y_KEYS: &[&str] = &["y", "py", "Py", "met_y"];
const MET_Z_KEYS: &[&str] = &["z", "pz", "Pz", "met_z"];

fn is_awkward_object(obj: &Bound<'_, PyAny>) -> bool {
    let py = obj.py();
    let Ok(sys) = py.import("sys") else {
        return false;
    };
    let Ok(modules) = sys.getattr("modules") else {
        return false;
    };
    let Ok(ak) = modules.get_item("awkward") else {
        return false;
    };
    let Ok(ak_array) = ak.getattr("Array") else {
        return false;
    };
    obj.is_instance(&ak_array).unwrap_or(false)
}

fn try_attr_scalar_f64(obj: &Bound<'_, PyAny>, keys: &[&str]) -> Option<f64> {
    for &k in keys {
        if let Ok(val) = obj.getattr(k) {
            if let Ok(arr) = val.cast::<PyUntypedArray>() {
                if arr.ndim() > 0 {
                    continue;
                }
            }
            if is_awkward_object(&val) {
                continue;
            }
            if let Ok(x) = val.extract::<f64>() {
                return Some(x);
            }
        }
    }
    None
}

fn try_attr_any<'py>(obj: &Bound<'py, PyAny>, keys: &[&str]) -> Option<Bound<'py, PyAny>> {
    for &k in keys {
        if let Ok(val) = obj.getattr(k) {
            return Some(val);
        }
    }
    None
}

fn mapping_get_item_any<'py>(
    mapping: &Bound<'py, PyAny>,
    keys: &[&str],
    context: &str,
) -> PyResult<Bound<'py, PyAny>> {
    if let Ok(dict) = mapping.cast::<PyDict>() {
        for &k in keys {
            if let Some(v) = dict.get_item(k)? {
                return Ok(v);
            }
        }
    } else {
        for &k in keys {
            if let Ok(v) = mapping.get_item(k) {
                return Ok(v);
            }
        }
    }
    Err(PyValueError::new_err(format!(
        "{context}: mapping missing expected key (one of {keys:?})"
    )))
}

fn mapping_get_f64(mapping: &Bound<'_, PyAny>, keys: &[&str], context: &str) -> PyResult<f64> {
    mapping_get_item_any(mapping, keys, context)?.extract::<f64>()
}

fn extract_1d_f64_vec(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<f64>> {
    if obj.cast::<PyUntypedArray>().is_ok() {
        let fi = FloatInput::extract(obj, name)?;
        let fs = fi.as_float_slice();
        return Ok((0..fi.len()).map(|i| fs.get(i)).collect());
    }
    if obj.cast::<PyString>().is_ok() {
        return Err(PyTypeError::new_err(format!(
            "{name}: expected 1D sequence of floats, got str"
        )));
    }
    let mut out = Vec::new();
    for item in obj
        .try_iter()
        .map_err(|_| PyTypeError::new_err(format!("{name}: expected 1D sequence of floats")))?
    {
        out.push(item?.extract::<f64>()?);
    }
    Ok(out)
}

fn build_four_vectors_from_cols(
    c0: Vec<f64>,
    c1: Vec<f64>,
    c2: Vec<f64>,
    c3: Vec<f64>,
    cartesian: bool,
    name: &str,
) -> PyResult<Vec<FourVector>> {
    let n = c0.len();
    if c1.len() != n || c2.len() != n || c3.len() != n {
        return Err(PyValueError::new_err(format!(
            "{name}: component lengths mismatch ({n}, {}, {}, {})",
            c1.len(),
            c2.len(),
            c3.len()
        )));
    }
    let mut out = Vec::with_capacity(n);
    if cartesian {
        for i in 0..n {
            out.push(FourVector::new(c0[i], c1[i], c2[i], c3[i]));
        }
    } else {
        for i in 0..n {
            out.push(FourVector::from_pt_eta_phi_m(c0[i], c1[i], c2[i], c3[i]));
        }
    }
    Ok(out)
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
    if let Ok(fv) = obj.extract::<PyRef<'_, PyFourVector>>() {
        return Ok(fv.inner);
    }
    if is_mapping(obj)? {
        if cartesian {
            let px = mapping_get_f64(obj, CART_PX_KEYS, name)?;
            let py_c = mapping_get_f64(obj, CART_PY_KEYS, name)?;
            let pz = mapping_get_f64(obj, CART_PZ_KEYS, name)?;
            let e = mapping_get_f64(obj, CART_E_KEYS, name)?;
            return Ok(FourVector::new(px, py_c, pz, e));
        } else {
            let pt = mapping_get_f64(obj, CYL_PT_KEYS, name)?;
            let eta = mapping_get_f64(obj, CYL_ETA_KEYS, name)?;
            let phi = mapping_get_f64(obj, CYL_PHI_KEYS, name)?;
            let m = mapping_get_f64(obj, CYL_M_KEYS, name)?;
            return Ok(FourVector::from_pt_eta_phi_m(pt, eta, phi, m));
        }
    }
    // Attribute-based objects: Awkward Record (events.Jet[0][i]), vector, dataclass, SimpleNamespace.
    if cartesian {
        if let (Some(px), Some(py_c), Some(pz), Some(e)) = (
            try_attr_scalar_f64(obj, CART_PX_KEYS),
            try_attr_scalar_f64(obj, CART_PY_KEYS),
            try_attr_scalar_f64(obj, CART_PZ_KEYS),
            try_attr_scalar_f64(obj, CART_E_KEYS),
        ) {
            return Ok(FourVector::new(px, py_c, pz, e));
        }
    } else if let (Some(pt), Some(eta), Some(phi), Some(m)) = (
        try_attr_scalar_f64(obj, CYL_PT_KEYS),
        try_attr_scalar_f64(obj, CYL_ETA_KEYS),
        try_attr_scalar_f64(obj, CYL_PHI_KEYS),
        try_attr_scalar_f64(obj, CYL_M_KEYS),
    ) {
        return Ok(FourVector::from_pt_eta_phi_m(pt, eta, phi, m));
    }
    if let Ok((a, b, c, d)) = obj.extract::<(f64, f64, f64, f64)>() {
        return Ok(if cartesian {
            FourVector::new(a, b, c, d)
        } else {
            FourVector::from_pt_eta_phi_m(a, b, c, d)
        });
    }
    // Generic 4-element iterable fallback (e.g. 1D NumPy row or list of 4 numbers).
    let mut vals = Vec::with_capacity(4);
    for item in obj.try_iter().map_err(|_| {
        PyTypeError::new_err(format!(
            "{name}: expected FourVector, 4-tuple of floats, dict, or object with pt/eta/phi/mass (or px/py/pz/e) attributes"
        ))
    })? {
        vals.push(item?.extract::<f64>()?);
        if vals.len() > 4 {
            return Err(PyValueError::new_err(format!(
                "{name}: expected exactly 4 components, got more"
            )));
        }
    }
    if vals.len() != 4 {
        return Err(PyValueError::new_err(format!(
            "{name}: expected exactly 4 components, got {}",
            vals.len()
        )));
    }
    Ok(if cartesian {
        FourVector::new(vals[0], vals[1], vals[2], vals[3])
    } else {
        FourVector::from_pt_eta_phi_m(vals[0], vals[1], vals[2], vals[3])
    })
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
    let py = obj.py();
    reject_masked_numpy(obj, name)?;
    if let Ok(untyped) = obj.cast::<PyUntypedArray>() {
        if untyped.ndim() != 2 {
            return Err(PyValueError::new_err(format!(
                "{name}: expected 2D NumPy array of shape (N, 4), got {}D",
                untyped.ndim()
            )));
        }
        let shape = untyped.shape();
        if shape[1] != 4 {
            return Err(PyValueError::new_err(format!(
                "{name}: expected shape (N, 4), got ({}, {})",
                shape[0], shape[1]
            )));
        }
        let dt = untyped.dtype();
        let n = shape[0];
        let mut out = Vec::with_capacity(n);
        if dt.is_equiv_to(&dtype::<f64>(py)) {
            let arr = obj.extract::<PyReadonlyArray2<'_, f64>>()?;
            let view = arr.as_array();
            for i in 0..n {
                let (a, b, c, d) = (view[[i, 0]], view[[i, 1]], view[[i, 2]], view[[i, 3]]);
                out.push(if cartesian {
                    FourVector::new(a, b, c, d)
                } else {
                    FourVector::from_pt_eta_phi_m(a, b, c, d)
                });
            }
            return Ok(out);
        } else if dt.is_equiv_to(&dtype::<f32>(py)) {
            let arr = obj.extract::<PyReadonlyArray2<'_, f32>>()?;
            let view = arr.as_array();
            for i in 0..n {
                let (a, b, c, d) = (
                    view[[i, 0]] as f64,
                    view[[i, 1]] as f64,
                    view[[i, 2]] as f64,
                    view[[i, 3]] as f64,
                );
                out.push(if cartesian {
                    FourVector::new(a, b, c, d)
                } else {
                    FourVector::from_pt_eta_phi_m(a, b, c, d)
                });
            }
            return Ok(out);
        }
    }

    // Mapping of 1D arrays: {"pt": [...], "eta": [...], "phi": [...], "mass": [...]} (or Cartesian).
    if is_mapping(obj)? {
        let (k0, k1, k2, k3) = if cartesian {
            (CART_PX_KEYS, CART_PY_KEYS, CART_PZ_KEYS, CART_E_KEYS)
        } else {
            (CYL_PT_KEYS, CYL_ETA_KEYS, CYL_PHI_KEYS, CYL_M_KEYS)
        };
        let a0 = mapping_get_item_any(obj, k0, name)?;
        let a1 = mapping_get_item_any(obj, k1, name)?;
        let a2 = mapping_get_item_any(obj, k2, name)?;
        let a3 = mapping_get_item_any(obj, k3, name)?;
        return build_four_vectors_from_cols(
            extract_1d_f64_vec(&a0, &format!("{name}.{}", k0[0]))?,
            extract_1d_f64_vec(&a1, &format!("{name}.{}", k1[0]))?,
            extract_1d_f64_vec(&a2, &format!("{name}.{}", k2[0]))?,
            extract_1d_f64_vec(&a3, &format!("{name}.{}", k3[0]))?,
            cartesian,
            name,
        );
    }

    // Columnar attribute object: e.g. single-event Awkward 1D record array (events.Jet[0])
    // or SimpleNamespace(pt=[...], eta=[...], phi=[...], mass=[...]).
    let (k0, k1, k2, k3) = if cartesian {
        (CART_PX_KEYS, CART_PY_KEYS, CART_PZ_KEYS, CART_E_KEYS)
    } else {
        (CYL_PT_KEYS, CYL_ETA_KEYS, CYL_PHI_KEYS, CYL_M_KEYS)
    };
    if let (Some(a0), Some(a1), Some(a2), Some(a3)) = (
        try_attr_any(obj, k0),
        try_attr_any(obj, k1),
        try_attr_any(obj, k2),
        try_attr_any(obj, k3),
    ) {
        if a0.cast::<PyString>().is_err() && a0.try_iter().is_ok() {
            return build_four_vectors_from_cols(
                extract_1d_f64_vec(&a0, &format!("{name}.{}", k0[0]))?,
                extract_1d_f64_vec(&a1, &format!("{name}.{}", k1[0]))?,
                extract_1d_f64_vec(&a2, &format!("{name}.{}", k2[0]))?,
                extract_1d_f64_vec(&a3, &format!("{name}.{}", k3[0]))?,
                cartesian,
                name,
            );
        }
    }

    let mut out = Vec::new();
    for (idx, item) in obj
        .try_iter()
        .map_err(|_| {
            PyTypeError::new_err(format!(
                "{name}: expected a sequence of 4-vectors, a 1D Awkward record array, a dict of 1D arrays, or an (N, 4) NumPy array"
            ))
        })?
        .enumerate()
    {
        let item = item?;
        let fv = extract_four_vector(&item, cartesian, &format!("{name}[{idx}]"))?;
        out.push(fv);
    }
    Ok(out)
}

/// Extracts a Cartesian 3-vector `Vec3` from a `PyVec3` or 3-tuple `(x, y, z)`.
pub fn extract_vec3_cartesian(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec3> {
    if let Ok(v) = obj.extract::<PyRef<'_, PyVec3>>() {
        return Ok(v.inner);
    }
    if let Ok((x, y, z)) = obj.extract::<(f64, f64, f64)>() {
        return Ok(Vec3::new(x, y, z));
    }
    let mut vals = Vec::with_capacity(3);
    for item in obj
        .try_iter()
        .map_err(|_| PyTypeError::new_err(format!("{name}: expected Vec3 or 3-tuple (x, y, z)")))?
    {
        vals.push(item?.extract::<f64>()?);
        if vals.len() > 3 {
            return Err(PyValueError::new_err(format!(
                "{name}: expected 3 components, got more"
            )));
        }
    }
    if vals.len() != 3 {
        return Err(PyValueError::new_err(format!(
            "{name}: expected 3 components, got {}",
            vals.len()
        )));
    }
    Ok(Vec3::new(vals[0], vals[1], vals[2]))
}

/// Extracts a MET 3-vector:
/// - `PyVec3`: always Cartesian `(x, y, z)`.
/// - `cartesian=false`: `(met_pt, met_phi)`, dict, or attribute object (e.g. `events.PuppiMET[0]`) with `pt`/`phi`.
/// - `cartesian=true`: `(met_x, met_y[, met_z])`, dict, or attribute object with `px`/`x`, `py`/`y`, optional `pz`/`z`.
pub fn extract_met(obj: &Bound<'_, PyAny>, cartesian: bool, name: &str) -> PyResult<Vec3> {
    if let Ok(v) = obj.extract::<PyRef<'_, PyVec3>>() {
        return Ok(v.inner);
    }
    if is_mapping(obj)? {
        if cartesian {
            let x = mapping_get_f64(obj, MET_X_KEYS, name)?;
            let y = mapping_get_f64(obj, MET_Y_KEYS, name)?;
            let z = mapping_get_f64(obj, MET_Z_KEYS, name).unwrap_or(0.0);
            return Ok(Vec3::new(x, y, z));
        } else {
            let pt = mapping_get_f64(obj, MET_PT_KEYS, name)?;
            let phi = mapping_get_f64(obj, MET_PHI_KEYS, name)?;
            return Ok(Vec3::from_pt_phi(pt, phi));
        }
    }
    // Attribute-based objects: Awkward Record (events.PuppiMET[0], events.MET[0]), SimpleNamespace, etc.
    if cartesian {
        if let (Some(x), Some(y)) = (
            try_attr_scalar_f64(obj, MET_X_KEYS),
            try_attr_scalar_f64(obj, MET_Y_KEYS),
        ) {
            let z = try_attr_scalar_f64(obj, MET_Z_KEYS).unwrap_or(0.0);
            return Ok(Vec3::new(x, y, z));
        }
    } else if let (Some(pt), Some(phi)) = (
        try_attr_scalar_f64(obj, MET_PT_KEYS),
        try_attr_scalar_f64(obj, MET_PHI_KEYS),
    ) {
        return Ok(Vec3::from_pt_phi(pt, phi));
    }
    if cartesian {
        if let Ok((x, y, z)) = obj.extract::<(f64, f64, f64)>() {
            return Ok(Vec3::new(x, y, z));
        }
        if let Ok((x, y)) = obj.extract::<(f64, f64)>() {
            return Ok(Vec3::new(x, y, 0.0));
        }
    } else if let Ok((pt, phi)) = obj.extract::<(f64, f64)>() {
        return Ok(Vec3::from_pt_phi(pt, phi));
    }
    let mut vals = Vec::with_capacity(3);
    for item in obj.try_iter().map_err(|_| {
        PyTypeError::new_err(format!(
            "{name}: expected Vec3, (met_pt, met_phi) tuple, Cartesian (x, y[, z]) tuple, dict, or object with pt/phi (or px/py) attributes"
        ))
    })? {
        vals.push(item?.extract::<f64>()?);
        if vals.len() > 3 {
            return Err(PyValueError::new_err(format!(
                "{name}: expected 2 or 3 MET components, got more"
            )));
        }
    }
    if cartesian {
        match vals.len() {
            2 => Ok(Vec3::new(vals[0], vals[1], 0.0)),
            3 => Ok(Vec3::new(vals[0], vals[1], vals[2])),
            n => Err(PyValueError::new_err(format!(
                "{name}: expected 2 or 3 Cartesian MET components, got {n}"
            ))),
        }
    } else {
        match vals.len() {
            2 => Ok(Vec3::from_pt_phi(vals[0], vals[1])),
            n => Err(PyValueError::new_err(format!(
                "{name}: expected 2 cylindrical MET components (pt, phi), got {n}"
            ))),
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
    let out: Vec<bool> = if let Ok(untyped) = btags.cast::<PyUntypedArray>() {
        if untyped.ndim() == 1 && untyped.shape()[0] == 0 {
            Vec::new()
        } else {
            extract_bool_1d(btags, "jet_is_btag")?.as_slice().to_vec()
        }
    } else {
        let mut v = Vec::with_capacity(expected_len);
        for item in btags
            .try_iter()
            .map_err(|_| PyTypeError::new_err("jet_is_btag: expected sequence of bools"))?
        {
            v.push(item?.is_truthy()?);
        }
        v
    };
    if !out.is_empty() && out.len() != expected_len {
        return Err(PyValueError::new_err(format!(
            "jet_is_btag length ({}) does not match jets length ({expected_len})",
            out.len()
        )));
    }
    Ok(out)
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
