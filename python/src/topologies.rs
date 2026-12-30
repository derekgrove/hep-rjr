use hep_rjr::engine::{FrameId, GroupId, JetsLepsIsrHandles, JigsawId, LepsIsrHandles};
use hep_rjr::topologies::{
    DiTopDileptonicHandles, DiTopSemileptonicHandles, GluinoPairHandles, HiggsToTauTauHandles,
    PairProductionHandles,
};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use pyo3::IntoPyObjectExt;

/// A handle that Python sees as an integer index, or `None` if the topology does not have it.
trait HandleId {
    type Index;
    fn index(self) -> Self::Index;
}

impl HandleId for FrameId {
    type Index = usize;
    fn index(self) -> usize {
        self.0
    }
}

impl HandleId for GroupId {
    type Index = usize;
    fn index(self) -> usize {
        self.0
    }
}

impl HandleId for JigsawId {
    type Index = usize;
    fn index(self) -> usize {
        self.0
    }
}

impl HandleId for Option<FrameId> {
    type Index = Option<usize>;
    fn index(self) -> Option<usize> {
        self.map(|f| f.0)
    }
}

macro_rules! impl_handles_class {
    (
        $(#[$doc:meta])*
        $py_ty:ident,
        $py_name:literal,
        $rust_ty:ty,
        fields: [ $( $field:ident ),+ $(,)? ]
    ) => {
        $(#[$doc])*
        #[pyclass(module = "hep_rjr._hep_rjr", name = $py_name, frozen)]
        #[derive(Debug, Clone, PartialEq, Eq)]
        pub struct $py_ty {
            inner: $rust_ty,
        }

        impl From<$rust_ty> for $py_ty {
            #[inline]
            fn from(inner: $rust_ty) -> Self {
                Self { inner }
            }
        }

        #[pymethods]
        impl $py_ty {
            $(
                #[getter]
                fn $field(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
                    self.inner.$field.index().into_py_any(py)
                }
            )+

            fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
                let d = PyDict::new(py);
                $(
                    d.set_item(stringify!($field), self.inner.$field.index())?;
                )+
                Ok(d)
            }

            fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
                other.cast::<Self>().is_ok_and(|o| self == o.get())
            }

            fn __repr__(&self) -> String {
                let fields = [$(
                    format!("{}={:?}", stringify!($field), self.inner.$field.index())
                ),+];
                format!("{}({})", $py_name, fields.join(", "))
            }
        }
    };
}

impl_handles_class!(
    PyJetsLepsIsrHandles,
    "JetsLepsIsrHandles",
    JetsLepsIsrHandles,
    fields: [
        lab, cm, s, isr, x2a, x2b, s_ja, s_jb, s_la, s_lb, ja, jb, la, lb, x1a, x1b,
        inv, comb_j, comb_l, inv_m, inv_eta, inv_split, comb_split_isr, comb_split_j, comb_split_l,
    ]
);

impl_handles_class!(
    PyLepsIsrHandles,
    "LepsIsrHandles",
    LepsIsrHandles,
    fields: [
        lab, cm, s, isr, x2a, x2b, s_la, s_lb, la, lb, x1a, x1b,
        inv, comb_l, inv_m, inv_eta, inv_split, comb_split_l,
    ]
);

impl_handles_class!(
    PyPairProductionHandles,
    "PairProductionHandles",
    PairProductionHandles,
    fields: [lab, x, xa, xb, va, vb, ia, ib, inv, inv_m, inv_eta, inv_split]
);

impl_handles_class!(
    PyDiTopDileptonicHandles,
    "DiTopDileptonicHandles",
    DiTopDileptonicHandles,
    fields: [
        lab, tt, ta, tb, ba, bb, wa, wb, la, lb, nua, nub,
        b_comb, l_comb, inv, comb_l, comb_b, inv_m, inv_eta, inv_split,
    ]
);

impl_handles_class!(
    PyDiTopSemileptonicHandles,
    "DiTopSemileptonicHandles",
    DiTopSemileptonicHandles,
    fields: [
        lab, tt, t_had, t_lep, b_had, b_lep, w_had, w_lep, j1, j2, lep, nu,
        j_comb, inv, comb_j, inv_m, inv_eta,
    ]
);

impl_handles_class!(
    PyGluinoPairHandles,
    "GluinoPairHandles",
    GluinoPairHandles,
    fields: [
        lab, x, ga, gb, s_ja, s_jb, ja, jb, xa, xb,
        j_comb, inv, comb_j, inv_m, inv_eta, inv_split,
    ]
);

impl_handles_class!(
    /// Typed frame, group, and jigsaw handles returned by `LabTree.higgs_to_tautau`.
    PyHiggsToTauTauHandles,
    "HiggsToTauTauHandles",
    HiggsToTauTauHandles,
    fields: [
        lab, cm, isr, h, tau_a, tau_b, va, vb, ia, ib,
        inv, inv_m, inv_eta, inv_split,
    ]
);

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyJetsLepsIsrHandles>()?;
    m.add_class::<PyLepsIsrHandles>()?;
    m.add_class::<PyPairProductionHandles>()?;
    m.add_class::<PyDiTopDileptonicHandles>()?;
    m.add_class::<PyDiTopSemileptonicHandles>()?;
    m.add_class::<PyHiggsToTauTauHandles>()?;
    m.add_class::<PyGluinoPairHandles>()?;
    Ok(())
}
