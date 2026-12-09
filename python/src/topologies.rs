use hep_rjr::engine::{JetsLepsIsrHandles, LepsIsrHandles};
use hep_rjr::topologies::{
    DiTopDileptonicHandles, DiTopSemileptonicHandles, GluinoPairHandles, HiggsToTauTauHandles,
    PairProductionHandles,
};
use pyo3::prelude::*;
use pyo3::types::PyDict;

macro_rules! impl_handles_class {
    (
        $py_ty:ident,
        $py_name:literal,
        $rust_ty:ty,
        fields: [ $( $field:ident ),+ $(,)? ]
    ) => {
        #[pyclass(module = "hep_rjr._hep_rjr", name = $py_name, frozen)]
        #[derive(Debug, Clone, PartialEq, Eq)]
        pub struct $py_ty {
            pub inner: $rust_ty,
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
                fn $field(&self) -> usize {
                    self.inner.$field.0
                }
            )+

            fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
                let d = PyDict::new(py);
                $(
                    d.set_item(stringify!($field), self.inner.$field.0)?;
                )+
                Ok(d)
            }

            fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
                other
                    .extract::<PyRef<'_, $py_ty>>()
                    .is_ok_and(|o| self.inner == o.inner)
            }

            fn __repr__(&self) -> String {
                let mut parts = Vec::new();
                $(
                    parts.push(format!("{}={}", stringify!($field), self.inner.$field.0));
                )+
                format!("{}({})", $py_name, parts.join(", "))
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

/// Typed frame, group, and jigsaw handles returned by `LabTree.higgs_to_tautau`.
#[pyclass(module = "hep_rjr._hep_rjr", name = "HiggsToTauTauHandles", frozen)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PyHiggsToTauTauHandles {
    pub inner: HiggsToTauTauHandles,
}

impl From<HiggsToTauTauHandles> for PyHiggsToTauTauHandles {
    #[inline]
    fn from(inner: HiggsToTauTauHandles) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyHiggsToTauTauHandles {
    #[getter]
    fn lab(&self) -> usize {
        self.inner.lab.0
    }
    #[getter]
    fn cm(&self) -> Option<usize> {
        self.inner.cm.map(|f| f.0)
    }
    #[getter]
    fn isr(&self) -> Option<usize> {
        self.inner.isr.map(|f| f.0)
    }
    #[getter]
    fn h(&self) -> usize {
        self.inner.h.0
    }
    #[getter]
    fn tau_a(&self) -> usize {
        self.inner.tau_a.0
    }
    #[getter]
    fn tau_b(&self) -> usize {
        self.inner.tau_b.0
    }
    #[getter]
    fn va(&self) -> usize {
        self.inner.va.0
    }
    #[getter]
    fn vb(&self) -> usize {
        self.inner.vb.0
    }
    #[getter]
    fn ia(&self) -> usize {
        self.inner.ia.0
    }
    #[getter]
    fn ib(&self) -> usize {
        self.inner.ib.0
    }
    #[getter]
    fn inv(&self) -> usize {
        self.inner.inv.0
    }
    #[getter]
    fn inv_m(&self) -> usize {
        self.inner.inv_m.0
    }
    #[getter]
    fn inv_eta(&self) -> usize {
        self.inner.inv_eta.0
    }
    #[getter]
    fn inv_split(&self) -> usize {
        self.inner.inv_split.0
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("lab", self.inner.lab.0)?;
        d.set_item("cm", self.inner.cm.map(|f| f.0))?;
        d.set_item("isr", self.inner.isr.map(|f| f.0))?;
        d.set_item("h", self.inner.h.0)?;
        d.set_item("tau_a", self.inner.tau_a.0)?;
        d.set_item("tau_b", self.inner.tau_b.0)?;
        d.set_item("va", self.inner.va.0)?;
        d.set_item("vb", self.inner.vb.0)?;
        d.set_item("ia", self.inner.ia.0)?;
        d.set_item("ib", self.inner.ib.0)?;
        d.set_item("inv", self.inner.inv.0)?;
        d.set_item("inv_m", self.inner.inv_m.0)?;
        d.set_item("inv_eta", self.inner.inv_eta.0)?;
        d.set_item("inv_split", self.inner.inv_split.0)?;
        Ok(d)
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other
            .extract::<PyRef<'_, PyHiggsToTauTauHandles>>()
            .is_ok_and(|o| self.inner == o.inner)
    }

    fn __repr__(&self) -> String {
        format!(
            "HiggsToTauTauHandles(lab={}, cm={:?}, isr={:?}, h={}, tau_a={}, tau_b={}, va={}, vb={}, ia={}, ib={}, inv={}, inv_m={}, inv_eta={}, inv_split={})",
            self.inner.lab.0,
            self.inner.cm.map(|f| f.0),
            self.inner.isr.map(|f| f.0),
            self.inner.h.0,
            self.inner.tau_a.0,
            self.inner.tau_b.0,
            self.inner.va.0,
            self.inner.vb.0,
            self.inner.ia.0,
            self.inner.ib.0,
            self.inner.inv.0,
            self.inner.inv_m.0,
            self.inner.inv_eta.0,
            self.inner.inv_split.0,
        )
    }
}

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
