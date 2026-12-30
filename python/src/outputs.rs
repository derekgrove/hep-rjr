//! Output fields of the two ISR trees, declared once per tree.
//!
//! Each `isr_output!` table lists the solver outputs in their public order: the key order of the
//! batch dictionaries and the field order of the NamedTuples in `hep_rjr/__init__.py`. A table
//! generates the single-event Python class and the NumPy columns of the batch functions.

use std::fmt;

use hep_rjr::isr::jets_leps_isr::JetsLepsIsrOutput;
use hep_rjr::isr::leps_isr::LepsIsrOutput;
use numpy::IntoPyArray;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use pyo3::IntoPyObjectExt;

use crate::batch::EventColumns;
use crate::convert::{json_error, json_str_to_py};

/// One output column of a batch, holding one entry per event.
trait Column: Sized {
    /// Type of the field in the solver output.
    type Field;

    fn with_capacity(n_events: usize) -> Self;
    fn push(&mut self, field: &Self::Field);
    /// Appends the entry for an invalid event (no solution).
    fn push_invalid(&mut self);
    /// Appends all entries from a subsequent chunk of events.
    fn append(&mut self, later: Self);
    fn into_py(self, py: Python<'_>) -> PyResult<Bound<'_, PyAny>>;
}

/// Element of a flat NumPy column.
trait Scalar: numpy::Element + Copy {
    type Field: Copy;
    /// Entry of an event without a solution.
    const INVALID: Self;

    fn from_field(field: Self::Field) -> Self;
}

impl Scalar for f64 {
    type Field = f64;
    const INVALID: Self = f64::NAN;

    fn from_field(field: f64) -> Self {
        field
    }
}

impl Scalar for bool {
    type Field = bool;
    const INVALID: Self = false;

    fn from_field(field: bool) -> Self {
        field
    }
}

impl Scalar for i64 {
    type Field = usize;
    const INVALID: Self = 0;

    fn from_field(field: usize) -> Self {
        field as i64
    }
}

impl<T: Scalar> Column for Vec<T> {
    type Field = T::Field;

    fn with_capacity(n_events: usize) -> Self {
        Vec::with_capacity(n_events)
    }

    #[inline]
    fn push(&mut self, field: &T::Field) {
        self.push(T::from_field(*field));
    }

    #[inline]
    fn push_invalid(&mut self) {
        self.push(T::INVALID);
    }

    fn append(&mut self, later: Self) {
        self.extend(later);
    }

    fn into_py(self, py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
        Ok(self.into_pyarray(py).into_any())
    }
}

/// Jagged object indices as `(offsets, values)`; an event without a solution has none.
struct JaggedIndices {
    offsets: Vec<i64>,
    values: Vec<i64>,
}

impl Column for JaggedIndices {
    type Field = Vec<usize>;

    fn with_capacity(n_events: usize) -> Self {
        let mut offsets = Vec::with_capacity(n_events + 1);
        offsets.push(0);
        Self {
            offsets,
            values: Vec::new(),
        }
    }

    #[inline]
    fn push(&mut self, indices: &Vec<usize>) {
        self.values.extend(indices.iter().map(|&i| i as i64));
        self.offsets.push(self.values.len() as i64);
    }

    #[inline]
    fn push_invalid(&mut self) {
        self.offsets.push(self.values.len() as i64);
    }

    fn append(&mut self, later: Self) {
        let start = self.values.len() as i64;
        self.offsets
            .extend(later.offsets[1..].iter().map(|offset| start + offset));
        self.values.extend(later.values);
    }

    fn into_py(self, py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
        (self.offsets.into_pyarray(py), self.values.into_pyarray(py)).into_bound_py_any(py)
    }
}

/// Batch columns of one ISR tree.
pub trait IsrColumns: EventColumns {
    fn with_capacity(n_events: usize) -> Self;
    fn into_py_dict(self, py: Python<'_>) -> PyResult<Bound<'_, PyDict>>;
}

// Column types named in the tables below.
type Float = Vec<f64>;
type Flag = Vec<bool>;
type Count = Vec<i64>;
type Indices = JaggedIndices;

macro_rules! isr_output {
    (
        $(#[$doc:meta])*
        event $event:ident = $name:literal, columns $columns:ident, from $output:ident;
        $( $column:ident: $( $field:ident ),+; )+
    ) => {
        $(#[$doc])*
        #[pyclass(module = "hep_rjr._hep_rjr", name = $name, frozen)]
        #[derive(Debug, Clone, PartialEq)]
        pub struct $event {
            inner: $output,
        }

        impl From<$output> for $event {
            fn from(inner: $output) -> Self {
                Self { inner }
            }
        }

        #[pymethods]
        impl $event {
            $($(
                #[getter]
                fn $field(&self) -> <$column as Column>::Field {
                    self.inner.$field.clone()
                }
            )+)+

            fn all_finite(&self) -> bool {
                self.inner.all_finite()
            }

            #[pyo3(signature = (pretty = false))]
            fn to_json(&self, pretty: bool) -> PyResult<String> {
                if pretty {
                    serde_json::to_string_pretty(&self.inner).map_err(json_error)
                } else {
                    serde_json::to_string(&self.inner).map_err(json_error)
                }
            }

            fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
                json_str_to_py(py, &self.to_json(false)?)
            }

            fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
                other.cast::<Self>().is_ok_and(|o| self == o.get())
            }

            fn __repr__(&self) -> String {
                self.to_string()
            }
        }

        pub struct $columns {
            valid: Flag,
            $($( $field: $column, )+)+
        }

        impl IsrColumns for $columns {
            fn with_capacity(n_events: usize) -> Self {
                Self {
                    valid: Column::with_capacity(n_events),
                    $($( $field: Column::with_capacity(n_events), )+)+
                }
            }

            fn into_py_dict(self, py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
                let dict = PyDict::new(py);
                dict.set_item("valid", self.valid.into_py(py)?)?;
                $($( dict.set_item(stringify!($field), self.$field.into_py(py)?)?; )+)+
                Ok(dict)
            }
        }

        impl EventColumns for $columns {
            type Row = $output;

            fn push(&mut self, output: &$output) {
                self.valid.push(true);
                $($( Column::push(&mut self.$field, &output.$field); )+)+
            }

            fn push_invalid(&mut self) {
                self.valid.push(false);
                $($( self.$field.push_invalid(); )+)+
            }

            fn append(&mut self, later: Self) {
                Column::append(&mut self.valid, later.valid);
                $($( Column::append(&mut self.$field, later.$field); )+)+
            }
        }
    };
}

isr_output! {
    /// Single-event output of the `JetsLeps_ISR` ISR-recoil RJR solver.
    event PyJetsLepsIsrEvent = "JetsLepsIsrEvent",
    columns JetsLepsIsrColumns,
    from JetsLepsIsrOutput;

    // Primary kinematics
    Float: pt_isr, r_isr, m_perp, gamma_t, pt_cm, pz_cm, dphi_cm_i, dphi_met_v, lephad_e_ratio;
    Flag: lead_sjet_pt45, b_side_is_a;
    // Object assignment
    Indices: index_jet_isr, index_jet_s, index_jet_a, index_jet_b;
    Indices: index_lep_s, index_lep_a, index_lep_b;
    Count: n_jet_isr, n_jet_s, n_jet_a, n_jet_b;
    Count: n_bjet_isr, n_bjet_s, n_bjet_a, n_bjet_b;
    Count: n_lep_s, n_lep_a, n_lep_b;
    // Extended t = 0 observables
    Float: eta_cm, phi_cm, m_cm, cos_cm, dphi_cm;
    Float: p_s, m_s, cos_s, dphi_s, dphi_si, pt_s, eta_s, phi_s, pz_s;
    Float: m_x2a, m_x2b, m_v, m_va, m_vb, m_ja, m_jb, m_la, m_lb;
    Float: cos_ja, cos_jb, cos_la, cos_lb;
    Float: p_isr, m_isr, r_isr_t, p_x2, p_x2_boost_t, m_x2a_boost_t, m_x2b_boost_t;
    Float: m_s_perp_cm0, m_a_perp_cm0, m_b_perp_cm0, m_q_perp_cm0, gamma_perp_cm0;
    Float: m_s_cm0, m_a_cm0, m_b_cm0, m_q_cm0, gamma_cm0, m_qv, gamma_v;
    Float: cos_decay_angle_s, cos_decay_angle_pa, cos_decay_angle_pb;
    Float: e_lep_lab, e_had_lab, e_l, e_j, e_l_boost_t, e_j_boost_t;
}

impl fmt::Display for PyJetsLepsIsrEvent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let o = &self.inner;
        write!(
            f,
            "JetsLepsIsrEvent(pt_isr={:.4}, r_isr={:.5}, m_perp={:.4}, gamma_t={:.5}, n_jet_isr={}, n_jet_s={}, n_lep_s={})",
            o.pt_isr, o.r_isr, o.m_perp, o.gamma_t, o.n_jet_isr, o.n_jet_s, o.n_lep_s,
        )
    }
}

isr_output! {
    /// Single-event output of the leptonic `Leps_ISR` ISR-recoil RJR solver.
    event PyLepsIsrEvent = "LepsIsrEvent",
    columns LepsIsrColumns,
    from LepsIsrOutput;

    Float: pt_isr, r_isr, m_perp, gamma_t, pt_cm, pz_cm, dphi_cm_i, dphi_met_v;
    Float: m_s, m_pa, m_pb, m_va, m_vb, m_a_ratio, m_b_ratio, m_qv, gamma_v, m_perp0, gamma_t0;
    Flag: b_side_is_a;
    Indices: index_lep_a, index_lep_b;
    Count: n_lep_a, n_lep_b;
}

impl fmt::Display for PyLepsIsrEvent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let o = &self.inner;
        write!(
            f,
            "LepsIsrEvent(pt_isr={:.4}, r_isr={:.5}, m_perp={:.4}, gamma_t={:.5}, n_lep_a={}, n_lep_b={})",
            o.pt_isr, o.r_isr, o.m_perp, o.gamma_t, o.n_lep_a, o.n_lep_b,
        )
    }
}
