use fnv::FnvHashMap;
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArrayDyn, PyReadonlyArray1, PyReadonlyArray2,
    PyReadonlyArrayDyn, PyUntypedArrayMethods,
    ndarray::{Array1, ArrayBase, ArrayViewD, Axis},
};
use pyo3::{exceptions::PyPendingDeprecationWarning, prelude::*};
use rand::seq::IndexedRandom;

type Action = i64;

pub mod deep;
pub mod environments;

pub trait Agent {
    fn update(
        &mut self,
        obs: PyReadonlyArray2<'_, f32>,
        actions: PyReadonlyArray1<i64>,
        rewards: PyReadonlyArray1<f64>,
        terminates: PyReadonlyArray1<bool>,
        next_obs: PyReadonlyArray2<'_, f32>,
    ) -> PyResult<()>;

    fn next_actions<'py>(
        &mut self,
        py: Python<'py>,
        obs: PyReadonlyArray2<'_, f32>,
    ) -> PyResult<Bound<'py, PyArray1<i64>>>;
}

/// A Python module implemented in Rust.
#[pymodule]
mod rl {
    #[pymodule_export]
    use crate::deep::vanilla_dqn::VanillaDQNAgentWrapper;
}
