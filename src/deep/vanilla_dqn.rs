use crate::Agent;
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
    ndarray::{Array1, ArrayBase, ArrayViewD, Axis},
};
use pyo3::{pyclass, pymethods};

#[derive(Debug)]
pub struct VanillaDQNAgent {}

impl VanillaDQNAgent {
    pub fn new() -> Self {
        Self {}
    }
}

impl Agent for VanillaDQNAgent {
    fn update(
        &mut self,
        obs: numpy::PyReadonlyArray2<'_, f32>,
        actions: numpy::PyReadonlyArray1<i64>,
        rewards: numpy::PyReadonlyArray1<f64>,
        terminates: numpy::PyReadonlyArray1<bool>,
        next_obs: numpy::PyReadonlyArray2<'_, f32>,
    ) -> pyo3::PyResult<()> {
        Ok(())
    }

    fn next_actions<'py>(
        &mut self,
        py: pyo3::Python<'py>,
        obs: numpy::PyReadonlyArray2<'_, f32>,
    ) -> pyo3::PyResult<pyo3::Bound<'py, numpy::PyArray1<i64>>> {
        let obs = obs.as_array();
        let actions = obs.axis_iter(Axis(0)).map(|axis| 0);

        let actions_array = Array1::from_iter(actions);
        Ok(actions_array.into_pyarray(py))
    }
}

#[pyclass]
pub struct VanillaDQNAgentWrapper {
    inner: VanillaDQNAgent,
}

#[pymethods]
impl VanillaDQNAgentWrapper {
    #[new]
    pub fn new() -> Self {
        Self {
            inner: VanillaDQNAgent::new(),
        }
    }

    fn update(
        &mut self,
        obs: numpy::PyReadonlyArray2<'_, f32>,
        actions: numpy::PyReadonlyArray1<i64>,
        rewards: numpy::PyReadonlyArray1<f64>,
        terminates: numpy::PyReadonlyArray1<bool>,
        next_obs: numpy::PyReadonlyArray2<'_, f32>,
    ) -> pyo3::PyResult<()> {
        self.inner
            .update(obs, actions, rewards, terminates, next_obs)
    }

    fn next_actions<'py>(
        &mut self,
        py: pyo3::Python<'py>,
        obs: numpy::PyReadonlyArray2<'_, f32>,
    ) -> pyo3::PyResult<pyo3::Bound<'py, numpy::PyArray1<i64>>> {
        self.inner.next_actions(py, obs)
    }
}
