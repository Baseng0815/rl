use crate::Agent;
use burn::{
    Tensor,
    backend::Wgpu,
    prelude::Backend,
    tensor::{Int, TensorData, ops::FloatTensor},
};
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
    ndarray::{Array1, ArrayBase, ArrayViewD, Axis},
};
use pyo3::{pyclass, pymethods};

#[derive(Debug)]
struct Experience<B: Backend> {
    obs: Tensor<B, 2>,
    actions: Tensor<B, 1, Int>,
    rewards: Tensor<B, 1>,
    next_obs: Tensor<B, 2>,
}

#[derive(Debug)]
pub struct VanillaDQNAgent<B: Backend> {
    // the DQN agent uses experience replay
    experience_buffer: Vec<Experience<B>>,
}

impl<B: Backend> VanillaDQNAgent<B> {
    pub fn new() -> Self {
        Self {
            experience_buffer: Vec::new(),
        }
    }
}

impl<B: Backend> Agent<B> for VanillaDQNAgent<B> {
    fn update(
        &mut self,
        device: &B::Device,
        obs: numpy::PyReadonlyArray2<'_, f32>,
        actions: numpy::PyReadonlyArray1<i64>,
        rewards: numpy::PyReadonlyArray1<f64>,
        terminates: numpy::PyReadonlyArray1<bool>,
        next_obs: numpy::PyReadonlyArray2<'_, f32>,
    ) -> pyo3::PyResult<()> {
        // let obs_data = Tensor::from_floats(floats, device);
        // let shape = obs.shape().to_vec();

        Ok(())
    }

    fn next_actions<'py>(
        &mut self,
        device: &B::Device,
        py: pyo3::Python<'py>,
        obs: numpy::PyReadonlyArray2<'_, f32>,
    ) -> pyo3::PyResult<pyo3::Bound<'py, numpy::PyArray1<i64>>> {
        let obs = obs.as_array();
        let actions = obs.axis_iter(Axis(0)).map(|axis| 0);

        let actions_array = Array1::from_iter(actions);
        Ok(actions_array.into_pyarray(py))
    }
}

type MyBackend = Wgpu<f32, i32>;

#[pyclass]
pub struct VanillaDQNAgentWrapper
where
    MyBackend: Backend,
{
    inner: VanillaDQNAgent<MyBackend>,
    device: <MyBackend as Backend>::Device,
}

#[pymethods]
impl VanillaDQNAgentWrapper {
    #[new]
    pub fn new() -> Self {
        let device = Default::default();

        Self {
            inner: VanillaDQNAgent::new(),
            device,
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
            .update(&self.device, obs, actions, rewards, terminates, next_obs)
    }

    fn next_actions<'py>(
        &mut self,
        py: pyo3::Python<'py>,
        obs: numpy::PyReadonlyArray2<'_, f32>,
    ) -> pyo3::PyResult<pyo3::Bound<'py, numpy::PyArray1<i64>>> {
        self.inner.next_actions(&self.device, py, obs)
    }
}
