use std::sync::Mutex;

use crate::{
    Agent,
    util::{
        burn_1d_tensor_to_numpy_tensor, numpy_1d_tensor_to_burn_tensor,
        numpy_2d_tensor_to_burn_tensor,
    },
};
use burn::{
    backend::{
        wgpu::{self, graphics::OpenGl}, Autodiff, Cuda, NdArray, Wgpu
    }, config::Config, module::Module, nn::{
        loss::{CrossEntropyLoss, MseLoss, Reduction}, Dropout, DropoutConfig, Gelu, Initializer, Linear, LinearConfig
    }, optim::{
        adaptor::OptimizerAdaptor, decay::WeightDecayConfig, Adam, AdamConfig, GradientsParams, Optimizer
    }, prelude::{Backend, ToElement}, tensor::{backend::AutodiffBackend, ops::FloatTensor, Float, Int, TensorData}, Tensor
};
use log::info;
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyUntypedArrayMethods,
    ndarray::{Array1, ArrayBase, ArrayViewD, Axis},
};
use pyo3::{pyclass, pymethods};
use rand::{random, random_range, seq::IndexedRandom};

#[derive(Debug)]
struct Experience<B: Backend> {
    obs: Tensor<B, 2>,
    actions: Tensor<B, 1, Int>,
    rewards: Tensor<B, 1>,
    next_obs: Tensor<B, 2>,
    terminates: Tensor<B, 1, Int>,
}

#[derive(Module, Debug)]
/// The Q network takes in a state representation and outputs a value estimation
/// for every action that could be taken in that state.
struct QNetwork<B: Backend> {
    linear_in: Linear<B>,
    linear_out: Linear<B>,
    dropout: Dropout,
    gelu: Gelu,
}

#[derive(Config, Debug)]
struct QNetworkConfig {
    input_size: usize,
    hidden_size: usize,
    output_size: usize,
    #[config(default = "0.5")]
    dropout: f64,
}

impl QNetworkConfig {
    pub fn init<B: Backend>(&self, device: &B::Device) -> QNetwork<B> {
        QNetwork {
            linear_in: LinearConfig::new(self.input_size, self.hidden_size)
                .with_initializer(Initializer::Normal {
                    mean: 0.0,
                    std: 1.0,
                })
                .init(device),
            linear_out: LinearConfig::new(self.hidden_size, self.output_size)
                .with_initializer(Initializer::Normal {
                    mean: 0.0,
                    std: 1.0,
                })
                .init(device),
            dropout: DropoutConfig::new(self.dropout).init(),
            gelu: Gelu::new(),
        }
    }
}

impl<B: Backend> QNetwork<B> {
    pub fn forward(&self, input: Tensor<B, 2>) -> Tensor<B, 2> {
        let x = self.linear_in.forward(input);
        let x = self.gelu.forward(x);
        let x = self.dropout.forward(x);
        let x = self.linear_out.forward(x);

        x
    }
}

pub struct VanillaDQNAgent<B: AutodiffBackend> {
    /// After storing `experience_buffer_size` experiences, existing ones will be replaced
    /// randomly.
    experience_buffer_size: usize,
    /// The same action will be repeated `action_hold` number of times to achieve a linear speedup.
    action_hold: usize,
    /// `epsilon` is the probability for a random action to be selected (epsilon-greedy).
    epsilon: f32,
    /// Rewards will be discounted by `discount_rate` for each step.
    discount_rate: f32,
    /// Oldest experiences will be deleted first if the buffer is full.
    oldest_experience: usize,
    /// `batch_size` experiences will be batched together for training.
    batch_size: usize,
    /// `epochs_per_step` training epochs will happen per environment step.
    epochs_per_step: u64,
    /// After `copy_period` training epochs, `q_network_policy` will be copied to
    /// `q_network_target`.
    copy_period: u64,

    /// (SARS)-experiences will be stored here and selected uniformly for training.
    experience_buffer: Vec<Experience<B>>,
    q_network_policy: QNetwork<B>,
    /// The target network will be used to generate Q-learning update targets and
    /// will be periodically reinitialized with the current value network for
    /// increased stability.
    q_network_target: QNetwork<B>,
    optim: OptimizerAdaptor<Adam, QNetwork<B>, B>,
    epoch_counter: u64,
}

impl<B: AutodiffBackend> VanillaDQNAgent<B> {
    pub fn new(
        device: &B::Device,
        experience_buffer_size: usize,
        action_hold: usize,
        epsilon: f32,
        discount_rate: f32,
        batch_size: usize,
        epochs_per_step: u64,
        copy_period: u64,
    ) -> Self {
        // 4 observations, 2 actions
        let q_network_config = QNetworkConfig::new(4, 512, 2);
        let q_network_policy = q_network_config.init(device);
        let q_network_target = q_network_config.init(device);

        let optim = AdamConfig::new()
            .with_epsilon(1e-8)
            .with_beta_1(0.9)
            .with_beta_2(0.999)
            .init();

        Self {
            experience_buffer_size,
            action_hold,
            epsilon,
            discount_rate,
            oldest_experience: 0,
            batch_size,
            epochs_per_step,
            copy_period,
            experience_buffer: Vec::new(),
            q_network_policy,
            q_network_target,
            optim,
            epoch_counter: 0,
        }
    }
}

impl<B: AutodiffBackend> VanillaDQNAgent<B> {
    fn train(&mut self, device: &B::Device) {
        for epoch in 0..self.epochs_per_step {
            let experience_batch = self
                .experience_buffer
                .choose_multiple(&mut rand::rng(), self.batch_size)
                .collect::<Vec<_>>();

            // batched state tensor: [batch, state]
            let state_batch = experience_batch
                .iter()
                .map(|experience| experience.obs.clone())
                .collect::<Vec<_>>();
            let state_batch = Tensor::cat(state_batch, 0);

            // batched state tensor: [batch, state]
            let next_state_batch = experience_batch
                .iter()
                .map(|experience| experience.next_obs.clone())
                .collect::<Vec<_>>();
            let next_state_batch = Tensor::cat(next_state_batch, 0);

            // batched reward tensor: [batch]
            let reward_batch = experience_batch
                .iter()
                .map(|experience| experience.rewards.clone())
                .collect::<Vec<_>>();
            let reward_batch = Tensor::cat(reward_batch, 0);

            // batched action tensor: [batch]
            let action_batch = experience_batch
                .iter()
                .map(|experience| experience.actions.clone())
                .collect::<Vec<_>>();
            let action_batch = Tensor::cat(action_batch, 0);

            let terminates_batch = experience_batch
                .iter()
                .map(|experience| {
                    let terminates = experience.terminates.clone().to_data().convert::<f32>();
                    Tensor::ones([terminates.shape[0]], device)
                        - Tensor::<B, 1, Float>::from_data(terminates, device)
                })
                .collect::<Vec<_>>();
            let terminates_batch = Tensor::cat(terminates_batch, 0);

            // batched target q value tensor: [batch]
            let next_state_value_batch = self.q_network_target.forward(next_state_batch.clone());
            let next_state_value_batch = next_state_value_batch.max_dim(1).squeeze_dim(1);

            let next_state_value_batch =
                self.discount_rate * next_state_value_batch * terminates_batch;

            let target_value_batch = reward_batch + next_state_value_batch;

            // squeezy
            let policy_value_batch = self.q_network_policy.forward(state_batch);
            let policy_value_batch: Tensor<B, 1> = policy_value_batch
                .gather(1, action_batch.clone().unsqueeze_dim(1))
                .squeeze_dim(1);

            // println!("target_value_batch:");
            // print_floats(target_value_batch.clone(), 0);
            // println!("policy_value_batch:");
            // print_floats(policy_value_batch.clone(), 0);

            let loss =
                MseLoss::new().forward(target_value_batch, policy_value_batch, Reduction::Sum);

            let scalar_loss = loss.clone().into_scalar().to_f32();
            info!("scalar loss: {scalar_loss}");

            let grads = loss.backward();
            let grads = GradientsParams::from_grads(grads, &self.q_network_policy);

            let model = self.q_network_policy.clone();
            self.q_network_policy = self.optim.step(0.001, model, grads);

            self.epoch_counter += 1;
            if self.epoch_counter == self.copy_period {
                self.q_network_target = self.q_network_policy.clone();
                self.epoch_counter = 0;
            }
        }
    }
}

impl<B: AutodiffBackend> Agent<B> for VanillaDQNAgent<B> {
    fn update(
        &mut self,
        device: &B::Device,
        obs: PyReadonlyArray2<'_, f32>,
        actions: PyReadonlyArray1<i64>,
        rewards: PyReadonlyArray1<f64>,
        terminates: PyReadonlyArray1<bool>,
        next_obs: PyReadonlyArray2<'_, f32>,
    ) -> pyo3::PyResult<()> {
        let obs: Tensor<B, _> = numpy_2d_tensor_to_burn_tensor(device, obs);
        let actions: Tensor<B, _, Int> = numpy_1d_tensor_to_burn_tensor(device, actions);
        let rewards: Tensor<B, _> = numpy_1d_tensor_to_burn_tensor(device, rewards);
        let next_obs: Tensor<B, _> = numpy_2d_tensor_to_burn_tensor(device, next_obs);
        let terminates: Tensor<B, _, Int> = numpy_1d_tensor_to_burn_tensor(device, terminates);

        let experience = Experience {
            obs,
            actions,
            rewards,
            next_obs,
            terminates,
        };

        if self.experience_buffer.len() < self.experience_buffer_size {
            self.experience_buffer.push(experience);
            info!("Experience buffer size: {}", self.experience_buffer.len());
        } else {
            self.experience_buffer[self.oldest_experience] = experience;
            self.oldest_experience = (self.oldest_experience + 1) % self.experience_buffer_size;
            self.train(device);
        }

        Ok(())
    }

    fn next_actions<'py>(
        &mut self,
        device: &B::Device,
        py: pyo3::Python<'py>,
        obs: PyReadonlyArray2<'_, f32>,
    ) -> pyo3::PyResult<pyo3::Bound<'py, PyArray1<i64>>> {
        let actions = if random::<f32>() < self.epsilon {
            let obs = obs.as_array();
            let actions = obs
                .axis_iter(Axis(0))
                .map(|axis| random_range(0..=1))
                .collect::<Vec<_>>();

            let numpy_tensor = PyArray1::from_vec(py, actions);
            numpy_tensor.reshape([obs.shape()[0]]).unwrap()
        } else {
            let obs = numpy_2d_tensor_to_burn_tensor(device, obs);
            let value_estimates = self.q_network_policy.forward(obs);
            let actions = value_estimates.argmax(1).squeeze_dim(1);
            burn_1d_tensor_to_numpy_tensor(device, py, actions)
        };

        Ok(actions)
    }
}

// type MyBackend = Autodiff<Wgpu<f32, i32>>;
// type MyBackend = Autodiff<NdArray<f32, i32>>;
type MyBackend = Autodiff<Cuda<f32, i32>>;

#[pyclass]
pub struct VanillaDQNAgentWrapper
where
    MyBackend: Backend,
{
    inner: Mutex<VanillaDQNAgent<MyBackend>>,
    device: <MyBackend as Backend>::Device,
}

#[pymethods]
impl VanillaDQNAgentWrapper {
    #[new]
    pub fn new(
        experience_buffer_size: usize,
        action_hold: usize,
        epsilon: f32,
        discount_rate: f32,
        batch_size: usize,
        epochs_per_step: u64,
        copy_period: u64,
    ) -> Self {
        env_logger::init();

        let device = Default::default();
        // wgpu::init_setup::<OpenGl>(&device, Default::default());

        Self {
            inner: Mutex::new(VanillaDQNAgent::new(
                &device,
                experience_buffer_size,
                action_hold,
                epsilon,
                discount_rate,
                batch_size,
                epochs_per_step,
                copy_period,
            )),
            device,
        }
    }

    fn update(
        &mut self,
        obs: PyReadonlyArray2<'_, f32>,
        actions: PyReadonlyArray1<i64>,
        rewards: PyReadonlyArray1<f64>,
        terminates: PyReadonlyArray1<bool>,
        next_obs: PyReadonlyArray2<'_, f32>,
    ) -> pyo3::PyResult<()> {
        let mut inner = self.inner.lock().unwrap();
        inner.update(&self.device, obs, actions, rewards, terminates, next_obs)
    }

    fn next_actions<'py>(
        &mut self,
        py: pyo3::Python<'py>,
        obs: PyReadonlyArray2<'_, f32>,
    ) -> pyo3::PyResult<pyo3::Bound<'py, PyArray1<i64>>> {
        let mut inner = self.inner.lock().unwrap();
        inner.next_actions(&self.device, py, obs)
    }
}

fn print_dims<B: Backend, const D: usize>(tensor: Tensor<B, D>) {
    let dims = tensor.dims();
    println!("{dims:?}");
}

fn print_floats<B: Backend, const D: usize>(tensor: Tensor<B, D>, dim: usize) {
    for tensor in tensor.iter_dim(dim) {
        let scalar = tensor.into_scalar().to_f32();
        print!("{scalar} ");
    }

    println!();
}
