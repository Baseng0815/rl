use burn::{
    Tensor,
    prelude::Backend,
    tensor::{BasicOps, Float, TensorData, TensorKind},
};
use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};

pub fn numpy_1d_tensor_to_burn_tensor<
    K: TensorKind<B> + BasicOps<B>,
    T: numpy::Element + burn::tensor::Element + Copy,
    B: Backend,
>(
    device: &B::Device,
    numpy_tensor: PyReadonlyArray1<T>,
) -> Tensor<B, 1, K> {
    let data = numpy_tensor.as_array().iter().copied().collect();
    let data = TensorData::new(data, [numpy_tensor.shape()[0]]);
    let tensor = Tensor::<B, 1, K>::from_data(data, device);
    tensor
}

pub fn numpy_2d_tensor_to_burn_tensor<
    K: TensorKind<B> + BasicOps<B>,
    T: numpy::Element + burn::tensor::Element + Copy,
    B: Backend,
>(
    device: &B::Device,
    numpy_tensor: PyReadonlyArray2<T>,
) -> Tensor<B, 2, K> {
    let data = numpy_tensor.as_array().iter().copied().collect();
    let data = TensorData::new(data, [numpy_tensor.shape()[0], numpy_tensor.shape()[1]]);
    let tensor = Tensor::<B, 2, K>::from_data(data, device);
    tensor
}

pub fn burn_1d_tensor_to_numpy_tensor<
    'py,
    K: TensorKind<B> + BasicOps<B>,
    T: numpy::Element + burn::tensor::Element + Copy,
    B: Backend,
>(
    device: &B::Device,
    py: pyo3::Python<'py>,
    burn_tensor: Tensor<B, 1, K>,
) -> pyo3::Bound<'py, PyArray1<T>> {
    let shape = burn_tensor.dims();
    let data: Vec<T> = burn_tensor.into_data().convert::<T>().to_vec().unwrap();

    let numpy_tensor = PyArray1::from_vec(py, data);
    let numpy_tensor = numpy_tensor.reshape([shape[0]]).unwrap();

    numpy_tensor
}
