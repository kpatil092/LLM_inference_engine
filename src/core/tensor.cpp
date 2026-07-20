#include "core/tensor.hpp"
#include "core/allocator.hpp"
#include <numeric>
#include <stdexcept>
#include <cstring>

#ifdef BYTEFLOW_USE_CUDA
#include <cuda_runtime.h>
#endif

namespace byteflow {

Tensor::Tensor(const std::vector<size_t>& shape, DataType dtype, DeviceType device)
    : shape_(shape), dtype_(dtype), device_(device), owns_data_(true) {
    numel_ = 1;
    for (size_t dim : shape_) {
        numel_ *= dim;
    }
    compute_strides();
    allocate();
}

Tensor::~Tensor() {
    free();
}

Tensor::Tensor(Tensor&& other) noexcept
    : shape_(std::move(other.shape_)),
      strides_(std::move(other.strides_)),
      dtype_(other.dtype_),
      device_(other.device_),
      numel_(other.numel_),
      data_(other.data_),
      owns_data_(other.owns_data_) {
    other.data_ = nullptr;
    other.owns_data_ = false;
}

Tensor& Tensor::operator=(Tensor&& other) noexcept {
    if (this != &other) {
        free();
        shape_ = std::move(other.shape_);
        strides_ = std::move(other.strides_);
        dtype_ = other.dtype_;
        device_ = other.device_;
        numel_ = other.numel_;
        data_ = other.data_;
        owns_data_ = other.owns_data_;
        other.data_ = nullptr;
        other.owns_data_ = false;
    }
    return *this;
}

void Tensor::compute_strides() {
    strides_.resize(shape_.size());
    size_t stride = 1;
    for (int i = static_cast<int>(shape_.size()) - 1; i >= 0; --i) {
        strides_[i] = stride;
        stride *= shape_[i];
    }
}

void Tensor::allocate() {
    if (numel_ == 0) return;
    data_ = MemoryManager::get_instance().allocate(size_in_bytes(), device_);
}

void Tensor::free() {
    if (data_ && owns_data_) {
        MemoryManager::get_instance().free(data_, device_);
        data_ = nullptr;
    }
}

void Tensor::to(DeviceType target_device) {
    if (device_ == target_device) return;

    size_t bytes = size_in_bytes();
    void* new_data = MemoryManager::get_instance().allocate(bytes, target_device);

    if (device_ == DeviceType::CPU && target_device == DeviceType::CUDA) {
#ifdef BYTEFLOW_USE_CUDA
        cudaError_t err = cudaMemcpy(new_data, data_, bytes, cudaMemcpyHostToDevice);
        if (err != cudaSuccess) {
            MemoryManager::get_instance().free(new_data, target_device);
            throw std::runtime_error(std::string("CUDA Memcpy HostToDevice failed: ") + cudaGetErrorString(err));
        }
#else
        MemoryManager::get_instance().free(new_data, target_device);
        throw std::runtime_error("CUDA support not compiled");
#endif
    } else if (device_ == DeviceType::CUDA && target_device == DeviceType::CPU) {
#ifdef BYTEFLOW_USE_CUDA
        cudaError_t err = cudaMemcpy(new_data, data_, bytes, cudaMemcpyDeviceToHost);
        if (err != cudaSuccess) {
            MemoryManager::get_instance().free(new_data, target_device);
            throw std::runtime_error(std::string("CUDA Memcpy DeviceToHost failed: ") + cudaGetErrorString(err));
        }
#else
        MemoryManager::get_instance().free(new_data, target_device);
        throw std::runtime_error("CUDA support not compiled");
#endif
    } else {
        // Fallback for direct CPU-CPU copy if somehow triggered, or handle CUDA-CUDA
        std::memcpy(new_data, data_, bytes);
    }

    free();
    data_ = new_data;
    device_ = target_device;
}

} // namespace byteflow
