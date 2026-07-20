#pragma once

#include <vector>
#include <string>
#include <memory>
#include <stdexcept>

namespace byteflow {

enum class DataType {
    FP32,
    FP16,
    BF16,
    INT8,
    INT4
};

enum class DeviceType {
    CPU,
    CUDA
};

inline size_t DataTypeSize(DataType type) {
    switch (type) {
        case DataType::FP32: return 4;
        case DataType::FP16: return 2;
        case DataType::BF16: return 2;
        case DataType::INT8: return 1;
        case DataType::INT4: return 1; // Strided/packed representation usually handled customly
        default: throw std::runtime_error("Unknown data type");
    }
}

class Tensor {
public:
    Tensor(const std::vector<size_t>& shape, DataType dtype, DeviceType device);
    ~Tensor();

    // Disable copy constructor/assignment to avoid accidental expensive copies
    Tensor(const Tensor&) = delete;
    Tensor& operator=(const Tensor&) = delete;

    Tensor(Tensor&& other) noexcept;
    Tensor& operator=(Tensor&& other) noexcept;

    const std::vector<size_t>& shape() const { return shape_; }
    const std::vector<size_t>& strides() const { return strides_; }
    DataType dtype() const { return dtype_; }
    DeviceType device() const { return device_; }

    size_t numel() const { return numel_; }
    size_t size_in_bytes() const { return numel_ * DataTypeSize(dtype_); }

    void* data() { return data_; }
    const void* data() const { return data_; }

    template<typename T>
    T* data() {
        return reinterpret_cast<T*>(data_);
    }

    template<typename T>
    const T* data() const {
        return reinterpret_cast<const T*>(data_);
    }

    void allocate();
    void free();

    // Deep copy tensor to target device (e.g. CPU -> GPU)
    void to(DeviceType device);

private:
    void compute_strides();

    std::vector<size_t> shape_;
    std::vector<size_t> strides_;
    DataType dtype_;
    DeviceType device_;
    size_t numel_;
    void* data_ = nullptr;
    bool owns_data_ = true;
};

} // namespace byteflow
