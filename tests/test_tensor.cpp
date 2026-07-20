#include "core/tensor.hpp"
#include <gtest/gtest.h>

using namespace byteflow;

TEST(TensorTest, ShapeAndStrides) {
    std::vector<size_t> shape = {2, 3, 4};
    Tensor tensor(shape, DataType::FP32, DeviceType::CPU);

    EXPECT_EQ(tensor.numel(), 24);
    EXPECT_EQ(tensor.size_in_bytes(), 96);
    EXPECT_EQ(tensor.dtype(), DataType::FP32);
    EXPECT_EQ(tensor.device(), DeviceType::CPU);

    const auto& strides = tensor.strides();
    ASSERT_EQ(strides.size(), 3);
    EXPECT_EQ(strides[0], 12);
    EXPECT_EQ(strides[1], 4);
    EXPECT_EQ(strides[2], 1);
}

TEST(TensorTest, DataAccess) {
    std::vector<size_t> shape = {10};
    Tensor tensor(shape, DataType::FP32, DeviceType::CPU);

    float* data = tensor.data<float>();
    ASSERT_NE(data, nullptr);

    for (size_t i = 0; i < 10; ++i) {
        data[i] = static_cast<float>(i * 1.5f);
    }

    const float* const_data = tensor.data<float>();
    for (size_t i = 0; i < 10; ++i) {
        EXPECT_FLOAT_EQ(const_data[i], static_cast<float>(i * 1.5f));
    }
}
