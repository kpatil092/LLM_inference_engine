#include "core/tensor.hpp"
#include "ops/ops.hpp"
#include <gtest/gtest.h>
#include <cmath>

using namespace byteflow;

TEST(OpsTest, RMSNorm) {
    Tensor x({1, 4}, DataType::FP32, DeviceType::CPU);
    Tensor w({4}, DataType::FP32, DeviceType::CPU);
    Tensor out({1, 4}, DataType::FP32, DeviceType::CPU);

    float* x_data = x.data<float>();
    x_data[0] = 1.0f; x_data[1] = 2.0f; x_data[2] = 3.0f; x_data[3] = 4.0f;

    float* w_data = w.data<float>();
    w_data[0] = 1.0f; w_data[1] = 1.0f; w_data[2] = 1.0f; w_data[3] = 1.0f;

    ops::rms_norm(x, w, out, 1e-6f);

    float* out_data = out.data<float>();
    float rms = std::sqrt(7.5f);
    EXPECT_NEAR(out_data[0], 1.0f / rms, 1e-5);
    EXPECT_NEAR(out_data[1], 2.0f / rms, 1e-5);
    EXPECT_NEAR(out_data[2], 3.0f / rms, 1e-5);
    EXPECT_NEAR(out_data[3], 4.0f / rms, 1e-5);
}

TEST(OpsTest, Softmax) {
    Tensor x({1, 3}, DataType::FP32, DeviceType::CPU);
    Tensor out({1, 3}, DataType::FP32, DeviceType::CPU);

    float* x_data = x.data<float>();
    x_data[0] = 1.0f;
    x_data[1] = 2.0f;
    x_data[2] = 3.0f;

    ops::softmax(x, out);

    float* out_data = out.data<float>();
    float sum = out_data[0] + out_data[1] + out_data[2];
    EXPECT_NEAR(sum, 1.0f, 1e-6);
    EXPECT_GT(out_data[2], out_data[1]);
    EXPECT_GT(out_data[1], out_data[0]);
    EXPECT_NEAR(out_data[0], 0.090030573f, 1e-5);
}

TEST(OpsTest, RoPE) {
    Tensor x({1, 1, 2}, DataType::FP32, DeviceType::CPU);
    Tensor out({1, 1, 2}, DataType::FP32, DeviceType::CPU);

    float* x_data = x.data<float>();
    x_data[0] = 1.0f;
    x_data[1] = 0.0f;

    ops::rope(x, out, 1, 10000.0f);

    float* out_data = out.data<float>();
    EXPECT_NEAR(out_data[0], 0.5403023f, 1e-5);
    EXPECT_NEAR(out_data[1], 0.84147098f, 1e-5);
}

TEST(OpsTest, MatMul) {
    Tensor A({2, 3}, DataType::FP32, DeviceType::CPU);
    Tensor B({3, 2}, DataType::FP32, DeviceType::CPU);
    Tensor C({2, 2}, DataType::FP32, DeviceType::CPU);

    float* a_data = A.data<float>();
    a_data[0] = 1.0f; a_data[1] = 2.0f; a_data[2] = 3.0f;
    a_data[3] = 4.0f; a_data[4] = 5.0f; a_data[5] = 6.0f;

    float* b_data = B.data<float>();
    b_data[0] = 7.0f; b_data[1] = 8.0f;
    b_data[2] = 9.0f; b_data[3] = 10.0f;
    b_data[4] = 11.0f; b_data[5] = 12.0f;

    ops::matmul(A, B, C);

    float* c_data = C.data<float>();
    EXPECT_FLOAT_EQ(c_data[0], 58.0f);
    EXPECT_FLOAT_EQ(c_data[1], 64.0f);
    EXPECT_FLOAT_EQ(c_data[2], 139.0f);
    EXPECT_FLOAT_EQ(c_data[3], 154.0f);
}

#ifdef BYTEFLOW_USE_CUDA
TEST(OpsTest, CUDA_RMSNorm) {
    Tensor x({1, 4}, DataType::FP32, DeviceType::CPU);
    Tensor w({4}, DataType::FP32, DeviceType::CPU);
    Tensor out({1, 4}, DataType::FP32, DeviceType::CPU);

    float* x_data = x.data<float>();
    x_data[0] = 1.0f; x_data[1] = 2.0f; x_data[2] = 3.0f; x_data[3] = 4.0f;
    float* w_data = w.data<float>();
    w_data[0] = 1.0f; w_data[1] = 1.0f; w_data[2] = 1.0f; w_data[3] = 1.0f;

    x.to(DeviceType::CUDA);
    w.to(DeviceType::CUDA);
    out.to(DeviceType::CUDA);

    ops::rms_norm(x, w, out, 1e-6f);

    out.to(DeviceType::CPU);
    float* out_data = out.data<float>();
    float rms = std::sqrt(7.5f);
    EXPECT_NEAR(out_data[0], 1.0f / rms, 1e-5);
    EXPECT_NEAR(out_data[1], 2.0f / rms, 1e-5);
    EXPECT_NEAR(out_data[2], 3.0f / rms, 1e-5);
    EXPECT_NEAR(out_data[3], 4.0f / rms, 1e-5);
}

TEST(OpsTest, CUDA_Softmax) {
    Tensor x({1, 3}, DataType::FP32, DeviceType::CPU);
    Tensor out({1, 3}, DataType::FP32, DeviceType::CPU);

    float* x_data = x.data<float>();
    x_data[0] = 1.0f; x_data[1] = 2.0f; x_data[2] = 3.0f;

    x.to(DeviceType::CUDA);
    out.to(DeviceType::CUDA);

    ops::softmax(x, out);

    out.to(DeviceType::CPU);
    float* out_data = out.data<float>();
    float sum = out_data[0] + out_data[1] + out_data[2];
    EXPECT_NEAR(sum, 1.0f, 1e-6);
    EXPECT_NEAR(out_data[0], 0.090030573f, 1e-5);
}

TEST(OpsTest, CUDA_RoPE) {
    Tensor x({1, 1, 2}, DataType::FP32, DeviceType::CPU);
    Tensor out({1, 1, 2}, DataType::FP32, DeviceType::CPU);

    float* x_data = x.data<float>();
    x_data[0] = 1.0f; x_data[1] = 0.0f;

    x.to(DeviceType::CUDA);
    out.to(DeviceType::CUDA);

    ops::rope(x, out, 1, 10000.0f);

    out.to(DeviceType::CPU);
    float* out_data = out.data<float>();
    EXPECT_NEAR(out_data[0], 0.5403023f, 1e-5);
    EXPECT_NEAR(out_data[1], 0.84147098f, 1e-5);
}

TEST(OpsTest, CUDA_MatMul) {
    Tensor A({2, 3}, DataType::FP32, DeviceType::CPU);
    Tensor B({3, 2}, DataType::FP32, DeviceType::CPU);
    Tensor C({2, 2}, DataType::FP32, DeviceType::CPU);

    float* a_data = A.data<float>();
    a_data[0] = 1.0f; a_data[1] = 2.0f; a_data[2] = 3.0f;
    a_data[3] = 4.0f; a_data[4] = 5.0f; a_data[5] = 6.0f;

    float* b_data = B.data<float>();
    b_data[0] = 7.0f; b_data[1] = 8.0f;
    b_data[2] = 9.0f; b_data[3] = 10.0f;
    b_data[4] = 11.0f; b_data[5] = 12.0f;

    A.to(DeviceType::CUDA);
    B.to(DeviceType::CUDA);
    C.to(DeviceType::CUDA);

    ops::matmul(A, B, C);

    C.to(DeviceType::CPU);
    float* c_data = C.data<float>();
    EXPECT_FLOAT_EQ(c_data[0], 58.0f);
    EXPECT_FLOAT_EQ(c_data[1], 64.0f);
    EXPECT_FLOAT_EQ(c_data[2], 139.0f);
    EXPECT_FLOAT_EQ(c_data[3], 154.0f);
}
#endif
