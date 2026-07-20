#include "core/allocator.hpp"
#include <stdexcept>
#include <cstdlib>

#ifdef BYTEFLOW_USE_CUDA
#include <cuda_runtime.h>
#endif

namespace byteflow {

void* MemoryManager::allocate(size_t size, DeviceType device) {
    if (size == 0) return nullptr;

    if (device == DeviceType::CPU) {
        void* ptr = ::malloc(size);
        if (!ptr) {
            throw std::runtime_error("MemoryManager: CPU allocation failed");
        }
        return ptr;
    } else if (device == DeviceType::CUDA) {
#ifdef BYTEFLOW_USE_CUDA
        void* ptr = nullptr;
        cudaError_t err = cudaMalloc(&ptr, size);
        if (err != cudaSuccess) {
            throw std::runtime_error(std::string("MemoryManager: CUDA allocation failed: ") + cudaGetErrorString(err));
        }
        return ptr;
#else
        throw std::runtime_error("MemoryManager: CUDA support not compiled");
#endif
    }
    return nullptr;
}

void MemoryManager::free(void* ptr, DeviceType device) {
    if (!ptr) return;

    if (device == DeviceType::CPU) {
        ::free(ptr);
    } else if (device == DeviceType::CUDA) {
#ifdef BYTEFLOW_USE_CUDA
        cudaFree(ptr);
#endif
    }
}

} // namespace byteflow
