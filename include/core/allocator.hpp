#pragma once

#include <cstddef>
#include "core/tensor.hpp"

namespace byteflow {

class MemoryManager {
public:
    static MemoryManager& get_instance() {
        static MemoryManager instance;
        return instance;
    }

    // Disable copy/move
    MemoryManager(const MemoryManager&) = delete;
    MemoryManager& operator=(const MemoryManager&) = delete;

    void* allocate(size_t size, DeviceType device);
    void free(void* ptr, DeviceType device);

private:
    MemoryManager() = default;
    ~MemoryManager() = default;
};

} // namespace byteflow
