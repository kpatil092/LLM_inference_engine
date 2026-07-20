# Source build configuration
file(GLOB_RECURSE SRC_SOURCES 
    "core/*.cpp"
    "ops/cpu/*.cpp"
    "models/*.cpp"
    "tokenizer/*.cpp"
    "server/*.cpp"
)

if(ENABLE_CUDA)
    file(GLOB_RECURSE CUDA_SOURCES "ops/cuda/*.cu")
    list(APPEND SRC_SOURCES ${CUDA_SOURCES})
endif()

# Build the main shared library
add_library(byteflow SHARED ${SRC_SOURCES})

if(OpenBLAS_FOUND)
    target_link_libraries(byteflow 
        PRIVATE 
            ${OpenBLAS_LIBRARIES}
    )
endif()

if(ENABLE_CUDA)
    target_link_libraries(byteflow 
        PRIVATE 
            CUDA::cudart
            CUDA::cublas
    )
endif()

# Build the standalone server executable
add_executable(byteflow_server main.cpp)
target_link_libraries(byteflow_server 
    PRIVATE 
        byteflow
)
