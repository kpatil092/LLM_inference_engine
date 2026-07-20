include(FetchContent)
FetchContent_Declare(
  googletest
  URL https://github.com/google/googletest/archive/refs/heads/main.zip
)
# For Windows: Prevent overriding the parent project's compiler/linker settings
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

add_executable(test_tensor test_tensor.cpp)
target_link_libraries(test_tensor 
    PRIVATE 
        byteflow
        gtest_main
)

add_executable(test_ops test_ops.cpp)
target_link_libraries(test_ops 
    PRIVATE 
        byteflow
        gtest_main
)

add_executable(test_tokenizer test_tokenizer.cpp)
target_link_libraries(test_tokenizer 
    PRIVATE 
        byteflow
        gtest_main
)

add_executable(test_model test_model.cpp)
target_link_libraries(test_model 
    PRIVATE 
        byteflow
        gtest_main
)

add_executable(test_server test_server.cpp)
target_link_libraries(test_server 
    PRIVATE 
        byteflow
        gtest_main
)

include(GoogleTest)
gtest_discover_tests(test_tensor)
gtest_discover_tests(test_ops)
gtest_discover_tests(test_tokenizer)
gtest_discover_tests(test_model)
gtest_discover_tests(test_server)
