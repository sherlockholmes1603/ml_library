cmake_minimum_required(VERSION 3.10)
project(MyMLPlusPlus VERSION 1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Enable AddressSanitizer for memory leak detection
add_compile_options(-fsanitize=address -fno-omit-frame-pointer)
add_link_options(-fsanitize=address)

# 1. Find Eigen3 package
find_package(Eigen3 3.3 REQUIRED NO_MODULE)

include_directories(include)

set(SOURCES
    src/tensor.cpp
    src/graph.cpp
    src/linear.cpp
    src/optimizer.cpp
    src/linear_regression.cpp
    src/logistic_regression.cpp
    src/ANN.cpp
    # Add new .cpp files here as you create them
)

# --- Test datasets (kept out of git, downloaded at configure time) ---
# If the download fails (e.g. offline), tests that need the data skip
# themselves instead of failing the build.
set(ANN_DATA_DIR ${CMAKE_CURRENT_SOURCE_DIR}/data)
set(ANN_DATA_FILE ${ANN_DATA_DIR}/iris.data)

if(NOT EXISTS ${ANN_DATA_FILE})
    file(DOWNLOAD
        https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data
        ${ANN_DATA_FILE}
        TIMEOUT 60
        STATUS IRIS_DL
    )
    list(GET IRIS_DL 0 IRIS_DL_CODE)
    if(NOT IRIS_DL_CODE EQUAL 0)
        list(GET IRIS_DL 1 IRIS_DL_MSG)
        message(WARNING "Could not download iris dataset: ${IRIS_DL_MSG}")
        file(REMOVE ${ANN_DATA_FILE})
    endif()
else()
    message(STATUS "Iris dataset found at ${ANN_DATA_FILE} — skipping download")
endif()


add_library(ml_lib ${SOURCES})
target_include_directories(ml_lib PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(ml_lib PUBLIC Eigen3::Eigen)

add_executable(ml_test_app apps/main.cpp)
target_link_libraries(ml_test_app ml_lib)

# Include test directories
add_subdirectory(tests)