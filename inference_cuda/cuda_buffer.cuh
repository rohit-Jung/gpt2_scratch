#pragma once

#include <cassert>
#include <cstdlib>
#include <cuda_runtime.h>
#include <iostream>

using namespace std;

// inline: compiler may replace the contents inside ?
inline void cudaCheck(cudaError_t err, const char* error) {
  if(err != cudaSuccess) {
    cout << error << cudaGetErrorString(err);
    exit(-1);
  }
}

template <typename T> class CudaBuffer {
  T* ptr    = nullptr;
  int n     = 0;
  int cap   = 0;
  bool owns = false;

  // default contstructor
  CudaBuffer() = default;

  // destructor
  ~CudaBuffer() { release(); }

  // do not allow implicit constructor conversion
  explicit CudaBuffer(size_t count) : n(count), cap(count), owns(false) {
    if(count == 0) return;
    cudaCheck(cudaMalloc(&ptr, count * sizeof(T)), "cudaMalloc Failed !!");
  }

  // copy host data to device
  CudaBuffer(const T* host, size_t count) {
    if(count == 0) return;
    cudaCheck(cudaMemcpy(ptr, host, count, cudaMemcpyDeviceToHost,
                         "cudaMemcpy Failed !!"));
  }

  void copyToHost(T* host) {
    cudaMemcpy(host, ptr, n * sizeof(T), cudaMemcpyDeviceToHost);
  }

private:
  // RAII
  void release() {
    if(owns && ptr) cudaFree(ptr);
    ptr  = nullptr;
    n    = 0;
    cap  = 0;
    owns = false;
  }
};
