#pragma once

#include "cudnn_api.hpp"
#include "nn/context.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

namespace nn {

struct ArenaBlock {
  void* ptr = nullptr;
  size_t bytes = 0;
  size_t used = 0;
};

struct Context::Impl {
  cudaStream_t stream = nullptr;
  cudnnHandle_t cudnn = nullptr;
  cublasHandle_t cublas = nullptr;
  DType activation = DType::BFloat16;
  std::vector<ArenaBlock> f32_arena;
  std::vector<ArenaBlock> bf16_arena;
};

struct ContextAccess {
  static Context::Impl& get(Context& ctx) { return *ctx.impl_; }
  static const Context::Impl& get(const Context& ctx) { return *ctx.impl_; }
};

inline cudaStream_t stream_of(Context& ctx) { return ContextAccess::get(ctx).stream; }
inline cudnnHandle_t cudnn_of(Context& ctx) { return ContextAccess::get(ctx).cudnn; }
inline cublasHandle_t cublas_of(Context& ctx) { return ContextAccess::get(ctx).cublas; }

}  // namespace nn
