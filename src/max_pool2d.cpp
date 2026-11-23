#include "nn/layers/max_pool2d.hpp"

#include "activate.hpp"
#include "context_impl.hpp"
#include "descriptors.hpp"
#include "ensure.hpp"
#include "nn/config.hpp"
#include "nn/error.hpp"

namespace nn {

struct MaxPool2d::Impl {
  TensorDesc x_desc;
  TensorDesc y_desc;
  PoolDesc pool;
};

MaxPool2d::MaxPool2d(Context& ctx, int kernel, int stride)
    : ctx_(&ctx), kernel_(kernel), stride_(stride), impl_(std::make_unique<Impl>()) {
  conv_out_size(kernel, kernel, stride, 0);
  impl_->pool.set_max(kernel, stride);
}

MaxPool2d::~MaxPool2d() = default;

std::vector<NamedParam> MaxPool2d::parameters() const { return {}; }

void MaxPool2d::zero_grad() {}

const Tensor& MaxPool2d::forward(const Tensor& input) {
  if (input.rank() != 4) throw Error("MaxPool2d input rank");
  const int n = input.shape()[0];
  const int c = input.shape()[1];
  const int h = input.shape()[2];
  const int w = input.shape()[3];
  const int ho = conv_out_size(h, kernel_, stride_, 0);
  const int wo = conv_out_size(w, kernel_, stride_, 0);
  impl_->x_desc.set4(n, c, h, w);
  impl_->y_desc.set4(n, c, ho, wo);
  int on = 0, oc = 0, oh = 0, ow = 0;
  check_cudnn(cudnnGetPooling2dForwardOutputDim(impl_->pool.raw, impl_->x_desc.raw, &on, &oc, &oh, &ow),
              "cudnnGetPooling2dForwardOutputDim");
  if (on != n || oc != c || oh != ho || ow != wo) throw Error("MaxPool2d output dim mismatch");
  ensure_activation(cache_x_, *ctx_, input.shape());
  ensure_activation(output_, *ctx_, {n, c, ho, wo});
  ensure_activation(cache_y_, *ctx_, output_->shape());
  const float one = 1.f;
  const float zero = 0.f;
  if (output_->dtype() == DType::BFloat16) {
    arena_reset(*ctx_);
    float* x = stage_f32(*ctx_, input);
    float* y = arena_f32(*ctx_, output_->numel());
    check_cudnn(cudnnPoolingForward(cudnn_of(*ctx_), impl_->pool.raw, &one, impl_->x_desc.raw, x,
                                    &zero, impl_->y_desc.raw, y),
                "cudnnPoolingForward");
    keep_f32(*ctx_, *cache_x_, x);
    keep_f32(*ctx_, *output_, y);
    keep_f32(*ctx_, *cache_y_, y);
    return *output_;
  }
  cache_x_->copy_from(input);
  check_cudnn(cudnnPoolingForward(cudnn_of(*ctx_), impl_->pool.raw, &one, impl_->x_desc.raw,
                                  input.data(), &zero, impl_->y_desc.raw, output_->data()),
              "cudnnPoolingForward");
  cache_y_->copy_from(*output_);
  return *output_;
}

const Tensor& MaxPool2d::backward(const Tensor& grad_output) {
  if (!cache_x_ || !cache_y_ || grad_output.shape() != cache_y_->shape()) {
    throw Error("MaxPool2d backward shape");
  }
  ensure_activation(grad_input_, *ctx_, cache_x_->shape());
  const float one = 1.f;
  const float zero = 0.f;
  if (grad_input_->dtype() == DType::BFloat16) {
    arena_reset(*ctx_);
    float* y = stage_f32(*ctx_, *cache_y_);
    float* dy = stage_f32(*ctx_, grad_output);
    float* x = stage_f32(*ctx_, *cache_x_);
    float* dx = arena_f32(*ctx_, grad_input_->numel());
    check_cudnn(cudnnPoolingBackward(cudnn_of(*ctx_), impl_->pool.raw, &one, impl_->y_desc.raw, y,
                                     impl_->y_desc.raw, dy, impl_->x_desc.raw, x, &zero,
                                     impl_->x_desc.raw, dx),
                "cudnnPoolingBackward");
    keep_f32(*ctx_, *grad_input_, dx);
    return *grad_input_;
  }
  check_cudnn(cudnnPoolingBackward(cudnn_of(*ctx_), impl_->pool.raw, &one, impl_->y_desc.raw,
                                   cache_y_->data(), impl_->y_desc.raw, grad_output.data(),
                                   impl_->x_desc.raw, cache_x_->data(), &zero, impl_->x_desc.raw,
                                   grad_input_->data()),
              "cudnnPoolingBackward");
  return *grad_input_;
}

}  // namespace nn
