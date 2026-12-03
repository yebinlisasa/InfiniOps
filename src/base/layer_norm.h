#ifndef INFINI_OPS_BASE_LAYER_NORM_H_
#define INFINI_OPS_BASE_LAYER_NORM_H_

#include <cstddef>
#include <functional>
#include <optional>
#include <vector>

#include "operator.h"
#include "tensor.h"

namespace infini::ops {

// Inference LayerNorm over the last dimension. The legacy Core training
// intermediates are deliberately not part of this operator's outputs.
class LayerNorm : public Operator<LayerNorm> {
 public:
  static constexpr bool kAutomaticDefault = true;

  // `input` and `out` share shape/dtype/device; `weight` and the optional
  // `bias` are one-dimensional affine parameters over the last dimension and
  // must match `input` on dtype and device.
  static bool Valid(const Tensor input, const Tensor weight,
                    const std::optional<Tensor> bias, const Tensor out) {
    if (input.ndim() == 0 || input.shape() != out.shape() ||
        input.size(-1) == 0 || weight.ndim() != 1 ||
        weight.size(0) != input.size(-1)) {
      return false;
    }
    if (input.dtype() != out.dtype() || input.device() != out.device() ||
        weight.device() != input.device()) {
      return false;
    }
    if (bias) {
      if (bias->ndim() != 1 || bias->size(0) != input.size(-1) ||
          bias->device() != input.device() ||
          bias->dtype() != weight.dtype()) {
        return false;
      }
    }

    return true;
  }

  static bool supports(const Tensor input, const Tensor weight,
                       const std::optional<Tensor> bias, float eps,
                       const Tensor out) {
    return Valid(input, weight, bias, out);
  }

  LayerNorm(const Tensor input, const Tensor weight,
            const std::optional<Tensor> bias, float eps, Tensor out)
      : input_meta_{input},
        weight_meta_{weight},
        bias_meta_{bias},
        out_meta_{out},
        input_shape_{input.shape()},
        input_strides_{input.strides()},
        out_shape_{out.shape()},
        out_strides_{out.strides()},
        device_{input.device()},
        eps_{eps} {
    assert(Valid(input, weight, bias, out) &&
           "Invalid LayerNorm shape, dtype or device");
    dim_ = out.size(-1);
    ndim_ = out.ndim();
  }

  virtual void operator()(const Tensor input, const Tensor weight,
                          const std::optional<Tensor> bias, float eps,
                          Tensor out) const = 0;

  virtual void operator()(const Tensor input, const Tensor weight,
                          const std::optional<Tensor> bias,
                          Tensor out) const {
    return operator()(input, weight, bias, eps_, out);
  }

 protected:
  const Tensor input_meta_, weight_meta_;
  const std::optional<Tensor> bias_meta_;
  const Tensor out_meta_;
  Tensor::Shape input_shape_;
  Tensor::Strides input_strides_;
  Tensor::Shape out_shape_;
  Tensor::Strides out_strides_;
  Device device_;
  float eps_{1e-5f};
  Tensor::Size dim_{0};
  Tensor::Size ndim_{0};
};

}  // namespace infini::ops

#endif
