#ifndef INFINI_OPS_BASE_HC_PRE_NORM_H_
#define INFINI_OPS_BASE_HC_PRE_NORM_H_

#include <cstdint>

#include "operator.h"
#include "tensor.h"

namespace infini::ops {

class HcPreNorm : public Operator<HcPreNorm> {
 public:
  static constexpr bool kAutomaticDefault = true;

  HcPreNorm(Tensor y, Tensor post, Tensor comb, Tensor norm_out,
            Tensor quant_out, Tensor quant_scale, const Tensor x,
            const Tensor hc_fn, const Tensor hc_scale, const Tensor hc_base,
            const Tensor gamma, int64_t hc_mult, int64_t hc_sinkhorn_iters,
            int64_t fuse_norm_mode, double norm_eps, double hc_eps) {}

  virtual void operator()(Tensor y, Tensor post, Tensor comb, Tensor norm_out,
                          Tensor quant_out, Tensor quant_scale, const Tensor x,
                          const Tensor hc_fn, const Tensor hc_scale,
                          const Tensor hc_base, const Tensor gamma,
                          int64_t hc_mult, int64_t hc_sinkhorn_iters,
                          int64_t fuse_norm_mode, double norm_eps,
                          double hc_eps) const = 0;
};

}  // namespace infini::ops

#endif

