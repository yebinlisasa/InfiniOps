#ifndef INFINI_OPS_ASCEND_HC_PRE_NORM_KERNEL_H_
#define INFINI_OPS_ASCEND_HC_PRE_NORM_KERNEL_H_

#include <stdexcept>

#include "base/hc_pre_norm.h"
#include "operator.h"

#ifdef INFINI_HAS_ASCEND_CUSTOM_TRANSFORMER
#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnnop/aclnn_hc_pre_norm.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
#include "native/ascend/workspace_pool_.h"
#endif

namespace infini::ops {

#ifdef INFINI_HAS_ASCEND_CUSTOM_TRANSFORMER
template <>
class Operator<HcPreNorm, Device::Type::kAscend, 0> : public HcPreNorm {
 public:
  static bool supports(Tensor y, Tensor post, Tensor comb, Tensor norm_out,
                       Tensor quant_out, Tensor quant_scale, const Tensor x,
                       const Tensor hc_fn, const Tensor hc_scale,
                       const Tensor hc_base, const Tensor gamma,
                       int64_t hc_mult, int64_t hc_sinkhorn_iters,
                       int64_t fuse_norm_mode, double norm_eps, double hc_eps) {
    const bool mode_quant = fuse_norm_mode == 1;
    const bool mode_bf16_norm = fuse_norm_mode == 1 || fuse_norm_mode == 2;
    const bool mode_f32_norm = fuse_norm_mode == 3;
    if (x.device().type() != Device::Type::kAscend ||
        x.dtype() != DataType::kBFloat16 || y.dtype() != DataType::kBFloat16 ||
        norm_out.dtype() != DataType::kBFloat16 ||
        post.dtype() != DataType::kFloat32 ||
        comb.dtype() != DataType::kFloat32 ||
        hc_fn.dtype() != DataType::kFloat32 ||
        hc_scale.dtype() != DataType::kFloat32 ||
        hc_base.dtype() != DataType::kFloat32 || y.device() != x.device() ||
        norm_out.device() != x.device() || post.device() != x.device() ||
        comb.device() != x.device() || hc_fn.device() != x.device() ||
        hc_scale.device() != x.device() || hc_base.device() != x.device() ||
        gamma.device() != x.device() ||
        (x.ndim() != 3 && x.ndim() != 4) || hc_mult != 4 ||
        hc_sinkhorn_iters <= 0 || norm_eps < 0.0 || hc_eps < 0.0 ||
        !x.IsContiguous() || !y.IsContiguous() || !norm_out.IsContiguous() ||
        !post.IsContiguous() || !comb.IsContiguous() ||
        !hc_fn.IsContiguous() || !hc_scale.IsContiguous() ||
        !hc_base.IsContiguous() || !gamma.IsContiguous() ||
        !(mode_bf16_norm || mode_f32_norm)) {
      return false;
    }
    if ((mode_bf16_norm && gamma.dtype() != DataType::kBFloat16) ||
        (mode_f32_norm && gamma.dtype() != DataType::kFloat32)) {
      return false;
    }
    const auto hc_axis = x.ndim() == 4 ? 2 : 1;
    const auto d_axis = x.ndim() == 4 ? 3 : 2;
    const auto d = x.shape()[d_axis];
    if (x.shape()[hc_axis] != 4 || (d != 4096 && d != 7168) ||
        hc_fn.shape() != Tensor::Shape{24, 4 * d} ||
        hc_scale.shape() != Tensor::Shape{3} ||
        hc_base.shape() != Tensor::Shape{24} ||
        gamma.shape() != Tensor::Shape{d}) {
      return false;
    }
    Tensor::Shape y_shape;
    Tensor::Shape post_shape;
    Tensor::Shape comb_shape;
    size_t rows = 0;
    if (x.ndim() == 3) {
      const auto tokens = x.shape()[0];
      rows = tokens;
      y_shape = Tensor::Shape{tokens, d};
      post_shape = Tensor::Shape{tokens, 4};
      comb_shape = Tensor::Shape{tokens, 4, 4};
    } else {
      const auto batch = x.shape()[0];
      const auto sequence = x.shape()[1];
      rows = batch * sequence;
      y_shape = Tensor::Shape{batch, sequence, d};
      post_shape = Tensor::Shape{batch, sequence, 4};
      comb_shape = Tensor::Shape{batch, sequence, 4, 4};
    }
    if (y.shape() != y_shape || norm_out.shape() != y_shape ||
        post.shape() != post_shape || comb.shape() != comb_shape) {
      return false;
    }
    if (mode_quant) {
      if (quant_out.device() != x.device() ||
          quant_out.dtype() != DataType::kInt8 ||
          quant_out.shape() != y_shape || !quant_out.IsContiguous() ||
          quant_scale.device() != x.device() ||
          quant_scale.dtype() != DataType::kFloat32 ||
          quant_scale.numel() != rows || !quant_scale.IsContiguous()) {
        return false;
      }
    }
    return true;
  }

  Operator(Tensor y, Tensor post, Tensor comb, Tensor norm_out,
           Tensor quant_out, Tensor quant_scale, const Tensor x,
           const Tensor hc_fn, const Tensor hc_scale, const Tensor hc_base,
           const Tensor gamma, int64_t hc_mult, int64_t hc_sinkhorn_iters,
           int64_t fuse_norm_mode, double norm_eps, double hc_eps)
      : HcPreNorm(y, post, comb, norm_out, quant_out, quant_scale, x, hc_fn,
                  hc_scale, hc_base, gamma, hc_mult, hc_sinkhorn_iters,
                  fuse_norm_mode, norm_eps, hc_eps),
        y_cache_(y),
        post_cache_(post),
        comb_cache_(comb),
        norm_out_cache_(norm_out),
        quant_out_cache_(quant_out),
        quant_scale_cache_(quant_scale),
        x_cache_(x),
        hc_fn_cache_(hc_fn),
        hc_scale_cache_(hc_scale),
        hc_base_cache_(hc_base),
        gamma_cache_(gamma),
        hc_mult_(hc_mult),
        hc_sinkhorn_iters_(hc_sinkhorn_iters),
        fuse_norm_mode_(fuse_norm_mode),
        norm_eps_(norm_eps),
        hc_eps_(hc_eps),
        t_y_(y_cache_.get(y.data())),
        t_post_(post_cache_.get(post.data())),
        t_comb_(comb_cache_.get(comb.data())),
        t_norm_out_(norm_out_cache_.get(norm_out.data())),
        t_x_(x_cache_.get(const_cast<void*>(x.data()))),
        t_hc_fn_(hc_fn_cache_.get(const_cast<void*>(hc_fn.data()))),
        t_hc_scale_(hc_scale_cache_.get(const_cast<void*>(hc_scale.data()))),
        t_hc_base_(hc_base_cache_.get(const_cast<void*>(hc_base.data()))),
        t_gamma_(gamma_cache_.get(const_cast<void*>(gamma.data()))) {
    if (!supports(y, post, comb, norm_out, quant_out, quant_scale, x, hc_fn,
                  hc_scale, hc_base, gamma, hc_mult, hc_sinkhorn_iters,
                  fuse_norm_mode, norm_eps, hc_eps)) {
      throw std::invalid_argument("unsupported Ascend HcPreNorm operands");
    }
    if (fuse_norm_mode_ == 1) {
      t_quant_out_ = quant_out_cache_.get(quant_out.data());
      t_quant_scale_ = quant_scale_cache_.get(quant_scale.data());
    }
    ascend::CheckAcl(
        aclnnHcPreNormGetWorkspaceSize(
            t_x_, t_hc_fn_, t_hc_scale_, t_hc_base_, nullptr,
            fuse_norm_mode_ == 3 ? nullptr : t_gamma_,
            fuse_norm_mode_ == 3 ? t_gamma_ : nullptr, hc_mult_,
            hc_sinkhorn_iters_, hc_eps_, norm_eps_, fuse_norm_mode_, t_y_,
            t_post_, t_comb_, nullptr, t_norm_out_, t_quant_out_,
            t_quant_scale_, &workspace_size_, &executor_),
        "HcPreNorm workspace query");
    ascend::CheckAcl(aclSetAclOpExecutorRepeatable(executor_),
                     "HcPreNorm repeatable executor");
  }

  ~Operator() {
    if (!ascend::IsAclRuntimeAlive()) return;
    y_cache_.release();
    post_cache_.release();
    comb_cache_.release();
    norm_out_cache_.release();
    quant_out_cache_.release();
    quant_scale_cache_.release();
    x_cache_.release();
    hc_fn_cache_.release();
    hc_scale_cache_.release();
    hc_base_cache_.release();
    gamma_cache_.release();
  }

  bool capture_safe() const override { return true; }

  void operator()(Tensor y, Tensor post, Tensor comb, Tensor norm_out,
                  Tensor quant_out, Tensor quant_scale, const Tensor x,
                  const Tensor hc_fn, const Tensor hc_scale,
                  const Tensor hc_base, const Tensor gamma, int64_t hc_mult,
                  int64_t hc_sinkhorn_iters, int64_t fuse_norm_mode,
                  double norm_eps, double hc_eps) const override {
    if (!supports(y, post, comb, norm_out, quant_out, quant_scale, x, hc_fn,
                  hc_scale, hc_base, gamma, hc_mult, hc_sinkhorn_iters,
                  fuse_norm_mode, norm_eps, hc_eps)) {
      throw std::invalid_argument("unsupported Ascend HcPreNorm operands");
    }
    ascend::CheckAcl(
        AclSetInputTensorAddr(executor_, 0, t_x_, const_cast<void*>(x.data())),
        "HcPreNorm x address");
    ascend::CheckAcl(AclSetInputTensorAddr(executor_, 1, t_hc_fn_,
                                           const_cast<void*>(hc_fn.data())),
                     "HcPreNorm hc_fn address");
    ascend::CheckAcl(AclSetInputTensorAddr(executor_, 2, t_hc_scale_,
                                           const_cast<void*>(hc_scale.data())),
                     "HcPreNorm hc_scale address");
    ascend::CheckAcl(AclSetInputTensorAddr(executor_, 3, t_hc_base_,
                                           const_cast<void*>(hc_base.data())),
                     "HcPreNorm hc_base address");
    const int64_t gamma_index = fuse_norm_mode_ == 3 ? 6 : 5;
    ascend::CheckAcl(
        AclSetInputTensorAddr(executor_, gamma_index, t_gamma_,
                              const_cast<void*>(gamma.data())),
        "HcPreNorm gamma address");
    ascend::CheckAcl(AclSetOutputTensorAddr(executor_, 0, t_y_, y.data()),
                     "HcPreNorm y address");
    ascend::CheckAcl(AclSetOutputTensorAddr(executor_, 1, t_post_, post.data()),
                     "HcPreNorm post address");
    ascend::CheckAcl(AclSetOutputTensorAddr(executor_, 2, t_comb_, comb.data()),
                     "HcPreNorm comb address");
    ascend::CheckAcl(
        AclSetOutputTensorAddr(executor_, 4, t_norm_out_, norm_out.data()),
        "HcPreNorm norm_out address");
    if (fuse_norm_mode_ == 1) {
      ascend::CheckAcl(
          AclSetOutputTensorAddr(executor_, 5, t_quant_out_, quant_out.data()),
          "HcPreNorm quant_out address");
      ascend::CheckAcl(
          AclSetOutputTensorAddr(executor_, 6, t_quant_scale_,
                                 quant_scale.data()),
          "HcPreNorm quant_scale address");
    }

    auto stream = static_cast<aclrtStream>(stream_);
    auto& arena = ascend::GetWorkspacePool().Ensure(stream, workspace_size_,
                                                    "hc_pre_norm");
    ascend::CheckAcl(
        aclnnHcPreNorm(arena.buf, workspace_size_, executor_, stream),
        "HcPreNorm execution");
  }

 private:
  mutable ascend::AclTensorCache y_cache_;
  mutable ascend::AclTensorCache post_cache_;
  mutable ascend::AclTensorCache comb_cache_;
  mutable ascend::AclTensorCache norm_out_cache_;
  mutable ascend::AclTensorCache quant_out_cache_;
  mutable ascend::AclTensorCache quant_scale_cache_;
  mutable ascend::AclTensorCache x_cache_;
  mutable ascend::AclTensorCache hc_fn_cache_;
  mutable ascend::AclTensorCache hc_scale_cache_;
  mutable ascend::AclTensorCache hc_base_cache_;
  mutable ascend::AclTensorCache gamma_cache_;
  int64_t hc_mult_;
  int64_t hc_sinkhorn_iters_;
  int64_t fuse_norm_mode_;
  double norm_eps_;
  double hc_eps_;
  aclTensor* t_y_{nullptr};
  aclTensor* t_post_{nullptr};
  aclTensor* t_comb_{nullptr};
  aclTensor* t_norm_out_{nullptr};
  aclTensor* t_quant_out_{nullptr};
  aclTensor* t_quant_scale_{nullptr};
  aclTensor* t_x_{nullptr};
  aclTensor* t_hc_fn_{nullptr};
  aclTensor* t_hc_scale_{nullptr};
  aclTensor* t_hc_base_{nullptr};
  aclTensor* t_gamma_{nullptr};
  mutable aclOpExecutor* executor_{nullptr};
  mutable uint64_t workspace_size_{0};
};
#else
template <>
class Operator<HcPreNorm, Device::Type::kAscend, 0> : public HcPreNorm {
 public:
  template <typename... Args>
  static bool supports(const Args&...) {
    return false;
  }

  Operator(Tensor y, Tensor post, Tensor comb, Tensor norm_out,
           Tensor quant_out, Tensor quant_scale, const Tensor x,
           const Tensor hc_fn, const Tensor hc_scale, const Tensor hc_base,
           const Tensor gamma, int64_t hc_mult, int64_t hc_sinkhorn_iters,
           int64_t fuse_norm_mode, double norm_eps, double hc_eps)
      : HcPreNorm(y, post, comb, norm_out, quant_out, quant_scale, x, hc_fn,
                  hc_scale, hc_base, gamma, hc_mult, hc_sinkhorn_iters,
                  fuse_norm_mode, norm_eps, hc_eps) {
    throw std::runtime_error("HcPreNorm requires INFINI_ASCEND_CUSTOM_OPAPI_ROOT");
  }

  void operator()(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor,
                  const Tensor, const Tensor, const Tensor, const Tensor,
                  const Tensor, int64_t, int64_t, int64_t, double,
                  double) const override {
    throw std::runtime_error("HcPreNorm Ascend provider is unavailable");
  }
};
#endif

}  // namespace infini::ops

#endif

