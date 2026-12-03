#ifndef INFINI_OPS_ASCEND_LAYER_NORM_KERNEL_H_
#define INFINI_OPS_ASCEND_LAYER_NORM_KERNEL_H_

#include <cstdint>
#include <mutex>
#include <optional>
#include <vector>

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnn_copy.h"
#include "aclnn_layer_norm.h"
#include "aclnnop/aclnn_cast.h"
#include "base/layer_norm.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
#include "native/ascend/workspace_pool_.h"
#include "operator.h"

namespace infini::ops {

// `LayerNorm` over the last dimension on Ascend, backed by CANN's
// `aclnnLayerNorm`.
//
// CANN requires `input`, `weight` and `bias` to share one dtype, so a non-fp32
// parameter is cast to fp32 before the normalization.  Mean / rstd are the
// training intermediates of the ATen op and are deliberately not produced: the
// base operator only exposes the normalized output.
//
// Two CANN details drive the implementation and are easy to get wrong:
//
//   * A repeatable `aclOpExecutor` whose operands were seeded with `nullptr`
//     produces all-NaN output for `aclnnLayerNorm` on CANN 9.1, and re-binding
//     data addresses through `AclSetTensorAddr` / `AclSetInputTensorAddr` on a
//     repeatable LayerNorm executor does not reliably take effect.  Every call
//     therefore runs one `GetWorkspaceSize` + execute pair built from the real
//     operand descriptors (a `GetWorkspaceSize` costs a few microseconds and
//     keeps the semantics identical to a first call).
//   * `aclCreateTensor` does not copy the shape/stride/storage arrays, so every
//     descriptor must be built from storage owned by an `AclTensorCache` member
//     instead of from temporary vectors.
template <>
class Operator<LayerNorm, Device::Type::kAscend> : public LayerNorm {
 public:
  static bool supports(const Tensor input, const Tensor weight,
                       const std::optional<Tensor> bias, float,
                       const Tensor out) {
    return Valid(input, weight, bias, out) && input.ndim() >= 2 &&
           input.strides().back() == 1 && out.strides().back() == 1 &&
           weight.strides().back() == 1;
  }

  Operator(const Tensor input, const Tensor weight,
           const std::optional<Tensor> bias, float eps, Tensor out)
      : LayerNorm(input, weight, bias, eps, out), eps_{eps} {
    assert(ndim_ >= 2 && "`LayerNorm` Ascend path requires rank >= 2");
    assert(input.strides().back() == 1 && out.strides().back() == 1 &&
           "`LayerNorm` Ascend path requires a contiguous last dimension");

    needs_input_staging_ = !input.IsContiguous();
    needs_out_staging_ = !out.IsContiguous();
    tensor_bytes_ = input.numel() * kDataTypeToSize.at(input.dtype());

    auto acl_in_dtype = ascend::ToAclDtype(input.dtype());
    auto acl_out_dtype = ascend::ToAclDtype(out.dtype());
    if (needs_input_staging_) {
      strided_in_cache_ = ascend::AclTensorCache(input);
      norm_in_cache_ = ascend::AclTensorCache(shape_vector(input), acl_in_dtype,
                                              nullptr);
    } else {
      norm_in_cache_ = ascend::AclTensorCache(input);
    }
    if (needs_out_staging_) {
      strided_out_cache_ = ascend::AclTensorCache(out);
      norm_out_cache_ =
          ascend::AclTensorCache(shape_vector(out), acl_out_dtype, nullptr);
    } else {
      norm_out_cache_ = ascend::AclTensorCache(out);
    }

    // CANN's `aclnnLayerNorm` takes one dtype for input/weight/bias.  Cast the
    // affine parameters to fp32 unless they already match fp32, so a mixed
    // fp16/bf16 activation with fp32 parameters layout stays supported.
    has_bias_ = bias.has_value();
    needs_param_cast_ = weight.dtype() != DataType::kFloat32;
    weight_cache_ = ascend::AclTensorCache(weight);
    if (bias) {
      bias_cache_ = ascend::AclTensorCache(*bias);
    }
    if (needs_param_cast_) {
      param_bytes_ = static_cast<size_t>(dim_) * sizeof(float);
      auto ret = aclrtMalloc(&weight_fp32_data_, param_bytes_,
                             ACL_MEM_MALLOC_NORMAL_ONLY);
      ascend::CheckAcl(ret, "LayerNorm cast weight allocation");
      weight_fp32_cache_ = ascend::AclTensorCache(param_shape_vector(),
                                                  ACL_FLOAT, weight_fp32_data_);
      if (bias) {
        ret = aclrtMalloc(&bias_fp32_data_, param_bytes_,
                          ACL_MEM_MALLOC_NORMAL_ONLY);
        ascend::CheckAcl(ret, "LayerNorm cast bias allocation");
        bias_fp32_cache_ = ascend::AclTensorCache(param_shape_vector(),
                                                  ACL_FLOAT, bias_fp32_data_);
      }
    }

    normalized_shape_ = param_shape_vector();
    normalized_shape_desc_ = aclCreateIntArray(
        normalized_shape_.data(),
        static_cast<int64_t>(normalized_shape_.size()));
    assert(normalized_shape_desc_ != nullptr &&
           "`LayerNorm` normalizedShape creation failed.");
  }

  ~Operator() {
    if (!ascend::IsAclRuntimeAlive()) return;

    norm_in_cache_.release();
    weight_cache_.release();
    bias_cache_.release();
    norm_out_cache_.release();
    weight_fp32_cache_.release();
    bias_fp32_cache_.release();
    if (weight_fp32_data_) {
      ascend::CheckAcl(aclrtFree(weight_fp32_data_),
                       "LayerNorm cast weight release");
    }
    if (bias_fp32_data_) {
      ascend::CheckAcl(aclrtFree(bias_fp32_data_),
                       "LayerNorm cast bias release");
    }
    if (normalized_shape_desc_) {
      aclDestroyIntArray(normalized_shape_desc_);
      normalized_shape_desc_ = nullptr;
    }
  }

  Operator(const Operator&) = delete;
  Operator& operator=(const Operator&) = delete;

  // Each invocation issues a fresh executor, so no graph capture.
  bool capture_safe() const override { return false; }

  void operator()(const Tensor input, const Tensor weight,
                  const std::optional<Tensor> bias, float eps,
                  Tensor out) const override {
    auto stream = static_cast<aclrtStream>(stream_);
    void* input_data = mutable_data(input);
    void* out_data = mutable_data(out);

    if (needs_input_staging_) {
      auto& staging = ascend::GetWorkspacePool().Ensure(stream, tensor_bytes_,
                                                        "layer_norm_input");
      CopyTensor(norm_in_cache_.get(staging.buf),
                 strided_in_cache_.get(input_data), stream);
      input_data = staging.buf;
    }
    if (needs_out_staging_) {
      auto& staging = ascend::GetWorkspacePool().Ensure(stream, tensor_bytes_,
                                                        "layer_norm_output");
      out_data = staging.buf;
    }

    auto t_in = norm_in_cache_.get(input_data);
    auto t_out = norm_out_cache_.get(out_data);
    aclTensor* t_weight;
    aclTensor* t_bias = nullptr;

    if (needs_param_cast_) {
      RunCast(weight_cache_.get(mutable_data(weight)),
              weight_fp32_cache_.get(weight_fp32_data_), stream);
      t_weight = weight_fp32_cache_.get(weight_fp32_data_);
      if (bias) {
        RunCast(bias_cache_.get(mutable_data(*bias)),
                bias_fp32_cache_.get(bias_fp32_data_), stream);
        t_bias = bias_fp32_cache_.get(bias_fp32_data_);
      }
    } else {
      t_weight = weight_cache_.get(mutable_data(weight));
      if (bias) {
        t_bias = bias_cache_.get(mutable_data(*bias));
      }
    }

    aclOpExecutor* executor = nullptr;
    uint64_t workspace_size = 0;
    ascend::CheckAcl(
        aclnnLayerNormGetWorkspaceSize(t_in, normalized_shape_desc_, t_weight,
                                       t_bias, static_cast<double>(eps), t_out,
                                       /*meanOutOptional=*/nullptr,
                                       /*rstdOutOptional=*/nullptr,
                                       &workspace_size, &executor),
        "LayerNorm workspace query");

    auto& arena = ascend::GetWorkspacePool().Ensure(stream, workspace_size,
                                                    "layer_norm");
    ascend::CheckAcl(
        aclnnLayerNorm(arena.buf, workspace_size, executor, stream),
        "LayerNorm execution");
    // The very first Ascend kernel executed in a process triggers a one-time
    // CANN lazy initialisation; when LayerNorm is that first kernel its
    // result can silently drop the bias / act on stale data.  Drain it once
    // per process so the first user-visible call is correct.  Subsequent
    // calls skip this branch entirely.
    static std::once_flag first_execution;
    std::call_once(first_execution, [&] {
      ascend::CheckAcl(aclrtSynchronizeStream(stream),
                       "LayerNorm first-call synchronisation");
    });
    // The executor is intentionally not destroyed: `aclDestroyAclOpExecutor`
    // aborts with "double free" on CANN 9.1 whenever it still references
    // descriptors (`64c367c`).  It is a few hundred bytes per call; see the
    // upstream discussion before changing this.

    if (needs_out_staging_) {
      CopyTensor(strided_out_cache_.get(out_data), t_out, stream);
    }
  }

 private:
  static std::vector<int64_t> shape_vector(const Tensor& t) {
    return std::vector<int64_t>(t.shape().begin(), t.shape().end());
  }

  std::vector<int64_t> param_shape_vector() const {
    return {static_cast<int64_t>(dim_)};
  }

  static void* mutable_data(const Tensor& t) {
    return const_cast<void*>(t.data());
  }

  void RunCast(aclTensor* src, aclTensor* dst, aclrtStream stream) const {
    aclOpExecutor* executor = nullptr;
    uint64_t workspace_size = 0;
    ascend::CheckAcl(aclnnCastGetWorkspaceSize(src, ACL_FLOAT, dst,
                                               &workspace_size, &executor),
                     "LayerNorm parameter cast workspace query");
    auto& arena = ascend::GetWorkspacePool().Ensure(stream, workspace_size,
                                                    "layer_norm_cast");
    ascend::CheckAcl(aclnnCast(arena.buf, workspace_size, executor, stream),
                     "LayerNorm parameter cast execution");
  }

  void CopyTensor(aclTensor* dst, const aclTensor* src,
                  aclrtStream stream) const {
    aclOpExecutor* executor = nullptr;
    uint64_t workspace_size = 0;
    auto status =
        aclnnInplaceCopyGetWorkspaceSize(dst, src, &workspace_size, &executor);
    ascend::CheckAcl(status, "LayerNorm copy workspace query");
    auto& arena = ascend::GetWorkspacePool().Ensure(stream, workspace_size,
                                                    "layer_norm_copy");
    status = aclnnInplaceCopy(arena.buf, workspace_size, executor, stream);
    ascend::CheckAcl(status, "LayerNorm staging copy");
  }

  mutable ascend::AclTensorCache strided_in_cache_;
  mutable ascend::AclTensorCache strided_out_cache_;
  mutable ascend::AclTensorCache norm_in_cache_;
  mutable ascend::AclTensorCache weight_cache_;
  mutable ascend::AclTensorCache bias_cache_;
  mutable ascend::AclTensorCache norm_out_cache_;
  mutable ascend::AclTensorCache weight_fp32_cache_;
  mutable ascend::AclTensorCache bias_fp32_cache_;
  bool has_bias_{false};
  bool needs_input_staging_{false};
  bool needs_out_staging_{false};
  bool needs_param_cast_{false};
  uint64_t tensor_bytes_{0};
  size_t param_bytes_{0};
  void* weight_fp32_data_{nullptr};
  void* bias_fp32_data_{nullptr};
  std::vector<int64_t> normalized_shape_;
  aclIntArray* normalized_shape_desc_{nullptr};
  float eps_{1e-5f};
};

}  // namespace infini::ops

#endif
