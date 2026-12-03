#ifndef INFINI_OPS_ASCEND_ARGMAX_KERNEL_H_
#define INFINI_OPS_ASCEND_ARGMAX_KERNEL_H_

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnnop/aclnn_max_dim.h"
#include "base/argmax.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
#include "native/ascend/workspace_pool_.h"
#include "operator.h"

namespace infini::ops {

// Greedy sampling reduction along the vocabulary dimension.
//
// `aclnnArgMax` accepts only FLOAT and FLOAT16, which forced a manual BF16
// promotion buffer built through `aclCreateTensor`. That descriptor was
// rejected by the framework with ACLNN_ERR_PARAM_INVALID (161001) even though
// the very same view/storage/dtype/dim combination is accepted by the
// framework's own tensor construction, so the reduction now goes through
// `aclnnMaxDim`, which takes BFLOAT16 directly. Keeping the input as the
// caller's own descriptor removes the promotion buffer entirely.
template <>
class Operator<Argmax, Device::Type::kAscend> : public Argmax {
 public:
  Operator(const Tensor input, const std::optional<int64_t> dim,
           const bool keepdim, Tensor out)
      : Argmax(input, dim, keepdim, out),
        input_cache_(input),
        out_cache_(out) {
    // Accepted forms: a rank-1 vocabulary row (implicit or explicit dim 0), or
    // `[rows, vocab]` reduced along dim 1. The index tensor carries one element
    // per row and stays at least rank 1 because a rank-0 `out` is rejected.
    const bool one_row =
        input.ndim() == 1 &&
        (!dim.has_value() || *dim == 0 || *dim == -1);
    const bool batched_rows = input.ndim() == 2 && dim.has_value() &&
                              (*dim == 1 || *dim == -1);
    assert((one_row || batched_rows) && input.numel() > 0 &&
           input.IsContiguous() && !keepdim && out.ndim() == 1 &&
           out.numel() == input.size(0) &&
           out.dtype() == DataType::kInt64 &&
           (input.dtype() == DataType::kFloat16 ||
            input.dtype() == DataType::kBFloat16 ||
            input.dtype() == DataType::kFloat32) &&
           "Ascend `Argmax` provider supports contiguous float rows");
    reduction_dim_ = one_row ? 0 : static_cast<int64_t>(input.ndim() - 1);

    // `aclnnMaxDim` reports both the maximum and its index. Only the index is
    // consumed here, so the value output is a small scratch buffer. It must use
    // the same dtype and shape as `self` reduced with keepdim=true, otherwise
    // the framework rejects the pair with ACLNN_ERR_PARAM_INVALID (161002).
    const auto value_count = std::max<int64_t>(1, out.numel());
    const auto value_bytes =
        value_count * static_cast<int64_t>(input.dtype() == DataType::kFloat32
                                               ? 4
                                               : 2);
    ascend::CheckAcl(
        aclrtMalloc(&values_data_, value_bytes, ACL_MEM_MALLOC_NORMAL_ONLY),
        "Argmax value buffer allocation");
    // Rank-1 `[rows]` shape keeps the descriptor rank >= 1 so `aclCreateTensor`
    // cannot fall back to a null tensor (surfacing as 161001).
    values_cache_ = ascend::AclTensorCache(
        std::vector<int64_t>{value_count}, ascend::ToAclDtype(input.dtype()),
        values_data_);
  }

  ~Operator() {
    if (!ascend::IsAclRuntimeAlive()) return;

    input_cache_.release();
    out_cache_.release();
    values_cache_.release();
    aclrtFree(values_data_);
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor input, const std::optional<int64_t> dim,
                  const bool keepdim, Tensor out) const override {
    (void)dim;
    (void)keepdim;
    auto stream = static_cast<aclrtStream>(stream_);
    auto t_input = input_cache_.get(const_cast<void*>(input.data()));
    auto t_out = out_cache_.get(out.data());
    auto t_values = values_cache_.get(values_data_);

    // The executor is built for this call only. `aclSetAclOpExecutorRepeatable`
    // is not relied on: when the framework declines it the executor is released
    // inside the first run, and reusing it then double-frees.
    aclOpExecutor* executor = nullptr;
    uint64_t ws_size = 0;
    // A rank-0 output cannot be described by `aclCreateTensor` (it returns a
    // null tensor, which surfaces as ACLNN_ERR_PARAM_NULLPTR 161001), so the
    // reduced dimension is kept: `[vocab]` with dim 0 and keepdim=true yields a
    // rank-1 `[1]` result that matches the caller's index tensor exactly.
    ascend::CheckAcl(
        aclnnMaxDimGetWorkspaceSize(t_input, reduction_dim_, true, t_values,
                                    t_out, &ws_size, &executor),
        "Argmax workspace query");

    // `WorkspacePool::Ensure` leaves `arena.buf` null when the requested size
    // is zero (`NextCapacity` returns 0 and nothing is allocated), and the
    // framework rejects a null workspace even when it declares none: the
    // reduction then fails with ACLNN_ERR_PARAM_NULLPTR (161001). Request a
    // minimal arena so the pointer handed to the executor is always valid.
    const uint64_t arena_bytes = ws_size > 0 ? ws_size : kMinWorkspaceBytes;
    auto& arena = ascend::GetWorkspacePool().Ensure(
        stream, arena_bytes, "argmax_reduce_workspace");
    ascend::CheckAcl(aclnnMaxDim(arena.buf, ws_size, executor, stream),
                     "Argmax execution");
    aclDestroyAclOpExecutor(executor);
  }

 private:
  static constexpr uint64_t kMinWorkspaceBytes = 64;

  mutable ascend::AclTensorCache input_cache_;
  mutable ascend::AclTensorCache out_cache_;
  mutable ascend::AclTensorCache values_cache_;
  void* values_data_{nullptr};
  int64_t reduction_dim_{0};
};

}  // namespace infini::ops

#endif  // INFINI_OPS_ASCEND_ARGMAX_KERNEL_H_
