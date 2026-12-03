#ifndef INFINI_OPS_ASCEND_COPY_KERNEL_H_
#define INFINI_OPS_ASCEND_COPY_KERNEL_H_

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnn_copy.h"
#include "base/copy.h"
#include "native/ascend/common.h"
#include "native/ascend/workspace_pool_.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<Copy, Device::Type::kAscend> : public Copy {
 public:
  Operator(const Tensor src, const bool non_blocking, Tensor out)
      : Copy(src, non_blocking, out),
        in_cache_(BroadcastView(src, out)),
        out_cache_(out) {}

  bool capture_safe() const override { return true; }

  void operator()(const Tensor src, const bool /*non_blocking*/,
                  Tensor out) const override {
    if (output_size_ == 0) return;

    auto stream = static_cast<aclrtStream>(stream_);

    // Byte-move fast path: identical dtypes, no broadcast, and both sides
    // contiguous means the copy is a plain memmove over `numel * elem`.
    //
    // Rationale for bypassing aclnn: `aclnnInplaceCopy` funnels into
    // `l0op::ViewCopy` -> `l0op::TensorMoveAiCore` -> `CreatAiCoreKernelLauncher`
    // -> `op::internal::BuildGraph` -> `BlockCache::CacheAllocImpl`. On CANN
    // 9.1.0 `BlockCache` is a 296-byte `thread_local`; its first access on a
    // worker thread reads an uninitialised free-list head (observed value
    // 0x1000) and dereferences it, segfaulting at `CacheAllocImpl+0x24c`.
    // Only the first thread to reach the op dies because the rest reuse the
    // already-warm entry, which is why exactly one of eight ranks crashed.
    // A byte move never enters the graph build path, so it sidesteps the
    // defect entirely; it is also cheaper for a plain elementwise copy.
    if (input_type_ == out_type_ && is_input_contiguous_ &&
        is_out_contiguous_ && src.shape() == out.shape() &&
        !out.HasBroadcastDim()) {
      const auto bytes = static_cast<size_t>(output_size_) *
                         static_cast<size_t>(src.element_size());
      ascend::CheckAcl(aclrtMemcpyAsync(out.data(), bytes, src.data(), bytes,
                                        ACL_MEMCPY_DEVICE_TO_DEVICE, stream),
                       "Copy device-to-device memcpy");
      return;
    }

    auto t_in = in_cache_.get(const_cast<void*>(src.data()));
    auto t_out = out_cache_.get(out.data());

    // InplaceCopy executors are consumed by CANN even after marking them
    // repeatable. Reusing the pointer causes a double-free or use-after-free
    // on a later model layer, so acquire an executor for every invocation.
    aclOpExecutor* executor = nullptr;
    uint64_t workspace_size = 0;
    aclnnInplaceCopyGetWorkspaceSize(t_out, t_in, &workspace_size, &executor);

    auto& arena = ascend::GetWorkspacePool().Ensure(stream, workspace_size);
    aclnnInplaceCopy(arena.buf, workspace_size, executor, stream);
  }

 private:
  static Tensor BroadcastView(const Tensor src, const Tensor out) {
    return Tensor{const_cast<void*>(src.data()), out.shape(), src.dtype(),
                  src.device(), BroadcastStrides(src, out)};
  }

  // Descriptors must outlive the asynchronous ACLNN call. The cached
  // operator owns them, while each invocation still gets a fresh executor.
  mutable ascend::AclTensorCache in_cache_;

  mutable ascend::AclTensorCache out_cache_;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_ASCEND_COPY_KERNEL_H_
