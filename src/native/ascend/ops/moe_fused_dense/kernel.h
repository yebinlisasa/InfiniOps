#ifndef INFINI_OPS_ASCEND_MOE_FUSED_DENSE_KERNEL_H_
#define INFINI_OPS_ASCEND_MOE_FUSED_DENSE_KERNEL_H_

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <optional>
#include <vector>

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnnop/aclnn_gather.h"
#include "aclnnop/aclnn_gemm.h"
#if __has_include("aclnnop/aclnn_inplace_index_add.h")
#include "aclnnop/aclnn_inplace_index_add.h"
#define INFINI_OPS_HAS_INPLACE_INDEX_ADD 1
#else
#include "aclnnop/aclnn_index_add.h"
#endif
#include "aclnnop/aclnn_mul.h"
#include "aclnnop/aclnn_silu.h"
#include "aclnnop/aclnn_zero.h"
#include "base/moe_fused_dense.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
#include "native/ascend/workspace_pool_.h"
#include "operator.h"

namespace infini::ops {

namespace ascend_moe_fused_dense_detail {

// 一次性执行一个 aclnn 算子：新建 executor -> 取 workspace -> 下发。
// executor 交给 CANN 回收（与 copy/kernel.h 的做法一致，避免 repeatable 带来的 double-free）。
template <class GetWs, class Exec>
inline void RunAclnn(GetWs get_ws, Exec exec, aclrtStream stream, const char *name) {
  uint64_t ws = 0;
  aclOpExecutor *executor = nullptr;
  ascend::CheckAcl(get_ws(&ws, &executor), name);
  auto &arena = ascend::GetWorkspacePool().Ensure(stream, ws);
  ascend::CheckAcl(exec(arena.buf, ws, executor, stream), name);
}

inline uint16_t F32ToBf16(float f) {
  uint32_t x;
  std::memcpy(&x, &f, sizeof(x));
  const uint32_t r = (x + 0x7fffu + ((x >> 16) & 1u)) >> 16;
  return static_cast<uint16_t>(r);
}

inline uint16_t F32ToFp16(float f) {
  __fp16 h = static_cast<__fp16>(f);
  uint16_t out;
  std::memcpy(&out, &h, sizeof(out));
  return out;
}

class DeviceBuffer {
 public:
  DeviceBuffer() = default;
  ~DeviceBuffer() { Release(); }
  void Ensure(size_t bytes) {
    if (bytes_ >= bytes && ptr_ != nullptr) return;
    Release();
    bytes_ = std::max<size_t>(bytes, 512);
    ascend::CheckAcl(aclrtMalloc(&ptr_, bytes_, ACL_MEM_MALLOC_NORMAL_ONLY),
                     "MoeFusedDense aclrtMalloc");
  }
  void *get() const { return ptr_; }
  void Release() {
    if (ptr_ != nullptr && ascend::IsAclRuntimeAlive()) {
      aclrtFree(ptr_);
    }
    ptr_ = nullptr;
    bytes_ = 0;
  }
 private:
  void *ptr_{nullptr};
  size_t bytes_{0};
};

}  // namespace ascend_moe_fused_dense_detail

// Ascend `MoeFusedDense`：参考 `Qwen3 patch/01` 中
// `src/infiniop/ops/moe_fused_dense/ascend/moe_fused_dense_ascend.cc` 的思路
// （gather -> 专家 GEMM -> SiLU(gate)*up -> 专家 GEMM -> 加权 index_add），
// 按重构后的 `Operator<Key, Device>` 结构重写。
// 实现为 host 编排的多个 aclnn 调用：D2H 读取 num_tokens_post_padded /
// sorted_token_ids / expert_ids / topk_weights，在主机上按专家分段，再对每个
// 专家用 aclnnGemm 等算子计算。需要主机同步，`capture_safe()` 返回 false，
// 由 InfiniLM 的 `RecordingPolicy::AllowHostReplay` 以 eager 方式回放。
template <>
class Operator<MoeFusedDense, Device::Type::kAscend> : public MoeFusedDense {
 public:
  Operator(Tensor output, const Tensor hidden, const Tensor w13, const Tensor w2,
           const Tensor weights, const Tensor ids, const Tensor sorted,
           const Tensor experts, const Tensor total, size_t block_size,
           const std::optional<Tensor> bias1, const std::optional<Tensor> bias2)
      : MoeFusedDense(output, hidden, w13, w2, weights, ids, sorted, experts,
                      total, block_size, bias1, bias2),
        hidden_cache_(hidden), w13_cache_(w13), w2_cache_(w2), output_cache_(output) {
    assert(!bias1.has_value() && !bias2.has_value() &&
           "Ascend `MoeFusedDense` provider does not support bias yet");
    assert((hidden.dtype() == DataType::kBFloat16 || hidden.dtype() == DataType::kFloat16) &&
           "Ascend `MoeFusedDense` supports bfloat16/float16");
  }

  ~Operator() {
    if (!ascend::IsAclRuntimeAlive()) return;
    hidden_cache_.release();
    w13_cache_.release();
    w2_cache_.release();
    output_cache_.release();
    if (zero_cache_) { zero_cache_->release(); delete zero_cache_; zero_cache_ = nullptr; }
    for (auto *c : owned_caches_) delete c;
    owned_caches_.clear();
  }

  bool capture_safe() const override { return false; }

  void operator()(Tensor output, const Tensor hidden, const Tensor w13,
                  const Tensor w2, const Tensor weights, const Tensor ids,
                  const Tensor sorted, const Tensor experts, const Tensor total,
                  size_t block_size, const std::optional<Tensor> bias1,
                  const std::optional<Tensor> bias2) const override {
    Invocation(output, hidden, w13, w2, weights, ids, sorted, experts, total,
               block_size, bias1, bias2);
    auto stream = static_cast<aclrtStream>(stream_);
    using namespace ascend_moe_fused_dense_detail;

    const size_t N = hidden.size(0), H = hidden.size(1);
    const size_t E = w13.size(0), I = w2.size(2), K = ids.size(1);
    const size_t pairs = N * K;
    const size_t max_padded = sorted.numel(), max_blocks = experts.numel();
    const size_t elem = (hidden.dtype() == DataType::kBFloat16) ? 2 : 2;
    const aclDataType adt = ascend::ToAclDtype(hidden.dtype());

    // 1) D2H 元数据
    int32_t n32 = 0;
    sorted_host_.resize(max_padded);
    experts_host_.resize(max_blocks);
    weights_host_.resize(pairs);
    ascend::CheckAcl(aclrtMemcpyAsync(&n32, sizeof(int32_t), total.data(), sizeof(int32_t),
                                      ACL_MEMCPY_DEVICE_TO_HOST, stream), "MoeFusedDense D2H total");
    ascend::CheckAcl(aclrtMemcpyAsync(sorted_host_.data(), max_padded * sizeof(int32_t), sorted.data(),
                                      max_padded * sizeof(int32_t), ACL_MEMCPY_DEVICE_TO_HOST, stream), "MoeFusedDense D2H sorted");
    ascend::CheckAcl(aclrtMemcpyAsync(experts_host_.data(), max_blocks * sizeof(int32_t), experts.data(),
                                      max_blocks * sizeof(int32_t), ACL_MEMCPY_DEVICE_TO_HOST, stream), "MoeFusedDense D2H experts");
    ascend::CheckAcl(aclrtMemcpyAsync(weights_host_.data(), pairs * sizeof(float), weights.data(),
                                      pairs * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST, stream), "MoeFusedDense D2H weights");
    ascend::CheckAcl(aclrtSynchronizeStream(stream), "MoeFusedDense sync");

    // 2) 输出清零
    aclTensor *t_out = output_cache_.get(output.data());
    {
      RunAclnn([&](uint64_t *ws, aclOpExecutor **ex) { return aclnnInplaceZeroGetWorkspaceSize(t_out, ws, ex); },
               [&](void *w, uint64_t s, aclOpExecutor *ex, aclrtStream st) { return aclnnInplaceZero(w, s, ex, st); },
               stream, "MoeFusedDense zero");
    }
    const size_t n = static_cast<size_t>(std::max<int32_t>(n32, 0));
    if (n == 0) return;

    // 3) 按专家分段（sorted 已按专家块排列）
    const size_t blk = block_size;
    const size_t nb = std::min((n + blk - 1) / blk, max_blocks);
    seg_begin_.assign(E + 1, 0);
    size_t acc = 0;
    for (size_t b = 0; b < nb; ++b) {
      const int32_t e = experts_host_[b];
      if (e < 0 || static_cast<size_t>(e) >= E) continue;
      acc += blk;
      seg_begin_[static_cast<size_t>(e) + 1] = acc;  // 每个专家的段是连续的块
    }
    for (size_t e = 0; e < E; ++e) seg_begin_[e + 1] = std::max(seg_begin_[e + 1], seg_begin_[e]);
    // 专家 e 的行范围 [seg_begin_[e], seg_begin_[e+1])

    auto *t_hidden = hidden_cache_.get(const_cast<void *>(hidden.data()));
    for (size_t e = 0; e < E; ++e) {
      const size_t r0 = seg_begin_[e], r1 = std::min(seg_begin_[e + 1], n);
      const size_t rows = r1 > r0 ? r1 - r0 : 0;
      if (rows == 0) continue;

      token_idx_host_.resize(rows);
      row_w_host_.resize(rows);
      for (size_t r = 0; r < rows; ++r) {
        const int32_t pair = sorted_host_[r0 + r];
        if (pair >= 0 && static_cast<size_t>(pair) < pairs) {
          token_idx_host_[r] = static_cast<int32_t>(static_cast<size_t>(pair) / K);
          const float w = weights_host_[static_cast<size_t>(pair)];
          row_w_host_[r] = (hidden.dtype() == DataType::kBFloat16) ? F32ToBf16(w) : F32ToFp16(w);
        } else {
          token_idx_host_[r] = 0;
          row_w_host_[r] = 0;
        }
      }
      idx_buf_.Ensure(rows * sizeof(int32_t));
      w_buf_.Ensure(rows * elem);
      x_buf_.Ensure(rows * H * elem);
      g_buf_.Ensure(rows * I * elem);
      u_buf_.Ensure(rows * I * elem);
      a_buf_.Ensure(rows * I * elem);
      y_buf_.Ensure(rows * H * elem);
      yw_buf_.Ensure(rows * H * elem);
      ascend::CheckAcl(aclrtMemcpyAsync(idx_buf_.get(), rows * sizeof(int32_t), token_idx_host_.data(),
                                        rows * sizeof(int32_t), ACL_MEMCPY_HOST_TO_DEVICE, stream), "MoeFusedDense H2D idx");
      ascend::CheckAcl(aclrtMemcpyAsync(w_buf_.get(), rows * elem, row_w_host_.data(), rows * elem,
                                        ACL_MEMCPY_HOST_TO_DEVICE, stream), "MoeFusedDense H2D w");

      // aclTensor 描述
      auto mk = [&](std::vector<int64_t> shape, aclDataType dt, void *p) {
        auto *c = new ascend::AclTensorCache(std::move(shape), dt, p);
        owned_caches_.push_back(c);
        return c->get(p);
      };
      const int64_t R = static_cast<int64_t>(rows);
      aclTensor *t_idx1 = mk({R}, ACL_INT32, idx_buf_.get());
      aclTensor *t_w = mk({R, 1}, adt, w_buf_.get());
      aclTensor *t_x = mk({R, static_cast<int64_t>(H)}, adt, x_buf_.get());
      aclTensor *t_g = mk({R, static_cast<int64_t>(I)}, adt, g_buf_.get());
      aclTensor *t_u = mk({R, static_cast<int64_t>(I)}, adt, u_buf_.get());
      aclTensor *t_a = mk({R, static_cast<int64_t>(I)}, adt, a_buf_.get());
      aclTensor *t_y = mk({R, static_cast<int64_t>(H)}, adt, y_buf_.get());
      aclTensor *t_yw = mk({R, static_cast<int64_t>(H)}, adt, yw_buf_.get());
      // w13[e] = [2I, H]，gate 行 [0,I)、up 行 [I,2I) 各自连续；w2[e] = [H, I]
      void *w13_e = static_cast<uint8_t *>(const_cast<void *>(w13.data())) + e * 2 * I * H * elem;
      void *w2_e = static_cast<uint8_t *>(const_cast<void *>(w2.data())) + e * H * I * elem;
      aclTensor *t_wg = mk({static_cast<int64_t>(I), static_cast<int64_t>(H)}, adt, w13_e);
      aclTensor *t_wu = mk({static_cast<int64_t>(I), static_cast<int64_t>(H)}, adt, static_cast<uint8_t *>(w13_e) + I * H * elem);
      aclTensor *t_w2 = mk({static_cast<int64_t>(H), static_cast<int64_t>(I)}, adt, w2_e);
      // Gemm 的 bias 入口传零向量（aclnnGemm 的 C 不接受空指针时使用）
      if (zero_cache_ == nullptr) {
        const size_t max_n = static_cast<size_t>(std::max<int64_t>(2 * I, static_cast<int64_t>(H)));
        zero_buf_.Ensure(max_n * elem);
        std::vector<uint8_t> z(max_n * elem, 0);
        ascend::CheckAcl(aclrtMemcpy(zero_buf_.get(), z.size(), z.data(), z.size(), ACL_MEMCPY_HOST_TO_DEVICE), "MoeFusedDense zero buf");
        zero_cache_ = new ascend::AclTensorCache({static_cast<int64_t>(max_n)}, adt, zero_buf_.get());
      }
      aclTensor *t_zero_ = zero_cache_->get(zero_buf_.get());

      // gather: X[r, :] = hidden[token_idx[r], :]
      RunAclnn([&](uint64_t *ws, aclOpExecutor **ex) { return aclnnGatherGetWorkspaceSize(t_hidden, 0, t_idx1, t_x, ws, ex); },
               [&](void *w, uint64_t s, aclOpExecutor *ex, aclrtStream st) { return aclnnGather(w, s, ex, st); },
               stream, "MoeFusedDense gather");
      auto gemm = [&](aclTensor *A, aclTensor *B, aclTensor *Y, const char *name) {
        RunAclnn([&](uint64_t *ws, aclOpExecutor **ex) {
                  return aclnnGemmGetWorkspaceSize(A, B, t_zero_, 1.0f, 0.0f, 0, 1, Y, 0, ws, ex); },
                 [&](void *w, uint64_t s, aclOpExecutor *ex, aclrtStream st) { return aclnnGemm(w, s, ex, st); },
                 stream, name);
      };
      gemm(t_x, t_wg, t_g, "MoeFusedDense gemm gate");
      gemm(t_x, t_wu, t_u, "MoeFusedDense gemm up");
      RunAclnn([&](uint64_t *ws, aclOpExecutor **ex) { return aclnnSiluGetWorkspaceSize(t_g, t_g, ws, ex); },
               [&](void *w, uint64_t s, aclOpExecutor *ex, aclrtStream st) { return aclnnSilu(w, s, ex, st); },
               stream, "MoeFusedDense silu");
      RunAclnn([&](uint64_t *ws, aclOpExecutor **ex) { return aclnnMulGetWorkspaceSize(t_g, t_u, t_a, ws, ex); },
               [&](void *w, uint64_t s, aclOpExecutor *ex, aclrtStream st) { return aclnnMul(w, s, ex, st); },
               stream, "MoeFusedDense mul act");
      gemm(t_a, t_w2, t_y, "MoeFusedDense gemm down");
      RunAclnn([&](uint64_t *ws, aclOpExecutor **ex) { return aclnnMulGetWorkspaceSize(t_y, t_w, t_yw, ws, ex); },
               [&](void *w, uint64_t s, aclOpExecutor *ex, aclrtStream st) { return aclnnMul(w, s, ex, st); },
               stream, "MoeFusedDense mul weight");
#if defined(INFINI_OPS_HAS_INPLACE_INDEX_ADD)
      RunAclnn([&](uint64_t *ws, aclOpExecutor **ex) { return aclnnInplaceIndexAddGetWorkspaceSize(t_out, 0, t_idx1, t_yw, ws, ex); },
               [&](void *w, uint64_t s, aclOpExecutor *ex, aclrtStream st) { return aclnnInplaceIndexAdd(w, s, ex, st); },
               stream, "MoeFusedDense index_add");
#else
      aclScalar *alpha = nullptr;
      static const float one_f = 1.0f;
      alpha = aclCreateScalar(const_cast<float *>(&one_f), ACL_FLOAT);
      RunAclnn([&](uint64_t *ws, aclOpExecutor **ex) { return aclnnIndexAddGetWorkspaceSize(t_out, 0, t_idx1, t_yw, alpha, t_out, ws, ex); },
               [&](void *w, uint64_t s, aclOpExecutor *ex, aclrtStream st) { return aclnnIndexAdd(w, s, ex, st); },
               stream, "MoeFusedDense index_add");
      aclDestroyScalar(alpha);
#endif
      for (auto *c : owned_caches_) delete c;
      owned_caches_.clear();
    }
    // 设备缓冲在算子对象析构时释放；这里等本流完成，避免析构时仍有异步访问
    ascend::CheckAcl(aclrtSynchronizeStream(stream), "MoeFusedDense tail sync");
  }

 private:
  mutable ascend::AclTensorCache hidden_cache_;
  mutable ascend::AclTensorCache w13_cache_;
  mutable ascend::AclTensorCache w2_cache_;
  mutable ascend::AclTensorCache output_cache_;
  mutable ascend::AclTensorCache *zero_cache_{nullptr};
  mutable std::vector<ascend::AclTensorCache *> owned_caches_;
  mutable ascend_moe_fused_dense_detail::DeviceBuffer idx_buf_, w_buf_, x_buf_, g_buf_, u_buf_, a_buf_, y_buf_, yw_buf_, zero_buf_;
  mutable std::vector<int32_t> sorted_host_, experts_host_, token_idx_host_;
  mutable std::vector<float> weights_host_;
  mutable std::vector<uint16_t> row_w_host_;
  mutable std::vector<size_t> seg_begin_;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_ASCEND_MOE_FUSED_DENSE_KERNEL_H_
