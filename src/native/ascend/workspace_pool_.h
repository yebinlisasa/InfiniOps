#ifndef INFINI_OPS_ASCEND_WORKSPACE_POOL__H_
#define INFINI_OPS_ASCEND_WORKSPACE_POOL__H_

#include <algorithm>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "acl/acl.h"

namespace infini::ops::ascend {

struct WorkspaceArena {
  void* buf = nullptr;

  uint64_t capacity = 0;
};

// Process-wide, growth-only device workspace arenas keyed by `(stream, slot)`.
//
// Invariants this implementation must preserve:
//
//  * `capacity` always describes the storage `buf` actually points at. A failed
//    `aclrtMalloc` must never advance it, otherwise every later call believes
//    an arena it does not own is big enough and gets a silent out-of-bounds
//    workspace pointer.
//  * Only one buffer is live per `(stream, slot)`. Growing an arena releases
//    the previous generation instead of parking it forever; a parked
//    generation is never returned to an operator again, so it is dead memory
//    that would only serve a graph captured at the old address. Graph capture
//    is not enabled for this backend (`set_capture_mode` has no caller), and
//    keeping old generations cost up to several hundred MB per stream on
//    long-context workloads.
//  * Allocation failure is reported, never reinterpreted as a zero-size arena.
//
// Do not reintroduce a per-thread cache here. The serving engine submits from
// hundreds of host threads on the same stream; a thread-local cache cannot see
// an arena another thread already grew or a pointer one thread just released,
// so it multiplies device footprint (and re-admits stale addresses) while
// adding nothing over a short lock-protected lookup.
class WorkspacePool {
 public:
  // Ensure the arena for `(stream, slot)` has at least `needed` bytes.
  //
  // The `slot` parameter defaults to `"workspace"` for backward
  // compatibility. Operators needing a separate temp arena pass
  // `"temp"`.
  WorkspaceArena& Ensure(aclrtStream stream, uint64_t needed,
                         const char* slot = "workspace") {
    std::lock_guard<std::mutex> lock(mutex_);

    SlotKey key{stream, slot};
    auto& owned = arenas_[key];

    if (!owned) {
      owned = std::make_unique<WorkspaceArena>();
    }

    auto* arena = owned.get();

    if (needed > arena->capacity) {
      const auto new_capacity = NextCapacity(arena->capacity, needed);
      void* new_buf = nullptr;

      auto ret = aclrtMalloc(&new_buf, new_capacity, ACL_MEM_MALLOC_NORMAL_ONLY);

      if (ret != ACL_SUCCESS || new_buf == nullptr) {
        // Keep the old arena intact: `capacity` still matches `buf`, and the
        // caller sees a hard error it can surface instead of reading past the
        // end of the workspace it was handed.
        throw std::runtime_error(
            "WorkspacePool: aclrtMalloc failed for a " +
            std::to_string(new_capacity) + " byte '" + key.slot +
            "' workspace arena (ACL status " + std::to_string(ret) + ")");
      }

      if (arena->buf != nullptr) {
        aclrtFree(arena->buf);
      }

      arena->buf = new_buf;
      arena->capacity = new_capacity;
    }

    return *arena;
  }

  // Set to true before NPUGraph capture, false after.  When true, the slow
  // path (which calls `aclrtMalloc`) fails loudly instead of recording an
  // allocation into the graph; every operator must run once during eager
  // warmup so the arenas are already large enough by capture time.
  void set_capture_mode(bool capturing) { capturing_ = capturing; }

  ~WorkspacePool() {
    for (auto& [key, arena] : arenas_) {
      if (arena && arena->capacity > 0) {
        // The CANN runtime may already be torn down when this static
        // destructor runs.  `aclrtGetDevice` fails in that case —
        // skip the free to avoid glibc "double free" abort.
        int32_t dev_id = -1;

        if (aclrtGetDevice(&dev_id) == ACL_SUCCESS) {
          aclrtFree(arena->buf);
        } else {
          fprintf(stderr,
                  "[InfiniOps] `WorkspacePool`: CANN runtime already "
                  "finalized, skipping `aclrtFree` (%" PRIu64
                  " bytes leaked).\n",
                  arena->capacity);
        }
      }
    }
  }

 private:
  static uint64_t NextCapacity(uint64_t current, uint64_t needed) {
    if (current == 0) {
      return needed;
    }

    const auto growth = current / 2;
    if (current > std::numeric_limits<uint64_t>::max() - growth) {
      return needed;
    }

    return std::max(needed, current + growth);
  }

  struct SlotKey {
    aclrtStream stream;
    std::string slot;

    bool operator==(const SlotKey& o) const {
      return stream == o.stream && slot == o.slot;
    }
  };

  struct SlotKeyHash {
    size_t operator()(const SlotKey& k) const {
      auto h1 = std::hash<void*>{}(static_cast<void*>(k.stream));
      auto h2 = std::hash<std::string>{}(k.slot);

      return h1 ^ (h2 << 1);
    }
  };

  std::unordered_map<SlotKey, std::unique_ptr<WorkspaceArena>, SlotKeyHash>
      arenas_;

  std::mutex mutex_;

  bool capturing_ = false;
};

inline WorkspacePool& GetWorkspacePool() {
  static WorkspacePool pool;

  return pool;
}

}  // namespace infini::ops::ascend

#endif
