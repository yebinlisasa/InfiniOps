# hc_pre_norm Ascend C operator (InfiniCore/InfiniOps-owned)

This directory contains the `hc_pre_norm` fused operator (HcPre + RMSNorm + optional INT8 quant) and a self-contained Ascend C op-build harness used to produce the R4 vendor library.

- Source: `build_tree/moe/hc_pre_norm/` (17 files)
- Build entry: `bash build_vendor.sh [output_vendor_dir]`
- Output: vendor directory containing `op_api/lib/libcust_r4api.so`, headers, proto, tiling and kernel binaries.

The build harness under `build_tree/` is vendored under InfiniCore/InfiniOps so this operator can be built from InfiniCore sources without checking out any external vllm-ascend repository. It uses only CANN/AscendC tooling installed by the CANN toolkit.

The generated `libcust_r4api.so` is consumed by InfiniOps' `HcPreNorm` wrapper; InfiniLM calls only `infini::ops::HcPreNorm`.
