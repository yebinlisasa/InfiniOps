#!/bin/bash
set -eo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${1:-$HERE/out/hc_pre_norm_vendor}"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
TMP="$(mktemp -d /tmp/hcpre_norm_build.XXXXXX)"
trap 'rm -rf "$TMP"' EXIT
cp -a "$HERE/build_tree"/. "$TMP"/
cd "$TMP"
rm -rf build build_out
bash build.sh --pkg --ops=hc_pre_norm --soc=ascend910_93 --vendor_name=custom
PKG_DIR=$(find build/_CPack_Packages -type d -path '*/packages/vendors/custom_transformer' | head -1)
test -n "$PKG_DIR"
rm -rf "$OUT"
mkdir -p "$OUT"
cp -a "$PKG_DIR"/. "$OUT"/
cp -f "$OUT/op_api/lib/libcust_opapi.so" "$OUT/op_api/lib/libcust_r4api.so"
python3 - "$OUT/op_api/lib/libcust_r4api.so" <<'PY'
import sys
p=sys.argv[1]
b=open(p,'rb').read()
old=b'libcust_opapi.so\x00'; new=b'libcust_r4api.so\x00'
assert len(old)==len(new) and old in b
open(p,'wb').write(b.replace(old,new))
PY
readelf -d "$OUT/op_api/lib/libcust_r4api.so" | grep -q 'libcust_r4api.so'
nm -D "$OUT/op_api/lib/libcust_r4api.so" | grep -q aclnnHcPreNorm
echo "HCPRE_NORM_VENDOR=$OUT"
