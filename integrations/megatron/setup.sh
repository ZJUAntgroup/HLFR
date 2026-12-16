#!/usr/bin/env bash
# Apply the HLFR changes to an isolated, version-pinned Megatron checkout.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=${MEGATRON_DIR:-"$here/../../Megatron-LM"}
commit=309ffca6a40553362d44fd17efc56b772fa1aa44
if [[ ! -e "$repo" ]]; then
    git clone --depth 1 --branch core_v0.15.3 https://github.com/NVIDIA/Megatron-LM.git "$repo"
fi
cd "$repo"
[[ $(git rev-parse HEAD) == "$commit" ]] || { echo "Expected Megatron-LM $commit" >&2; exit 1; }
if git apply --reverse --check "$here/hlfr.patch" 2>/dev/null; then
    echo "HLFR changes already present"
else
    git apply --check "$here/hlfr.patch"
    git apply "$here/hlfr.patch"
fi
echo "Ready: $PWD"
