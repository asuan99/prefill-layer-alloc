#!/bin/bash
# Build the PUBLIC image sglang-py312-xfer-runtime (sglang-py312-runtime@4414b5f9 byte-unchanged + mooncake / sglang-router / libibverbs).
# Usage: build_image_sglang_py312_xfer.sh [tag]   (default tag sglang-py312-xfer-runtime:0.5.10-mooncake0.3.14-<short commit>)
# Push is NOT done here: docker tag/push to ghcr.io/asuan99/sglang-py312-xfer-runtime, make the ghcr package PUBLIC, then record the digest
# as PDMUX_VESSL_IMAGE_XFER in scripts/vessl/vessl.xfer.env.  Needs the user's approval before any push.
set -euo pipefail
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(git -C "${script_dir}" rev-parse --show-toplevel)"
commit="$(git -C "${repo}" rev-parse HEAD)"
tag="${1:-sglang-py312-xfer-runtime:0.5.10-mooncake0.3.14-${commit:0:8}}"
if [[ -n "$(git -C "${repo}" status --porcelain -- workspace/engine-port/env/docker)" ]]; then
  echo "ERROR: uncommitted changes in the image recipe; commit first" >&2; exit 2
fi
ctx="$(mktemp -d "${TMPDIR:-/tmp}/sglang-py312-xfer-ctx.XXXXXX")"
trap 'rm -rf "${ctx}"' EXIT
for f in Dockerfile.sglang-py312-xfer-runtime requirements.xfer-addon.txt; do
  git -C "${repo}" show "${commit}:workspace/engine-port/env/docker/${f}" > "${ctx}/${f}"
done
docker build --progress=plain -f "${ctx}/Dockerfile.sglang-py312-xfer-runtime" \
  --build-arg REPO_COMMIT="${commit}" -t "${tag}" "${ctx}"
echo "built ${tag} (recipe ${commit})"
