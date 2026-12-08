#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

if [[ ! -d .upstream ]]; then
  git clone --depth 1 --branch v1.1.2 https://github.com/jkrajniak/knapsack-hld.git .upstream
fi
if [[ $(git -C .upstream rev-parse HEAD) != c1764180c027f7e24ae8b134c01b96b15bc291df ]]; then
  printf '%s\n' '.upstream does not point to the v1.1.2 commit.' >&2
  exit 1
fi
(cd .upstream && uv sync --locked --python 3.12)

if [[ ${1:-} == --data ]]; then
  archive_sha256=4863538aabd841629f580bd7737a4db830e105012b59e10d57e9461e00476647
  if [[ ! -f .zenodo-data.tar.gz ]]; then
    archive_url=https://zenodo.org/api/records/21107049/files/knapsack-hld-dataset-v1.2_20260701T125259Z.tar.gz/content
    curl --fail --location --silent --show-error --retry 2 "$archive_url" --output .zenodo-data.part
    printf '%s  %s\n' "$archive_sha256" .zenodo-data.part | sha256sum --check
    mv -- .zenodo-data.part .zenodo-data.tar.gz
  fi
  printf '%s  %s\n' "$archive_sha256" .zenodo-data.tar.gz | sha256sum --check
fi
