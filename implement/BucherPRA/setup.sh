#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

deps="$PWD/.deps"
upstream="$deps/fast-qaoa-c"
release_commit=4a8714023dbc1ac874950e95a366e09f0dfa2a63
mkdir -p "$deps"

if [[ ! -d "$upstream/.git" ]]; then
    git clone --depth 1 --filter=blob:none --sparse --branch v0.2.0 \
        https://github.com/dbucher97/fast-qaoa-c.git "$upstream"
    git -C "$upstream" sparse-checkout set data experiments fastqaoa notebooks problems src tests
fi
if [[ $(git -C "$upstream" rev-parse HEAD) != "$release_commit" ]]; then
    printf 'Expected FastQAOA v0.2.0 at %s\n' "$release_commit" >&2
    exit 1
fi

# Ubuntu/Debian can supply a local liblbfgs without a system install.
if command -v dpkg-deb >/dev/null && command -v apt-get >/dev/null; then
    multiarch=$(cc -print-multiarch)
    local_liblbfgs="$deps/lbfgs/usr/lib/$multiarch"
    if [[ ! -e "$local_liblbfgs/liblbfgs.so" ]] && \
        ! printf '#include <lbfgs.h>\nint main(void) { return 0; }\n' | \
            cc -x c - -llbfgs -o "$deps/check-lbfgs" 2>/dev/null; then
        (
            cd -- "$deps"
            apt-get download liblbfgs-dev liblbfgs0
            for archive in liblbfgs-dev_*.deb liblbfgs0_*.deb; do
                dpkg-deb -x "$archive" lbfgs
            done
        )
    fi
fi

cd -- "$upstream"
if [[ -n ${local_liblbfgs:-} && -e "$local_liblbfgs/liblbfgs.so" ]]; then
    C_INCLUDE_PATH="$deps/lbfgs/usr/include${C_INCLUDE_PATH:+:$C_INCLUDE_PATH}" \
        make LDFLAGS="-L\"$local_liblbfgs\" -Wl,-rpath,\"$local_liblbfgs\""
else
    make
fi
uv sync --locked --no-dev --python 3.12
# Both are imported by upstream code but absent from the base direct dependencies.
uv pip install --python .venv/bin/python scipy==1.13.1 toml==0.10.2
