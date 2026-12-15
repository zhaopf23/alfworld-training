#!/usr/bin/env bash
# Run on the Linux login/preparation node before requesting GPUs.
set -euo pipefail
profile=${1:-small}
if [[ $# -gt 1 || ! "$profile" =~ ^(small|full)$ ]]; then echo "Usage: bash tools/setup_webshop.sh [small|full]" >&2; exit 2; fi
root=$(cd "$(dirname "$0")/.." && pwd)
work=${ALF_WORK:-"$root/work"}
mkdir -p "$work"
work=$(cd "$work" && pwd)
webshop=${WEBSHOP_ROOT:-"$work/webshop"}
mkdir -p "$webshop"
webshop=$(cd "$webshop" && pwd)
revision=20bd331bdbc9026a5668e11362178e10ab7400c8
source="$webshop/source"
# One setup at a time for this data root.
exec 9>"$webshop/.setup.lock"
flock -x 9
if [[ ! -d "$source" ]]; then
    staging=$(mktemp -d "$webshop/.source.XXXXXX")
    git init -q "$staging/checkout"
    GIT_LFS_SKIP_SMUDGE=1 git -C "$staging/checkout" fetch -q --depth=1 \
        https://github.com/llm-flash/GIGPO.git "$revision"
    test "$(git -C "$staging/checkout" rev-parse FETCH_HEAD)" = "$revision"
    mkdir "$staging/source"
    git -C "$staging/checkout" archive \
        "FETCH_HEAD:agent_system/environments/env_package/webshop/webshop" | tar -xf - -C "$staging/source"
    printf '%s\n' "$revision" > "$staging/source/.upstream-revision"
    mv "$staging/source" "$source"
    rm -rf "$staging"
fi
test "$(cat "$source/.upstream-revision")" = "$revision"

if [[ -n "${WEBSHOP_PYTHON:-}" ]]; then
    python=("$WEBSHOP_PYTHON")
else
    conda=${CONDA_EXE:-conda}
    name=${WEBSHOP_CONDA_ENV:-webshop-cpu}
    python=("$conda" run --no-capture-output -n "$name" python)
    if ! "${python[@]}" --version >/dev/null 2>&1; then
        "$conda" create -y -n "$name" -c conda-forge python=3.10 openjdk=11 pip
    fi
fi
"${python[@]}" -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 10) else "WebShop requires Python 3.10")'
"${python[@]}" -m pip install 'torch==2.6.0' --index-url https://download.pytorch.org/whl/cpu
"${python[@]}" -m pip install -r "$root/tools/requirements-webshop.txt"
"${python[@]}" -m pip install 'https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.7.1/en_core_web_sm-3.7.1-py3-none-any.whl'
"${python[@]}" "$root/tools/prepare_webshop.py" "$source" "$profile"
