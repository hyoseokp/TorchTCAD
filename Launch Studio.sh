#!/usr/bin/env sh
set -eu
cd "$(dirname "$0")"
unset PYTHONPATH
export PYTHONUTF8=1
if [ -z "${TORCHTCAD_PYTHON:-}" ]; then
    if [ ! -e .studio-env/bin/python ]; then
        if command -v uv >/dev/null 2>&1; then
            uv venv --seed --python 3.12 .studio-env
        else
            python3 -m venv .studio-env
        fi
    fi
    TORCHTCAD_PYTHON="$PWD/.studio-env/bin/python"
    if [ ! -f .studio-env/.torchtcad-0.2.0 ]; then
        extras="studio,io"
        if [ -z "${TORCHTCAD_CPU_ONLY:-}" ] && command -v nvidia-smi >/dev/null 2>&1; then
            extras="studio,io,cuda12"
        fi
        "$TORCHTCAD_PYTHON" -m pip install ".[$extras]"
        touch .studio-env/.torchtcad-0.2.0
    fi
fi
case "${1:-}" in
    --check) exec "$TORCHTCAD_PYTHON" -m torchtcad doctor ;;
    --no-browser) exec "$TORCHTCAD_PYTHON" -m torchtcad studio --port 0 ;;
    *) exec "$TORCHTCAD_PYTHON" -m torchtcad studio --open --port 0 ;;
esac
