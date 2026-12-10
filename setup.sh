#!/bin/bash

# AUTHOR: DAN NJUGUNA
# DATE: 13-04-2025

set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

# Install required packages with uv (CPU-only torch, versions pinned in uv.lock)
if ! command -v uv >/dev/null 2>&1; then
    echo "uv not found. Install it: https://docs.astral.sh/uv/getting-started/installation/"
    exit 1
fi

uv sync --frozen "$@"

# Apply database migrations and make sure a model version is active
uv run --no-sync movie-recommender init
