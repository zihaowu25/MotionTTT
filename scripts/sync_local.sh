#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ "$(git -C "$repo_dir" branch --show-current)" != "main" ]]; then
  echo "Expected the local main branch; inspect the checkout before syncing." >&2
  exit 1
fi

if [[ -n "$(git -C "$repo_dir" status --porcelain --untracked-files=normal)" ]]; then
  echo "Local checkout has changes; inspect them before syncing." >&2
  exit 1
fi

git -C "$repo_dir" fetch origin main
git -C "$repo_dir" merge --ff-only origin/main
