#!/usr/bin/env bash
# Dört algoritma branch'ini .worktrees/ altına yan yana açar (veya günceller).
# Merge yapılmaz: her branch kendi klasöründe kalır, bu yüzden çakışma olmaz.
# Worktree'ler "detached" açılır; branch'ler ana klasörde checkout edilebilir kalır.
set -euo pipefail
cd "$(dirname "$0")/.."
git fetch origin
exclude="$(git rev-parse --git-common-dir)/info/exclude"
mkdir -p "$(dirname "$exclude")"
grep -qxF '.worktrees/' "$exclude" 2>/dev/null || echo '.worktrees/' >> "$exclude"
for b in q-learning masked-dqn maskppo behavior-cloning; do
  if [ -e ".worktrees/$b/.git" ]; then
    git -C ".worktrees/$b" checkout --quiet --detach "origin/$b"
  else
    git worktree add --quiet --detach ".worktrees/$b" "origin/$b"
  fi
  echo "$b -> $(git -C ".worktrees/$b" log -1 --format='%h %s')"
done
