#!/bin/bash
set -u

GIT_DIR=$(git rev-parse --git-dir 2>/dev/null) || {
  echo "pr-gate: not inside a git worktree — cannot verify code-review stamp." >&2
  exit 1
}
HEAD=$(git rev-parse HEAD 2>/dev/null) || {
  echo "pr-gate: cannot resolve HEAD — cannot verify code-review stamp." >&2
  exit 1
}

stamp="$GIT_DIR/code-review-stamp"
if [ ! -f "$stamp" ]; then
  echo "pr-gate: code-review has not run on this branch — run /bstack-code-review." >&2
  exit 1
fi
if [ "$(cat "$stamp")" != "$HEAD" ]; then
  echo "pr-gate: code-review stamped $(cat "$stamp"), which is not HEAD ($HEAD) — re-run /bstack-code-review." >&2
  exit 1
fi

[ $# -eq 0 ] || exec "$@"
