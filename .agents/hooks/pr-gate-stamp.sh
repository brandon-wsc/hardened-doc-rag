#!/bin/bash
set -u
# Never honor refs/replace while stamping: a replaced commit must not make
# the stamp bind benign objects while push ships the real ones.
GIT_NO_REPLACE_OBJECTS=1
export GIT_NO_REPLACE_OBJECTS

base_ref=${1:-}
if [ -z "$base_ref" ]; then
  echo "pr-gate: usage: pr-gate-stamp.sh <base-ref>" >&2
  exit 1
fi

GIT_DIR=$(git rev-parse --git-dir 2>/dev/null) || {
  echo "pr-gate: not inside a git worktree — cannot write code-review stamp." >&2
  exit 1
}
resolved_base_ref=$base_ref
case $base_ref in
  origin/*|refs/*) ;;
  *)
    if git rev-parse --verify "origin/${base_ref}^{commit}" >/dev/null 2>&1; then
      resolved_base_ref="origin/$base_ref"
    fi
    ;;
esac
base=$(git rev-parse --verify "${resolved_base_ref}^{commit}" 2>/dev/null) || {
  echo "pr-gate: cannot resolve base ref '$base_ref'." >&2
  exit 1
}
head=$(git rev-parse --verify HEAD 2>/dev/null) || {
  echo "pr-gate: cannot resolve HEAD." >&2
  exit 1
}
merge_base=$(git merge-base "$base" "$head" 2>/dev/null) || {
  echo "pr-gate: cannot compute merge-base of $base_ref and HEAD." >&2
  exit 1
}

computed=$(python3 - "$merge_base" "$head" <<'PY'
import hashlib, subprocess, sys
merge_base, head = sys.argv[1:3]


def git_bytes(*args):
    result = subprocess.run(
        ["git", *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if result.returncode != 0:
        raise RuntimeError(args[0])
    return result.stdout


def canonical_diff_digest(raw):
    fields = raw.split(b"\0")
    if fields and fields[-1] == b"":
        fields.pop()
    if len(fields) % 2:
        raise ValueError("malformed raw diff")
    records = []
    for index in range(0, len(fields), 2):
        records.append(fields[index] + b"\0" + fields[index + 1] + b"\0")
    return hashlib.sha256(b"".join(sorted(records))).hexdigest(), records


def feed_len_prefixed(digest, value):
    digest.update(len(value).to_bytes(8, "big"))
    digest.update(value)


def resolution_inputs_digest():
    try:
        branch = git_bytes("symbolic-ref", "--quiet", "--short", "HEAD").strip()
    except RuntimeError:
        branch = b""
    raw_config = git_bytes("config", "--null", "--list")
    branch_prefix = b"branch." + branch.lower() + b"." if branch else b""
    branch_keys = {b"remote", b"pushremote", b"merge", b"gh-merge-base"}
    entries = []
    for record in raw_config.split(b"\0"):
        if not record or b"\n" not in record:
            continue
        key, value = record.split(b"\n", 1)
        lowered = key.lower()
        relevant = (
            lowered.startswith(b"remote.")
            or lowered.startswith(b"url.")
            or lowered == b"push.default"
            or (
                branch_prefix
                and lowered.startswith(branch_prefix)
                and lowered[len(branch_prefix):] in branch_keys
            )
        )
        if relevant:
            entries.append((key, value))
    digest = hashlib.sha256()
    feed_len_prefixed(digest, branch)
    for key, value in entries:
        feed_len_prefixed(digest, key)
        feed_len_prefixed(digest, value)
    return digest.hexdigest()


try:
    raw_diff = git_bytes(
        "diff-tree", "-r", "--full-index", "--no-renames", "--ignore-submodules=none", "-z", "--raw", merge_base, head
    )
    digest, records = canonical_diff_digest(raw_diff)
    if not records:
        raise ValueError("empty diff")
    print(digest)
    print(resolution_inputs_digest())
except (RuntimeError, ValueError):
    raise SystemExit(1)
PY
) || {
  echo "pr-gate: refusing to stamp an empty diff, or python3/git diff-tree failed." >&2
  exit 1
}
hash=$(printf '%s\n' "$computed" | sed -n '1p')
resolution_hash=$(printf '%s\n' "$computed" | sed -n '2p')
if [ -z "$hash" ] || [ -z "$resolution_hash" ]; then
  echo "pr-gate: python3 returned incomplete stamp data." >&2
  exit 1
fi

stamp="$GIT_DIR/code-review-stamp"
tmp=$(mktemp "${stamp}.XXXXXX") || {
  echo "pr-gate: cannot create a temporary stamp file." >&2
  exit 1
}
python3 - "$tmp" "$base" "$head" "$merge_base" "$hash" "$resolution_hash" <<'PY' || {
import json, sys
path, base, head, merge_base, digest, resolution_digest = sys.argv[1:7]
with open(path, "w") as handle:
    json.dump({
        "version": 2,
        "base": base,
        "head": head,
        "merge_base": merge_base,
        "diff_sha256": digest,
        "resolution_sha256": resolution_digest,
    }, handle, separators=(",", ":"))
    handle.write("\n")
PY
  rm -f "$tmp"
  echo "pr-gate: python3 failed while writing the stamp." >&2
  exit 1
}
mv -f "$tmp" "$stamp" || {
  rm -f "$tmp"
  echo "pr-gate: cannot install the stamp." >&2
  exit 1
}

printf 'bstack-review-receipt: v2 head=%s base=%s merge_base=%s diff_sha256=%s\n' "$head" "$base" "$merge_base" "$hash"
