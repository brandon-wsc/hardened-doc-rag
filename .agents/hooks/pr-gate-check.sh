#!/bin/bash
set -u
# Never honor refs/replace while verifying: a replaced commit must not make
# this checker read benign objects while push ships the real ones.
GIT_NO_REPLACE_OBJECTS=1
export GIT_NO_REPLACE_OBJECTS

fail() {
  echo "pr-gate: $1" >&2
  exit 1
}

command -v python3 >/dev/null 2>&1 || fail "python3 is required to verify the code-review stamp."

GIT_DIR=$(git rev-parse --git-dir 2>/dev/null) || fail "not inside a git worktree — cannot verify code-review stamp."
HEAD=$(git rev-parse HEAD 2>/dev/null) || fail "cannot resolve HEAD — cannot verify code-review stamp."

stamp="$GIT_DIR/code-review-stamp"
[ -f "$stamp" ] || fail "code-review has not run on this branch — run /bstack-code-review."

python3 - "$stamp" "$HEAD" <<'PY' || exit 1
import hashlib, json, os, subprocess, sys

stamp_path, head = sys.argv[1:3]

def fail(message):
    print(f"pr-gate: {message}", file=sys.stderr)
    raise SystemExit(1)

try:
    data = json.loads(open(stamp_path).read())
except (OSError, json.JSONDecodeError):
    fail("code-review stamp is malformed — re-run /bstack-code-review.")

if not isinstance(data, dict) or data.get("version") != 2:
    fail("code-review stamp is not a v2 stamp — re-run /bstack-code-review.")

required = ("base", "head", "merge_base", "diff_sha256", "resolution_sha256")
if any(not isinstance(data.get(key), str) or not data.get(key) for key in required):
    fail("code-review stamp is missing required fields — re-run /bstack-code-review.")

if data["head"] != head:
    fail(f"code-review stamped head {data['head']}, which is not HEAD ({head}) — re-run /bstack-code-review.")


def optional_git(*args):
    return subprocess.run(["git", *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE)


requested_base = os.environ.get("PR_GATE_REQUESTED_BASE", "")
if not requested_base:
    branch_result = optional_git("symbolic-ref", "--quiet", "--short", "HEAD")
    branch = branch_result.stdout.decode(errors="replace").strip() if branch_result.returncode == 0 else ""
    if branch:
        configured_base = optional_git("config", "--get", f"branch.{branch}.gh-merge-base")
        if configured_base.returncode == 0:
            requested_base = configured_base.stdout.decode(errors="replace").strip()
if requested_base:
    candidates = []
    if not requested_base.startswith(("origin/", "refs/")):
        candidates.append(f"origin/{requested_base}")
    candidates.append(requested_base)
    resolved_base = None
    for candidate in candidates:
        result = optional_git("rev-parse", "--verify", f"{candidate}^{{commit}}")
        if result.returncode == 0:
            resolved_base = result.stdout.decode().strip()
            break
    if resolved_base is None:
        fail(f"cannot resolve requested PR base '{requested_base}' in the reviewed worktree — re-run /bstack-code-review.")
    if resolved_base != data["base"]:
        fail(f"requested PR base '{requested_base}' does not resolve to the stamped base commit — re-run /bstack-code-review.")
    # GitHub resolves the PR base against the remote branch, while
    # resolved_base above came from local refs, which anyone can update-ref
    # or leave stale. Bind the two, and fail closed when the remote cannot be
    # consulted or disagrees with the local resolution.
    base_ref_name = requested_base
    if base_ref_name.startswith("origin/"):
        base_ref_name = base_ref_name[len("origin/"):]
    remote_ref = base_ref_name if base_ref_name.startswith("refs/") else f"refs/heads/{base_ref_name}"
    try:
        remote_probe = subprocess.run(
            ["git", "ls-remote", "origin", remote_ref],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        remote_probe = None
    remote_line = (
        remote_probe.stdout.decode(errors="replace").split()
        if remote_probe is not None and remote_probe.returncode == 0
        else []
    )
    if not remote_line:
        fail(f"cannot verify the PR base '{requested_base}' against the 'origin' remote — fetch and re-run /bstack-code-review.")
    if remote_line[0] != resolved_base:
        fail(f"requested PR base '{requested_base}' resolves to {resolved_base} locally but to {remote_line[0]} on the 'origin' remote — fetch and re-run /bstack-code-review.")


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


def git(*args):
    result = subprocess.run(["git", *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if result.returncode != 0:
        fail("cannot recompute the reviewed diff — re-run /bstack-code-review.")
    return result.stdout


def feed_len_prefixed(digest, value):
    digest.update(len(value).to_bytes(8, "big"))
    digest.update(value)


def resolution_inputs_digest():
    branch_result = subprocess.run(
        ["git", "symbolic-ref", "--quiet", "--short", "HEAD"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    branch = branch_result.stdout.strip() if branch_result.returncode == 0 else b""
    raw_config = git("config", "--null", "--list")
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


resolution_digest = resolution_inputs_digest()
if resolution_digest != data["resolution_sha256"]:
    fail("git remote, branch upstream, URL rewrite, or gh resolution configuration changed after review — re-run /bstack-code-review.")

merge_base = git("merge-base", data["base"], head).decode().strip()
if merge_base != data["merge_base"]:
    fail(
        f"code-review stamp merge-base {data['merge_base']} does not match "
        f"{data['base']}...HEAD ({merge_base}) — re-run /bstack-code-review."
    )

raw_diff = git("diff-tree", "-r", "--full-index", "--no-renames", "--ignore-submodules=none", "-z", "--raw", merge_base, head)
try:
    digest, _records = canonical_diff_digest(raw_diff)
except ValueError:
    fail("cannot canonicalize the reviewed diff — re-run /bstack-code-review.")
if digest != data["diff_sha256"]:
    fail("code-review stamp diff hash does not match the current diff — re-run /bstack-code-review.")
PY
