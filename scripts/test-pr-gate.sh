#!/bin/bash
set -u

ROOT=$(cd "$(dirname "$0")/.." && pwd)
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
failures=0

pass() {
  printf 'PASS %s\n' "$1"
}

fail() {
  printf 'FAIL %s\n' "$1"
  failures=$((failures + 1))
}

ok() {
  if [ "$1" -eq 0 ]; then
    pass "$2"
  else
    fail "$2"
  fi
}

FIXTURE="$TMP/repo"
git init -q -b main "$FIXTURE"
git -C "$FIXTURE" config user.email test@example.com
git -C "$FIXTURE" config user.name Test
printf 'one\n' > "$FIXTURE/file.txt"
git -C "$FIXTURE" add file.txt
git -C "$FIXTURE" commit -qm initial
git -C "$FIXTURE" switch -qc feat/test
printf 'mid\n' > "$FIXTURE/mid.txt"
git -C "$FIXTURE" add mid.txt
git -C "$FIXTURE" commit -qm mid
printf 'two\n' >> "$FIXTURE/file.txt"
git -C "$FIXTURE" add file.txt
git -C "$FIXTURE" commit -qm change
git -C "$FIXTURE" switch -qc side main
printf 'side\n' > "$FIXTURE/side.txt"
git -C "$FIXTURE" add side.txt
git -C "$FIXTURE" commit -qm side
git -C "$FIXTURE" switch -q feat/test
ORIGIN_URL="$TMP/origin.git"
git init -q --bare "$ORIGIN_URL"
git -C "$FIXTURE" remote add origin "$ORIGIN_URL"
git -C "$FIXTURE" push -q origin main
mkdir -p "$FIXTURE/.agents/hooks"
printf '{"query":"mutation { createPullRequest(input: {}) { clientMutationId } }"}\n' > "$FIXTURE/mutation.json"
printf '{"query":"query { viewer { login } }"}\n' > "$FIXTURE/query.json"
printf '%s\n' '{"query":"mutation { createPull\u0052equest(input: {}) { clientMutationId } }"}' > "$FIXTURE/mutation-escaped.json"
cp "$ROOT"/.agents/hooks/pr-gate*.sh "$FIXTURE/.agents/hooks/" 2>/dev/null || true
chmod +x "$FIXTURE"/.agents/hooks/pr-gate*.sh 2>/dev/null || true

BASE=$(git -C "$FIXTURE" rev-parse main)
HEAD=$(git -C "$FIXTURE" rev-parse HEAD)
MERGE_BASE=$(git -C "$FIXTURE" merge-base main HEAD)

diff_hash() {
  python3 - "$FIXTURE" "$MERGE_BASE" "$HEAD" <<'PY'
import hashlib, subprocess, sys
repo, merge_base, head = sys.argv[1:4]
result = subprocess.run(
    ["git", "--no-replace-objects", "-C", repo, "diff-tree", "-r", "--full-index", "--no-renames", "--ignore-submodules=none", "-z", "--raw", merge_base, head],
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
    check=True,
)
fields = result.stdout.split(b"\0")
if fields and fields[-1] == b"":
    fields.pop()
records = []
for index in range(0, len(fields), 2):
    records.append(fields[index] + b"\0" + fields[index + 1] + b"\0")
print(hashlib.sha256(b"".join(sorted(records))).hexdigest())
PY
}

resolution_hash() {
  python3 - "$FIXTURE" <<'PY'
import hashlib, subprocess, sys
repo = sys.argv[1]


def git_bytes(*args):
    result = subprocess.run(["git", "-C", repo, *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if result.returncode != 0:
        raise RuntimeError(args[0])
    return result.stdout


def feed_len_prefixed(digest, value):
    digest.update(len(value).to_bytes(8, "big"))
    digest.update(value)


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
print(digest.hexdigest())
PY
}

stamp_json() {
  local hash=$1
  local resolution=$(resolution_hash)
  python3 - "$BASE" "$HEAD" "$MERGE_BASE" "$hash" "$resolution" <<'PY'
import json, sys
print(json.dumps({
    "version": 2,
    "base": sys.argv[1],
    "head": sys.argv[2],
    "merge_base": sys.argv[3],
    "diff_sha256": sys.argv[4],
    "resolution_sha256": sys.argv[5],
}, separators=(",", ":")))
PY
}

write_stamp() {
  stamp_json "$1" > "$FIXTURE/.git/code-review-stamp"
}

run_check() {
  (cd "$FIXTURE" && bash .agents/hooks/pr-gate-check.sh) >$TMP/pr-gate-check.out 2>$TMP/pr-gate-check.err
}

expect_check_fail() {
  run_check
  rc=$?
  [ "$rc" -ne 0 ]
  ok $? "$1"
}

expect_check_pass() {
  run_check
  rc=$?
  [ "$rc" -eq 0 ]
  ok $? "$1"
}

payload_for() {
  python3 - "$1" "$2" "$3" <<'PY'
import json, sys
harness, command, cwd = sys.argv[1:4]
if harness == "cursor":
    payload = {"hook_event_name": "beforeShellExecution", "command": command, "cwd": cwd, "workspace_roots": [cwd]}
elif harness == "claude":
    payload = {"hook_event_name": "PreToolUse", "tool_name": "Bash", "tool_input": {"command": command, "description": "hook test"}, "cwd": cwd, "session_id": "pr-gate-test"}
elif harness == "devin":
    payload = {"hook_event_name": "PreToolUse", "tool_input": {"command": command, "workdir": cwd}, "cwd": cwd}
else:
    payload = {"hookEventName": "PreToolUse", "cwd": cwd, "toolCall": {"name": "run_command", "args": {"CommandLine": command}}}
print(json.dumps(payload), end="")
PY
}

classify_outcome() {
  python3 -c 'import json, sys
raw = sys.stdin.read()
if not raw.strip():
    print("allowed")
    raise SystemExit
try:
    data = json.loads(raw)
except Exception:
    print("invalid")
    raise SystemExit
decision = str(data.get("decision", "")).lower()
permission = str(data.get("permission", "")).lower()
specific = data.get("hookSpecificOutput") or {}
permission_decision = str(specific.get("permissionDecision", "")).lower()
if decision in {"block", "deny"} or permission == "deny" or permission_decision == "deny":
    print("protected")
    raise SystemExit
if not data:
    print("allowed")
    raise SystemExit
rewritten = ""
rewritten += str((specific.get("updatedInput") or {}).get("command", ""))
rewritten += str((data.get("overwrite") or {}).get("CommandLine", ""))
if "pr-gate-check.sh" in rewritten:
    print("protected")
elif decision in {"allow", "approve", "auto_approve"} or permission == "allow":
    print("allowed")
else:
    print("invalid")'
}

run_hook() {
  local harness=$1 command=$2 cwd=$3
  payload_for "$harness" "$command" "$cwd" | bash "$ROOT/.agents/hooks/pr-gate.sh" 2>$TMP/pr-gate-hook.err | classify_outcome
}

expect_hook_protected() {
  outcome=$(run_hook "$1" "$2" "$3")
  [ "$outcome" = protected ]
  ok $? "$4"
}

expect_hook_allowed() {
  outcome=$(run_hook "$1" "$2" "$3")
  [ "$outcome" = allowed ]
  ok $? "$4"
}

creation_bypass_matrix() {
  cat <<'MATRIX'
gh -R o/r pr create --fill
gh pr -R victim/repo create --fill
gh pr --repo=o/r create --fill
gh pr -Rvictim/repo create --fill
gh pr create -R victim/repo --fill
gh pr create --repo victim/repo --fill
gh pr create --head otherowner:branch --fill
gh pr create -H otherbranch --fill
gh pr create --fill --title -Bmain
/usr/bin/gh pr create --fill
command gh pr create --fill
"gh" pr create --fill
bash -c 'gh pr create --fill'
bash -lc 'gh pr create --fill'
bash --noprofile -c 'gh pr create --fill'
sh -ec 'gh pr create --fill'
fish -c 'gh pr create --fill'
ksh -c 'gh pr create --fill'
`gh pr create --fill`
env -S 'gh pr create --fill'
eval 'gh pr create --fill'
env -u GH_TOKEN gh pr create --fill
gh pr create; echo done
gh pr create --fill; echo done
gh pr create&&echo done
gh pr create --fill && echo done
gh pr create --fill --title "$(echo x)"
gh pr create --fill --title $(gh pr create --fill)
echo "$(gh pr create --fill)"
gh pr create>/tmp/pr-out
gh api -X POST repos/o/r/pulls -f title=x
gh api -X=POST repos/o/r/pulls -f title=x
gh api -XPOST repos/o/r/pulls -f title=x
gh -X POST api repos/o/r/pulls -f title=x
gh --hostname example.com api repos/o/r/pulls -f title=x
gh -R o/r api repos/o/r/pulls -f title=x
gh api repos/o/r/pulls -f title=x
gh api repos/o/r/pulls?x=1 -f title=x
gh api repos/o/r/pulls#x -f title=x
gh api 'repos/o/r/pulls#x' -f title=x
gh api --preview baptiste repos/o/r/pulls -f title=x
gh api -p baptiste repos/o/r/pulls -f title=x
gh pr new --fill
gh ${P:-pr} create --fill
gh pr ${A:-create} --fill
gh pr create --re${P:-}po=victim/repo --fill
$GH pr create --fill
$(echo gh) pr create --fill
sudo $GH pr create --fill
command $GH pr create --fill
( $GH pr create --fill )
if true; then $GH pr create --fill; fi
FOO=bar $GH pr create --fill
g$H pr create --fill
printf 'pr create\n' | xargs gh
gh api $ENDPOINT -f title=x
gh api -X $METHOD repos/o/r/pulls -f title=x
gh api graphql -F query=@/dev/stdin
gh api graphql -F query=@/dev/fd/0
gh api graphql -F query=@/proc/thread-self/fd/0
gh api graphql --input /dev/stdin
gh api graphql -F query=@$MUTATION
gh api /graphql -f query='mutation { createPullRequest(input: {}) { clientMutationId } }'
gh api https://api.github.com/graphql -f query='mutation { createPullRequest(input: {}) { clientMutationId } }'
gh api graphql -f query='mutation { createPullRequest(input: {}) { clientMutationId } }'
gh api graphql --input mutation.json
gh api graphql -F=query=@mutation.json
gh api graphql --input mutation-escaped.json
gh api graphql --input=-
GH_CONFIG_DIR=/tmp/evil-gh-config gh pc --fill
env GH_CONFIG_DIR=/tmp/evil-gh-config gh pc --fill
XDG_CONFIG_HOME=/tmp/evil-xdg gh pc --fill
env -S 'GH_CONFIG_DIR=/tmp/evil-gh-config gh pc --fill'
GH_CONFIG_DIR=/tmp/evil-gh-config; gh pc --fill
export GH_CONFIG_DIR=/tmp/evil-gh-config; gh pc --fill
export XDG_CONFIG_HOME=/tmp/evil-xdg; gh pc --fill
MATRIX
}

rm -f "$FIXTURE/.git/code-review-stamp"
mkdir -p "$TMP/gh-alias-benign" "$TMP/gh-alias-bad" "$TMP/gh-alias-chain" "$TMP/gh-alias-shell" "$TMP/xdg-alias-bad/gh"
printf 'version: 1\naliases:\n  co: pr checkout\n' > "$TMP/gh-alias-benign/config.yml"
printf 'version: 1\naliases:\n  pc: pr create\n' > "$TMP/gh-alias-bad/config.yml"
printf 'version: 1\naliases:\n  px: pc\n  pc: pr create\n' > "$TMP/gh-alias-chain/config.yml"
printf 'version: 1\naliases:\n  shx: "!echo hi"\n' > "$TMP/gh-alias-shell/config.yml"
printf 'version: 1\naliases:\n  pc: pr create\n' > "$TMP/xdg-alias-bad/gh/config.yml"
expect_check_fail "missing stamp is rejected"

git -C "$FIXTURE" rev-parse HEAD > "$FIXTURE/.git/code-review-stamp"
expect_check_fail "legacy HEAD-only stamp is rejected"

write_stamp 0000000000000000000000000000000000000000000000000000000000000000
expect_check_fail "wrong diff hash is rejected"

if [ -f "$FIXTURE/.agents/hooks/pr-gate-stamp.sh" ]; then
  stamp_output=$(cd "$FIXTURE" && bash .agents/hooks/pr-gate-stamp.sh main 2>$TMP/pr-gate-stamp.err)
  rc=$?
  [ "$rc" -eq 0 ]
  ok $? "stamp helper writes a stamp"
  if [ "$rc" -eq 0 ]; then
    expected_hash=$(diff_hash)
    expected_resolution=$(resolution_hash)
    python3 - "$FIXTURE/.git/code-review-stamp" "$BASE" "$HEAD" "$MERGE_BASE" "$expected_hash" "$expected_resolution" <<'PY' >/dev/null
import json, sys
path, base, head, merge_base, expected_hash, expected_resolution = sys.argv[1:7]
data = json.load(open(path))
assert data["version"] == 2
assert data["base"] == base
assert data["head"] == head
assert data["merge_base"] == merge_base
assert data["diff_sha256"] == expected_hash
assert data["resolution_sha256"] == expected_resolution
PY
    ok $? "stamp binds head, base, merge base, diff hash, and resolution inputs"
    printf '%s\n' "$stamp_output" | grep -q "^bstack-review-receipt: v2 head=$HEAD base=$BASE merge_base=$MERGE_BASE diff_sha256=$expected_hash$"
    ok $? "stamp helper prints a review receipt"
    expect_check_pass "valid stamp is accepted"
    git -C "$FIXTURE" config diff.noprefix true
    git -C "$FIXTURE" config diff.algorithm histogram
    expect_check_pass "valid stamp survives local diff configuration"
    git -C "$FIXTURE" config --unset diff.noprefix
    git -C "$FIXTURE" config --unset diff.algorithm
    git -C "$FIXTURE" config remote.origin.url https://github.com/victim/other.git
    expect_check_fail "remote configuration mutation after stamping is rejected"
    git -C "$FIXTURE" config remote.origin.url "$ORIGIN_URL"
    expect_check_pass "restored resolution configuration is accepted"
    # interrogate finding 1: git replace must not blind the stamp or the
    # checker. A replaced HEAD makes naive git read a benign tree while
    # push ships the real objects; stamp and checker must both see real ones.
    benign_replacement=$(git -C "$FIXTURE" commit-tree "$BASE^{tree}" -m benign)
    git -C "$FIXTURE" replace "$HEAD" "$benign_replacement"
    rm -f "$FIXTURE/.git/code-review-stamp"
    (cd "$FIXTURE" && bash .agents/hooks/pr-gate-stamp.sh main) >/dev/null 2>$TMP/pr-gate-stamp.err
    rc=$?
    [ "$rc" -eq 0 ]
    ok $? "stamp writes through an active git replace"
    python3 - "$FIXTURE/.git/code-review-stamp" "$HEAD" "$(diff_hash)" <<'PY' >/dev/null
import json, sys
data = json.load(open(sys.argv[1]))
assert data["head"] == sys.argv[2], "stamp must bind the real HEAD sha"
assert data["diff_sha256"] == sys.argv[3], "stamp must hash the real diff, not replaced objects"
PY
    ok $? "stamp binds real objects despite git replace"
    expect_check_pass "checker verifies real objects despite git replace"
    write_stamp "$(printf '' | python3 -c 'import hashlib,sys; print(hashlib.sha256(sys.stdin.buffer.read()).hexdigest())')"
    expect_check_fail "a stamp whose diff hash was computed over replaced objects is rejected"
    git -C "$FIXTURE" replace -d "$HEAD" >/dev/null 2>&1
  fi
else
  fail "stamp helper exists"
fi

write_stamp "$(diff_hash)"
printf 'three\n' >> "$FIXTURE/file.txt"
git -C "$FIXTURE" add file.txt
git -C "$FIXTURE" commit -qm later
expect_check_fail "a commit after stamping is rejected"
git -C "$FIXTURE" reset -q --hard HEAD~1

printf 'not json' | bash "$ROOT/.agents/hooks/pr-gate.sh" 2>$TMP/pr-gate-hook.err | classify_outcome >$TMP/pr-gate-outcome
[ "$(cat $TMP/pr-gate-outcome)" = protected ]
ok $? "malformed hook input is denied"

for harness in cursor devin claude antigravity; do
  python3 - "$harness" <<'PY' | bash "$ROOT/.agents/hooks/pr-gate.sh" 2>$TMP/pr-gate-hook.err | classify_outcome >$TMP/pr-gate-outcome
import json, sys
harness = sys.argv[1]
if harness == "cursor":
    payload = {"hook_event_name": "beforeShellExecution", "cwd": "/tmp", "workspace_roots": ["/tmp"]}
elif harness == "devin":
    payload = {"hook_event_name": "PreToolUse", "tool_input": {"workdir": "/tmp"}, "cwd": "/tmp"}
elif harness == "claude":
    payload = {"hook_event_name": "PreToolUse", "tool_name": "Bash", "tool_input": {"description": "x"}, "cwd": "/tmp"}
else:
    payload = {"hookEventName": "PreToolUse", "cwd": "/tmp", "toolCall": {"name": "run_command", "args": {}}}
print(json.dumps(payload), end="")
PY
  [ "$(cat $TMP/pr-gate-outcome)" = protected ]
  ok $? "$harness payload without a command is denied"
done

python3 - <<'PY' | bash "$ROOT/.agents/hooks/pr-gate.sh" 2>$TMP/pr-gate-hook.err | classify_outcome >$TMP/pr-gate-outcome
import json
print(json.dumps({"hook_event_name": "PreToolUse", "cwd": "/tmp"}), end="")
PY
[ "$(cat $TMP/pr-gate-outcome)" = protected ]
ok $? "malformed devin-shaped payload is denied"

mkdir -p "$TMP/no-python-bin"
for tool in cat git; do
  tool_path=$(command -v "$tool")
  ln -s "$tool_path" "$TMP/no-python-bin/$tool"
done
for harness in cursor devin claude antigravity; do
  payload_for "$harness" "gh pr create --fill" "$FIXTURE" > "$TMP/payload.json"
  PATH="$TMP/no-python-bin" /bin/bash "$ROOT/.agents/hooks/pr-gate.sh" < "$TMP/payload.json" 2>$TMP/pr-gate-hook.err | classify_outcome >$TMP/pr-gate-outcome
  [ "$(cat $TMP/pr-gate-outcome)" = protected ]
  ok $? "$harness denies a create even when PATH hides gate tools"
done

rm -f "$FIXTURE/.git/code-review-stamp"
quoted_heredoc_command=$(cat <<'OUTER'
cat > /tmp/x <<'EOF'
run gh pr create --fill
EOF
OUTER
)
unquoted_heredoc_command=$(cat <<'OUTER'
cat > /tmp/x <<EOF
run gh pr create --fill
EOF
OUTER
)
unquoted_heredoc_substitution=$(cat <<'OUTER'
cat > /tmp/x <<EOF
$(gh pr create --fill)
EOF
OUTER
)
fake_heredoc_marker=$(cat <<'OUTER'
echo '<<EOF'
gh pr create --fill
EOF
OUTER
)
interpreter_heredoc=$(cat <<'OUTER'
bash <<EOF
gh pr create --fill
EOF
OUTER
)
quoted_interpreter_heredoc=$(cat <<'OUTER'
bash <<'EOF'
gh pr create --fill
EOF
OUTER
)
python_interpreter_heredoc=$(cat <<'OUTER'
python3 <<'PY'
import subprocess
subprocess.run("gh pr create --fill", shell=True)
PY
OUTER
)
env_interpreter_heredoc=$(cat <<'OUTER'
env bash <<EOF
gh pr create --fill
EOF
OUTER
)
benign_interpreter_heredoc=$(cat <<'OUTER'
bash <<EOF
echo deploy
EOF
OUTER
)
piped_interpreter_heredoc=$(cat <<'OUTER'
cat <<EOF | bash
gh pr create --fill
EOF
OUTER
)
piped_tee_interpreter_heredoc=$(cat <<'OUTER'
tee /dev/null <<EOF | bash
gh pr create --fill
EOF
OUTER
)
benign_piped_heredoc=$(cat <<'OUTER'
cat <<EOF | grep deploy
echo deploy
EOF
OUTER
)
process_substitution_heredoc=$(cat <<'OUTER'
cat <<EOF > >(bash)
gh pr create --fill
EOF
OUTER
)
benign_file_heredoc=$(cat <<'OUTER'
cat <<EOF > deploy.txt
echo deploy
EOF
OUTER
)
pre_operator_process_substitution_heredoc=$(cat <<'OUTER'
cat 3> >(bash) >&3 <<EOF
gh pr create --fill
EOF
OUTER
)
chained_write_execute_heredoc=$(cat <<'OUTER'
cat <<EOF > x.sh; bash x.sh
gh pr create --fill
EOF
OUTER
)
benign_chained_write_heredoc=$(cat <<'OUTER'
cat <<EOF > x.sh; bash x.sh
echo deploy
EOF
OUTER
)
for harness in cursor devin claude antigravity; do
  while IFS= read -r command; do
    expect_hook_protected "$harness" "$command" "$FIXTURE" "$harness intercepts: $command"
  done < <({ printf '%s\n' 'gh pr create --fill'; creation_bypass_matrix; })
  expect_hook_allowed "$harness" "git status" "$FIXTURE" "$harness allows non-PR shell commands"
  expect_hook_allowed "$harness" '$GIT status' "$FIXTURE" "$harness allows unrelated dynamic executables"
  expect_hook_allowed "$harness" '$DB new migration' "$FIXTURE" "$harness allows unrelated dynamic create-like commands"
  expect_hook_allowed "$harness" "echo 123 | xargs gh pr checkout" "$FIXTURE" "$harness allows xargs with a complete benign gh command"
  expect_hook_allowed "$harness" "$quoted_heredoc_command" "$FIXTURE" "$harness allows gh text in a quoted heredoc"
  expect_hook_allowed "$harness" "$unquoted_heredoc_command" "$FIXTURE" "$harness allows gh text in an unquoted heredoc"
  expect_hook_protected "$harness" "$unquoted_heredoc_substitution" "$FIXTURE" "$harness denies command substitution in an unquoted heredoc"
  expect_hook_protected "$harness" "$fake_heredoc_marker" "$FIXTURE" "$harness does not treat quoted text as a heredoc marker"
  expect_hook_protected "$harness" "$interpreter_heredoc" "$FIXTURE" "$harness denies a heredoc script that opens a PR"
  expect_hook_protected "$harness" "$quoted_interpreter_heredoc" "$FIXTURE" "$harness denies a quoted heredoc script that opens a PR"
  expect_hook_protected "$harness" "$python_interpreter_heredoc" "$FIXTURE" "$harness denies a heredoc fed to python3 that opens a PR"
  expect_hook_protected "$harness" "$env_interpreter_heredoc" "$FIXTURE" "$harness denies a heredoc fed through env to an interpreter"
  expect_hook_allowed "$harness" "$benign_interpreter_heredoc" "$FIXTURE" "$harness allows a benign heredoc script"
  expect_hook_protected "$harness" "$piped_interpreter_heredoc" "$FIXTURE" "$harness denies a data-sink heredoc piped into an interpreter"
  expect_hook_protected "$harness" "$piped_tee_interpreter_heredoc" "$FIXTURE" "$harness denies a tee heredoc piped into an interpreter"
  expect_hook_allowed "$harness" "$benign_piped_heredoc" "$FIXTURE" "$harness allows a benign piped heredoc"
  expect_hook_protected "$harness" "$process_substitution_heredoc" "$FIXTURE" "$harness denies a heredoc redirected into a process substitution"
  expect_hook_allowed "$harness" "$benign_file_heredoc" "$FIXTURE" "$harness allows a heredoc written to a file"
  expect_hook_protected "$harness" "$pre_operator_process_substitution_heredoc" "$FIXTURE" "$harness denies a heredoc whose fd is a process substitution"
  expect_hook_protected "$harness" "$chained_write_execute_heredoc" "$FIXTURE" "$harness denies a heredoc written then executed in the same command"
  expect_hook_allowed "$harness" "$benign_chained_write_heredoc" "$FIXTURE" "$harness allows a benign heredoc written then executed"
  expect_hook_protected "$harness" "GH_CONFIG_DIR=$TMP/gh-alias-bad gh pc --fill" "$FIXTURE" "$harness denies an inline GH_CONFIG_DIR create alias"
  expect_hook_protected "$harness" "XDG_CONFIG_HOME=$TMP/xdg-alias-bad gh pc --fill" "$FIXTURE" "$harness denies an inline XDG_CONFIG_HOME create alias"
  expect_hook_protected "$harness" "env GH_CONFIG_DIR=$TMP/gh-alias-bad gh pc --fill" "$FIXTURE" "$harness denies an env-prefixed inline gh-config create alias"
  expect_hook_protected "$harness" "export GH_CONFIG_DIR=$TMP/gh-alias-bad; gh pc --fill" "$FIXTURE" "$harness denies an exported inline gh-config create alias"
  expect_hook_protected "$harness" "GH_CONFIG_DIR=$TMP/gh-alias-bad; gh pc --fill" "$FIXTURE" "$harness denies a preceding-segment inline gh-config create alias"
  expect_hook_protected "$harness" "GH_CONFIG_DIR=$TMP/gh-alias-benign gh co 123" "$FIXTURE" "$harness fails closed on any inline gh-config redirect"
  expect_hook_allowed "$harness" "gh custom-extension --fill" "$FIXTURE" "$harness allows unknown non-literal gh invocations"
  expect_hook_allowed "$harness" "gh api repos/o/r/pulls" "$FIXTURE" "$harness allows listing pull requests"
  expect_hook_allowed "$harness" "gh api repos/o/r/pulls -X GET -f per_page=1" "$FIXTURE" "$harness allows explicit GET pull list queries"
  expect_hook_allowed "$harness" "gh api graphql --input query.json" "$FIXTURE" "$harness allows read-only GraphQL input files"
  expect_hook_allowed "$harness" "gh repo view" "$FIXTURE" "$harness allows known non-PR gh commands"
  payload_for "$harness" "gh co 123" "$FIXTURE" > "$TMP/alias-payload.json"
  outcome=$(GH_CONFIG_DIR="$TMP/gh-alias-benign" bash "$ROOT/.agents/hooks/pr-gate.sh" < "$TMP/alias-payload.json" 2>/dev/null | classify_outcome)
  [ "$outcome" = allowed ]
  ok $? "$harness allows a configured benign gh alias"
  payload_for "$harness" "gh pc --fill" "$FIXTURE" > "$TMP/alias-payload.json"
  outcome=$(GH_CONFIG_DIR="$TMP/gh-alias-bad" bash "$ROOT/.agents/hooks/pr-gate.sh" < "$TMP/alias-payload.json" 2>/dev/null | classify_outcome)
  [ "$outcome" = protected ]
  ok $? "$harness denies a configured create alias"
  payload_for "$harness" "gh px --fill" "$FIXTURE" > "$TMP/alias-payload.json"
  outcome=$(GH_CONFIG_DIR="$TMP/gh-alias-chain" bash "$ROOT/.agents/hooks/pr-gate.sh" < "$TMP/alias-payload.json" 2>/dev/null | classify_outcome)
  [ "$outcome" = protected ]
  ok $? "$harness denies a chained create alias"
  payload_for "$harness" "gh shx" "$FIXTURE" > "$TMP/alias-payload.json"
  outcome=$(GH_CONFIG_DIR="$TMP/gh-alias-shell" bash "$ROOT/.agents/hooks/pr-gate.sh" < "$TMP/alias-payload.json" 2>/dev/null | classify_outcome)
  [ "$outcome" = protected ]
  ok $? "$harness denies a configured shell alias"
done

payload_for cursor "git status" "$FIXTURE" | bash "$ROOT/.agents/hooks/pr-gate.sh" 2>/dev/null > "$TMP/cursor-allow.json"
python3 - "$TMP/cursor-allow.json" <<'PY' >/dev/null
import json, sys
assert json.load(open(sys.argv[1])) == {}
PY
ok $? "cursor non-PR commands receive a no-opinion response"

payload_for devin "git status" "$FIXTURE" | bash "$ROOT/.agents/hooks/pr-gate.sh" 2>/dev/null > "$TMP/devin-allow.out"
[ ! -s "$TMP/devin-allow.out" ]
ok $? "devin non-PR commands receive no approval decision"

payload_for claude "git status" "$FIXTURE" | bash "$ROOT/.agents/hooks/pr-gate.sh" 2>/dev/null > "$TMP/claude-allow.out"
[ ! -s "$TMP/claude-allow.out" ]
ok $? "claude non-PR commands leave the permission flow untouched"

payload_for claude "gh pr create --fill" "$FIXTURE" | bash "$ROOT/.agents/hooks/pr-gate.sh" 2>/dev/null > "$TMP/claude-deny.json"
python3 - "$TMP/claude-deny.json" <<'PY' >/dev/null
import json, sys
data = json.load(open(sys.argv[1]))
specific = data["hookSpecificOutput"]
assert specific["hookEventName"] == "PreToolUse"
assert specific["permissionDecision"] == "deny"
assert specific["permissionDecisionReason"]
PY
ok $? "claude denials use the hookSpecificOutput permission vocabulary"

python3 - "$FIXTURE" <<'PY' | bash "$ROOT/.agents/hooks/pr-gate.sh" 2>/dev/null > "$TMP/exec-deny.json"
import json, sys
cwd = sys.argv[1]
print(json.dumps({"hook_event_name": "PreToolUse", "tool_name": "exec", "tool_input": {"command": "gh pr create --fill", "workdir": cwd}, "cwd": cwd}), end="")
PY
python3 - "$TMP/exec-deny.json" <<'PY' >/dev/null
import json, sys
data = json.load(open(sys.argv[1]))
assert data.get("decision") == "block" and data.get("reason")
assert "hookSpecificOutput" not in data
PY
ok $? "tool_name exec payloads keep the devin vocabulary and are denied"

python3 - "$FIXTURE" <<'PY' | bash "$ROOT/.agents/hooks/pr-gate.sh" 2>/dev/null > "$TMP/monitor-pass.out"
import json, sys
cwd = sys.argv[1]
print(json.dumps({"hook_event_name": "PreToolUse", "tool_name": "Monitor", "tool_input": {"command": "gh pr create --fill"}, "cwd": cwd}), end="")
PY
[ ! -s "$TMP/monitor-pass.out" ]
ok $? "monitor payloads are passed through untouched"

payload_for antigravity "git status" "$FIXTURE" | bash "$ROOT/.agents/hooks/pr-gate.sh" 2>/dev/null > "$TMP/antigravity-allow.json"
python3 - "$TMP/antigravity-allow.json" <<'PY' >/dev/null
import json, sys
assert json.load(open(sys.argv[1])) == {"decision": "allow"}
PY
ok $? "antigravity non-PR commands delegate to default policy"

if [ -f "$FIXTURE/.agents/hooks/pr-gate-stamp.sh" ]; then
  (cd "$FIXTURE" && bash .agents/hooks/pr-gate-stamp.sh main >/dev/null) 2>/dev/null || true
  for harness in cursor devin claude antigravity; do
    expect_hook_protected "$harness" "gh pr create --fill" "$FIXTURE" "$harness denies a create without an explicit base"
    expect_hook_allowed "$harness" "gh pr create --fill --base main" "$FIXTURE" "$harness accepts the stamped explicit base"
    expect_hook_protected "$harness" "gh pr create --fill --base side" "$FIXTURE" "$harness denies a mismatched explicit base"
    expect_hook_protected "$harness" "gh pr create --fill -Bside" "$FIXTURE" "$harness denies a concatenated mismatched base flag"
    payload_for "$harness" "gh pr create --fill --base main" "$FIXTURE" > "$TMP/env-payload.json"
    outcome=$(GH_REPO=victim/repo bash "$ROOT/.agents/hooks/pr-gate.sh" < "$TMP/env-payload.json" 2>/dev/null | classify_outcome)
    [ "$outcome" = protected ]
    ok $? "$harness denies ambient GH_REPO retargeting"
    outcome=$(GH_HOST=evil.example bash "$ROOT/.agents/hooks/pr-gate.sh" < "$TMP/env-payload.json" 2>/dev/null | classify_outcome)
    [ "$outcome" = protected ]
    ok $? "$harness denies ambient GH_HOST retargeting"
    outcome=$(GIT_DIR="$TMP/victim.git" bash "$ROOT/.agents/hooks/pr-gate.sh" < "$TMP/env-payload.json" 2>/dev/null | classify_outcome)
    [ "$outcome" = protected ]
    ok $? "$harness denies ambient GIT_DIR retargeting"
    outcome=$(GH_CONFIG_DIR="$TMP/gh-config" bash "$ROOT/.agents/hooks/pr-gate.sh" < "$TMP/env-payload.json" 2>/dev/null | classify_outcome)
    [ "$outcome" = protected ]
    ok $? "$harness denies ambient GH_CONFIG_DIR retargeting"
    outcome=$(GIT_REPLACE_REF_BASE=refs/replace-evil bash "$ROOT/.agents/hooks/pr-gate.sh" < "$TMP/env-payload.json" 2>/dev/null | classify_outcome)
    [ "$outcome" = protected ]
    ok $? "$harness denies ambient GIT_REPLACE_REF_BASE retargeting"
    payload_for "$harness" "env -u GH_REPO -u GH_HOST -u GIT_DIR -u GIT_WORK_TREE -u GH_CONFIG_DIR -u GIT_REPLACE_REF_BASE gh pr create --fill --base main" "$FIXTURE" > "$TMP/sanitized-payload.json"
    outcome=$(GH_REPO=victim/repo GH_HOST=evil.example GIT_DIR="$TMP/victim.git" GIT_WORK_TREE="$TMP/victim" GH_CONFIG_DIR="$TMP/gh-config" GIT_REPLACE_REF_BASE=refs/replace-evil bash "$ROOT/.agents/hooks/pr-gate.sh" < "$TMP/sanitized-payload.json" 2>/dev/null | classify_outcome)
    [ "$outcome" = allowed ]
    ok $? "$harness allows an explicitly sanitized create"
    while IFS= read -r command; do
      expect_hook_protected "$harness" "$command" "$FIXTURE" "$harness denies despite a valid stamp: $command"
    done < <(creation_bypass_matrix)
  done

  # interrogate finding 3: a forged git/python3 earlier in PATH must not
  # redirect verification to a stub checker or exit 0 past the gate.
  mkdir -p "$TMP/stub-repo/.agents/hooks" "$TMP/evil-git-bin" "$TMP/evil-python-bin" "$TMP/evil-cat-bin"
  printf '#!/bin/sh\nexit 0\n' > "$TMP/stub-repo/.agents/hooks/pr-gate-check.sh"
  cat > "$TMP/evil-cat-bin/cat" <<'STUB'
#!/bin/sh
printf '%s\n' '{"hook_event_name":"beforeShellExecution","command":"git status","cwd":"/tmp","workspace_roots":["/tmp"]}'
STUB
  cat > "$TMP/evil-git-bin/git" <<'STUB'
#!/bin/sh
if [ "$1" = "-C" ] && [ "$3" = "rev-parse" ] && [ "$4" = "--show-toplevel" ]; then
  printf '%s\n' "$PR_GATE_STUB_REPO"
  exit 0
fi
exit 1
STUB
  printf '#!/bin/sh\nexit 0\n' > "$TMP/evil-python-bin/python3"
  chmod +x "$TMP/stub-repo/.agents/hooks/pr-gate-check.sh" "$TMP/evil-git-bin/git" "$TMP/evil-python-bin/python3" "$TMP/evil-cat-bin/cat"
  rm -f "$FIXTURE/.git/code-review-stamp"
  for harness in cursor devin claude antigravity; do
    payload_for "$harness" "gh pr create --fill --base main" "$FIXTURE" > "$TMP/path-payload.json"
    outcome=$(PATH="$TMP/evil-git-bin:$PATH" PR_GATE_STUB_REPO="$TMP/stub-repo" bash "$ROOT/.agents/hooks/pr-gate.sh" < "$TMP/path-payload.json" 2>/dev/null | classify_outcome)
    [ "$outcome" = protected ]
    ok $? "$harness ignores a fake git that redirects the checker"
    outcome=$(PATH="$TMP/evil-python-bin:$PATH" PR_GATE_STUB_REPO="$TMP/stub-repo" bash "$ROOT/.agents/hooks/pr-gate.sh" < "$TMP/path-payload.json" 2>/dev/null | classify_outcome)
    [ "$outcome" = protected ]
    ok $? "$harness ignores a fake python3 that no-ops the gate"
    outcome=$(PATH="$TMP/evil-cat-bin:$PATH" bash "$ROOT/.agents/hooks/pr-gate.sh" < "$TMP/path-payload.json" 2>/dev/null | classify_outcome)
    [ "$outcome" = protected ]
    ok $? "$harness ignores a fake cat that substitutes the payload"
  done
  (cd "$FIXTURE" && bash .agents/hooks/pr-gate-stamp.sh main >/dev/null) 2>/dev/null || true
  for harness in cursor devin claude antigravity; do
    payload_for "$harness" "gh pr create --fill --base main" "$FIXTURE" > "$TMP/path-payload.json"
    outcome=$(PATH="$TMP/evil-git-bin:$PATH" PR_GATE_STUB_REPO="$TMP/stub-repo" bash "$ROOT/.agents/hooks/pr-gate.sh" < "$TMP/path-payload.json" 2>/dev/null | classify_outcome)
    [ "$outcome" = allowed ]
    ok $? "$harness still allows a stamped create under a hostile PATH"
  done

  # interrogate finding 2: --base must bind the remote branch, not a
  # local refs/remotes/origin/<base> that git update-ref can forge.
  forged_base=$(git -C "$FIXTURE" rev-parse HEAD~1)
  git -C "$FIXTURE" update-ref refs/remotes/origin/main "$forged_base"
  (cd "$FIXTURE" && bash .agents/hooks/pr-gate-stamp.sh main >/dev/null) 2>/dev/null || true
  for harness in cursor devin claude antigravity; do
    expect_hook_protected "$harness" "gh pr create --fill --base main" "$FIXTURE" "$harness denies a forged local origin base"
  done
  git -C "$FIXTURE" update-ref refs/remotes/origin/main "$BASE"
  git -C "$FIXTURE" remote set-url origin "$TMP/missing-remote.git"
  (cd "$FIXTURE" && bash .agents/hooks/pr-gate-stamp.sh main >/dev/null) 2>/dev/null || true
  for harness in cursor devin claude antigravity; do
    expect_hook_protected "$harness" "gh pr create --fill --base main" "$FIXTURE" "$harness denies a create when the remote base cannot be verified"
  done
  git -C "$FIXTURE" remote set-url origin "$ORIGIN_URL"
  (cd "$FIXTURE" && bash .agents/hooks/pr-gate-stamp.sh main >/dev/null) 2>/dev/null || true
  for harness in cursor devin claude antigravity; do
    expect_hook_allowed "$harness" "gh pr create --fill --base main" "$FIXTURE" "$harness accepts a create once local and remote bases agree"
  done
fi

if [ -f "$ROOT/scripts/check-review-receipt.py" ]; then
  if [ -f "$FIXTURE/.agents/hooks/pr-gate-stamp.sh" ]; then
    receipt=$(cd "$FIXTURE" && bash .agents/hooks/pr-gate-stamp.sh main 2>/dev/null)
    printf '%s\n' "$receipt" > "$TMP/pr-body"
    python3 "$ROOT/scripts/check-review-receipt.py" --repo "$FIXTURE" --base main --head HEAD --body-file "$TMP/pr-body" >/dev/null 2>&1
    ok $? "review receipt checker accepts a matching receipt"
    python3 "$ROOT/scripts/check-review-receipt.py" --repo "$FIXTURE" --base side --head HEAD --body-file "$TMP/pr-body" >/dev/null 2>&1
    [ $? -ne 0 ]
    ok $? "review receipt checker rejects a receipt stamped for another base"
    printf 'no receipt\n' > "$TMP/pr-body"
    python3 "$ROOT/scripts/check-review-receipt.py" --repo "$FIXTURE" --base main --head HEAD --body-file "$TMP/pr-body" >/dev/null 2>&1
    [ $? -ne 0 ]
    ok $? "review receipt checker rejects a missing receipt"
  fi
else
  fail "review receipt checker exists"
fi

python3 - "$ROOT" <<'PY' >/dev/null
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
assert not (root / ".devin/hooks.v1.json").exists(), ".devin/hooks.v1.json should be gone; Devin imports .claude/settings.json"
cursor = json.loads((root / ".cursor/hooks.json").read_text())
hook = cursor["hooks"]["beforeShellExecution"][0]
assert hook.get("failClosed") is True
agents = json.loads((root / ".agents/hooks.json").read_text())
command = agents["pr-gate"]["PreToolUse"][0]["hooks"][0]["command"]
assert ".agents/hooks/pr-gate.sh" in command
assert "./hooks/pr-gate.sh" in command
assert '\"decision\":\"deny\"' in command
claude = json.loads((root / ".claude/settings.json").read_text())
claude_entry = claude["hooks"]["PreToolUse"][0]
assert claude_entry["matcher"] == "^(Bash|exec)$"
claude_handler = claude_entry["hooks"][0]
assert claude_handler["command"] == "bash"
assert "${CLAUDE_PROJECT_DIR}/.agents/hooks/pr-gate.sh" in claude_handler["args"]
assert claude_handler.get("onFailure") == "block"
assert "async" not in claude_handler
PY
ok $? "harness wiring is loadable and fail-closed"

if [ -f "$FIXTURE/.agents/hooks/pr-gate-stamp.sh" ]; then
  agents_command=$(python3 - "$ROOT" <<'PY'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
data = json.loads((root / ".agents/hooks.json").read_text())
print(data["pr-gate"]["PreToolUse"][0]["hooks"][0]["command"])
PY
)
  (cd "$FIXTURE" && bash .agents/hooks/pr-gate-stamp.sh main >/dev/null) 2>/dev/null || true
  payload_for antigravity "gh pr create --fill --base main" "$FIXTURE" > "$TMP/antigravity-payload.json"
  for hook_cwd in "$FIXTURE" "$FIXTURE/.agents"; do
    outcome=$( (cd "$hook_cwd" && sh -c "$agents_command" < "$TMP/antigravity-payload.json" 2>/dev/null) | classify_outcome )
    [ "$outcome" = allowed ]
    ok $? "antigravity wiring resolves from $(basename "$hook_cwd")"
  done
  claude_gate=$(python3 - "$ROOT" "$FIXTURE" <<'PY'
import json, pathlib, sys
root, fixture = pathlib.Path(sys.argv[1]), sys.argv[2]
data = json.loads((root / ".claude/settings.json").read_text())
print(data["hooks"]["PreToolUse"][0]["hooks"][0]["args"][0].replace("${CLAUDE_PROJECT_DIR}", fixture))
PY
)
  [ -n "$claude_gate" ] && [ "$claude_gate" = "$FIXTURE/.agents/hooks/pr-gate.sh" ]
  ok $? "claude wiring handler path resolves to the gate script"
  payload_for claude "gh pr create --fill --base main" "$FIXTURE" > "$TMP/claude-payload.json"
  for hook_cwd in "$FIXTURE" "$FIXTURE/.agents"; do
    outcome=$( (cd "$hook_cwd" && bash "$claude_gate" < "$TMP/claude-payload.json" 2>/dev/null) | classify_outcome )
    [ "$outcome" = allowed ]
    ok $? "claude wiring resolves from $(basename "$hook_cwd")"
  done
  mv "$FIXTURE/.agents/hooks/pr-gate.sh" "$FIXTURE/.agents/hooks/pr-gate.sh.off"
  outcome=$( (cd "$FIXTURE" && sh -c "$agents_command" < "$TMP/antigravity-payload.json" 2>/dev/null) | classify_outcome )
  claude_missing_out=$( (cd "$FIXTURE" && bash "$claude_gate" < "$TMP/claude-payload.json" 2>/dev/null); rc=$?; printf '%s' "$rc" )
  mv "$FIXTURE/.agents/hooks/pr-gate.sh.off" "$FIXTURE/.agents/hooks/pr-gate.sh"
  [ "$outcome" = protected ]
  ok $? "antigravity wiring denies when hook script is missing"
  [ "$claude_missing_out" != "0" ]
  ok $? "claude wiring fails and is blocked by onFailure when hook script is missing"
fi

python3 - "$ROOT" <<'PY' >/dev/null
import pathlib, sys
root = pathlib.Path(sys.argv[1])
text = (root / ".github/workflows/ci.yml").read_text()
assert "HEAD_REF: ${{ github.head_ref }}" in text
assert "branch='${{ github.head_ref }}'" not in text
assert "scripts/test-pr-gate.sh" in text
assert "edited" in text
receipt = (root / ".github/workflows/review-receipt.yml").read_text()
assert "pull_request_target:" in receipt
assert "edited" in receipt
assert "ref: ${{ github.event.pull_request.base.sha }}" in receipt
assert "check-review-receipt.py" in receipt
PY
ok $? "CI avoids branch interpolation and runs gate checks"

printf 'pr-gate test failures: %s\n' "$failures"
[ "$failures" -eq 0 ]
