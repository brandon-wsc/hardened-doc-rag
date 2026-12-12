#!/bin/bash
set -u

# Read the payload with a shell builtin, never an external cat: a forged cat
# earlier in the session PATH could otherwise substitute a benign payload
# and let the real command through unseen.
input=
IFS= read -r -d '' input || true

# The gate resolves its own git/python3/gh/bash from a fixed trusted
# directory list, never from the invoking session's PATH: a forged git or
# python3 earlier in PATH could otherwise redirect verification to a stub
# checker or exit 0 past the gate. A missing pinned python3 denies.
PR_GATE_TRUSTED_PATH="/usr/bin:/bin:/usr/sbin:/sbin:/usr/local/bin:/opt/homebrew/bin"
trusted_python3=""
trusted_ifs=$IFS
IFS=:
for trusted_dir in $PR_GATE_TRUSTED_PATH; do
  if [ -x "${trusted_dir}/python3" ]; then
    trusted_python3="${trusted_dir}/python3"
    break
  fi
done
IFS=$trusted_ifs
if [ -z "$trusted_python3" ]; then
  case $input in
    *'"hookEventName"'*)
      printf '%s\n' '{"decision":"deny","reason":"pr-gate: python3 is required and missing."}'
      ;;
    *'"tool_name"'*)
      printf '%s\n' '{"hookSpecificOutput":{"hookEventName":"PreToolUse","permissionDecision":"deny","permissionDecisionReason":"pr-gate: python3 is required and missing."}}'
      ;;
    *'"tool_input"'*)
      printf '%s\n' '{"decision":"block","reason":"pr-gate: python3 is required and missing."}'
      ;;
    *)
      printf '%s\n' '{"permission":"deny","user_message":"Blocked: pr-gate requires python3.","agent_message":"pr-gate: python3 is required and missing."}'
      ;;
  esac
  exit 0
fi
PATH="$PR_GATE_TRUSTED_PATH"
export PATH
# Never honor refs/replace while verifying: a replaced commit must not make
# the stamp, the checker, or this hook read benign objects while push ships
# the real ones.
GIT_NO_REPLACE_OBJECTS=1
export GIT_NO_REPLACE_OBJECTS

"$trusted_python3" - "$input" <<'PY'
import json
import os
import re
import shlex
import stat
import subprocess
import sys

raw = sys.argv[1]
harness = "cursor"


def internal_error_hook(exc_type, exc_value, exc_traceback):
    message = "pr-gate: internal hook error — denying the command."
    if harness == "devin":
        print(json.dumps({"decision": "block", "reason": message}))
    elif harness == "claude":
        print(json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny", "permissionDecisionReason": message}}))
    elif harness == "antigravity":
        print(json.dumps({"decision": "deny", "reason": message}))
    else:
        print(json.dumps({"permission": "deny", "user_message": message, "agent_message": message}))
    sys.stdout.flush()
    os._exit(2)


sys.excepthook = internal_error_hook


def is_git_retargeting_name(name):
    return (
        name in {
            "GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR", "GIT_OBJECT_DIRECTORY",
            "GIT_ALTERNATE_OBJECT_DIRECTORIES", "GIT_INDEX_FILE", "GIT_NAMESPACE",
            "GIT_CONFIG", "GIT_CONFIG_FILE", "GIT_CONFIG_PARAMETERS", "GIT_CONFIG_COUNT",
            "GIT_CONFIG_GLOBAL", "GIT_CONFIG_SYSTEM", "GH_CONFIG_DIR",
            "GIT_REPLACE_REF_BASE",
        }
        or name.startswith("GIT_CONFIG")
        or name.startswith("GIT_NAMESPACE_")
    )


def scrubbed_git_env():
    env = os.environ.copy()
    for name in list(env):
        if is_git_retargeting_name(name) or name in {"GH_REPO", "GH_HOST"}:
            env.pop(name, None)
    env["GIT_NO_REPLACE_OBJECTS"] = "1"
    return env


def combined_deny(message):
    print(json.dumps({
        "decision": "block",
        "permission": "deny",
        "reason": message,
        "user_message": message,
        "agent_message": message,
    }))


try:
    payload = json.loads(raw)
except Exception:
    combined_deny("pr-gate: malformed hook input — denying the command.")
    raise SystemExit
if not isinstance(payload, dict):
    combined_deny("pr-gate: malformed hook input — denying the command.")
    raise SystemExit


def text(value):
    return value if isinstance(value, str) else ""


def first_text(*values):
    for value in values:
        if isinstance(value, str) and value:
            return value
    return ""


def first_item(value):
    if isinstance(value, list) and value and isinstance(value[0], str):
        return value[0]
    return ""


hook_event = text(payload.get("hookEventName"))
snake_event = text(payload.get("hook_event_name"))
tool_call = payload.get("toolCall") if isinstance(payload.get("toolCall"), dict) else {}
tool_input = payload.get("tool_input") if isinstance(payload.get("tool_input"), dict) else {}
args = tool_call.get("args") if isinstance(tool_call.get("args"), dict) else {}

tool_name = text(payload.get("tool_name"))
if tool_call or hook_event:
    harness = "antigravity"
elif tool_name == "Bash":
    harness = "claude"
elif tool_name and tool_name != "exec":
    # Claude Code fires a Bash-matcher hook on other shell-bearing tools
    # (Monitor) where the hook verdict has no effect — nothing to gate.
    raise SystemExit
elif tool_input or snake_event == "PreToolUse":
    harness = "devin"
else:
    harness = "cursor"

if harness == "antigravity":
    if hook_event and hook_event != "PreToolUse":
        raise SystemExit
    raw_command = args.get("CommandLine")
    cwd = first_text(payload.get("cwd")) or first_item(payload.get("workspacePaths"))
elif harness == "claude":
    if snake_event and snake_event != "PreToolUse":
        raise SystemExit
    raw_command = tool_input.get("command")
    cwd = first_text(payload.get("cwd"))
elif harness == "devin":
    if snake_event and snake_event != "PreToolUse":
        raise SystemExit
    raw_command = tool_input.get("command")
    cwd = first_text(
        tool_input.get("workdir"),
        tool_input.get("cwd"),
        payload.get("cwd"),
        os.environ.get("DEVIN_PROJECT_DIR"),
    )
else:
    if snake_event and snake_event != "beforeShellExecution":
        raise SystemExit
    raw_command = payload.get("command")
    cwd = first_text(payload.get("cwd")) or first_item(payload.get("workspace_roots"))

if not isinstance(raw_command, str) or not raw_command.strip():
    combined_deny("pr-gate: shell hook payload has no command string — denying the command.")
    raise SystemExit
command = raw_command
cwd = cwd or os.getcwd()


def allow():
    if harness == "cursor":
        print("{}")
    elif harness in {"devin", "claude"}:
        pass
    else:
        print(json.dumps({"decision": "allow"}))


def deny(message):
    if harness == "cursor":
        print(json.dumps({"permission": "deny", "user_message": message, "agent_message": message}))
    elif harness == "devin":
        print(json.dumps({"decision": "block", "reason": message}))
    elif harness == "claude":
        print(json.dumps({
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": "deny",
                "permissionDecisionReason": message,
            }
        }))
    else:
        print(json.dumps({"decision": "deny", "reason": message}))


def tokens_for(command_text):
    try:
        lexer = shlex.shlex(command_text, posix=True, punctuation_chars="();<>|&`")
        lexer.whitespace_split = True
        lexer.commenters = ""
        return list(lexer)
    except ValueError:
        return command_text.split()


def is_gh(token):
    return token == "gh" or token.endswith("/gh")


expansion_chars = frozenset("$`{}*?[]~")


def has_expansion_syntax(token):
    return any(char in token for char in expansion_chars)


command_starters = {";", "&&", "||", "|", "&", "(", ")", "if", "then", "elif", "else", "while", "until", "do", "!"}
command_prefixes = {"sudo", "doas", "nice", "time", "exec", "nohup", "command", "builtin", "env", "stdbuf", "setsid"}
assignment_token = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
inline_gh_config_assignment = re.compile(r"^(GH_CONFIG_DIR|XDG_CONFIG_HOME)=")


def command_position_indices(tokens):
    positions = {0}
    for index, token in enumerate(tokens[:-1]):
        if token in command_starters:
            positions.add(index + 1)
    expanded = set()
    for position in positions:
        while position < len(tokens) and assignment_token.match(tokens[position]):
            position += 1
        while position < len(tokens) and tokens[position].rsplit("/", 1)[-1] in command_prefixes:
            position += 1
            while position < len(tokens) and assignment_token.match(tokens[position]):
                position += 1
        expanded.add(position)
    return expanded


def dynamic_file_reference(reference):
    if reference in {"-", "/dev/stdin"}:
        return True
    lowered = reference.lower()
    if lowered.startswith("/dev/fd/") or (lowered.startswith("/proc/") and "/fd/" in lowered):
        return True
    return has_expansion_syntax(reference)


def gh_command_segment(tokens, index):
    segment = []
    for token in tokens[index + 1:]:
        if token in {";", "&&", "||", "|"}:
            break
        segment.append(token)
    return segment


def creates_pr_api(tokens, index):
    segment = gh_command_segment(tokens, index)
    if "api" not in segment:
        return False
    api_index = segment.index("api")
    rest = segment[:api_index] + segment[api_index + 1:]
    method = ""
    method_passed = False
    endpoint = ""
    has_payload = False
    graphql_files = []
    input_files = []
    value_options = {
        "-H", "--header", "-q", "--jq", "-t", "--template",
        "--cache", "--hostname", "-b", "--branch", "-R", "--repo", "-p", "--preview",
    }
    field_options = {"-f", "--raw-field", "-F", "--field"}
    boolean_options = {
        "-i", "--include", "--paginate", "--slurp", "--silent", "--verbose",
        "--allow-escape-sequences", "--help",
    }
    unknown_options = []
    redirections = {">", ">>", "<", "<<"}
    cursor = 0
    while cursor < len(rest):
        item = rest[cursor]
        if item.isdigit() and cursor + 1 < len(rest) and rest[cursor + 1] in redirections:
            cursor += 1
            continue
        if item in redirections and cursor + 1 < len(rest):
            cursor += 2
            continue
        if item in ("-X", "--method") and cursor + 1 < len(rest):
            method = rest[cursor + 1]
            method_passed = True
            cursor += 2
            continue
        if item.startswith("--method="):
            method = item.split("=", 1)[1]
            method_passed = True
        elif item.startswith("-X") and len(item) > 2:
            method = item[2:]
            if method.startswith("="):
                method = method[1:]
            method_passed = True
        elif item in field_options and cursor + 1 < len(rest):
            value = rest[cursor + 1]
            has_payload = True
            if item in ("-F", "--field") and value.startswith("query=@"):
                graphql_files.append(value[len("query=@"):])
            cursor += 2
            continue
        elif item.startswith("--raw-field=") or item.startswith("--field="):
            value = item.split("=", 1)[1]
            has_payload = True
            if item.startswith("--field=") and value.startswith("query=@"):
                graphql_files.append(value[len("query=@"):])
        elif (item.startswith("-f") or item.startswith("-F")) and len(item) > 2:
            value = item[2:]
            if value.startswith("="):
                value = value[1:]
            has_payload = True
            if item.startswith("-F") and value.startswith("query=@"):
                graphql_files.append(value[len("query=@"):])
        elif item == "--input" and cursor + 1 < len(rest):
            has_payload = True
            input_files.append(rest[cursor + 1])
            cursor += 2
            continue
        elif item.startswith("--input="):
            has_payload = True
            input_files.append(item.split("=", 1)[1])
        elif item in value_options and cursor + 1 < len(rest):
            cursor += 2
            continue
        elif item in boolean_options or any(item.startswith(option + "=") for option in boolean_options if option.startswith("--")):
            pass
        elif item.startswith("-"):
            unknown_options.append(item)
        elif not endpoint:
            endpoint = item
        cursor += 1

    def normalized_endpoint(value):
        return value.split("?", 1)[0].split("#", 1)[0].rstrip("/")

    def creation_endpoint(value):
        normalized_value = normalized_endpoint(value)
        return (
            normalized_value.lstrip("/") == "graphql"
            or normalized_value.endswith("/graphql")
            or normalized_value.endswith("/pulls")
        )

    if unknown_options and any(
        not item.startswith("-") and creation_endpoint(item)
        for item in rest
    ):
        return True

    if (method_passed and has_expansion_syntax(method)) or (endpoint and has_expansion_syntax(endpoint)):
        return True

    normalized = normalized_endpoint(endpoint)
    graphql_endpoint = normalized.lstrip("/") == "graphql" or normalized.endswith("/graphql")
    if graphql_endpoint:
        joined = "\n".join(tokens)
        if "createPullRequest" in joined:
            return True
        for reference in graphql_files + input_files:
            if dynamic_file_reference(reference):
                return True
            reference_path = reference if os.path.isabs(reference) else os.path.join(cwd, reference)
            try:
                reference_stat = os.stat(reference_path)
                if not stat.S_ISREG(reference_stat.st_mode):
                    return True
                graphql_document = open(reference_path, encoding="utf-8").read()
            except (OSError, UnicodeError, ValueError):
                return True
            try:
                parsed_document = json.loads(graphql_document)
            except json.JSONDecodeError:
                parsed_document = None
            if isinstance(parsed_document, dict) and isinstance(parsed_document.get("query"), str):
                graphql_document = parsed_document["query"]
            if "createPullRequest" in graphql_document:
                return True
        return False
    if not normalized.endswith("/pulls"):
        return False
    if method_passed:
        return method.upper() == "POST"
    return has_payload


def configured_gh_aliases():
    """Return {alias words: expansion} from `gh alias list`, or None when gh
    cannot be consulted at all — callers must treat None as "aliases cannot
    be verified" and fail closed, not as "no aliases exist"."""
    try:
        result = subprocess.run(
            ["gh", "alias", "list"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=os.environ.copy(),
            timeout=2,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    aliases = {}
    for line in result.stdout.decode(errors="replace").splitlines():
        if ":" not in line:
            continue
        name, expansion = line.split(":", 1)
        name = name.strip()
        expansion = expansion.strip()
        if len(expansion) >= 2 and expansion[0] == expansion[-1] and expansion[0] in {"'", '"'}:
            expansion = expansion[1:-1]
        try:
            parts = shlex.split(name)
        except ValueError:
            parts = name.split()
        if parts and expansion:
            aliases[tuple(parts)] = expansion
    return aliases


def gh_positional_words(segment, limit=None):
    value_flags = {"-R", "--repo", "--hostname"}
    words = []
    cursor = 0
    while cursor < len(segment) and (limit is None or len(words) < limit):
        item = segment[cursor]
        if item in value_flags and cursor + 1 < len(segment):
            cursor += 2
            continue
        if item.startswith("-R") and len(item) > 2:
            cursor += 1
            continue
        if any(item.startswith(flag + "=") for flag in value_flags if flag.startswith("--")):
            cursor += 1
            continue
        if item.startswith("-"):
            cursor += 1
            continue
        words.append(item)
        cursor += 1
    return words


def gh_subcommand_pair(segment):
    return gh_positional_words(segment, 2)


def alias_expansion_creates_pr(expansion, aliases, depth=0):
    if depth > 4:
        return True
    if expansion.lstrip().startswith("!"):
        return True
    expansion_tokens = tokens_for(expansion)
    expansion_words = gh_positional_words(expansion_tokens)
    if len(expansion_words) >= 2 and expansion_words[0] == "pr" and expansion_words[1] in {"create", "new"}:
        return True
    if expansion_words and expansion_words[0] == "api" and creates_pr_api(["gh"] + expansion_tokens, 0):
        return True
    for alias, target in aliases.items():
        if tuple(expansion_words[:len(alias)]) == alias:
            if alias_expansion_creates_pr(target, aliases, depth + 1):
                return True
    return False


def dynamic_command_creates_pr(tokens, index):
    start = index + 1
    if tokens[index] == "$" and start < len(tokens) and tokens[start] == "(":
        depth = 0
        for close_index in range(start, len(tokens)):
            if tokens[close_index] == "(":
                depth += 1
            elif tokens[close_index] == ")":
                depth -= 1
                if depth == 0:
                    start = close_index + 1
                    break
    following = []
    for item in tokens[start:]:
        if item in {";", "&&", "||", "|", "&", "(", ")"}:
            break
        following.append(item)
    return any(
        first == "pr" and second in {"create", "new"}
        for first, second in zip(following, following[1:])
    )


def heredoc_markers(line):
    markers = []
    quote = None
    escaped = False
    cursor = 0
    while cursor < len(line):
        char = line[cursor]
        if escaped:
            escaped = False
            cursor += 1
            continue
        if char == "\\" and quote != "'":
            escaped = True
            cursor += 1
            continue
        if quote:
            if char == quote:
                quote = None
            cursor += 1
            continue
        if char in {"'", '"'}:
            quote = char
            cursor += 1
            continue
        if char == "<" and line[cursor:cursor + 3] not in {"<<<"} and line[cursor:cursor + 2] == "<<":
            scan = cursor + 2
            strip_tabs = False
            if scan < len(line) and line[scan] == "-":
                strip_tabs = True
                scan += 1
            while scan < len(line) and line[scan] in " \t":
                scan += 1
            delimiter = ""
            quoted = False
            if scan < len(line) and line[scan] in {"'", '"'}:
                quoted = True
                delimiter_quote = line[scan]
                scan += 1
                end = line.find(delimiter_quote, scan)
                if end != -1:
                    delimiter = line[scan:end]
                    scan = end + 1
            else:
                end = scan
                while end < len(line) and line[end] not in " \t;|&<>()":
                    end += 1
                delimiter = line[scan:end]
                scan = end
            if delimiter:
                markers.append((delimiter, quoted, strip_tabs))
            cursor = max(scan, cursor + 2)
            continue
        cursor += 1
    return markers


def split_heredocs(command_text):
    output = []
    heredocs = []
    active = None
    for line in command_text.splitlines(keepends=True):
        if active:
            delimiter, quoted, strip_tabs, marker_line, body = active
            end = line.rstrip("\r\n")
            if strip_tabs:
                end = end.lstrip("\t")
            if end == delimiter:
                heredocs.append((marker_line, "".join(body), quoted))
                active = None
            else:
                body.append(line)
            continue
        output.append(line)
        markers = heredoc_markers(line)
        if markers:
            delimiter, quoted, strip_tabs = markers[0]
            active = (delimiter, quoted, strip_tabs, line, [])
    if active:
        heredocs.append((active[3], "".join(active[4]), active[1]))
    return "".join(output), heredocs


def command_substitution_bodies(text):
    bodies = []
    cursor = 0
    while cursor < len(text):
        if text.startswith("$(", cursor):
            depth = 1
            scan = cursor + 2
            quote = None
            escaped = False
            while scan < len(text) and depth:
                char = text[scan]
                if escaped:
                    escaped = False
                elif char == "\\" and quote != "'":
                    escaped = True
                elif quote:
                    if char == quote:
                        quote = None
                elif char in {"'", '"'}:
                    quote = char
                elif char == "(":
                    depth += 1
                elif char == ")":
                    depth -= 1
                scan += 1
            end = scan - 1 if depth == 0 else scan
            bodies.append(text[cursor + 2:end])
            cursor = scan
            continue
        if text[cursor] == "`":
            end = text.find("`", cursor + 1)
            if end == -1:
                bodies.append(text[cursor + 1:])
                break
            bodies.append(text[cursor + 1:end])
            cursor = end + 1
            continue
        cursor += 1
    return bodies


def contains_pr_creation(tokens, depth=0):
    command_positions = command_position_indices(tokens)
    alias_cache = {}
    for index, token in enumerate(tokens):
        if depth < 5 and ("$" in token or "`" in token) and contains_pr_creation(tokens_for(token), depth + 1):
            return True
        if index in command_positions and has_expansion_syntax(token) and dynamic_command_creates_pr(tokens, index):
            return True
        if is_gh(token):
            segment = gh_command_segment(tokens, index)
            if any(inline_gh_config_assignment.match(other) for other in tokens):
                # An inline GH_CONFIG_DIR=/XDG_CONFIG_HOME= assignment anywhere
                # in the command re-points gh's config and alias resolution
                # somewhere the ambient alias consult never looked — whether
                # it prefixes the gh invocation, rides an export/declare, or
                # sits in an earlier segment of the same command string. There
                # is no legitimate reason to redirect gh's config inline, so
                # this is a creation form.
                return True
            if "aliases" not in alias_cache:
                aliases = configured_gh_aliases()
                alias_cache["aliases"] = aliases if aliases is not None else {}
                alias_cache["aliases_available"] = aliases is not None
            if not alias_cache["aliases_available"]:
                # gh could not be consulted, so alias-based creation cannot
                # be ruled out — fail closed on any gh use.
                return True
            positional_words = gh_positional_words(segment)
            for alias, expansion in alias_cache["aliases"].items():
                if tuple(positional_words[:len(alias)]) == alias and alias_expansion_creates_pr(expansion, alias_cache["aliases"]):
                    return True
            subcommands = gh_subcommand_pair(segment)
            if subcommands and has_expansion_syntax(subcommands[0]):
                return True
            if len(subcommands) >= 2 and subcommands[0] == "pr" and has_expansion_syntax(subcommands[1]):
                return True
            if len(subcommands) >= 2 and subcommands[0] == "pr" and subcommands[1] in {"create", "new"}:
                return True
            if creates_pr_api(tokens, index):
                return True
        executable = token.rsplit("/", 1)[-1]
        if executable in {"xargs", "parallel"}:
            for later_index in range(index + 1, len(tokens)):
                if not is_gh(tokens[later_index]):
                    continue
                words = gh_positional_words(gh_command_segment(tokens, later_index))
                if not words or has_expansion_syntax(words[0]):
                    return True
                if words[0] == "api":
                    return True
                if words[0] == "pr" and (len(words) < 2 or words[1] in {"create", "new"} or has_expansion_syntax(words[1])):
                    return True
        if executable in {"bash", "sh", "zsh", "dash", "fish", "ksh"}:
            for option_index in range(index + 1, len(tokens)):
                option = tokens[option_index]
                is_command_option = option == "-c" or (
                    option.startswith("-")
                    and not option.startswith("--")
                    and "c" in option[1:]
                )
                if is_command_option and option_index + 1 < len(tokens):
                    if contains_pr_creation(tokens_for(tokens[option_index + 1]), depth + 1):
                        return True
        if executable == "env":
            for option_index in range(index + 1, len(tokens)):
                option = tokens[option_index]
                payload = None
                if option in {"-S", "--split-string"} and option_index + 1 < len(tokens):
                    payload = tokens[option_index + 1]
                elif option.startswith("-S") and len(option) > 2:
                    payload = option[2:]
                elif option.startswith("--split-string="):
                    payload = option.split("=", 1)[1]
                if payload and contains_pr_creation(tokens_for(payload), depth + 1):
                    return True
        if token == "eval" and index + 1 < len(tokens):
            if contains_pr_creation(tokens_for(" ".join(tokens[index + 1:])), depth + 1):
                return True
    return False


heredoc_data_targets = {"cat", "tee"}


def has_process_substitution(tokens):
    return any(
        token.endswith("(") and token[:-1] and set(token[:-1]) <= {">", "<"}
        for token in tokens
    )


def heredoc_body_needs_scan(marker_line):
    """Decide whether the heredoc body opened on marker_line must be scanned
    as a script. cat/tee are data sinks only while the marker line ends
    there; a pipe, background job, chained command, or process substitution
    can hand their output to a program we cannot vouch for. Every other
    target (interpreters, wrappers, unknown or dynamic command words) may
    execute its body."""
    try:
        lexer = shlex.shlex(marker_line, posix=True, punctuation_chars="();<>|&`")
        lexer.whitespace_split = True
        lexer.commenters = ""
        line_tokens = list(lexer)
    except ValueError:
        return True
    marker_index = None
    for position, line_token in enumerate(line_tokens):
        if line_token == "<<":
            marker_index = position
            break
    if marker_index is None:
        return True
    position = 0
    while position < marker_index and (
        assignment_token.match(line_tokens[position])
        or line_tokens[position].rsplit("/", 1)[-1] in command_prefixes
    ):
        position += 1
    if position >= marker_index:
        return True
    target = line_tokens[position].rsplit("/", 1)[-1]
    if target not in heredoc_data_targets:
        return True
    # A data sink is only proven data while its marker line ends there: a
    # pipe, background job, or chained command can hand the body to an
    # interpreter (`cat <<EOF | bash`, `cat <<EOF > x.sh; bash x.sh`), and
    # process substitution `>(...)`/`<(...)` anywhere on the line does the
    # same.
    if has_process_substitution(line_tokens):
        return True
    return any(
        token in {"|", "|&", ";", "&&", "||", "&"}
        for token in line_tokens[marker_index:]
    )


def heredoc_body_creates_pr(body):
    if contains_pr_creation(tokens_for(body), 1):
        return True
    # Interpreter bodies are not shell token streams (a quoted string stays a
    # single token), so also watch for the literal creation words.
    return re.search(r"\bpr\s+create\b|\bpr\s+new\b|createPullRequest", body) is not None


scan_command, heredocs = split_heredocs(command)
tokens = tokens_for(scan_command)
heredoc_creation = False
for marker_line, body, quoted in heredocs:
    if heredoc_creation:
        break
    if not quoted and any(
        contains_pr_creation(tokens_for(substitution))
        for substitution in command_substitution_bodies(body)
    ):
        heredoc_creation = True
        break
    if heredoc_body_needs_scan(marker_line) and heredoc_body_creates_pr(body):
        heredoc_creation = True
        break

if not contains_pr_creation(tokens) and not heredoc_creation:
    allow()
    raise SystemExit

plain_literal = re.match(r"^gh[ \t]+pr[ \t]+create(?:[ \t]|$)", command) is not None
sanitized_literal = re.match(r"^env[ \t]+-u[ \t]+GH_REPO[ \t]+-u[ \t]+GH_HOST[ \t]+-u[ \t]+GIT_DIR[ \t]+-u[ \t]+GIT_WORK_TREE[ \t]+-u[ \t]+GH_CONFIG_DIR[ \t]+-u[ \t]+GIT_REPLACE_REF_BASE[ \t]+gh[ \t]+pr[ \t]+create(?:[ \t]|$)", command) is not None
literal = plain_literal or sanitized_literal
shell_control = {";", "&&", "||", "|", "&", ">", ">>", "<", "<<", "`"}
has_command_substitution = re.search(r"\$\(|`", command) is not None
has_control_operator = any(token in shell_control for token in tokens) or "\n" in command or "\r" in command or has_command_substitution
if not literal or has_control_operator:
    deny("Blocked: only a single literal `gh pr create` command may open a pull request. Rewritten, quoted, wrapped, chained, or API creation forms are denied.")
    raise SystemExit

if any(char in command for char in expansion_chars):
    deny("Blocked: `gh pr create` must use literal arguments. Parameter, brace, tilde, and glob expansions are denied because they can alter the argv after inspection.")
    raise SystemExit

git_retargeting_env = [name for name in os.environ if is_git_retargeting_name(name)]
if not sanitized_literal and (os.environ.get("GH_REPO") or os.environ.get("GH_HOST")):
    deny("Blocked: unset GH_REPO and GH_HOST before opening a pull request so the command cannot be retargeted outside this repository.")
    raise SystemExit
if sanitized_literal:
    git_retargeting_env = [
        name for name in git_retargeting_env
        if name not in {"GIT_DIR", "GIT_WORK_TREE", "GH_CONFIG_DIR", "GIT_REPLACE_REF_BASE"}
    ]
if git_retargeting_env:
    deny("Blocked: unset git and gh configuration environment overrides before opening a pull request so the command cannot be retargeted outside this repository.")
    raise SystemExit

creation_options = tokens[tokens.index("create") + 1:]
if any(
    token in {"-R", "--repo", "-H", "--head"}
    or token.startswith("--repo=")
    or token.startswith("--head=")
    or (token.startswith("-R") and len(token) > 2)
    or (token.startswith("-H") and len(token) > 2)
    for token in creation_options
):
    deny("Blocked: `gh pr create` may not use `-R`/`--repo` or `-H`/`--head`; the review receipt only applies to the current branch in the current repository.")
    raise SystemExit

requested_base = ""
create_value_options = {
    "-a", "--assignee", "-b", "--body", "-F", "--body-file", "-l", "--label",
    "-m", "--milestone", "-p", "--project", "-r", "--reviewer", "-T", "--template",
    "-t", "--title", "--recover",
}
cursor = 0
while cursor < len(creation_options):
    option = creation_options[cursor]
    if option == "--":
        break
    if option in {"-B", "--base"}:
        if cursor + 1 >= len(creation_options):
            deny("Blocked: `gh pr create` has a `--base` option without a value.")
            raise SystemExit
        requested_base = creation_options[cursor + 1]
        cursor += 2
        continue
    if option in create_value_options:
        cursor += 2
        continue
    if option.startswith("--base="):
        requested_base = option.split("=", 1)[1]
    elif option.startswith("-B") and len(option) > 2:
        requested_base = option[2:]
    cursor += 1

if not requested_base:
    deny("Blocked: `gh pr create` must pass `--base` explicitly so the pull-request base is bound to the reviewed diff.")
    raise SystemExit

try:
    top = subprocess.run(
        ["git", "-C", cwd, "rev-parse", "--show-toplevel"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
        env=scrubbed_git_env(),
    )
except OSError:
    deny("Blocked: pr-gate could not resolve the active git worktree.")
    raise SystemExit
if top.returncode != 0:
    deny("Blocked: pr-gate could not resolve the active git worktree from the hook payload cwd.")
    raise SystemExit

repo_root = top.stdout.decode().strip()
checker = os.path.join(repo_root, ".agents", "hooks", "pr-gate-check.sh")
if not os.path.isfile(checker):
    deny("Blocked: active worktree does not have .agents/hooks/pr-gate-check.sh.")
    raise SystemExit

check_env = scrubbed_git_env()
if requested_base:
    check_env["PR_GATE_REQUESTED_BASE"] = requested_base
try:
    result = subprocess.run(["bash", checker], cwd=repo_root, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=check_env)
except OSError:
    deny("Blocked: pr-gate could not execute the code-review stamp checker.")
    raise SystemExit
if result.returncode != 0:
    reason = result.stderr.decode(errors="replace").strip() or "pr-gate: code-review stamp verification failed."
    deny(reason)
    raise SystemExit

allow()
PY
