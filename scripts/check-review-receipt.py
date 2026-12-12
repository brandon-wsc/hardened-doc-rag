#!/usr/bin/env python3
import argparse
import hashlib
import pathlib
import subprocess
import sys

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


def git(repo, *args, binary=False):
    result = subprocess.run(
        ["git", "-C", repo, *args],
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.decode(errors="replace").strip())
    return result.stdout if binary else result.stdout.decode().strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True)
    parser.add_argument("--base", required=True)
    parser.add_argument("--head", required=True)
    parser.add_argument("--body-file", required=True)
    args = parser.parse_args()

    try:
        base = git(args.repo, "rev-parse", args.base)
        head = git(args.repo, "rev-parse", args.head)
        merge_base = git(args.repo, "merge-base", base, head)
        if not merge_base:
            raise RuntimeError("no merge base found")
        raw_diff = git(
            args.repo,
            "diff-tree",
            "-r",
            "--full-index",
            "--no-renames",
            "--ignore-submodules=none",
            "-z",
            "--raw",
            merge_base,
            head,
            binary=True,
        )
        digest, records = canonical_diff_digest(raw_diff)
        if not records:
            raise RuntimeError("empty diff")
        receipt = (
            "bstack-review-receipt: v2 "
            f"head={head} base={base} merge_base={merge_base} diff_sha256={digest}"
        )
        body = pathlib.Path(args.body_file).read_text()
    except (RuntimeError, OSError, ValueError) as error:
        print(f"review receipt check failed: {error}", file=sys.stderr)
        return 1

    if receipt not in body:
        print("review receipt check failed: matching bstack-review-receipt line is missing", file=sys.stderr)
        print(f"expected receipt: {receipt}", file=sys.stderr)
        return 1

    print(f"review receipt matches {head}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
