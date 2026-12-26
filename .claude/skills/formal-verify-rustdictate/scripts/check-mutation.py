#!/usr/bin/env python3
"""Mutation proof for formal-verify-rustdictate: verifier must fail when ApiKey redaction breaks."""
import subprocess
import sys


def main() -> int:
    mutated = subprocess.run(
        ["cargo", "test", "--test", "formal_invariants", "--features", "break-invariant"],
        capture_output=True,
        text=True,
    )
    if mutated.returncode == 0:
        print("FAIL: formal verifier passed with break-invariant enabled!", file=sys.stderr)
        return 1

    clean = subprocess.run(
        ["cargo", "test", "--test", "formal_invariants"],
        capture_output=True,
        text=True,
    )
    if clean.returncode != 0:
        print("FAIL: formal verifier failed on unmutated build!", file=sys.stderr)
        print(clean.stdout, clean.stderr, file=sys.stderr)
        return 1

    print("PASS: formal-verify-rustdictate mutation check succeeded.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
