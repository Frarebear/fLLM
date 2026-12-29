#!/usr/bin/env python3
"""Every shell script handed to bash must parse: run the workflow `run:` blocks
and the shell files of packaging/ and scripts/ through `bash -n`.

    python3 scripts/check-shell.py            # all checks, exit 1 on any error

A `run:` block of a workflow counts when its shell is bash: an explicit
`shell: bash` on the step, job or workflow defaults, or no shell at all
(the runner default on Linux/macOS is bash; on Windows it is pwsh, so a
Windows-only job without an explicit shell is skipped). `${{ ... }}`
expressions are replaced by a word first (they are not shell syntax).
The shell files are the `*.sh` under packaging/ and scripts/.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXPR = re.compile(r"\$\{\{.*?\}\}", re.DOTALL)


def bash_n(name: str, text: str) -> str | None:
    script = EXPR.sub("word", text)
    r = subprocess.run(["bash", "-n", "/dev/stdin"], input=script, capture_output=True, text=True)
    if r.returncode != 0:
        first = (r.stderr.strip().splitlines() or ["bash -n failed"])[0]
        return f"{name}: {first}"
    return None


def shell_of(node, inherited: str | None) -> str | None:
    if isinstance(node, dict) and isinstance(node.get("shell"), str):
        return node["shell"]
    return inherited


def workflow_blocks(path: Path) -> list[tuple[str, str]]:
    """(step name, script) for every bash run block of one workflow file."""
    try:
        import yaml
    except ImportError:
        return []
    doc = yaml.safe_load(path.read_text()) or {}
    # PyYAML reads the `on:` key as boolean True; nothing here needs it
    blocks: list[tuple[str, str]] = []
    wf_shell = shell_of(doc, None)
    jobs = doc.get("jobs") or {}
    for job_name, job in jobs.items():
        if not isinstance(job, dict):
            continue
        job_shell = shell_of(job, wf_shell)
        runs_on = str(job.get("runs-on", ""))
        windows = "windows" in runs_on.lower()
        for step in job.get("steps") or []:
            if not isinstance(step, dict) or not isinstance(step.get("run"), str):
                continue
            shell = shell_of(step, job_shell)
            if shell is None:
                # runner default: bash everywhere except Windows jobs
                if windows:
                    continue
                shell = "bash"
            if shell.split()[0] != "bash":
                continue
            name = step.get("name") or f"{job_name} (unnamed step)"
            blocks.append((f"{path.relative_to(ROOT)}: {name}", step["run"]))
    return blocks



# --- unbound variables under `set -u` ---------------------------------------
# bash -n parses what it cannot run: a script under `set -u` that reads a
# variable nobody set dies at runtime (start-test.sh read the workflow's
# $image at its last line: the debian run passed, then unbound). For every
# packaging/ script with set -u, each read variable must be assigned in the
# file, carry a default, be a shell/environment builtin, or be passed in by
# a caller (a workflow's docker -e/--env).
BUILTIN_VARS = {
    "HOME", "PATH", "PWD", "OLDPWD", "USER", "LOGNAME", "SHELL", "HOSTNAME",
    "DISPLAY", "LANG", "LC_ALL", "TERM", "TMPDIR", "UID", "EUID", "PPID",
    "RANDOM", "SECONDS", "LINENO", "FUNCNAME", "BASH_SOURCE", "BASH_VERSION",
    "OSTYPE", "MACHTYPE", "IFS", "PS1", "PS2", "OPTIND", "OPTARG",
}
PASS_RE = re.compile(r"(?:-e|--env)[= ][\"']?([A-Za-z_][A-Za-z0-9_]*)")
ASSIGN_RE = re.compile(r"(?m)(?:^|[;|&\s(])(?:local[ \t]+|declare[ \t]+\S+[ \t]+|typeset[ \t]+\S+[ \t]+|export[ \t]+|readonly[ \t]+)?([A-Za-z_][A-Za-z0-9_]*)=")
LOOP_RE = re.compile(r"\bfor[ \t]+([A-Za-z_][A-Za-z0-9_]*)[ \t]+in\b")
READ_RE = re.compile(r"\bread\b[^\n]*?\b([A-Za-z_][A-Za-z0-9_]*)\b")
READ_VAR = re.compile(r"\$\{!?(#)?([A-Za-z_][A-Za-z0-9_]*)([^}]*)\}|\$([A-Za-z_][A-Za-z0-9_]*)")
DEFAULT_RE = re.compile(r"\$\{!?([A-Za-z_][A-Za-z0-9_]*)(?::?[-=])")


def passed_in_vars() -> set[str]:
    out: set[str] = set()
    for yml in sorted((ROOT / ".github" / "workflows").glob("*.yml")):
        text = yml.read_text(errors="replace")
        out.update(PASS_RE.findall(text))
    return out


def unbound_vars(path: Path, passed: set[str]) -> list[str]:
    text = path.read_text(errors="replace")
    if not re.search(r"set\s+-[A-Za-z]*u|set\s+-[A-Za-z]*\s+-u", text):
        return []
    assigned = set(ASSIGN_RE.findall(text)) | set(LOOP_RE.findall(text))
    for m in READ_RE.finditer(text):
        line = text[m.start():text.find("\n", m.start())]
        assigned.update(w for w in re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\b", line) if w != "read")
    defaulted = set(DEFAULT_RE.findall(text))
    bad = []
    for m in READ_VAR.finditer(text):
        name = m.group(2) or m.group(4)
        if m.group(1):  # ${#VAR} length of: still reads it
            pass
        if name in BUILTIN_VARS or name in assigned or name in defaulted or name in passed:
            continue
        bad.append(name)
    return sorted(set(bad))

def main() -> int:
    errors: list[str] = []
    checked = 0
    for yml in sorted((ROOT / ".github" / "workflows").glob("*.yml")) + sorted((ROOT / ".github" / "workflows").glob("*.yaml")):
        for name, script in workflow_blocks(yml):
            checked += 1
            if (err := bash_n(name, script)) is not None:
                errors.append(err)
    passed = passed_in_vars()
    for sh in sorted((ROOT / "packaging").rglob("*.sh")):
        if ".git" in sh.parts:
            continue
        checked += 1
        if (err := bash_n(str(sh.relative_to(ROOT)), sh.read_text(errors="replace"))) is not None:
            errors.append(err)
            continue
        for var in unbound_vars(sh, passed):
            errors.append(f"{sh.relative_to(ROOT)}: ${var} is read under set -u but never set here, has no default, and no workflow passes it in (-e/--env)")
    for sh in sorted((ROOT / "scripts").rglob("*.sh")):
        if ".git" in sh.parts:
            continue
        checked += 1
        if (err := bash_n(str(sh.relative_to(ROOT)), sh.read_text(errors="replace"))) is not None:
            errors.append(err)
    for err in errors:
        print(f"shell: {err}", file=sys.stderr)
    print(f"shell: {checked} scripts parse" if not errors else f"shell: {len(errors)} of {checked} scripts do not parse")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
