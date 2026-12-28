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


def main() -> int:
    errors: list[str] = []
    checked = 0
    for yml in sorted((ROOT / ".github" / "workflows").glob("*.yml")) + sorted((ROOT / ".github" / "workflows").glob("*.yaml")):
        for name, script in workflow_blocks(yml):
            checked += 1
            if (err := bash_n(name, script)) is not None:
                errors.append(err)
    for folder in ("packaging", "scripts"):
        for sh in sorted((ROOT / folder).rglob("*.sh")):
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
