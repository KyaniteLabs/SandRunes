#!/usr/bin/env python3
"""Check a pull request's public text for internal references and secrets.

Scans the pull request title, body and every commit message through the
``gh`` command line tool (it reads ``GH_TOKEN``). Blocking findings fail the
check; warnings are printed only. The rules are generic on purpose: this
file is public, so it must never contain an internal name.

Usage: ``python tools/sandrune/check_public_text.py --repo OWNER/NAME --pull-request N``
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import re
import subprocess
import sys

# Addresses anyone may write in public text.
MAIL_ALLOWLIST: tuple[str, ...] = ("@users.noreply.github.com", "@kyanitelabs.tech")
# The shared address range written as a range is documentation; a host inside it is not.
_DEPENDABOT_DCO_RE = re.compile(r"^Signed-off-by:\s*dependabot\[bot\]\s*<support@github\.com>\s*$", re.M | re.I)
_MAIL_RE = re.compile(r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9.-]{1,253}\.[A-Za-z]{2,63}\b")
_RANGE_RE = re.compile(r"(?<![\d.])100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}(?![\d.])")
_RANGE_LITERAL_RE = re.compile(r"^100\.64\.0\.0/10(?![\d./])")


@dataclass(frozen=True)
class Finding:
    where: str
    rule: str
    match: str
    blocking: bool


def _redact(token: str) -> str:
    return token[:4] + "...(" + str(len(token)) + " chars)" if token else token


def _redact_mail(address: str) -> str:
    return "***" + address[address.index("@"):]


# (rule, pattern, blocking, redact): order is the order the rules are reported.
_RULES: tuple[tuple[str, re.Pattern[str], bool, bool], ...] = (
    ("private key material", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"), True, True),
    (
        "token-shaped string",
        re.compile(
            r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,}"
            r"|sk-[A-Za-z0-9_-]{24,}|xox[baprs]-[A-Za-z0-9-]{16,}|AKIA[0-9A-Z]{16}"
            r"|hf_[A-Za-z0-9]{30,})\b"
        ),
        True,
        True,
    ),
    ("tracker id", re.compile(r"\btd-[0-9a-f]{6}\b"), True, False),
    ("session id", re.compile(r"\bsess_[0-9a-f]{8,}\b"), True, False),
    ("tailnet hostname", re.compile(r"(?<![A-Za-z0-9.-])(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)+ts\.net\b", re.I), True, True),
    ("home path", re.compile(r"(?:/Users/[A-Za-z0-9_.-]+|/home/[A-Za-z0-9_.-]+)"), True, True),
    ("external volume path", re.compile(r"/Volumes/[A-Za-z0-9_.-]+"), True, True),
    ("internal world label", re.compile(r"\bworld\s+[ab]\b", re.I), True, False),
    (
        "handoff named as a document",
        re.compile(r"\bthe handoff\b|\bhandoff (?:doc(?:ument)?|file)\b", re.I),
        True,
        False,
    ),
    (
        "internal audit narration",
        re.compile(r"\b(?:adversarial\s+)?truth[- ]audit\b|\bcaught in the wild\b", re.I),
        True,
        False,
    ),
    (
        "internal priority tag",
        re.compile(r"\bP[012]\s*(?:\u2014|--|-|:|\band\b\s*P[012])"),
        True,
        False,
    ),
    ("word 'orchestrator'", re.compile(r"\borchestrat(?:or|ion|ing)\b", re.I), False, False),
    ("numbered item or loop", re.compile(r"\b(?:item|loop)\s+#?\d+\b", re.I), False, False),
    ("seat count", re.compile(r"\b\d+[- ]seats?\b", re.I), False, False),
    ("tracker trailer", re.compile(r"^Tracking:\s*\S+", re.M), False, False),
    ("tool advertisement footer", re.compile(r"<!--\s*codesmith:footer", re.I), False, False),
)

_DISCLOSURE_RE = re.compile(r"AI usage disclosure\s*[:\-]", re.I)

BOT_PR_AUTHORS: frozenset[str] = frozenset({
    "dependabot[bot]",
    "app/dependabot",
    "github-actions[bot]",
    "app/github-actions",
})


def is_bot_pr_author(pr: dict) -> bool:
    """True when the pull request author is an allowlisted automation bot."""
    login = str((pr.get("user") or {}).get("login") or "").strip().lower()
    return login in BOT_PR_AUTHORS


def scan(text: str, where: str) -> list[Finding]:
    """Return every finding in one piece of public text."""
    findings: list[Finding] = []
    if not text:
        return findings
    for rule, pattern, blocking, redact in _RULES:
        for m in pattern.finditer(text):
            findings.append(Finding(where, rule, _redact(m.group(0)) if redact else m.group(0), blocking))
    mail_text = _DEPENDABOT_DCO_RE.sub("", text)
    for m in _MAIL_RE.finditer(mail_text):
        address = m.group(0)
        if not address.lower().endswith(MAIL_ALLOWLIST):
            findings.append(Finding(where, "mail address outside the allowlist", _redact_mail(address), True))
    for m in _RANGE_RE.finditer(text):
        if _RANGE_LITERAL_RE.match(text[m.start():]):
            continue
        findings.append(Finding(where, "address inside the shared range", _redact(m.group(0)), True))
    return findings


def missing_disclosure(body: str) -> bool:
    """True when the pull request body has no AI usage disclosure line."""
    return _DISCLOSURE_RE.search(body or "") is None


def _gh_json(*args: str) -> str:
    proc = subprocess.run(["gh", *args], capture_output=True, text=True, timeout=60)
    if proc.returncode != 0:
        raise SystemExit("gh " + " ".join(args) + " failed: " + (proc.stderr or proc.stdout).strip()[:400])
    return proc.stdout


def _paged(path: str) -> list[dict]:
    out = _gh_json("api", "--paginate", path)
    decoder = json.JSONDecoder()
    items: list[dict] = []
    pos = 0
    while pos < len(out):
        while pos < len(out) and out[pos].isspace():
            pos += 1
        if pos >= len(out):
            break
        obj, pos = decoder.raw_decode(out, pos)
        if not isinstance(obj, list):
            raise SystemExit(f"unexpected non-list JSON response from {path}")
        items.extend(obj)
    return items


def check_pull_request(repo: str, number: int) -> list[Finding]:
    """Scan the title, the body and every commit message of one pull request."""
    pr = json.loads(_gh_json("api", f"repos/{repo}/pulls/{number}"))
    findings = scan(pr.get("title") or "", "pull request title")
    body = pr.get("body") or ""
    findings += scan(body, "pull request body")
    if not is_bot_pr_author(pr) and missing_disclosure(body):
        findings.append(Finding("pull request body", "no AI usage disclosure line", "", True))
    for commit in _paged(f"repos/{repo}/pulls/{number}/commits?per_page=100"):
        sha = str(commit.get("sha") or "")[:10]
        findings += scan((commit.get("commit") or {}).get("message") or "", f"commit {sha}")
    return findings


def check_local_text(
    *,
    title: str = "",
    body: str = "",
    commits: list[str] | None = None,
    require_disclosure: bool = True,
) -> list[Finding]:
    """Scan local PR title, body, and commit messages before pushing or creating a PR."""
    findings: list[Finding] = []
    if title:
        findings += scan(title, "pull request title")
    findings += scan(body, "pull request body")
    if require_disclosure and missing_disclosure(body):
        findings.append(Finding("pull request body", "no AI usage disclosure line", "", True))
    for idx, msg in enumerate(commits or [], 1):
        findings += scan(msg, f"commit #{idx}")
    return findings


def _local_commits(commit_range: str) -> list[str]:
    proc = subprocess.run(
        ["git", "log", "--format=%B%x1e", commit_range],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if proc.returncode != 0:
        raise SystemExit(
            f"git log {commit_range} failed: {(proc.stderr or proc.stdout).strip()[:400]}"
        )
    return [chunk.strip() for chunk in proc.stdout.split("\x1e") if chunk.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--repo", help="OWNER/NAME (GitHub PR mode)")
    parser.add_argument("--pull-request", type=int, help="PR number (GitHub PR mode)")
    parser.add_argument("--body-file", help="Path to local PR body file, or '-' for stdin (pre-PR mode)")
    parser.add_argument("--title", default="", help="PR title for --body-file pre-PR mode")
    parser.add_argument("--commit-range", default="", help="Optional git rev-range (e.g. origin/main..HEAD) for pre-PR mode")
    parser.add_argument("--no-disclosure-check", action="store_true", help="Skip AI usage disclosure check in pre-PR mode")
    args = parser.parse_args(argv)
    try:
        if args.body_file is not None:
            if args.repo or args.pull_request is not None:
                raise SystemExit("cannot combine --body-file with --repo/--pull-request")
            if args.body_file == "-":
                body = sys.stdin.read()
            else:
                with open(args.body_file, encoding="utf-8") as fh:
                    body = fh.read()
            commits = _local_commits(args.commit_range) if args.commit_range else []
            findings = check_local_text(
                title=args.title,
                body=body,
                commits=commits,
                require_disclosure=not args.no_disclosure_check,
            )
        else:
            if not args.repo or args.pull_request is None:
                raise SystemExit("provide either --repo OWNER/NAME --pull-request N or --body-file PATH")
            findings = check_pull_request(args.repo, args.pull_request)
    except (OSError, SystemExit, json.JSONDecodeError, subprocess.TimeoutExpired) as exc:
        print(exc, file=sys.stderr)
        return 2
    blocking = [f for f in findings if f.blocking]
    for f in findings:
        print(f"[{'BLOCK' if f.blocking else 'WARN'}] {f.rule}: {f.where}: {f.match}")
    print(f"public text check: {len(blocking)} blocking, {len(findings) - len(blocking)} warning(s)")
    return 1 if blocking else 0


if __name__ == "__main__":
    raise SystemExit(main())
