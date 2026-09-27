#!/usr/bin/env python3
"""
archive_session.py – Moves completed TODOs and ERLEDIGT blocks from CLAUDE.md → claude_log.md.

Run from anywhere (script locates project root automatically):
    python claude_tool/archive_session.py
    python claude_tool/archive_session.py --dry-run

What is detected in CLAUDE.md:
    TODO items    Lines matching `- [x] ...` plus indented continuation lines (6+ spaces)
    Detail blocks `###` headings ending with `— ERLEDIGT DD.MM.YYYY`

What is written to claude_log.md:
    - New row(s) in the "## Erledigte TODOs" table
    - New entries appended to "## Detaillierte abgeschlossene Tasks"

What is removed from CLAUDE.md:
    - The matched [x] TODO lines (including continuations)
    - The matched detail blocks (heading + body, up to the next heading or ---)
    - Resulting double blank lines and orphaned separators are collapsed automatically

Conventions Claude Code must follow when completing a task:
    1. Mark TODO:    - [x] **Name** ✅ Erledigt (DD.MM.YYYY) – one-line summary
                         continuation if needed (6 spaces indent)
    2. Mark block:   ### [existing heading] — ERLEDIGT DD.MM.YYYY
                     (append to the existing ### heading line, keep body unchanged)
"""

import re
import sys
import argparse
from datetime import date
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────────

ROOT       = Path(__file__).resolve().parent.parent   # Project/
CLAUDE_MD  = ROOT / "CLAUDE.md"
CLAUDE_LOG = ROOT / "claude_log.md"

# ── Regex ──────────────────────────────────────────────────────────────────────

RE_DONE_TODO    = re.compile(r'^\s*-\s+\[x\]', re.IGNORECASE)
RE_CONTINUATION = re.compile(r'^\s{6,}\S')            # 6+ spaces, not a new list item
RE_ERLEDIGT     = re.compile(r'^#{2,}\s+.+[–—-]\s*ERLEDIGT\s+\d', re.IGNORECASE)
RE_HEADING      = re.compile(r'^#{1,6}\s')
RE_SEPARATOR    = re.compile(r'^---\s*$')
RE_TABLE_ROW    = re.compile(r'^\s*\|')
RE_TODO_NAME    = re.compile(r'\*\*(.+?)\*\*')
RE_DATE         = re.compile(r'\(?\b(\d{2}\.\d{2}\.\d{4})\b\)?')
RE_SUMMARY      = re.compile(r'[–—]\s*(.+)')          # text after em/en-dash on first line

DETAIL_HEADING  = '## Detaillierte abgeschlossene Tasks'
DETAIL_NOTE     = '> Archivierte Detail-Blöcke aus CLAUDE.md. Reine Referenz – wird von Claude Code nicht automatisch geladen.'

MAX_SUMMARY_LEN = 130   # truncate long summaries in table


# ── I/O ────────────────────────────────────────────────────────────────────────

def read_file(path: Path) -> tuple[list[str], bytes]:
    """Read file, detect line ending, return (lines_without_eol, original_eol)."""
    raw = path.read_bytes()
    eol = b'\r\n' if b'\r\n' in raw[:4096] else b'\n'
    text = raw.decode('utf-8').replace('\r\n', '\n')
    return text.split('\n'), eol


def write_file(path: Path, lines: list[str], eol: bytes) -> None:
    path.write_bytes('\n'.join(lines).encode('utf-8').replace(b'\n', eol))


# ── Extraction from CLAUDE.md ──────────────────────────────────────────────────

def extract_todos(lines: list[str]) -> list[dict]:
    """
    Find all [x] TODO items (with indented continuation lines).

    Each result dict:
        start    int         first line index (inclusive)
        raw      list[str]   all lines belonging to this item
        name     str         text between first **...**
        date     str         DD.MM.YYYY (today if not found)
        summary  str         text after em/en-dash, continuation appended
    """
    results = []
    i = 0
    while i < len(lines):
        if RE_DONE_TODO.match(lines[i]):
            start = i
            raw = [lines[i]]
            i += 1
            # Collect indented continuation lines
            while i < len(lines) and RE_CONTINUATION.match(lines[i]):
                raw.append(lines[i])
                i += 1

            first   = raw[0]
            name_m  = RE_TODO_NAME.search(first)
            date_m  = RE_DATE.search(first)
            summ_m  = RE_SUMMARY.search(first)

            name    = name_m.group(1).rstrip(':').strip() if name_m else first.strip()
            date_s  = date_m.group(1) if date_m else date.today().strftime('%d.%m.%Y')
            summary = summ_m.group(1).strip() if summ_m else ''

            # Strip checkmark Erledigt (date) from the summary if it leaked in
            summary = re.sub(r'[^\x00-\x7F]*\s*Erledigt\s*\(?\d{2}\.\d{2}\.\d{4}\)?\s*[–—]?\s*', '', summary).strip()

            # Append continuation lines
            extra = ' '.join(l.strip() for l in raw[1:] if l.strip())
            if extra:
                summary = (summary + ' ' + extra).strip()

            results.append(dict(start=start, raw=raw, name=name, date=date_s, summary=summary))
        else:
            i += 1
    return results


def extract_blocks(lines: list[str]) -> list[dict]:
    """
    Find all ### ... — ERLEDIGT DD.MM.YYYY blocks.
    Block ends at the next heading (any level) or --- separator (not included).

    Each result dict:
        start    int         first line index (inclusive)
        end      int         first line NOT in the block (exclusive)
        content  list[str]   block lines stripped of trailing blanks (for log)
        heading  str         the ### heading line (for display)
    """
    results = []
    i = 0
    while i < len(lines):
        if RE_ERLEDIGT.match(lines[i]):
            start = i
            i += 1
            while i < len(lines) and not RE_HEADING.match(lines[i]) and not RE_SEPARATOR.match(lines[i]):
                i += 1
            end = i  # stopping line stays in CLAUDE.md

            content = list(lines[start:end])
            while content and content[-1].strip() == '':
                content.pop()

            results.append(dict(start=start, end=end, content=content, heading=lines[start]))
        else:
            i += 1
    return results


# ── CLAUDE.md cleanup ──────────────────────────────────────────────────────────

def remove_and_clean(lines: list[str], todos: list[dict], blocks: list[dict]) -> list[str]:
    """
    Remove extracted lines from CLAUDE.md, then:
    1. Collapse 3+ consecutive blank lines → max 2
    2. Remove duplicate separators (--- [blanks] --- → single ---)
    """
    delete: set[int] = set()
    for t in todos:
        delete.update(range(t['start'], t['start'] + len(t['raw'])))
    for b in blocks:
        delete.update(range(b['start'], b['end']))

    kept = [l for i, l in enumerate(lines) if i not in delete]

    # Pass 1: collapse blank lines
    collapsed: list[str] = []
    blank_run = 0
    for line in kept:
        if line.strip() == '':
            blank_run += 1
            if blank_run <= 2:
                collapsed.append(line)
        else:
            blank_run = 0
            collapsed.append(line)

    # Pass 2: collapse duplicate separators (--- [blanks] ---)
    cleaned: list[str] = []
    i = 0
    while i < len(collapsed):
        if RE_SEPARATOR.match(collapsed[i]):
            j = i + 1
            while j < len(collapsed) and collapsed[j].strip() == '':
                j += 1
            if j < len(collapsed) and RE_SEPARATOR.match(collapsed[j]):
                i = j          # skip first --- and blanks; keep second ---
                continue
        cleaned.append(collapsed[i])
        i += 1

    return cleaned


# ── claude_log.md updates ──────────────────────────────────────────────────────

def build_table_row(todo: dict) -> str:
    summary = todo['summary']
    if len(summary) > MAX_SUMMARY_LEN:
        summary = summary[:MAX_SUMMARY_LEN - 3] + '...'
    return f"| **{todo['name']}** | {todo['date']} | {summary} |"


def insert_table_rows(log_lines: list[str], new_rows: list[str]) -> list[str]:
    """Append new rows after the last | row in the 'Erledigte TODOs' table."""
    in_section = False
    last_row_idx = -1

    for i, line in enumerate(log_lines):
        if re.match(r'^##\s+Erledigte TODOs', line):
            in_section = True
        if in_section:
            if RE_TABLE_ROW.match(line):
                last_row_idx = i
            elif last_row_idx > 0 and not RE_TABLE_ROW.match(line) and line.strip() == '':
                break  # first blank line after table = table end

    if last_row_idx < 0:
        print("  [WARN] 'Erledigte TODOs' table not found -- table rows not inserted.")
        return log_lines

    return log_lines[:last_row_idx + 1] + new_rows + log_lines[last_row_idx + 1:]


def append_detail_blocks(log_lines: list[str], blocks: list[dict]) -> list[str]:
    """
    Append blocks to the '## Detaillierte abgeschlossene Tasks' section.
    Creates the section (with a note) if it doesn't exist yet.
    """
    if not any(DETAIL_HEADING in l for l in log_lines):
        log_lines = log_lines + ['', '---', '', DETAIL_HEADING, '', DETAIL_NOTE]

    for block in blocks:
        log_lines = log_lines + ['', '---', ''] + block['content']

    return log_lines


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description='Archive completed TODOs and ERLEDIGT blocks from CLAUDE.md into claude_log.md.'
    )
    parser.add_argument(
        '--dry-run', action='store_true',
        help='Show what would be archived without modifying any file.'
    )
    args = parser.parse_args()

    # Validate paths
    for p in (CLAUDE_MD, CLAUDE_LOG):
        if not p.exists():
            sys.exit(f"Error: {p} not found.\n  Expected project root: {ROOT}")

    claude_lines, claude_eol = read_file(CLAUDE_MD)
    log_lines,   log_eol    = read_file(CLAUDE_LOG)

    todos  = extract_todos(claude_lines)
    blocks = extract_blocks(claude_lines)

    if not todos and not blocks:
        print("Nothing to archive — no [x] TODOs or ERLEDIGT blocks found in CLAUDE.md.")
        return

    # ── Report ────────────────────────────────────────────────────────────────
    tag = 'DRY RUN — ' if args.dry_run else ''
    print(f"\n{tag}Archiving session results")
    print('=' * 55)

    if todos:
        print(f"\n  TODO items ({len(todos)}):")
        for t in todos:
            snippet = t['summary'][:60] + ('...' if len(t['summary']) > 60 else '')
            print(f"    [OK] {t['name']}  ({t['date']})")
            if snippet:
                print(f"        {snippet}")

    if blocks:
        print(f"\n  Detail blocks ({len(blocks)}):")
        for b in blocks:
            print(f"    [>>] {b['heading'].strip()}")
            print(f"        {len(b['content'])} lines")

    if args.dry_run:
        print("\n  Dry run complete. No files modified.")
        return

    # ── Apply changes ─────────────────────────────────────────────────────────
    new_claude = remove_and_clean(claude_lines, todos, blocks)

    new_log = log_lines
    if todos:
        new_log = insert_table_rows(new_log, [build_table_row(t) for t in todos])
    if blocks:
        new_log = append_detail_blocks(new_log, blocks)

    write_file(CLAUDE_MD,  new_claude, claude_eol)
    write_file(CLAUDE_LOG, new_log,    log_eol)

    print(f"\n  [OK] CLAUDE.md   {len(claude_lines)} -> {len(new_claude)} lines  "
          f"(-{len(claude_lines) - len(new_claude)})")
    print(f"  [OK] claude_log.md  +{len(todos)} table row(s), +{len(blocks)} detail block(s)")
    print()


if __name__ == '__main__':
    main()