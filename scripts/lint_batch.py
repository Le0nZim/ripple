#!/usr/bin/env python3
r"""Static lint for cmd.exe batch files (run: python3 scripts/lint_batch.py *.bat scripts/*.bat).

cmd.exe parses a whole ( ... ) block before running it, and inside a block any
unescaped, unquoted ")" ends the block, even in echo text. That produces errors
such as "... was unexpected at this time." This lint flags those parentheses,
:labels inside blocks, and unquoted path variables inside blocks (a path such
as "C:\Program Files (x86)" contains ")").

The same whole-block parse expands every %VAR% before the block runs, so a
variable set inside a block and read there as %VAR% still has its old value
(use !VAR! with delayed expansion, or the value itself).

--launcher FILE also lints the RIPPLE.bat that FILE (quickstart.bat) writes
with ( echo ... ) > "%~dp0RIPPLE.bat".
"""
import re
import sys

SET_VAR = re.compile(r'\bset\s+(?:/[ap]\s+)?"?([A-Za-z_][\w.]*)=', re.I)
PCT_VAR = re.compile(r"(?<!%)%([A-Za-z_][\w.]*)%")
PATHY = re.compile(r"%(PATH|PROJECT_DIR|REPO_ROOT|CD|cd|USERPROFILE|LOCALAPPDATA|PROGRAMDATA|TEMP|JAVA_HOME|CONDA_DIR|LOG|~dp0|~1)%")


def scan(line):
    """Return list of (kind, col) tokens for unescaped, unquoted parens."""
    out = []
    in_q = False
    i = 0
    while i < len(line):
        c = line[i]
        if c == '"':
            in_q = not in_q
        elif not in_q and c == '^':
            i += 2
            continue
        elif not in_q and c in '()':
            out.append((c, i))
        i += 1
    return out


def lint(path):
    with open(path, encoding="utf-8", errors="replace") as fh:
        return lint_lines(fh.read().splitlines())


def lint_lines(lines):
    problems = []
    depth = 0
    block_sets = set()  # variables set so far in the current outermost block
    for n, raw in enumerate(lines, 1):
        line = raw.strip()
        low = line.lower()
        if not line or low.startswith("rem ") or low == "rem" or line.startswith("::"):
            continue
        if line.startswith(":") and depth > 0:
            problems.append((n, "label inside a parenthesised block", raw))
        toks = scan(line)
        # model: '(' opens a block when it is the last token on the line, or the
        # line starts a block with '(' alone. ')' at line start closes.
        is_echo = re.match(r"^\)?\s*(else\s*\(?\s*)?(@?echo)\b", low) is not None
        body_start = 0
        if line.startswith(")"):
            depth -= 1
            body_start = 1
        # For lines like `if ... ( cmd )` on one line, balance within the line.
        if is_echo and depth > 0:
            # Any ')' in echo text closes the block early.
            m = re.match(r"^(?:\)\s*else\s*\(\s*)?@?echo", line, re.I)
            text = line[m.end():] if m else line
            for c, col in scan(text):
                if c == ')':
                    problems.append((n, "unescaped ')' in echo inside a block", raw))
                    break
        if depth == 0:
            block_sets = set()
        else:
            # Read with %VAR% after a set in the same block: expanded too early.
            code = line if not is_echo else ""
            stale = [v for v in PCT_VAR.findall(code.replace("%%", "")) if v.upper() in block_sets]
            if stale:
                problems.append((n, f"%{stale[0]}% is set earlier in this block and read with "
                                    f"%...% (old value); use !{stale[0]}! or the value", raw))
        if depth > 0 or line.endswith("("):
            block_sets.update(v.upper() for v in SET_VAR.findall(line if not is_echo else ""))
        if depth > 0:
            # %VAR% that may hold a path with ')' (e.g. "Program Files (x86)") used unquoted
            unq = re.sub(r'"[^"]*"', '""', line)
            if PATHY.search(unq) and not low.startswith("set \""):
                problems.append((n, "path-like %VAR% unquoted inside a block", raw))
        # update depth by remaining tokens on the line (excluding echo text)
        if is_echo:
            # echo at depth 0: parens are literal; nothing changes depth
            if line.endswith("(") and not line.endswith("^("):
                depth += 1
            continue
        rest = line[body_start:]
        # for /f ... in (...) do ... : parens of the in-set balance themselves
        for c, col in scan(rest):
            if c == '(':
                depth += 1
            else:
                depth -= 1
        if depth < 0:
            depth = 0
    if depth != 0:
        problems.append((len(lines), f"unbalanced blocks at EOF (depth {depth})", ""))
    return problems


def generated_launcher(path):
    """The RIPPLE.bat text that quickstart.bat writes with ( echo ... ) > file."""
    with open(path, encoding="utf-8", errors="replace") as fh:
        lines = fh.read().splitlines()
    start = next(i for i, l in enumerate(lines) if l.strip() == "(" and
                 lines[i + 1].strip().lower().startswith("echo @echo off"))
    out = []
    for l in lines[start + 1:]:
        if l.strip().startswith(")") and "RIPPLE.bat" in l:
            return out
        text = re.sub(r"^\s*echo(\.|\s)?", "", l)
        # A single %VAR% is filled in when quickstart writes the file; show it as
        # <VAR> so only the launcher's own %%VAR%% reads count as reads.
        text = re.sub(r"(?<!%)%([A-Za-z_][\w.]*)%(?!%)", r"<\1>", text)
        out.append(text.replace("%%", "%").replace("^^!", "!").replace("^(", "(").replace("^)", ")"))
    raise ValueError("no launcher block found")


if __name__ == "__main__":
    rc = 0
    args = sys.argv[1:]
    targets = []
    while args:
        a = args.pop(0)
        if a == "--launcher":
            src = args.pop(0)
            targets.append((f"{src} (generated RIPPLE.bat)", lint_lines(generated_launcher(src))))
        else:
            targets.append((a, lint(a)))
    for name, problems in targets:
        for n, msg, raw in problems:
            rc = 1
            print(f"{name}:{n}: {msg}: {raw.strip()}")
    sys.exit(rc)
