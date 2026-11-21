#!/usr/bin/env python3
"""Check the NOTICE inventory against every tracked path.

The repository ships third-party source and data beside Ember's own code.  `NOTICE` owns the inventory: each entry declares its files and globs on
`Inventory:` lines, with a leading `!` to exclude a path from that entry.  This
script parses those declarations, classifies every path from `git ls-files`
against them, and treats every undeclared path as Ember-authored.  There is no
second path list in this file, so `NOTICE` and the classification cannot drift.

The check fails while:

  * an `Inventory:` glob matches no tracked path (a stale declaration),
  * two entries declare the same tracked path (an ambiguous classification),
  * a tracked path or path glob named in a third-party entry's prose is
    neither declared nor excluded there (for example an audio file the entry
    discusses but its inventory omits).

Run it from anywhere:

    python3 tools/check-notice.py

Exit codes: 0 clean, 1 a classification disagreement, stale declaration or
ambiguous path, 2 usage, not a git checkout, or an unreadable NOTICE.  It needs Python 3 and git; no Rust toolchain or network.

The printed table is generated from `NOTICE` and the tree.  The PR body for
this change quotes it; regenerate that quote instead of editing it by hand.
"""

import argparse
import fnmatch
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field

CATCH_ALL_GROUP = "Ember-authored (not declared in NOTICE)"
CATCH_ALL_ORIGIN = "ours"
CATCH_ALL_LICENCE = "n/a"

INVENTORY_RE = re.compile(r"^[ \t]+Inventory:[ \t]*(\S.*?)[ \t]*$", re.M)
COPYRIGHT_RE = re.compile(
    r"^[ \t]*(?:Derived from .*?,\s*)?Copyright[ \t]+(.+?)[ \t]*$", re.M)
EMBER_RE = re.compile(r"^[ \t]*Ember-authored(?:[;.]|$)", re.M)
MIT_RE = re.compile(r"^[ \t]*MIT License[ \t]*$", re.M)
APACHE_RE = re.compile(r"^[ \t]*Apache License, Version 2\.0[ \t]*$", re.M)
UNSTATED = "Terms not stated in this repository"
GLOB_TOKEN_RE = re.compile(r"[A-Za-z0-9_.*/{},+@-]+")


@dataclass
class Entry:
    group: str
    section: str
    body: str
    includes: list = field(default_factory=list)
    excludes: list = field(default_factory=list)
    ember: bool = False
    licence: str = "n/a"
    origin: str = "ours"

    @property
    def third_party(self):
        return not self.ember and self.licence != "n/a"


def run_git(root, args):
    try:
        return subprocess.check_output(["git", "-C", root] + args,
                                       stderr=subprocess.PIPE)
    except (OSError, subprocess.CalledProcessError) as exc:
        sys.stderr.write("check-notice: git %s failed: %s\n" % (" ".join(args), exc))
        raise SystemExit(2)


def tracked_paths(root):
    return [p.decode("utf-8", "surrogateescape")
            for p in run_git(root, ["ls-files", "-z"]).split(b"\0") if p]


def matches(pattern, path):
    return fnmatch.fnmatchcase(path.lower(), pattern.lower())


def read_notice(root):
    try:
        with open(os.path.join(root, "NOTICE"), "r", encoding="utf-8") as handle:
            return handle.read()
    except OSError as exc:
        sys.stderr.write("check-notice: cannot read NOTICE: %s\n" % exc)
        raise SystemExit(2)


def parse_entries(notice):
    """Split NOTICE into section-delimited entries with their declarations."""
    lines = notice.splitlines()
    entries = []
    section = None
    current = None
    index = 0
    while index < len(lines):
        line = lines[index]
        if (line.strip() and index + 1 < len(lines)
                and re.fullmatch(r"-{3,}", lines[index + 1].strip())):
            section = line.strip()
            current = None
            index += 2
            continue
        if section is not None and line.strip() and not line[0].isspace():
            current = Entry(group=line.strip(), section=section, body="")
            entries.append(current)
            index += 1
            continue
        if current is not None:
            current.body += line + "\n"
        index += 1
    return entries


def inventory_patterns(body):
    patterns = []
    for match in INVENTORY_RE.finditer(body):
        pattern = match.group(1).strip()
        if pattern.startswith("`") and pattern.endswith("`") and len(pattern) > 2:
            pattern = pattern[1:-1].strip()
        if pattern:
            patterns.append(pattern)
    return patterns


def describe_entry(entry):
    """Read the entry's terms from the lines that state them, not prose mentions."""
    body = entry.body
    entry.ember = bool(EMBER_RE.search(body))
    entry.licence = "n/a"
    if entry.ember:
        if "Apache License, Version 2.0" in body:
            entry.licence = "Apache-2.0"
        entry.origin = "ours"
    elif MIT_RE.search(body):
        entry.licence = "MIT"
    elif APACHE_RE.search(body):
        entry.licence = "Apache-2.0"
    elif UNSTATED in body:
        entry.licence = "unknown"
    elif MIT_RE.search(entry.group) or "MIT License" in entry.group:
        entry.licence = "MIT"
    elif APACHE_RE.search(entry.group) or "Apache License, Version 2.0" in entry.group:
        entry.licence = "Apache-2.0"
    if entry.third_party:
        copyrights = [match.group(1).strip()
                      for match in COPYRIGHT_RE.finditer(body)]
        detail = "; ".join(copyrights) if copyrights else entry.group
        entry.origin = "third party: " + detail


def build_entries(notice):
    entries = []
    problems = []
    for entry in parse_entries(notice):
        patterns = inventory_patterns(entry.body)
        entry.includes = [p for p in patterns if not p.startswith("!")]
        entry.excludes = [p[1:].strip() for p in patterns if p.startswith("!")]
        describe_entry(entry)
        if not entry.includes:
            if entry.third_party and entry.section != "Licence texts":
                problems.append(
                    "NOTICE entry '%s' states third-party terms but declares no "
                    "Inventory: lines" % entry.group)
            continue
        if not entry.ember and entry.licence == "n/a":
            problems.append(
                "NOTICE entry '%s' declares paths but no licence or "
                "'Ember-authored' term" % entry.group)
        entries.append(entry)
    return entries, problems


def match_entry(path, entry):
    if not any(matches(pattern, path) for pattern in entry.includes):
        return False
    return not any(matches(pattern, path) for pattern in entry.excludes)


def classify(paths, entries):
    """Assign each path to the one entry that declares it; return conflicts too."""
    assigned = {}
    conflicts = []
    for path in paths:
        hits = [entry for entry in entries if match_entry(path, entry)]
        if len(hits) > 1:
            conflicts.append((path, [entry.group for entry in hits]))
        if hits:
            assigned[path] = hits[0]
    return assigned, conflicts


def first_include(entry, path):
    for pattern in entry.includes:
        if matches(pattern, path):
            return pattern
    return entry.includes[0]


def counts_by_row(paths, entries, assigned):
    counts = {(entry.group, pattern): 0
              for entry in entries for pattern in entry.includes}
    for path in paths:
        entry = assigned.get(path)
        if entry is not None:
            counts[(entry.group, first_include(entry, path))] += 1
    return counts


def markdown_table(paths, entries, counts):
    lines = [
        "| group | path glob | count | origin | licence | notice |",
        "|---|---|---:|---|---|---|",
    ]
    for entry in entries:
        for pattern in entry.includes:
            lines.append("| %s | `%s` | %d | %s | %s | yes |" %
                         (entry.group, pattern, counts[(entry.group, pattern)],
                          entry.origin, entry.licence))
    declared = sum(counts.values())
    lines.append("| **total declared** | | **%d** | | | |" % declared)
    lines.append("| %s | `**` | %d | %s | %s | no |" %
                 (CATCH_ALL_GROUP, len(paths) - declared,
                  CATCH_ALL_ORIGIN, CATCH_ALL_LICENCE))
    lines.append("| **total** | | **%d** | | | |" % len(paths))
    return "\n".join(lines)


def stale_declarations(paths, entries, counts):
    problems = []
    for entry in entries:
        for pattern in entry.includes:
            if counts[(entry.group, pattern)]:
                continue
            if any(matches(pattern, path) for path in paths):
                problems.append(
                    "NOTICE entry '%s' declares %s, but every matching path is "
                    "excluded or claimed by another entry" % (entry.group, pattern))
            else:
                problems.append(
                    "NOTICE entry '%s' declares %s, but no tracked path matches"
                    % (entry.group, pattern))
        for pattern in entry.excludes:
            if not any(matches(pattern, path) for path in paths):
                problems.append(
                    "NOTICE entry '%s' excludes %s, but no tracked path matches"
                    % (entry.group, pattern))
    return problems


def mentioned_paths(body, paths):
    """Tracked paths named literally in an entry, longest match only."""
    found = [path for path in paths if "/" in path and path in body]
    kept = []
    for path in sorted(found, key=lambda item: (-len(item), item)):
        if not any(path != other and path in other for other in kept):
            kept.append(path)
    return kept


def expand_braces(pattern):
    match = re.search(r"\{([^{}]+)\}", pattern)
    if not match:
        return [pattern]
    expanded = []
    for option in match.group(1).split(","):
        expanded.extend(expand_braces(
            pattern[:match.start()] + option + pattern[match.end():]))
    return expanded


def glob_claims(body, paths):
    """Path globs and directory prefixes an entry names, with their tracked matches."""
    claims = {}
    for raw in set(GLOB_TOKEN_RE.findall(body)):
        token = raw.rstrip(".,;:")
        if "/" not in token:
            continue
        if "*" in token or "{" in token:
            patterns = expand_braces(token)
        elif token.endswith("/"):
            patterns = [token + "**"]
        else:
            continue
        matched = sorted({path for pattern in patterns for path in paths
                          if matches(pattern, path)})
        if matched:
            claims[token] = matched
    return claims


def covered_by_entry(path, entry):
    return (any(matches(pattern, path) for pattern in entry.includes)
            or any(matches(pattern, path) for pattern in entry.excludes))


def prose_disagreements(paths, entries, assigned):
    """A path discussed by a third-party entry must be declared or excluded there."""
    problems = []
    seen = set()

    def add(problem):
        if problem not in seen:
            seen.add(problem)
            problems.append(problem)

    for entry in entries:
        if not entry.third_party:
            continue
        for path in mentioned_paths(entry.body, paths):
            if covered_by_entry(path, entry):
                continue
            owner = assigned.get(path)
            if owner is not None and owner.third_party:
                continue
            add("NOTICE entry '%s' names %s, but classification is %s; "
                "declare it on an Inventory: line or exclude it"
                % (entry.group, path,
                   owner.group if owner is not None else CATCH_ALL_GROUP))
        for token, matched in sorted(glob_claims(entry.body, paths).items()):
            if all(covered_by_entry(path, entry) for path in matched):
                continue
            if all(assigned.get(path) is not None and assigned[path].third_party
                   for path in matched):
                continue
            missing = [path for path in matched
                       if not covered_by_entry(path, entry)
                       and not (assigned.get(path) is not None
                                and assigned[path].third_party)]
            add("NOTICE entry '%s' names %s, but %d matched path(s) are "
                "classified Ember-authored (first: %s); declare them on an "
                "Inventory: line or exclude them"
                % (entry.group, token, len(missing), missing[0]))
    return problems


def main():
    parser = argparse.ArgumentParser(
        description="Classify every tracked path from NOTICE's Inventory: lines.")
    parser.add_argument("--root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        help="repository checkout (default: the parent of this script)")
    args = parser.parse_args()

    root = args.root.rstrip("/") or "/"
    paths = tracked_paths(root)
    if not paths:
        sys.stderr.write("check-notice: git ls-files returned no paths in %s\n" % root)
        return 2

    notice = read_notice(root)
    entries, problems = build_entries(notice)
    if not entries and not problems:
        sys.stderr.write("check-notice: NOTICE declares no Inventory: lines\n")
        return 2

    assigned, conflicts = classify(paths, entries)
    counts = counts_by_row(paths, entries, assigned)
    print(markdown_table(paths, entries, counts))
    print()
    print("tracked paths: %d" % len(paths))
    print("unclassified: 0")
    print("declared third-party paths: %d" %
          sum(1 for entry in assigned.values() if entry.third_party))
    print("declared Ember-authored paths: %d" %
          sum(1 for entry in assigned.values() if not entry.third_party))
    print("Ember-authored (not declared): %d" % (len(paths) - len(assigned)))

    for path, groups in conflicts:
        problems.append("path %s is declared by both %s"
                        % (path, " and ".join("'%s'" % group for group in groups)))
    problems.extend(stale_declarations(paths, entries, counts))
    problems.extend(prose_disagreements(paths, entries, assigned))

    empty = [key for key, count in counts.items() if not count]
    print("empty notice groups: %d" % len(empty))
    for group, pattern in empty:
        print("  no paths for %s: %s" % (group, pattern))

    print("classification disagreements: %d" % len(problems))
    for problem in problems:
        print("  %s" % problem)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
