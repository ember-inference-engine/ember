#!/usr/bin/env python3
"""Static scan for the runtime #760 unbacked_sources failure class (c140091/c140112).

aot.py:819 marks every int reached as forward.<...>.<x>handle / .launch_order / .plans[i] / .quantizers[i]
as a size-like unbacked SymInt, which carries an implicit `0 <= u` runtime assert (r5c failure) and makes
Python branches that are not decidable from u >= 0 (e.g. `if u:`, `u == 0`, `u < 5`) data-dependent errors.
#2479 c140091 c140112

Reports, per file:
  NEG  - a store of a possibly negative value (literal -N, or a conditional containing -N) into such an attribute
         or list (x.handle = ... -1, x.quantizers[i] = -1, x.plans = [.., -1]).
  BR   - a branch/compare on such a value in code that may be traced (i.e. not inside a
         @torch.library.custom_op / @custom_op body, which runs opaque), excluding `>= 0` / `< 0` / `> -1`
         forms that size-like ranges decide statically (those are NEG-only risks).

usage: unbacked_scan.py <root>...
exit: 0 scan complete, 2 usage
"""
import ast
import pathlib
import re
import sys

NAME = re.compile(r'^(?:[A-Za-z0-9_]*handle|launch_order)$')
LISTS = {"plans", "quantizers"}


def is_src(node):
    if isinstance(node, ast.Attribute):
        return bool(NAME.match(node.attr))
    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Attribute):
        return node.value.attr in LISTS
    return False


def maybe_negative(node):
    return any(isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub) and isinstance(n.operand, ast.Constant)
               and isinstance(n.operand.value, int) and n.operand.value > 0 for n in ast.walk(node))


def opaque(fn):
    for d in fn.decorator_list:
        s = ast.unparse(d)
        if "custom_op" in s or "triton_op" in s:
            return True
    return False


STATIC_OK = {("GtE", 0), ("Lt", 0), ("Gt", -1), ("LtE", -1)}


def cmp_static(c):
    if len(c.ops) != 1 or not isinstance(c.comparators[0], (ast.Constant, ast.UnaryOp)):
        return False
    try:
        v = ast.literal_eval(c.comparators[0])
    except Exception:  # noqa: BLE001
        return False
    return (type(c.ops[0]).__name__, v) in STATIC_OK


def scan(path):
    """Return [(kind, lineno, function, source-text)] for one file."""
    src = path.read_text(errors="replace")
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return []
    out = []

    def visit(node, in_opaque, fn):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            in_opaque = in_opaque or opaque(node)
            fn = node.name
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for t in targets:
                hit = is_src(t) or (isinstance(t, ast.Attribute) and t.attr in LISTS)
                if hit and maybe_negative(node.value):
                    out.append(("NEG", node.lineno, fn, ast.unparse(node)[:140]))
        if not in_opaque and isinstance(node, (ast.If, ast.IfExp, ast.While, ast.Assert)):
            test = node.test
            for n in ast.walk(test):
                if isinstance(n, ast.Compare) and any(is_src(x) for x in [n.left, *n.comparators]):
                    if not cmp_static(n):
                        out.append(("BR", node.lineno, fn, ast.unparse(test)[:140]))
                    break
                if n is test and is_src(n):
                    out.append(("BR", node.lineno, fn, ast.unparse(test)[:140]))
                    break
                if isinstance(n, ast.BoolOp) and any(is_src(v) for v in n.values):
                    out.append(("BR", node.lineno, fn, ast.unparse(test)[:140]))
                    break
                if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.Not) and is_src(n.operand):
                    out.append(("BR", node.lineno, fn, ast.unparse(test)[:140]))
                    break
        for child in ast.iter_child_nodes(node):
            visit(child, in_opaque, fn)

    visit(tree, False, "<module>")
    return out


def main(argv=None):
    roots = sys.argv[1:] if argv is None else list(argv)
    if not roots:
        print("usage: unbacked_scan.py <root>...", file=sys.stderr)
        return 2
    for root in roots:
        root_path = pathlib.Path(root)
        files = [root_path] if root_path.is_file() else sorted(root_path.rglob("*.py"))
        for p in files:
            if "/tests/" in str(p) or p.name.startswith("test_"):
                continue
            for kind, line, fn, text in scan(p):
                print(f"{kind}\t{p}:{line}\t{fn}\t{text}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
