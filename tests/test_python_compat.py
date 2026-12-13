"""The package supports Python 3.10+ (pyproject.toml), but development runs on newer Pythons.

Python 3.12 (PEP 701) accepts f-strings that 3.10/3.11 reject with a SyntaxError
as soon as the module is imported: a nested string that reuses the enclosing
quote, a backslash or comment inside a replacement field, or a single-quoted
f-string that spans lines. This test finds them with the 3.12+ tokenizer, so
they are caught before CI's 3.11 job or a 3.11 install meets them.
"""
import sys
import tokenize
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _quote(text: str) -> str:
    body = text.lstrip("rRbBuUfF")
    return body[:3] if body[:3] in ('"""', "'''") else body[:1]


def pep701_only_fstrings(path: Path) -> list[str]:
    problems = []
    with path.open("rb") as handle:
        tokens = list(tokenize.tokenize(handle.readline))
    stack: list[tuple[str, int]] = []
    for token in tokens:
        where = f"{path.relative_to(ROOT)}:{token.start[0]}"
        if token.type == tokenize.FSTRING_START:
            quote = _quote(token.string)
            if stack and len(stack[-1][0]) == 1 and quote[0] == stack[-1][0]:
                problems.append(f"{where}: nested f-string reuses the enclosing quote")
            stack.append((quote, token.start[0]))
        elif token.type == tokenize.FSTRING_END:
            quote, line = stack.pop()
            if len(quote) == 1 and token.end[0] != line:
                problems.append(f"{path.relative_to(ROOT)}:{line}: single-quoted f-string spans lines")
        elif stack and token.type == tokenize.STRING:
            if len(stack[-1][0]) == 1 and _quote(token.string)[0] == stack[-1][0]:
                problems.append(f"{where}: string inside an f-string reuses the enclosing quote")
            if "\\" in token.string:
                problems.append(f"{where}: backslash inside an f-string replacement field")
        elif stack and token.type == tokenize.COMMENT:
            problems.append(f"{where}: comment inside an f-string")
    return problems


class PythonCompatibilityTest(unittest.TestCase):
    @unittest.skipIf(sys.version_info < (3, 12), "needs the Python 3.12+ f-string tokenizer")
    def test_no_fstrings_that_need_python_312(self):
        problems = [problem for folder in ("src", "scripts", "tests") for path in sorted((ROOT / folder).rglob("*.py"))
                    for problem in pep701_only_fstrings(path)]
        self.assertEqual(problems, [], "\n".join(problems))

    def test_every_module_compiles(self):
        for path in sorted((ROOT / "src").rglob("*.py")):
            with self.subTest(path=path.name):
                compile(path.read_bytes(), str(path), "exec")   # bytes, as import reads them (some files start with a BOM)


if __name__ == "__main__":
    unittest.main()
