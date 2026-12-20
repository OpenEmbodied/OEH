#!/usr/bin/env python3
"""Check the atlas pages: both editions exist, parse, link only to pages of their own edition, and match.

The Chinese page of each pair must have the same element structure as the English one and the same text
inside every <code> and <pre>. Run from anywhere; exits 1 if anything is wrong:

    python3 docs/atlas/tools/check_pages.py
"""
import re
import sys
from html.parser import HTMLParser
from pathlib import Path

ATLAS = Path(__file__).resolve().parent.parent
IDS = ["index", "overview", "invariants", "admission", "rules", "world-log", "brains", "protocol", "adapters", "kernel"]
VOID = {"meta", "link", "br", "hr", "img", "input", "path", "rect", "circle", "line", "polyline", "polygon",
        "ellipse", "use", "stop", "source", "col", "wbr"}
INLINE = {"code", "span", "em", "strong", "b", "i", "a", "kbd", "sub", "sup", "br"}
CJK = re.compile(r"[一-鿿]")
ENGLISH_RUN = re.compile(r"(?:\b[A-Za-z][a-z]+\b[ ,;:]+){5,}\b[a-z]+\b")


class Page(HTMLParser):
    """Collects the tag sequence, the code and pre text, the links and the prose of one page."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack, self.errors = [], []
        self.shape, self.code, self.links, self.prose = [], [], [], []
        self._code = None
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        self.shape.append((tag, a.get("class") or "", a.get("id") or ""))
        if tag == "a" and a.get("href"):
            self.links.append((a["href"], a.get("class") or ""))
        if tag == "link" and a.get("rel") == "alternate":
            self.links.append((a.get("href") or "", "alternate"))
        if tag in VOID:
            return
        self.stack.append(tag)
        if tag in ("code", "pre") and self._code is None:
            self._code = [tag, ""]
        if tag in ("script", "style"):
            self._skip += 1

    def handle_endtag(self, tag):
        if tag in VOID:
            return
        if tag in ("script", "style"):
            self._skip -= 1
        if self._code and self._code[0] == tag:
            self.code.append(self._code[1])
            self._code = None
        if self.stack and self.stack[-1] == tag:
            self.stack.pop()
        elif tag in self.stack:
            while self.stack[-1] != tag:
                self.errors.append(f"unclosed <{self.stack.pop()}>")
            self.stack.pop()
        else:
            self.errors.append(f"stray </{tag}>")

    def handle_data(self, data):
        if self._code:
            self._code[1] += data
        elif not self._skip and data.strip():
            self.prose.append(data.strip())


def load(name):
    page = Page()
    page.feed((ATLAS / name).read_text(encoding="utf-8"))
    page.errors += [f"unclosed <{t}>" for t in page.stack]
    return page


def main():
    problems = []

    def bad(name, what):
        problems.append(f"{name}: {what}")

    for pid in IDS:
        en_name, zh_name = f"{pid}.html", f"{pid}.zh.html"
        if not (ATLAS / en_name).is_file() or not (ATLAS / zh_name).is_file():
            bad(pid, "one edition is missing")
            continue
        en, zh = load(en_name), load(zh_name)
        for name, page, own, other in ((en_name, en, ".html", ".zh.html"), (zh_name, zh, ".zh.html", ".html")):
            for e in page.errors:
                bad(name, e)
            for href, cls in page.links:
                if href.startswith(("http", "#")):
                    continue
                target = href.split("#")[0]
                switch = cls in ("lang", "alternate")
                want = f"{pid}{other}" if switch else None
                if switch:
                    if target != want:
                        bad(name, f"language link {href} should be {want}")
                    continue
                stem = target[: -len(own)] if target.endswith(own) else None
                if own == ".html" and target.endswith(".zh.html"):
                    stem = None
                if stem not in IDS:
                    bad(name, f"link {href} does not point to a page of this edition")
        if pid == "index":
            continue  # both maps come from the same generator
        # inline elements may change order inside a sentence; everything else must line up one to one
        en_blocks = [s for s in en.shape if s[0] not in INLINE]
        zh_blocks = [s for s in zh.shape if s[0] not in INLINE]
        if en_blocks != zh_blocks:
            n = next((i for i, (a, b) in enumerate(zip(en_blocks, zh_blocks)) if a != b), min(len(en_blocks), len(zh_blocks)))
            bad(zh_name, f"structure differs from {en_name} at block {n}: {en_blocks[n:n + 1]} vs {zh_blocks[n:n + 1]}")
        if sorted(en.shape) != sorted(zh.shape):
            extra = sorted(set(zh.shape) - set(en.shape))[:3] or sorted(set(en.shape) - set(zh.shape))[:3]
            bad(zh_name, f"inline elements differ from {en_name}, for example {extra}")
        if sorted(en.code) != sorted(zh.code):
            gone = [c for c in en.code if c not in zh.code][:3]
            new = [c for c in zh.code if c not in en.code][:3]
            bad(zh_name, f"code text differs from {en_name}: missing {gone}, added {new}")
        for text in en.prose:
            if CJK.search(text) and text != "中文":
                bad(en_name, f"Chinese text in the English page: {text[:40]}")
        for text in zh.prose:
            if not CJK.search(text) and ENGLISH_RUN.search(text):
                bad(zh_name, f"untranslated sentence: {text[:70]}")

    for p in problems:
        print(p)
    print(f"{len(IDS)} page pairs checked, {len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
