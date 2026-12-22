#!/usr/bin/env python3
"""Stage gate for revising a whole paper. A stage is open only when every check up to it passes.

    gate.py init PAPER_DIR OUT --main main.tex --venue conference|journal [--pages N]
    gate.py check OUT STAGE [--reset]      STAGE: 1 read, 2 structure, 3 chapters, 4 scan, 5 references, 6 final
    gate.py chapter OUT NAME [--unchanged REASON]   record one finished chapter, in document order
    gate.py status OUT
    gate.py deliver OUT                    copy work/ to final/ and write REPORT.md; only after stage 6 passes

Each check runs again from stage 1 on the current text, so an earlier stage that breaks closes the later ones.
Findings are of three kinds:
    FIX     change the text or supply the file; no exemption
    DECIDE  change the text, or record a reason in OUT/decisions.json
    AUTHOR  change the text, or record the author's own words in OUT/decisions.json
decisions.json is a list of {"id", "by": "agent"|"author", "reason", "quote"}; quote is needed when by is author.
An id depends on the wording it was given for, so a decision lapses when that wording changes.
Exit 0 pass, 1 findings, 2 usage or parse error. Reads LaTeX as text; never runs TeX.
"""
import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import unicodedata
from collections import namedtuple
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fidelity  # noqa: E402
import guardrails  # noqa: E402

LINT = HERE.parents[2] / "policy" / "lint.sh"
STAGES = {1: "read", 2: "structure", 3: "chapters", 4: "scan", 5: "references", 6: "final"}
SCAN_RULES = {"PROSE.OVER_DEFENSIVE", "PROSE.SELF_UNDERMINING", "PROSE.NO_INTERNAL_PROVENANCE",
              "PROSE.DEVELOPER_VOICE"}
LONG, SHORT = 200, 30      # words; candidates to look at, not targets
BODY_END = r"\\bibliography\b|\\begin\{thebibliography\}|\\printbibliography|\\appendix\b|\\appendices\b|\\begin\{appendices\}"
LISTS = r"[A-Za-z]*(?:itemize|enumerate|item|enum|description|list)"
BUILD_JUNK = (".git", "*.aux", "*.log", "*.bbl", "*.blg", "*.out", "*.fls", "*.fdb_latexmk", "*.synctex.gz")

Finding = namedtuple("Finding", "kind id message")
Chapter = namedtuple("Chapter", "name title start end appendix")


class GateError(Exception):
    pass


def sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def squash(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def finding(kind: str, check: str, text: str, message: str) -> Finding:
    return Finding(kind, f"{check}:{sha(squash(text))[:8]}", message)


def read_json(path: Path, default):
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except ValueError as e:
        raise GateError(f"{path} is not valid JSON: {e}")


class Paper:
    """The paper as one string, inputs expanded and comments blanked, cut into chapters."""

    def __init__(self, main: Path):
        source = guardrails.Source(main)
        try:
            expanded, _ = source.expand(main)
        except (OSError, UnicodeError, ValueError) as e:
            raise GateError(f"cannot read {main}: {e}")
        self.main = main
        self.files = list(source.files)
        self.text = guardrails.view(expanded, [m if m == "comment" else "" for m in guardrails.lexical(expanded)])
        a = re.search(r"\\begin\{abstract\}", self.text)
        if not a:
            raise GateError("no \\begin{abstract} found")
        end = self.text.find("\\end{document}")
        self.end = end if end >= 0 else len(self.text)
        self.abstract_end = self.text.index("\\end{abstract}", a.end()) + len("\\end{abstract}")
        app = re.search(r"\\appendix\b|\\appendices\b|\\begin\{appendices\}", self.text)
        self.appendix = app.start() if app else self.end
        secs = [m for m in re.finditer(r"\\section\*?\s*(?:\[[^\]]*\])?\{((?:[^{}]|\{[^{}]*\})*)\}", self.text)
                if a.start() < m.start() < self.end]
        if not secs:
            raise GateError("no \\section found")
        starts = [(a.start(), "abstract")] + [(m.start(), squash(m[1])) for m in secs]
        self.chapters = []
        for i, (pos, title) in enumerate(starts):
            stop = starts[i + 1][0] if i + 1 < len(starts) else self.end
            slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:30] or "section"
            self.chapters.append(Chapter(f"{i:02d}-{slug}", title, pos, stop, pos > self.appendix))

    def body(self, c: Chapter) -> str:
        return self.text[c.start:c.end]

    def find(self, pattern: str):
        return next((c for c in self.chapters if not c.appendix and re.search(pattern, c.title, re.I)), None)

    def cited(self) -> set:
        """Keys of every citation command, multicites such as \\parencites[a]{x}[b]{y} included."""
        opt = r"\s*(?:\[[^\]]*\]\s*)*"
        keys = set()
        for m in re.finditer(r"\\[a-z]*cite([a-z]*)\*?((?:" + opt + r"\{[^}]*\})+)", self.text, re.I):
            groups = re.findall(opt + r"\{([^}]*)\}", m[2])
            for g in groups if m[1].lower() == "s" else groups[:1]:
                keys |= {k.strip() for k in g.split(",")}
        return keys - {"", "*"}

    def prose(self) -> str:
        """Body after the abstract without headings and cross-reference keys, for first-use checks."""
        s = self.text[self.abstract_end:self.end]
        s = re.sub(r"\\(?:sub)*section\*?\{(?:[^{}]|\{[^{}]*\})*\}", " ", s)
        return squash(re.sub(r"\\(?:label|ref|eqref|autoref|[cC]ref|cite\w*|bibliography\w*)\*?(?:\[[^\]]*\])*\{[^}]*\}", " ", s))


class Run:
    def __init__(self, out: Path):
        self.out = out
        self.state = read_json(out / "state.json", None)
        if self.state is None:
            raise GateError(f"{out} has no state.json; run init first")
        self.orig = Paper(out / "orig" / self.state["main"])
        if sha(self.orig.text) != self.state["orig"]:
            raise GateError("orig/ changed since init; it must stay the author's original")
        self.work = Paper(out / "work" / self.state["main"])

    def save(self) -> None:
        (self.out / "state.json").write_text(json.dumps(self.state, indent=1, ensure_ascii=False), encoding="utf-8")

    def need_file(self, name: str, what: str) -> list:
        p = self.out / name
        if p.is_file() and p.read_text(encoding="utf-8").strip():
            return []
        return [finding("FIX", "file", name, f"{name} is missing or empty: {what}")]

    # 1 read -----------------------------------------------------------------------------------------------
    def read(self) -> list:
        out = self.ledger("reader-ledger.md", self.orig)
        if not self.state.get("read") and self.work.text != self.orig.text:
            out.append(finding("FIX", "edited-early", "work", "work/ was edited before stage 1 passed; read the original first"))
        return out

    def current(self, name: str, what: str) -> list:
        """The artifact must be written after the last edit of the text it reports on."""
        p = self.out / name
        late = sorted(Path(f).name for f in self.work.files if Path(f).stat().st_mtime > p.stat().st_mtime)
        return [finding("FIX", "stale", name, f"{name} is older than {', '.join(late)}: {what}")] if late else []

    def ledger(self, name: str, paper: Paper) -> list:
        out = self.need_file(name, "a new subagent reads the paper in order and records expectations and where they are met")
        if out:
            return out
        text = squash((self.out / name).read_text(encoding="utf-8")).lower()
        return [finding("FIX", "ledger", name + c.name, f"{name} does not mention section \"{c.title}\"")
                for c in paper.chapters if c.title.lower() not in text]

    # 2 structure ------------------------------------------------------------------------------------------
    def structure(self) -> list:
        out = []
        for f, what in (("spine.md", "claims and what each section owes them"),
                        ("paragraph-audit.md", "keep / move / merge / cut per paragraph"),
                        ("relocation-map.md", "where each moved passage went")):
            out += self.need_file(f"architecture-review/{f}", what)
        return out + self.introduction() + self.floats() + self.paragraphs() + self.definitions()

    def introduction(self) -> list:
        c = self.work.find(r"\bintroduction\b")
        if not c:
            return [finding("FIX", "intro", "none", "no Introduction section found")]
        s, out = self.work.body(c), []
        if re.search(r"\\subsection\b", s):
            out.append(finding("DECIDE", "intro-subsection", s, "the introduction uses \\subsection; use bold run-in labels"))
        labels = [(m, squash(m[1])) for m in re.finditer(
            r"\\noindent\s*(?:\{\s*)?\\(?:textbf|textit|emph|bfseries)\s*\{?((?:[^{}]|\{[^{}]*\})*)\}", s)]
        for word, name in ((r"gap", "Research gaps"), (r"contribution", "Contributions")):
            if not any(re.search(word, t, re.I) for _, t in labels):
                out.append(finding("DECIDE", "intro-label", name, f"the introduction has no \\noindent\\textbf{{{name}.}} label"))
        if self.state["venue"] == "journal" and not any(re.search(r"organi[sz]ation|roadmap", t, re.I) for _, t in labels):
            out.append(finding("DECIDE", "intro-label", "organization", "a journal introduction closes with a Paper Organization paragraph"))
        start = next((m.end() for m, t in labels if re.search(r"contribution", t, re.I)), None)
        lists = list(re.finditer(r"\\begin\{(" + LISTS + r")\}(.*?)\\end\{\1\}", s, re.S))
        block = next((m for m in lists if start is not None and m.start() >= start), lists[-1] if lists else None)
        if not block:
            return out + [finding("DECIDE", "contributions", "none", "the contributions are not a bullet list")]
        for item in re.split(r"\\item\b\s*(?:\[[^\]]*\])?", block[2])[1:]:
            if not re.match(r"(?:\s|\{|\\textbf|\\emph)*We\b", item):
                out.append(finding("DECIDE", "contribution-we", item, f"contribution does not start with \"We\": {squash(item)[:70]}"))
        after = [p for p in re.split(r"\n\s*\n|(?=\\noindent)", s[block.end():]) if words(p) >= 15]
        results = [p for p in after if not re.search(r"organi[sz]ation|roadmap|remainder of (?:this|the) paper|rest of (?:this|the) paper", p[:200], re.I)]
        if not results:
            out.append(finding("DECIDE", "results-paragraph", s[block.start():], "no paragraph of main results follows the contribution list"))
        return out

    def floats(self) -> list:
        t, out = self.work.text, []
        if not re.search(r"\\begin\{(?:algorithm|algorithm2e|algorithmic|pseudocode)\*?\}", t):
            out.append(finding("AUTHOR", "algorithm", "none", "no algorithm block; the main procedure needs one"))
        if self.state["venue"] == "journal":
            m = re.search(r"\\label\{tab:notations?\}", t)
            if not m or m.start() < self.work.appendix:
                out.append(finding("DECIDE", "notation", "place", "a journal paper needs a notation table (\\label{tab:notation}) in the appendix"))
            elif not re.search(r"\\(?:ref|autoref|[cC]ref)\{tab:notations?\}", t[:self.work.appendix]):
                out.append(finding("DECIDE", "notation", "ref", "the body never points to the notation table"))
        return out

    def paragraphs(self) -> list:
        out = []
        for c in self.work.chapters:
            if c.name.startswith("00-"):
                continue
            s = re.split(BODY_END, self.work.body(c))[0]
            s = re.sub(r"\\(?:sub)*section\*?\s*\{(?:[^{}]|\{[^{}]*\})*\}|\\looseness=-?\d+", "\n\n", s)
            # Keep a marker where a display or a list stood: the short line that leads into it is not a stray paragraph.
            env = r"\\begin\{(equation|align|gather|multline|" + LISTS + r")(\*?)\}.*?\\end\{\1\2\}"
            s = re.sub(env, " @@ ", s, flags=re.S)
            s = re.sub(r"\\\[.*?\\\]|\$\$.*?\$\$", " @@ ", s, flags=re.S)
            s = re.sub(r"\n\s*\n\s*@@", " @@", s)
            s = re.sub(r"\\begin\{([A-Za-z]+\*?)\}.*?\\end\{\1\}", "\n\n", s, flags=re.S)
            for p in re.split(r"\n\s*\n|(?=\\noindent\b)|(?=\\paragraph\b)", s):
                n = words(p)
                if n > LONG:
                    out.append(finding("DECIDE", "long-paragraph", p, f"{c.name}: {n} words, split it or list its parallel items: {plain(p)[:60]}"))
                elif 0 < n < SHORT and not c.appendix and "@@" not in p:
                    out.append(finding("DECIDE", "short-paragraph", p, f"{c.name}: {n} words, merge it into its neighbour: {plain(p)[:60]}"))
        return out

    def definitions(self) -> list:
        rows = read_json(self.out / "definitions.json", None)
        if not isinstance(rows, list) or not rows:
            return [finding("FIX", "definitions", "none", "definitions.json is missing or empty: one row per term and symbol")]
        out, prose, everything = [], self.work.prose(), squash(self.work.text)
        for r in rows:
            name, quote = squash(r.get("name", "")), squash(r.get("defined_by", ""))
            if not name or not quote:
                out.append(finding("FIX", "definitions", str(r), f"definitions.json row needs name and defined_by: {r}"))
                continue
            at = prose.find(quote)
            if at < 0:
                out.append(finding("FIX", "definition-quote", name + quote, f"the sentence that defines \"{name}\" is not in the text: {quote[:60]}"))
                continue
            first = re.search(bounded(name), prose)
            if first and first.start() < at:
                near = prose[max(0, first.start() - 30):first.end() + 30]
                out.append(finding("DECIDE", "used-before-defined", name + near, f"\"{name}\" is used before its definition: ...{near}..."))
            for alias in r.get("not", []):
                m = re.search(bounded(squash(alias)), everything)
                if m:
                    out.append(finding("DECIDE", "second-name", name + alias, f"\"{alias}\" names the same thing as \"{name}\""))
        for m in re.finditer(r"\(([A-Z][A-Za-z]*[A-Z][A-Za-z]*?)s?\)", prose):
            use = re.search(bounded(m[1]), prose)
            before = re.findall(r"[A-Za-z]+", prose[max(0, m.start() - 120):m.start()])[-len(m[1]):]
            if use and use.start() < m.start(1) and before and before[0][:1].lower() == m[1][0].lower():
                out.append(finding("DECIDE", "abbreviation", m[1], f"{m[1]} is used before it is spelled out"))
        return out

    # 3 chapters -------------------------------------------------------------------------------------------
    def chapters(self) -> list:
        out, done = [], self.state.get("done", {})
        for c in self.work.chapters:
            if c.name[:2] not in done:
                out.append(finding("FIX", "chapter", c.name, f"chapter {c.name} has not been recorded"))
        return out + self.punctuation() + self.kept() + self.lint(errors=True)

    def punctuation(self) -> list:
        r = guardrails.scan(self.work.main)
        if r["errors"]:
            return [finding("FIX", "punctuation", e, f"punctuation scan did not finish: {e}") for e in r["errors"]]
        lines = {}
        out = [finding("DECIDE", "not-scanned", n, f"\\input{{{n}}} sits in a macro and was not scanned; read those files")
               for n in r["uncovered_inputs"]]
        for h in r["findings"]:
            if h["status"] not in ("violation", "pending"):
                continue
            f = Path(h["file"])
            if f not in lines:
                lines[f] = f.read_text(encoding="utf-8").splitlines()
            line = lines[f][h["line"] - 1]
            kind = "FIX" if h["status"] == "violation" else "DECIDE"
            out.append(finding(kind, h["kind"], line, f"{f.name}:{h['line']} {h['rule_id']}: {squash(line)[:80]}"))
        return out

    def kept(self) -> list:
        old, o = fidelity.grab(self.out / "orig")
        _, w = fidelity.grab(self.out / "work")
        out = []
        cited_o, cited_w = self.orig.cited(), self.work.cited()
        for k in cited_o - cited_w:
            out.append(finding("DECIDE", "citation-gone", k, f"citation {k} disappeared"))
        for k in cited_w - cited_o:
            out.append(finding("AUTHOR", "citation-new", k, f"citation {k} is not in the original"))
        for k in set(o["label"]) - set(w["label"]):
            out.append(finding("DECIDE", "label-gone", k, f"label {k} disappeared"))
        for k in {k for k in w["reference"] if "#" not in k} - set(w["label"]):
            out.append(finding("FIX", "reference", k, f"reference to {k}, which has no label"))
        for x in set(o["number"]) - set(w["number"]):
            out.append(finding("DECIDE", "number-gone", x, f"number {x} no longer appears"))
        for x in set(w["number"]) - set(o["number"]):
            if not re.search(rf"(?<![\w.]){re.escape(x)}(?!\d)", old):
                out.append(finding("DECIDE", "number-new", x, f"number {x} is not in the original"))
        for x in set(w["formula"]) - set(o["formula"]):
            if fidelity.flat(x.strip("$")) not in fidelity.flat(old):
                out.append(finding("DECIDE", "formula-new", x, f"formula is not in the original: {x[:70]}"))
        relation = re.compile(r"[=<>]|\\(?:le|ge|leq|geq|in|sim|approx|frac|sum|prod|min|max|to|propto)\b|\\begin")
        new = {fidelity.flat(x) for x in w["formula"]}
        for x in set(o["formula"]) - set(w["formula"]):
            if relation.search(x) and fidelity.flat(x) not in new:
                out.append(finding("DECIDE", "formula-gone", x, f"formula disappeared: {x[:70]}"))
        return sorted(out)

    def run_lint(self) -> list:
        """policy/lint.sh over the files the paper really inputs; the last result is reused while they are unchanged."""
        root = (self.out / "work").resolve()
        texts = {str(Path(f).relative_to(root)): Path(f).read_text(encoding="utf-8") for f in self.work.files}
        key = sha(json.dumps([texts, sha("".join(p.read_text(encoding="utf-8") for p in sorted((LINT.parent / "rules").glob("*.md")))
                                         + LINT.read_text(encoding="utf-8"))], sort_keys=True))
        cache = self.out / "lint.json"
        old = read_json(cache, {})
        if old.get("key") == key:
            return old["hits"]
        with tempfile.TemporaryDirectory() as d:
            for name, text in texts.items():
                (Path(d) / name).parent.mkdir(parents=True, exist_ok=True)
                (Path(d) / name).write_text(text, encoding="utf-8")
            p = subprocess.run(["bash", str(LINT), d], capture_output=True, text=True)
        text = re.sub(r"\x1b\[[0-9;]*m", "", p.stdout)
        if p.returncode not in (0, 1) or "Rules checked" not in text:
            raise GateError(f"policy/lint.sh did not finish: {(p.stderr or text)[-300:]}")
        hits, rule = [], ""
        for line in text.splitlines():
            head = re.match(r"\s*\[([A-Z][A-Z0-9_.]+)\]", line)
            hit = re.match(r"\s+(ERROR|WARN)\s+(.*)", line)
            if head:
                rule = head[1]
            elif hit:
                hits.append([rule, hit[1], hit[2]])
        cache.write_text(json.dumps({"key": key, "hits": hits}), encoding="utf-8")
        return hits

    def lint(self, errors: bool) -> list:
        if not hasattr(self, "_lint"):
            self._lint = self.run_lint()
        out = []
        for rule, level, detail in self._lint:
            if (rule in SCAN_RULES) == errors or (errors and level != "ERROR"):
                continue
            place = re.match(r"(.*?\.(?:tex|bib|py)):(\d+):?\s*(.*)", detail)
            text = place[3] if place else detail
            where = f"{Path(place[1]).name}:{place[2]} " if place else ""
            out.append(finding("DECIDE", rule, text, f"{where}{rule}: {squash(text)[:90]}"))
        return out

    # 4 scan -----------------------------------------------------------------------------------------------
    def scan(self) -> list:
        out = self.lint(errors=False)
        rep = read_json(self.out / "scan.json", None)
        if not isinstance(rep, dict) or not isinstance(rep.get("items"), list):
            return out + [finding("FIX", "scan", "none", "scan.json is missing: {\"read\": [chapters], \"items\": [...]}")]
        out += self.current("scan.json", "scan the changed passages again")
        read = {str(n)[:2] for n in rep.get("read", [])}
        for c in self.work.chapters:
            if c.name[:2] not in read:
                out.append(finding("FIX", "scan-read", c.name, f"scan.json does not list {c.name} as read"))
        text, orig = squash(self.work.text), squash(self.orig.text)
        disc = self.work.find(r"discussion|limitation|threats")
        if not disc:        # then the last chapter before the conclusion holds them
            main = [c for c in self.work.chapters if not c.appendix]
            disc = main[-2] if re.search(r"conclu", main[-1].title, re.I) and len(main) > 2 else main[-1]
        cut = disc.start
        before, after = squash(self.work.text[:cut]), squash(self.work.text[cut:])
        keys = set(self.bib(self.orig))
        for it in rep["items"]:
            quote, action, now = squash(it.get("quote", "")), it.get("action"), squash(it.get("now", ""))
            tag = quote[:60]

            def bad(why):
                out.append(finding("FIX", "scan-item", quote + why, f"scan.json: {why}: {tag}"))
            if not quote or action not in ("delete", "rewrite", "move", "keep"):
                bad("item needs quote and action delete/rewrite/move/keep")
                continue
            if not it.get("reason"):
                bad("no reason given")
            if action in ("delete", "rewrite") and quote in text:
                bad(f"marked {action} but still in the text")
            if action == "keep" and quote not in text:
                bad("marked keep but not in the text")
            if action == "move" and quote in before:
                bad("marked move but still before the Discussion")
            if action in ("move", "rewrite") and (not now or now not in (after if action == "move" else text)):
                bad("the new wording (now) is not where it should be")
            if it.get("kind") == "limitation":
                if action == "delete":
                    bad("a limitation stays; explain it, do not delete it")
                sup = it.get("support") or {}
                kind, value = sup.get("type"), squash(str(sup.get("value", "")))
                if kind not in ("paper", "cite", "question") or not value:
                    bad("a limitation needs support: paper (quote), cite (key) or question (for the author)")
                elif kind == "paper" and value not in orig:
                    bad("the deployment quoted as support is not in the original paper")
                elif kind == "cite" and value not in keys:
                    bad(f"support cites {value}, which is not in the original .bib")
        return out

    # 5 references -----------------------------------------------------------------------------------------
    def bib(self, paper: Paper) -> dict:
        entries = {}
        for m in re.finditer(r"\\(?:bibliography|addbibresource)(?:\[[^\]]*\])?\{([^}]*)\}", paper.text):
            for name in m[1].split(","):
                p = paper.main.parent / name.strip()
                p = p if p.suffix == ".bib" else p.with_name(p.name + ".bib")
                if p.is_file():
                    entries.update(parse_bib(p.read_text(encoding="utf-8")))
        return entries

    def references(self) -> list:
        cited = self.work.cited()
        entries = self.bib(self.work)
        if not cited:
            return [finding("AUTHOR", "references", "none", "the paper cites nothing")]
        if not entries:
            return [finding("AUTHOR", "references", "bib", "no .bib file found, so the reference list was not checked")]
        records = {r.get("key"): r for r in read_json(self.out / "references.json", [])}
        out = []
        for k in sorted(cited):
            if k not in entries:
                out.append(finding("FIX", "ref-key", k, f"{k} is cited but not in the .bib"))
            elif k not in records:
                out.append(finding("FIX", "ref-record", k, f"{k} has no record in references.json"))
            else:
                out += compare(k, entries[k], records[k])
        return out

    # 6 final ----------------------------------------------------------------------------------------------
    def final(self) -> list:
        out = self.ledger("reader-ledger-final.md", self.work)
        out += self.current("reader-ledger-final.md", "read the changed chapters again") if not out else []
        out += self.need_file("questions.md", "what only the author can answer; write \"none\" when there is nothing")
        log = self.out / "build" / (Path(self.state["main"]).stem + ".log")
        newest = max(f.stat().st_mtime for f in (self.out / "work").rglob("*") if f.suffix in (".tex", ".bib"))
        if not log.is_file() or log.stat().st_mtime < newest:
            return out + [finding("AUTHOR", "build", "stale", f"build/{log.name} is missing or older than work/; compile the current text")]
        text = log.read_text(encoding="utf-8", errors="ignore")
        if re.search(r"There were undefined (?:references|citations)|(?:Reference|Citation) [`'][^']*'[^.]*undefined", text.replace("\n", "")):
            out.append(finding("FIX", "build", "undefined", "the build has undefined references or citations"))
        error = re.search(r"^! .*", text, re.M)
        if error or "Output written on" not in text:
            out.append(finding("FIX", "build", "failed", f"the build failed: {error[0] if error else 'no PDF'}"))
        if self.state.get("pages"):
            n = read_json(self.out / "final.json", {}).get("body_pages")
            if not isinstance(n, (int, float)):
                out.append(finding("FIX", "pages", "none", "final.json needs body_pages, counted in the PDF"))
            elif n > self.state["pages"]:
                out.append(finding("AUTHOR", "pages", str(n), f"{n} body pages, the limit is {self.state['pages']}"))
        return out

    # ------------------------------------------------------------------------------------------------------
    def decided(self) -> dict:
        rows = read_json(self.out / "decisions.json", [])
        if not isinstance(rows, list):
            raise GateError("decisions.json must be a list")
        return {r.get("id"): r for r in rows if isinstance(r, dict)}

    def open_findings(self, stage: int) -> list:
        rows, out, seen = self.decided(), [], set()
        for n in range(1, stage + 1):
            for f in getattr(self, STAGES[n])():
                r = rows.get(f.id, {})
                ok = str(r.get("reason", "")).strip() and (
                    (f.kind == "DECIDE" and r.get("by") in ("agent", "author"))
                    or (f.kind == "AUTHOR" and r.get("by") == "author"))
                if ok and r["by"] == "author" and not str(r.get("quote", "")).strip():
                    ok = False
                if not ok and f.id not in seen:
                    seen.add(f.id)
                    out.append((n, f))
        return out


def plain(s: str) -> str:
    s = re.sub(r"\$[^$]*\$", " x ", s.replace("@@", " "))
    s = re.sub(r"\\(?:label|ref|eqref|autoref|[cC]ref|cite\w*|vspace|input|bibliography\w*)\*?(?:\[[^\]]*\])*\{[^}]*\}", " ", s)
    return squash(re.sub(r"\\[A-Za-z]+\*?|[{}~\\]", " ", s))


def words(s: str) -> int:
    return len(re.findall(r"[A-Za-z0-9][\w'-]*", plain(s)))


def bounded(name: str) -> str:
    return (r"(?<![\w\\])" if name[:1].isalnum() else "") + re.escape(name) + (r"(?![\w])" if name[-1:].isalnum() else "")


def parse_bib(s: str) -> dict:
    out, strings = {}, {}
    for m in re.finditer(r"@string\s*[{(]\s*([\w-]+)\s*=\s*(?:\{((?:[^{}]|\{[^{}]*\})*)\}|\"([^\"]*)\")", s, re.I):
        strings[m[1].lower()] = m[2] or m[3] or ""
    for m in re.finditer(r"@(\w+)\s*[{(]\s*([^,\s]+)\s*,", s):
        if m[1].lower() in ("comment", "string", "preamble"):
            continue
        i, fields = m.end(), {}
        while True:
            f = re.compile(r"[\s,]*([\w-]+)\s*=\s*").match(s, i)
            if not f:
                break
            i = f.end()
            value = ""
            while True:
                if s[i:i + 1] in ("{", '"'):
                    quote, depth, j = s[i] == '"', 0, i + 1
                    while j < len(s) and not (depth == 0 and s[j] == ('"' if quote else "}")):
                        depth += (s[j] == "{") - (s[j] == "}")
                        j += 2 if s[j] == "\\" else 1
                    value, i = value + s[i + 1:j], j + 1
                else:
                    v = re.compile(r"[^,})#\s]*").match(s, i)
                    value, i = value + strings.get(v[0].lower(), v[0]), v.end()
                more = re.compile(r"\s*#\s*").match(s, i)
                if not more:
                    break
                i = more.end()
            fields[f[1].lower()] = squash(value)
        out[m[2]] = fields
    return out


TEX_LETTERS = {"ss": "ss", "o": "o", "O": "O", "l": "l", "L": "L", "ae": "ae", "AE": "AE", "oe": "oe", "OE": "OE",
               "aa": "a", "AA": "A", "ell": "l", "i": "i", "j": "j", "dj": "d", "DJ": "D"}


def untex(s: str) -> str:
    """Accents and special letters to plain ones; other commands and braces dropped."""
    s = re.sub(r"\\(ell|ss|ae|AE|oe|OE|aa|AA|dj|DJ|[oOlLij])(?![A-Za-z])\s*(?:\{\})?", lambda m: TEX_LETTERS[m[1]], s)
    s = re.sub(r"\\[`'^\"~=.]\s*|\\[uvHcdbkrt](?=\s*\{)|\\[uvHcdbkrt]\s+|\\[A-Za-z]+\s*", "", s)
    return squash(re.sub(r"[{}\\]", "", s))


def letters(s: str) -> str:
    s = s.translate(str.maketrans({"ß": "ss", "ø": "o", "Ø": "o", "ł": "l", "Ł": "l", "æ": "ae", "Æ": "ae", "œ": "oe", "ı": "i", "đ": "d", "Đ": "d"}))
    return "".join(c for c in unicodedata.normalize("NFKD", untex(s)).lower() if c.isalnum() or c == " ")


def same_person(a: str, b: str) -> bool:
    """Same name however it is split or abbreviated: J. Doe, Doe, Jane and Jane M. Doe agree; Mary Doe does not."""
    x, y = (letters(re.sub(r"[-.,~]", " ", untex(n))).split() for n in (a, b))
    if "".join(x) == "".join(y):
        return bool(x)
    for name, own, other in ((a, x, y), (b, y, x)):      # the family name must be there in full on both sides
        family = letters(untex(name).split(",")[0].replace("-", " ")).split() if "," in name else own[-1:]
        if not {w for w in family if len(w) > 1} <= set(other):
            return False
    if "," in a and "," in b and not set(letters(untex(a).split(",")[0].replace("-", " ")).split()) & set(
            letters(untex(b).split(",")[0].replace("-", " ")).split()):
        return False
    if len(x) > len(y):
        x, y = y, x
    left, shared = list(y), 0
    for w in sorted(x, key=len, reverse=True):
        hit = next((v for v in left if v == w), None) or next((v for v in left if 1 in (len(v), len(w)) and v[0] == w[0]), None)
        if not hit:
            return False
        left.remove(hit)
        shared += len(w) > 1 and hit == w
    return shared > 0


def compare(key: str, bib: dict, rec: dict) -> list:
    def bad(kind, check, why):
        return finding(kind, check, key + why, f"{key}: {why}")
    if rec.get("status") != "verified":
        return [bad("AUTHOR", "ref-unverified", "not verified against a source; fix, replace or ask the author")]
    out, source = [], str(rec.get("source", ""))
    if not re.match(r"https?://", source) or re.search(r"scholar\.google|[?&]q=|/search", source):
        out.append(bad("FIX", "ref-source", "source must be the page of the work itself, not a search page"))
    title, real = (letters(str(x)).replace(" ", "") for x in (bib.get("title", ""), rec.get("title", "")))
    if not title or title != real:
        out.append(bad("FIX", "ref-title", f"title differs: .bib \"{bib.get('title', '')}\", source \"{rec.get('title', '')}\""))
    names = [n for n in re.split(r"\s+and\s+", bib.get("author", "")) if n.strip()]
    if any(squash(n).lower() in ("others", "et al.", "et al") for n in names):
        out.append(bad("FIX", "ref-authors", "the .bib cuts the author list with \"and others\""))
    else:
        real = [str(n) for n in rec.get("authors", [])]
        if not names or len(names) != len(real) or not all(map(same_person, names, real)):
            out.append(bad("FIX", "ref-authors", f"authors or their order differ: .bib {names}, source {rec.get('authors', [])}"))
    year = re.search(r"\d{4}", bib.get("year", "") or bib.get("date", ""))
    if not year or year[0] != str(rec.get("year", "")):
        out.append(bad("DECIDE", "ref-year", f"year differs: .bib {year[0] if year else 'none'}, source {rec.get('year')}"))
    venue = bib.get("booktitle") or bib.get("journal") or bib.get("journaltitle") or ""
    if venue and not same_venue(venue, str(rec.get("venue", ""))):
        out.append(bad("DECIDE", "ref-venue", f"venue differs: .bib \"{venue}\", source \"{rec.get('venue', '')}\""))
    if bib.get("doi") and doi(bib["doi"]) != doi(str(rec.get("doi", ""))):
        out.append(bad("FIX", "ref-doi", f"DOI differs: .bib {bib['doi']}, source {rec.get('doi')}"))
    url = bib.get("url", "").replace("\\", "").rstrip("/")
    known = [str(u).rstrip("/") for u in [source, *rec.get("urls", [])]]
    if url and url not in known and not (rec.get("doi") and doi(url) == doi(str(rec["doi"]))):
        out.append(bad("FIX", "ref-url", f"URL was not opened and recorded: {url}"))
    return out


def doi(s: str) -> str:
    return re.sub(r"^(?:https?://)?(?:dx\.)?doi\.org/", "", s.replace("\\", "").strip().lower())


def same_venue(a: str, b: str) -> bool:
    stop = {"proceedings", "of", "the", "on", "in", "and", "conference", "international", "annual", "ieee", "acm", "for", "a"}
    x, y = (letters(re.sub(r"(?<=\w )\([^)]*\)", "", v)) for v in (a, b))        # "... Data Engineering (ICDE)"
    tx, ty = ({w for w in s.split() if w not in stop and not re.search(r"\d", w)} for s in (x, y))
    initials = ["".join(w[0] for w in s.split() if w not in ("of", "the", "on", "in", "and", "for", "a")) for s in (x, y)]
    for short, own, other, first in ((a, tx, ty, initials[1]), (b, ty, tx, initials[0])):
        if len(own) == 1 and len(re.findall(r"[A-Z]", short)) > 2:      # an acronym such as ICML or IEEE CCNC
            w = next(iter(own))
            if w in other or w in first:
                return True
    def covered(p, q):
        return all(any(w == v or min(len(w), len(v)) > 2 and (v.startswith(w) or w.startswith(v)) for v in q) for w in p)
    return bool(tx and ty) and covered(tx, ty) and covered(ty, tx)


def init(a) -> int:
    src, out = Path(a.paper).resolve(), Path(a.out).resolve()
    if not (src / a.main).is_file():
        raise GateError(f"{src / a.main} not found")
    if out.exists():
        raise GateError(f"{out} already exists")
    if src in out.parents:
        raise GateError("put OUT beside the paper directory, not inside it")
    junk = shutil.ignore_patterns(*BUILD_JUNK, Path(a.main).stem + ".pdf")
    for d in ("orig", "work"):
        shutil.copytree(src, out / d, ignore=junk)
    paper = Paper(out / "orig" / a.main)
    state = {"main": a.main, "venue": a.venue, "pages": a.pages, "orig": sha(paper.text)}
    (out / "state.json").write_text(json.dumps(state, indent=1), encoding="utf-8")
    print("chapters: " + " ".join(c.name for c in paper.chapters))
    return 0


def check(run: Run, stage: int, reset: bool) -> int:
    if reset:
        run.state.pop("base", None)
        run.state.pop("done", None)
    left = run.open_findings(stage)
    for n, f in left:
        print(f"[{n} {STAGES[n]}] {f.kind:6} {f.id}  {f.message}")
    if left:
        print(f"stage {stage} is closed: {len(left)} open")
    else:
        print(f"stage {stage} ({STAGES[stage]}) passed")
        run.state["read"] = True
        if stage >= 2 and "base" not in run.state:
            run.state["base"] = {c.name[:2]: sha(run.work.body(c)) for c in run.work.chapters}
            run.state["done"] = {}
    run.save()
    return 1 if left else 0


def chapter(run: Run, name: str, unchanged: str) -> int:
    base, done = run.state.get("base"), run.state.get("done", {})
    if base is None:
        raise GateError("stage 2 has not passed yet")
    now = {c.name[:2]: c for c in run.work.chapters}
    if set(now) != set(base):
        raise GateError("sections were added or removed after stage 2; run check OUT 2 --reset")
    todo = [k for k in sorted(base) if k not in done]
    if not todo:
        raise GateError("every chapter is recorded")
    c = now[todo[0]]
    if name[:2] != todo[0]:
        raise GateError(f"chapters go in order; the next one is {c.name}")
    ahead = [now[k].name for k in todo[1:] if sha(run.work.body(now[k])) != base[k]]
    if ahead:
        raise GateError(f"later chapters changed before {c.name} was finished: {', '.join(ahead)}")
    text = run.work.body(c)
    if sha(text) == base[todo[0]] and not unchanged:
        raise GateError(f"{c.name} did not change; pass --unchanged with the reason if that is right")
    try:
        part = guardrails.drop_outer(run.work.text[:c.start], re.split(BODY_END, text)[0])
        hits = guardrails.enumerate_body(part)[0]
    except ValueError as e:
        raise GateError(f"cannot scan {c.name}: {e}")
    hits = [h for h in hits if h["status"] == "violation"]
    for h in hits:
        print(f"FIX {h['rule_id']}: {squash(text[max(0, h['offset'] - 40):h['offset'] + 40])}")
    if hits:
        return 1
    done[todo[0]] = {"sha": sha(text), "unchanged": unchanged}
    run.state["done"] = done
    run.save()
    print(f"recorded {c.name}" + (f"; next {now[todo[1]].name}" if len(todo) > 1 else "; all chapters done"))
    return 0


def status(run: Run) -> int:
    for n in STAGES:
        left = run.open_findings(n)
        print(f"{n} {STAGES[n]}: " + (f"{len(left)} open" if left else "passed"))
        if left:
            break
    done = run.state.get("done", {})
    print("chapters: " + " ".join(("+" if c.name[:2] in done else "-") + c.name for c in run.work.chapters))
    return 0


def deliver(run: Run) -> int:
    if check(run, 6, False):
        return 1
    n = 1
    while (run.out / ("final" if n == 1 else f"final-{n}")).exists():
        n += 1
    target = run.out / ("final" if n == 1 else f"final-{n}")
    shutil.copytree(run.out / "work", target)
    lines = ["# Revision report", "", f"Text: {target.name}/{run.state['main']}", "", "## Decisions", ""]
    lines += [f"- {r['id']} ({r.get('by')}): {r.get('reason')}" + (f" Author: {r['quote']}" if r.get("quote") else "")
              for r in run.decided().values()] or ["none"]
    lines += [f"- {k} left unchanged: {d['unchanged']}" for k, d in run.state["done"].items() if d["unchanged"]]
    lines += ["", "## Questions for the author", "", (run.out / "questions.md").read_text(encoding="utf-8").strip(), ""]
    (run.out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {target} and {run.out / 'REPORT.md'}")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("init")
    s.add_argument("paper"), s.add_argument("out")
    s.add_argument("--main", default="main.tex")
    s.add_argument("--venue", choices=("conference", "journal"), required=True)
    s.add_argument("--pages", type=float, help="body page limit, checked only at stage 6")
    s = sub.add_parser("check")
    s.add_argument("out"), s.add_argument("stage", type=int, choices=STAGES)
    s.add_argument("--reset", action="store_true", help="after a new restructuring: clear the chapter records")
    s = sub.add_parser("chapter")
    s.add_argument("out"), s.add_argument("name"), s.add_argument("--unchanged", default="", metavar="REASON")
    for name in ("status", "deliver"):
        sub.add_parser(name).add_argument("out")
    a = p.parse_args(argv)
    try:
        if a.cmd == "init":
            return init(a)
        run = Run(Path(a.out).resolve())
        if a.cmd == "check":
            return check(run, a.stage, a.reset)
        if a.cmd == "chapter":
            return chapter(run, a.name, a.unchanged)
        return status(run) if a.cmd == "status" else deliver(run)
    except GateError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
