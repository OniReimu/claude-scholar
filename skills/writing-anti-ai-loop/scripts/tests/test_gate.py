"""gate.py: one paper that passes every stage, then one break per check."""
import json
import os
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gate  # noqa: E402

FILL = " ".join(["The operator reads the shared record and acts on what it says before the next request arrives."] * 3)
INTRO = r"""\section{Introduction}
\noindent\textbf{Research gaps.} %s

\noindent\textbf{Contributions.} The paper makes the following contributions to the operation of shared records in practice, and each one answers a gap named above, in the same order as the gaps appear there.
\begin{itemize}
\item We design a record that every operator can read.
\item \textbf{We} measure the record on a deployed service.
\end{itemize}
%s The record cuts the delay to 12 ms on the deployed service.

\noindent\textbf{Paper Organization.} %s
""" % (FILL, FILL, FILL)
PAPER = r"""\documentclass{article}
\begin{document}
\begin{abstract}
We present a shared record for operators.
\end{abstract}
""" + INTRO + r"""
\section{Design}
A shared record is a list that every operator can read, where $y=x+1$ holds. """ + FILL + r""" Table~\ref{tab:notation} lists the symbols~\citep[see][]{doe2020}.
\begin{algorithm}
\caption{Update}
\end{algorithm}
\section{Discussion}
""" + FILL + r""" The record was tested with one operator group.
\bibliography{refs}
\appendix
\section{Symbols}
\begin{table}
\caption{List of notation}\label{tab:notation}
\end{table}
More text.
\end{document}
"""
BIB = r"""@inproceedings{doe2020, title={Shared {R}ecords}, author={Doe, Jane and M{\"u}ller, Karl}, year={2020},
 booktitle={Proceedings of the ACM Conference on Records}, doi={10.1/abc}}
"""
RECORD = {"key": "doe2020", "status": "verified", "source": "https://doi.org/10.1/abc", "title": "Shared records",
          "authors": ["Jane Doe", "Karl Müller"], "year": 2020, "venue": "ACM Conference on Records", "doi": "10.1/ABC"}


def dump(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


@pytest.fixture(autouse=True)
def no_lint(monkeypatch):
    real = gate.subprocess.run
    monkeypatch.setattr(gate.subprocess, "run", lambda *a, **k: gate.subprocess.CompletedProcess(a, 0, "Rules checked: 0", ""))
    return real


def make(tmp_path, venue="journal", text=PAPER, pages=()):
    src, out = tmp_path / "paper", tmp_path / "out"
    src.mkdir()
    (src / "main.tex").write_text(text, encoding="utf-8")
    (src / "refs.bib").write_text(BIB, encoding="utf-8")
    assert gate.main(["init", str(src), str(out), "--venue", venue, *pages]) == 0
    return out


def fill(out):
    """Every artifact of a clean run except the chapter records."""
    titles = "abstract introduction design discussion symbols"
    (out / "reader-ledger.md").write_text(titles)
    (out / "reader-ledger-final.md").write_text(titles)
    (out / "questions.md").write_text("none")
    (out / "architecture-review").mkdir()
    for f in ("spine", "paragraph-audit", "relocation-map"):
        (out / "architecture-review" / f"{f}.md").write_text("x")
    dump(out / "definitions.json", [{"name": "relay", "defined_by": "A shared record is a list"}])
    dump(out / "scan.json", {"read": ["00", "01", "02", "03", "04"], "items": []})
    dump(out / "references.json", [RECORD])
    (out / "build").mkdir()
    (out / "build" / "main.log").write_text("Output written on main.pdf (9 pages)")
    os.utime(out / "build" / "main.log", (time.time() + 60,) * 2)


def edit(out, old, new, file="main.tex"):
    p = out / "work" / file
    s = p.read_text(encoding="utf-8")
    assert old in s
    p.write_text(s.replace(old, new), encoding="utf-8")


def ids(out, stage):
    return {f.id.split(":")[0]: f for _, f in gate.Run(out).open_findings(stage)}


def record_all(out):
    assert gate.main(["check", str(out), "2"]) == 0
    for c in gate.Run(out).work.chapters:
        assert gate.main(["chapter", str(out), c.name, "--unchanged", "already clear"]) == 0


def ready(tmp_path, **k):
    out = make(tmp_path, **k)
    fill(out)
    record_all(out)
    return out


def test_clean_paper_is_delivered(tmp_path):
    out = ready(tmp_path)
    assert gate.main(["check", str(out), "6"]) == 0
    assert gate.main(["deliver", str(out)]) == 0
    assert (out / "final" / "main.tex").is_file() and "already clear" in (out / "REPORT.md").read_text()


def test_nothing_is_delivered_before_the_last_stage(tmp_path):
    out = make(tmp_path)
    fill(out)
    assert gate.main(["deliver", str(out)]) == 1
    assert not (out / "final").exists()


def test_reader_goes_first(tmp_path):
    out = make(tmp_path)
    assert "file" in ids(out, 1)
    fill(out)
    edit(out, "More text", "Other text")
    assert "edited-early" in ids(out, 1)


def test_original_is_protected(tmp_path):
    out = make(tmp_path)
    (out / "orig" / "main.tex").write_text(PAPER.replace("More", "Less"))
    assert gate.main(["check", str(out), "1"]) == 2


@pytest.mark.parametrize("old,new,check", [
    (r"\noindent\textbf{Research gaps.}", "", "intro-label"),
    (r"\item We design", r"\item A design of", "contribution-we"),
    (FILL + " The record cuts the delay to 12 ms on the deployed service.", "", "results-paragraph"),
    (r"\begin{algorithm}", r"\begin{figure}", "algorithm"),
    ("\\appendix\n", "", "notation"),
    (r"Table~\ref{tab:notation} lists", "It lists", "notation"),
    ("More text.", FILL * 5, "long-paragraph"),
    ("The record was tested with one operator group.", "\n\nIt was tested once.", "short-paragraph"),
])
def test_structure_breaks(tmp_path, old, new, check):
    out = make(tmp_path)
    fill(out)
    assert gate.main(["check", str(out), "2"]) == 0
    edit(out, old, new)
    assert check in ids(out, 2)


def test_conference_needs_no_notation_table(tmp_path):
    out = make(tmp_path, venue="conference", text=PAPER.replace(r"\label{tab:notation}", "").replace(r"Table~\ref{tab:notation} lists", "It lists"))
    fill(out)
    assert not ids(out, 2)


def test_terms(tmp_path):
    out = make(tmp_path)
    fill(out)
    dump(out / "definitions.json", [{"name": "record", "defined_by": "A shared record is a list", "not": ["operator group"]}])
    found = ids(out, 2)
    assert "used-before-defined" in found and "second-name" in found
    dump(out / "definitions.json", [{"name": "record", "defined_by": "never written"}])
    assert "definition-quote" in ids(out, 2)


def test_abbreviation_before_expansion(tmp_path):
    out = make(tmp_path, text=PAPER.replace("one operator group", "one SRG, a shared record group (SRG)"))
    fill(out)
    assert "abbreviation" in ids(out, 2)


def test_chapters_are_serial(tmp_path, capsys):
    out = make(tmp_path)
    fill(out)
    assert gate.main(["chapter", str(out), "00"]) == 2          # stage 2 not passed
    assert gate.main(["check", str(out), "2"]) == 0
    assert gate.main(["chapter", str(out), "01"]) == 2          # out of order
    assert gate.main(["chapter", str(out), "00"]) == 2          # unchanged, no reason
    edit(out, "More text", "Other text")
    assert gate.main(["chapter", str(out), "00", "--unchanged", "fine"]) == 2
    assert "04-symbols" in capsys.readouterr().err              # a later chapter was edited ahead
    assert "chapter" in ids(out, 3)


def test_chapter_with_banned_punctuation_is_refused(tmp_path):
    out = make(tmp_path)
    fill(out)
    assert gate.main(["check", str(out), "2"]) == 0
    edit(out, "a shared record for operators", "a record; it is shared")
    assert gate.main(["chapter", str(out), "00"]) == 1


@pytest.mark.parametrize("old,new,check,kind", [
    ("12 ms", "11 ms", "number-new", "DECIDE"),
    ("12 ms", "a few ms", "number-gone", "DECIDE"),
    ("$y=x+1$", "it", "formula-gone", "DECIDE"),
    (r"\citep[see][]{doe2020}", r"\citep[see][]{roe2021}", "citation-new", "AUTHOR"),
    (r"\ref{tab:notation}", r"\ref{tab:notation} and \ref{sec:none}", "reference", "FIX"),
])
def test_facts_are_kept(tmp_path, old, new, check, kind):
    out = ready(tmp_path)
    edit(out, old, new)
    assert ids(out, 3)[check].kind == kind


def test_decisions(tmp_path):
    out = ready(tmp_path)
    edit(out, "12 ms", "a few ms")
    f = ids(out, 3)["number-gone"]
    dump(out / "decisions.json", [{"id": f.id, "by": "agent", "reason": ""}])
    assert "number-gone" in ids(out, 3)
    dump(out / "decisions.json", [{"id": f.id, "by": "agent", "reason": "kept in Table 2"}])
    assert "number-gone" not in ids(out, 3)


def test_author_items_need_the_author(tmp_path):
    out = make(tmp_path, text=PAPER.replace(r"\begin{algorithm}", r"\begin{figure}").replace(r"\end{algorithm}", r"\end{figure}"))
    fill(out)
    f = ids(out, 2)["algorithm"]
    for row, passed in (({"by": "agent", "reason": "empirical"}, False), ({"by": "author", "reason": "empirical"}, False),
                        ({"by": "author", "reason": "empirical", "quote": "no pseudocode here"}, True)):
        dump(out / "decisions.json", [{"id": f.id, **row}])
        assert ("algorithm" not in ids(out, 2)) == passed


LIMIT = "The record was tested with one operator group."


@pytest.mark.parametrize("item,ok", [
    ({"action": "keep", "support": {"type": "paper", "value": "deployed service"}}, True),
    ({"action": "keep", "support": {"type": "cite", "value": "doe2020"}}, True),
    ({"action": "keep", "support": {"type": "question", "value": "which deployment has one group?"}}, True),
    ({"action": "keep", "support": {"type": "paper", "value": "a hospital in Oslo"}}, False),
    ({"action": "keep", "support": {"type": "cite", "value": "made-up"}}, False),
    ({"action": "keep"}, False),
    ({"action": "delete"}, False),
])
def test_limitations(tmp_path, item, ok):
    out = ready(tmp_path)
    dump(out / "scan.json", {"read": ["00", "01", "02", "03", "04"], "items": [{"quote": LIMIT, "kind": "limitation", "reason": "r", **item}]})
    assert (not ids(out, 4)) == ok


def test_scan_moves_and_coverage(tmp_path):
    out = ready(tmp_path)
    early = "The record cuts the delay to 12 ms on the deployed service."
    dump(out / "scan.json", {"read": ["00", "01"], "items": [{"quote": early, "action": "move", "now": early, "reason": "r"}]})
    assert {"scan-read", "scan-item"} <= set(ids(out, 4))


@pytest.mark.parametrize("change,check", [
    ({"authors": ["Karl Müller", "Jane Doe"]}, "ref-authors"),
    ({"authors": ["Jane Doe"]}, "ref-authors"),
    ({"authors": ["Mary Doe", "Karl Müller"]}, "ref-authors"),
    ({"title": "Shared ledgers"}, "ref-title"),
    ({"year": 2021}, "ref-year"),
    ({"venue": "Journal of Botany"}, "ref-venue"),
    ({"doi": "10.1/xyz"}, "ref-doi"),
    ({"source": "https://scholar.google.com/scholar?q=shared"}, "ref-source"),
    ({"status": "unverified"}, "ref-unverified"),
])
def test_references(tmp_path, change, check):
    out = ready(tmp_path)
    assert not ids(out, 5)
    dump(out / "references.json", [{**RECORD, **change}])
    assert check in ids(out, 5)
    dump(out / "references.json", [])
    assert "ref-record" in ids(out, 5)


def test_bib_that_cuts_the_authors_or_has_an_unopened_url(tmp_path):
    out = ready(tmp_path)
    edit(out, r"Doe, Jane and M{\"u}ller, Karl", "Doe, Jane and others", "refs.bib")
    edit(out, "doi={10.1/abc}", "doi={10.1/abc}, url={https://example.org/x}", "refs.bib")
    assert {"ref-authors", "ref-url"} <= set(ids(out, 5))


def test_names():
    for a, b in ((r"{\O}degaard, Martin", "Martin Ødegaard"), (r"van der Maaten, Laurens", "Laurens van der Maaten"),
                 (r"Garc{\'\i}a, Ana", "Ana García"), (r"Erd{\H{o}}s, Paul", "Paul Erdős"), ("{OpenAI}", "OpenAI"),
                 (r"Stra{\ss}er, Bo", "Bo Straßer"), (r"{\L}ukasz Kaiser", "Łukasz Kaiser"), (r"\v{C}ech, E.", "Eduard Čech"),
                 ("De Domenico, Antonio", "Domenico, Antonio De"), ("Clemm, A.", "Alexander Clemm"),
                 ("Granville, L. Z.", "Z. Granville, L."), ("Cheng, Ray-Guang", "Ray Guang Cheng")):
        assert gate.same_person(a, b), a
    for a, b in (("Doe, Jane", "Doe, Mary"), ("Doe, Jane", "Jane, Doe"), ("Doe, J.", "Roe, J."), ("Wang, Wei", "Wang, Li"), ("Smith, John", "Smith-Jones, John"), ("Smith, John", "John Smith-Jones")):
        assert not gate.same_person(a, b), a


def test_edits_after_the_scan_and_the_last_reading_reopen_them(tmp_path):
    out = ready(tmp_path)
    assert not ids(out, 6)
    later = time.time() + 30
    os.utime(out / "work" / "main.tex", (later, later))
    assert "stale" in ids(out, 4)
    os.utime(out / "scan.json", (later, later))
    assert not ids(out, 4) and "stale" in ids(out, 6)


def test_capital_citation_commands_are_checked(tmp_path):
    out = make(tmp_path, text=PAPER.replace(r"\citep[see][]{doe2020}", r"\citep{doe2020}\Citet{roe2021}"))
    assert gate.Run(out).work.cited() == {"doe2020", "roe2021"}


def test_multicites_and_plain_groups(tmp_path):
    out = make(tmp_path, text=PAPER.replace(r"\citep[see][]{doe2020}", r"\parencites[see][]{a}[p. 3]{b,c} \cite{d}{not a key}"))
    assert gate.Run(out).work.cited() == {"a", "b", "c", "d"}


def test_bib_entry_in_parentheses():
    e = gate.parse_bib("@article(a, title={A (b)}, author={Doe, Jane}, year=2020)\n@article{b, title={B}, year=2021}")
    assert e == {"a": {"title": "A (b)", "author": "Doe, Jane", "year": "2020"}, "b": {"title": "B", "year": "2021"}}


def test_bib_strings_and_concatenation():
    e = gate.parse_bib('@string{pc = "Proc. "}\n@article{k, title={Shared } # {records}, journal=pc # "of Records", author={Doe, Jane}, year=2020}')["k"]
    assert e == {"title": "Shared records", "journal": "Proc. of Records", "author": "Doe, Jane", "year": "2020"}


def test_abstract_inside_frontmatter(tmp_path):
    out = make(tmp_path, text=PAPER.replace(r"\begin{abstract}", "\\begin{frontmatter}\n\\begin{abstract}").replace(r"\end{abstract}", "\\end{abstract}\n\\end{frontmatter}"))
    fill(out)
    record_all(out)
    assert not ids(out, 6)


def test_without_a_discussion_the_chapter_before_the_conclusion_takes_limits(tmp_path):
    text = PAPER.replace(r"\section{Discussion}", r"\section{Results}").replace(r"\bibliography{refs}", "\\section{Conclusion}\n" + FILL + "\n\\bibliography{refs}")
    out = make(tmp_path, text=text)
    fill(out)
    for f in ("reader-ledger.md", "reader-ledger-final.md"):
        (out / f).write_text("abstract introduction design results conclusion symbols")
    record_all(out)
    dump(out / "scan.json", {"read": ["00", "01", "02", "03", "04", "05"], "items": [{"quote": "old words", "now": LIMIT, "action": "move", "reason": "r"}]})
    assert not ids(out, 4)


def test_failed_build(tmp_path):
    out = ready(tmp_path)
    (out / "build" / "main.log").write_text("! Undefined control sequence.\nOutput written on main.pdf (9 pages)")
    os.utime(out / "build" / "main.log", (time.time() + 60,) * 2)
    assert "build" in ids(out, 6)


def test_math_in_titles():
    assert gate.letters(r"$\ell$-Diversity: Beyond $k$-{A}nonymity") == gate.letters("l-Diversity: Beyond k-Anonymity")


def test_venues():
    assert gate.same_venue("IEEE Trans. Knowl. Data Eng.", "IEEE Transactions on Knowledge and Data Engineering")
    assert gate.same_venue("ICML", "International Conference on Machine Learning")
    assert gate.same_venue("IEEE CCNC", "2025 IEEE 22nd Consumer Communications & Networking Conference (CCNC)")
    assert gate.same_venue("ACM Transactions on Records (TOR)", "ACM Transactions on Records")
    for a, b in (("Journal of Botany", "ACM Conference on Records"), ("Nature", "Nature Communications"), ("Science", "Science Advances")):
        assert not gate.same_venue(a, b)


def test_final_build_and_pages(tmp_path):
    out = ready(tmp_path, pages=("--pages", "9"))
    assert "pages" in ids(out, 6)
    dump(out / "final.json", {"body_pages": 10})
    assert ids(out, 6)["pages"].kind == "AUTHOR"
    dump(out / "final.json", {"body_pages": 9})
    assert not ids(out, 6)
    os.utime(out / "build" / "main.log", (1, 1))
    assert "build" in ids(out, 6)


def test_lint_findings_reach_the_gate(tmp_path, monkeypatch, no_lint):
    out = ready(tmp_path)
    monkeypatch.setattr(gate.subprocess, "run", no_lint)
    edit(out, "A shared record is a list", "Unfortunately, a shared record is a list")
    dump(out / "definitions.json", [{"name": "relay", "defined_by": "a shared record is a list"}])
    assert "PROSE.SELF_UNDERMINING" in ids(out, 4)
