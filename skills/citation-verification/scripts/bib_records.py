#!/usr/bin/env python3
"""Look up the works a paper cites and write what the source says to references.json.

    bib_records.py MAIN.tex references.json

Entries with a DOI are read from Crossref, arXiv-only entries from the arXiv API, the rest from Crossref by exact title.
Only identifiers and titles are sent. Everything still not found is written as "unverified" with a note: open the page of the work and fill the record in by hand
(key, status "verified", source, title, authors in order, year, venue, doi, urls opened). A record already marked
verified is kept. An entry that names a venue but has only an arXiv id is looked up by title too, because arXiv does not
confirm the venue. The comparison with the .bib is done by writing-anti-ai-loop/scripts/gate.py check OUT 5.
"""
import html
import json
import re
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "writing-anti-ai-loop" / "scripts"))
import gate  # noqa: E402

ARXIV = re.compile(r"(?:arxiv[.:/ ]*(?:org/(?:abs|pdf)/)?|10\.48550/arxiv\.)(\d{4}\.\d{4,5}|[a-z-]+(?:\.[A-Z]{2})?/\d{7})", re.I)
ATOM = {"a": "http://www.w3.org/2005/Atom"}


def get(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "bib-records/1.0"})
    with urllib.request.urlopen(request, timeout=20) as r:
        return r.read()


def arxiv_id(entry: dict) -> str:
    eprint = entry.get("eprint", "")
    if re.fullmatch(r"\d{4}\.\d{4,5}(v\d+)?", eprint):
        return eprint.split("v")[0]
    m = ARXIV.search(" ".join(entry.get(f, "") for f in ("doi", "url", "journal", "note", "howpublished", "eprint")))
    return m[1] if m else ""


def crossref(dois: dict) -> dict:
    """{key: DOI} -> {key: record}, one request per 20 works"""
    out, keys = {}, list(dois)
    for i in range(0, len(keys), 20):
        part, why = keys[i:i + 20], "Crossref has no such DOI"
        query = urllib.parse.urlencode({"rows": 40, "filter": ",".join("doi:" + dois[k] for k in part)})
        try:
            found = {w["DOI"].lower(): w for w in json.loads(get("https://api.crossref.org/works?" + query))["message"]["items"]}
        except (OSError, ValueError, KeyError) as e:
            found, why = {}, f"Crossref lookup failed ({e})"
        for k in part:
            w = found.get(dois[k])
            out[k] = work(k, w) if w else {"key": k, "status": "unverified", "note": f"{why}: {dois[k]}"}
    return out


def work(key: str, w: dict) -> dict:
    title = " ".join(w.get("title") or [])
    if w.get("subtitle") and gate.letters(w["subtitle"][0]) not in gate.letters(title):
        title += ": " + w["subtitle"][0]
    names = [f"{a['family']}, {a.get('given', '')}".rstrip(", ") if a.get("family") else a.get("name", "") for a in w.get("author", [])]
    year = (w.get("issued", {}).get("date-parts") or [[None]])[0][0]
    return {"key": key, "status": "verified", "by": "crossref", "source": "https://doi.org/" + w["DOI"], "title": re.sub(r"<[^>]+>", "", html.unescape(title)),
            "authors": names, "year": year, "venue": html.unescape(" ".join(w.get("container-title") or [])), "doi": w["DOI"]}


def by_title(key: str, entry: dict) -> dict:
    """The Crossref work with exactly this title; a published version and the same authors are preferred."""
    def plain(t):
        return gate.letters(t).replace(" ", "")
    title = gate.untex(entry.get("title", ""))
    query = urllib.parse.urlencode({"query.bibliographic": title + " " + gate.untex(entry.get("author", ""))[:80], "rows": 5})
    try:
        items = json.loads(get("https://api.crossref.org/works?" + query))["message"]["items"]
    except (OSError, ValueError, KeyError) as e:
        return {"key": key, "status": "unverified", "note": f"Crossref title lookup failed ({e})"}
    rows = [(w, work(key, w)) for w in items if w.get("title")]
    rows = [(w, r) for w, r in rows if title and plain(r["title"]) == plain(title)]
    names = re.split(r"\s+and\s+", entry.get("author", ""))
    rows.sort(key=lambda x: (x[0].get("type") == "posted-content", -sum(map(gate.same_person, names, x[1]["authors"])), str(x[1]["year"]) != entry.get("year")))
    if not rows:
        return {"key": key, "status": "unverified", "note": "no DOI or arXiv id, and Crossref has no such title; open the page of the work"}
    return rows[0][1]


def arxiv(ids: dict) -> dict:
    """{key: arXiv id} -> {key: record}, one request per 50 works"""
    out, keys = {}, list(ids)
    for i in range(0, len(keys), 50):
        part = keys[i:i + 50]
        found = {}
        try:
            feed = ET.fromstring(get("https://export.arxiv.org/api/query?max_results=50&id_list=" + ",".join(ids[k] for k in part)))
            for e in feed.findall("a:entry", ATOM):
                number = re.sub(r"v\d+$", "", e.findtext("a:id", "", ATOM).split("/abs/")[-1])
                found[number] = e
            why = "arXiv has no such work"
        except (OSError, ET.ParseError) as e:
            why = f"arXiv lookup failed: {e}"
        for k in part:
            e = found.get(ids[k])
            if e is None:
                out[k] = {"key": k, "status": "unverified", "note": f"{why}: {ids[k]}"}
                continue
            out[k] = {"key": k, "status": "verified", "by": "arxiv", "source": "https://arxiv.org/abs/" + ids[k],
                      "title": gate.squash(e.findtext("a:title", "", ATOM)),
                      "authors": [n.text for n in e.findall("a:author/a:name", ATOM)],
                      "year": int(e.findtext("a:published", "0", ATOM)[:4]), "venue": "arXiv", "doi": "10.48550/arXiv." + ids[k]}
    return out


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    paper, target = gate.Paper(Path(sys.argv[1]).resolve()), Path(sys.argv[2])
    entries = gate.Run.bib(None, paper)
    kept = {r["key"]: r for r in gate.read_json(target, []) if r.get("status") == "verified"}
    todo = {k: entries[k] for k in sorted(paper.cited()) if k in entries and k not in kept}
    dois = {k: gate.doi(e["doi"]) for k, e in todo.items() if e.get("doi") and not ARXIV.search(e["doi"])}
    ids = {k: arxiv_id(e) for k, e in todo.items() if k not in dois and arxiv_id(e)}
    with ThreadPoolExecutor(2) as pool:         # two services, one connection each
        a, b = pool.submit(crossref, dois), pool.submit(arxiv, ids)
        new = {**a.result(), **b.result()}
    stop = time.monotonic() + 50                 # one slow request per title: save and continue on the next run
    for k, e in todo.items():
        venue = e.get("booktitle") or e.get("journal") or e.get("journaltitle") or ""
        preprint = new.get(k, {}).get("by") == "arxiv" and venue and "arxiv" not in venue.lower()
        if new.get(k, {}).get("status") != "verified" or preprint:
            if time.monotonic() > stop:
                new[k] = {"key": k, "status": "unverified", "note": "not looked up yet; run this again"}
                continue
            new[k] = by_title(k, e)
            time.sleep(1)
            if preprint and new[k]["status"] != "verified":
                new[k]["note"] = f"arXiv confirms title and authors; confirm \"{venue}\" on its own page"
    rows = {**kept, **new}
    target.write_text(json.dumps([rows[k] for k in sorted(rows)], indent=1, ensure_ascii=False), encoding="utf-8")
    left = [r for r in rows.values() if r["status"] != "verified"]
    print(f"{len(rows) - len(left)} verified, {len(left)} to do by hand")
    for r in left:
        print(f"  {r['key']}: {r['note']}")
    return 1 if left else 0


if __name__ == "__main__":
    sys.exit(main())
