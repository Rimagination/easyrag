"""Import reference-manager exports and resolve explicitly local PDF attachments."""

from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit
from urllib.request import url2pathname

from defusedxml.common import DefusedXmlException
from defusedxml import ElementTree as XML

REFERENCE_SUFFIXES = {".ris", ".xml", ".bib", ".bibtex", ".json", ".nbib", ".enw", ".txt"}


def _read_export(path: Path) -> str:
    data = path.read_bytes()
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("gb18030")


def tagged_text_type(path: Path) -> str | None:
    with path.open("rb") as stream:
        raw = stream.read(2048)
    encoding = "utf-16" if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
    first = raw.decode(encoding, errors="replace").lstrip()
    if re.match(r"TY\s+-", first):
        return ".ris"
    if first.startswith("%0 "):
        return ".enw"
    if re.match(r"PMID\s*-", first):
        return ".nbib"
    return None


def _tagged(path: Path, pattern: str, end: str | None, start: str, mapping=None):
    fields = defaultdict(list)
    tag = None
    for line in _read_export(path).splitlines():
        if end is None and not line.strip():
            if fields:
                yield fields
            fields = defaultdict(list)
            tag = None
            continue
        if match := re.match(pattern, line):
            tag, text = match.groups()
            if tag == start and fields:
                yield fields
                fields = defaultdict(list)
            if tag == end:
                if fields:
                    yield fields
                fields = defaultdict(list)
                tag = None
            else:
                if mapping is not None:
                    tag = mapping.get(tag)
                if not tag:
                    continue
                fields[tag].append(text.strip())
        elif tag and line.strip():
            fields[tag][-1] += " " + line.strip()
    if fields:
        yield fields


def _xml(path: Path):
    try:
        root = XML.parse(path).getroot()
    except (XML.ParseError, DefusedXmlException) as error:
        raise ValueError(f"Unreadable EndNote XML export: {error}") from error
    if root.tag == "CitaviExchangeData":
        yield from _citavi(root)
        return
    if root.tag not in {"xml", "records", "record"}:
        raise ValueError("Expected an EndNote or Citavi XML bibliography")
    for record in root.iter("record"):
        def content(selector):
            return ["".join(element.itertext()).strip() for element in record.findall(selector)]

        yield {
            "TI": content("./titles/title"), "DO": content("./electronic-resource-num"),
            "AB": content("./abstract"), "PY": content("./dates/year"), "N1": content("./notes"),
            "L1": content("./urls/pdf-urls/url") + content("./urls/file-urls/url"),
            "UR": content("./urls/related-urls/url"),
            "AU": content("./contributors/authors/author"),
        }


def _citavi(root):
    people = {p.get("id"): " ".join(filter(None, (p.findtext("FirstName"), p.findtext("LastName"))))
              for p in root.findall("./Persons/Person")}
    authors = {}
    for entry in root.findall("./ReferenceAuthors/OnetoN"):
        reference, *person_ids = (entry.text or "").split(";")
        authors[reference] = [people[key] for key in person_ids if key in people]

    notes = defaultdict(list)
    for entry in root.findall(".//KnowledgeItems/KnowledgeItem"):
        text = "\n".join(value for tag in ("CoreStatement", "Text", "PageRange")
                         if (value := entry.findtext(tag)))
        if text:
            notes[entry.findtext("ReferenceID")].append(text)

    locations = defaultdict(list)
    for item in root.findall(".//Locations/Location"):
        address = (item.findtext("Address") or "").strip()
        if address.startswith("{"):
            entry = json.loads(address)
            address = entry.get("UriString") or ""
        if address and not address.startswith(("http://", "https://")):
            locations[item.findtext("ReferenceID")].append(address)

    for entry in root.findall("./References/Reference"):
        key = entry.get("id")
        title = ": ".join(value for tag in ("Title", "Subtitle") if (value := entry.findtext(tag)))
        yield {
            "TI": [title], "DO": [entry.findtext("DOI") or ""],
            "PY": [entry.findtext("DateForSorting") or entry.findtext("Year") or ""],
            "AU": authors.get(key, []), "AB": [entry.findtext("Abstract") or ""],
            "N1": [entry.findtext("Notes") or "", *notes[key]], "L1": locations[key],
            "UR": [entry.findtext("OnlineAddress") or ""], "PMID": [entry.findtext("PubMedID") or ""],
        }


def _bibtex(path: Path):
    import bibtexparser
    from bibtexparser.bparser import BibTexParser
    from bibtexparser.customization import convert_to_unicode

    parser = BibTexParser(common_strings=True)
    parser.ignore_nonstandard_types = False
    data = bibtexparser.loads(_read_export(path), parser=parser)
    for entry in data.entries:
        files = _bibtex_files(entry.get("file", ""))
        entry = convert_to_unicode(entry)
        yield {
            "TI": [entry.get("title", "")], "DO": [entry.get("doi", "")],
            "PY": [entry.get("year", "") or entry.get("date", "")],
            "AU": re.split(r"\s+and\s+", entry["author"]) if entry.get("author") else [],
            "AB": [entry.get("abstract", "")], "N1": [entry.get("note", "")],
            "L1": files, "UR": [entry.get("url", "")],
        }


def _bibtex_files(value: str):
    # JabRef serializes description:path:type. Also accept the bare path from other exporters.
    for raw in re.split(r"(?<!\\);", value):
        raw = raw.strip()
        if not raw:
            continue
        if match := re.fullmatch(r"([^:]*):(.*):(pdf|application/pdf)", raw, re.I):
            raw = match[2]
        yield raw.replace(r"\:", ":").replace(r"\;", ";")


def _csl(path: Path):
    data = json.loads(_read_export(path))
    if isinstance(data, dict):
        data = data.get("items") if "items" in data else [data]
    if not isinstance(data, list) or any(
        not isinstance(item, dict) or not isinstance(item.get("type"), str)
        or not isinstance(item.get("title"), str) for item in data
    ):
        raise ValueError("Expected CSL JSON citation records with type and title")
    for item in data:
        issued = item.get("issued") or {}
        dates = issued.get("date-parts", []) if isinstance(issued, dict) else []
        year = dates[0][0] if isinstance(dates, list) and dates and isinstance(dates[0], list) and dates[0] else ""
        authors = [" ".join(part for part in (author.get("given", ""), author.get("family", "")) if part)
                   or author.get("literal", "") for author in (item.get("author") or [])
                   if isinstance(author, dict)]
        yield {
            "TI": [item["title"]], "DO": [item.get("DOI") or ""], "PY": [str(year)], "AU": authors,
            "AB": [item.get("abstract") or ""], "N1": [item.get("note") or ""],
            "UR": [item.get("URL") or ""], "PMID": [str(item.get("PMID") or "")],
        }


def bibliography_entries(path: Path):
    suffix = path.suffix.lower()
    if suffix == ".txt":
        suffix = tagged_text_type(path)
    if suffix == ".ris":
        yield from _tagged(path, r"^([A-Z0-9]{2})\s+-\s?(.*)$", "ER", "TY")
    elif suffix == ".enw":
        yield from _tagged(path, r"^%([A-Za-z0-9>@])\s+(.*)$", None, "0", {
            "T": "TI", "A": "AU", "D": "PY", "X": "AB", "R": "DO", "Z": "N1",
            "U": "UR", ">": "L1",
        })
    elif suffix == ".nbib":
        yield from _tagged(path, r"^([A-Z0-9]{2,4})\s*-\s?(.*)$", None, "PMID", {
            "TI": "TI", "FAU": "AU", "DP": "PY", "AB": "AB", "AID": "AID", "LID": "AID",
            "PMID": "PMID",
        })
    elif suffix in {".bib", ".bibtex"}:
        yield from _bibtex(path)
    elif suffix == ".json":
        yield from _csl(path)
    elif suffix in {".xml", ".ctv", ".ctv5", ".ctv6", ".ctv7"}:
        yield from _xml(path)
    else:
        raise ValueError("Use RIS, EndNote or Citavi XML, EndNote Tagged, BibTeX, CSL JSON or PubMed NBIB")


def _pdf(raw: str, root: Path) -> Path | None:
    if raw.startswith("internal-pdf://"):
        value = unquote(raw.removeprefix("internal-pdf://"))
    elif raw.casefold().startswith("file:"):
        parsed = urlsplit(raw)
        if parsed.netloc not in {"", "localhost"}:
            return None
        value = url2pathname(parsed.path)
    elif "://" in raw:
        return None
    else:
        value = raw
    from .sources import attachment_under

    path = attachment_under(root, value)
    if path is None or path.suffix.lower() != ".pdf" or not path.is_file():
        return None
    return path


def references(path: Path, linked_base: str | None = None, *, restrict_base=False):
    """Yield title, metadata, text fields and locally resolved attachments."""
    from .sources import attachment_under, local_path

    root = local_path(Path(linked_base)) if linked_base else path.parent
    endnote_roots = [p for name in ("PDF", path.stem + ".Data/PDF")
                     if not restrict_base and (p := attachment_under(root, name)) and p.is_dir()]
    for i, fields in enumerate(bibliography_entries(path), 1):
        def first(*keys):
            return next((value for key in keys for value in fields.get(key, []) if value), "")

        title = first("TI", "T1", "CT")
        if not title:
            continue
        doi = first("DO") or next((value.removesuffix(" [doi]") for value in fields.get("AID", [])
                                  if value.endswith(" [doi]")), "")
        metadata = {"DOI": doi, "date": first("PY", "Y1"), "authors": fields.get("AU", []),
                    "export_record": i, "export_path": str(path)}
        if pmid := first("PMID"):
            metadata["PMID"] = pmid
        if url := first("UR"):
            metadata["url"] = url
        key = hashlib.sha256(f"{i}\0{doi}\0{title}".encode()).hexdigest()[:24]
        raw_links = [*fields.get("L1", []), *(value for value in fields.get("L2", [])
                                               if value.lower().endswith(".pdf") or value.startswith("file:"))]
        attachments = []
        for value in raw_links:
            if not value:
                continue
            found = None if restrict_base and not linked_base else _pdf(value, root)
            if found is None and value.startswith("internal-pdf://"):
                matches = {candidate for folder in endnote_roots if (candidate := _pdf(value, folder)) is not None}
                if len(matches) == 1:
                    found = matches.pop()
            attachments.append(found)
        if None in attachments:
            metadata["attachment_unavailable"] = True
        choices = list(dict.fromkeys(path for path in attachments if path is not None))
        yield key, title, metadata, first("AB", "N2"), fields.get("N1", []), choices
