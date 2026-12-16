"""Cross-passage checks for one cited document. Candidate text is never itself a citation."""
from hashlib import sha256
import re

_STOP = set("with about above each more that this those also these other most which were than their from between within when during only into over after against either where through showed results using changes based across both found before they have species study significant higher lower figure table showed data estimates".split())
_LIMIT = re.compile(r"except|exclud|includ|excluded|unknown|considered|defined|classif|assigned|categor|eligib|inclusion|criterion|criteria|missing|only if|unless|failed|not followed|limitation|adjusted|未知|判定|定义|排除|纳入|限定|剔除|仅在|缺失",re.I)
_DESIGN = re.compile(r"random|manipulat|measur|placed|experiment|sample|observ|protocol|estimated|treatment|monitored|allocated|calculated|control|实验|样本|对照|测量|分配|观测",re.I)
_ALT = re.compile(r"w(?:as|ere) (?:considered|classified|recorded|defined|labelled|designated) .{1,150}?\b(?:or if|or when|unless|except)\b|(?:定义为|判定为).{1,80}(?:或|除外)",re.I)


def _words(s):
    words = (
        re.findall(r"[a-z]{4,}|\d{2,}", s.lower()) + re.findall(r"(?=([\u3400-\u9fff]{2}))", s))
    return {w.rstrip("s") for w in words if w not in _STOP}


def context_options(paper, row, limit=3):
    proof = row["proof"]
    witness = proof.get("measurement") or {}
    seed = witness.get("excerpt") or row["value"]
    query = _words(" ".join((seed, row.get("field",""), witness.get("metric_label",""), witness.get("group_label",""))))
    if witness:
        query = {w for w in query if not w.isdigit()}
    if not query:
        return []
    page = proof["physical_page"]
    strip = lambda s: re.sub(r"[\s\W_]+", "", s.lower())
    key = strip(seed)
    scored = []
    for n, chunk in paper.chunks:
        normalized = " ".join(chunk.replace("\x02","").replace("\xad","").split())
        if re.match(r"^(references|bibliography|参考文献)\s",normalized,re.I):
            break
        if not normalized:
            continue
        # Keep contextual sentence boundaries and avoid returning the original hit.
        for part in re.split(r"(?<=[。！？])|(?<=[!?\.])\s+(?=[A-Z])", normalized):
            if len(part)<28 or (key and key in strip(part)) or len(re.findall(r"\b\d+\.\d+\b",part)) > 8:
                continue
            overlap = _words(part) & query
            if not overlap or (len(query)>3 and len(overlap)<2 and not any(w.isdigit() for w in overlap)):
                continue
            alt = bool(_ALT.search(part))
            score = (3*len(overlap) + 6*alt + 3*bool(_LIMIT.search(part)) + 2*bool(_DESIGN.search(part))
                     + 6*any(w.isdigit() for w in overlap) + 5*bool(re.search(r"assigned|sample size|confir|allocated|selected|identified|classified",part,re.I)) * any(w.isdigit() for w in overlap) + (n==page) - 2*(n==1 and page!=1))
            if re.search(r"\b(?:doi\.org|https?://|10\.\d{4,}/)",part):
                continue
            if n==page and strip(part) in key:
                continue
            scored.append((score,n,part[:620],alt))
    results = []
    for _,n,text,alt in sorted(scored, key=lambda z:-z[0]):
        if any(strip(text) in strip(q["text"]) or strip(q["text"]) in strip(text) for q in results):
            continue
        ref = sha256(f"{n} {text}".encode()).hexdigest()[:12]
        results.append({"id":ref, "page":n, "text":text, "alternative_definition":alt})
        if len(results)==limit:
            break
    return results


def verify_context(options, ref, selected, point):
    if not options:
        return None, []
    candidate = next((c for c in options if c["id"]==ref),None)
    if ref == "unrelated" and not any(c["alternative_definition"] for c in options):
        return {"id":ref, "examined":[c["id"] for c in options]}, []
    if not candidate:
        return None, ["请对照同篇其他段落，填写本行 context_id，并在 reason 中说明对结论的影响"]
    flags = []
    if re.search(r"定义|判为|视为|记为|算作|计入|归入|considered|classified|defined",point,re.I):
        if any(c["alternative_definition"] for c in options) and not _ALT.search(" ".join(selected)):
            flags.append("候选段落另有判据，请核实并标出完整定义或收窄表述")
    return candidate, flags

