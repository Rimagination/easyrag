"""Bind each measured value to its literal in the original sentence or table."""
from contextlib import closing
import re

import pypdfium2 as pdfium

from .documents import _quote_rects, table_pdf_rect
from .measurements import (is_measurement, literal, measurement_issue, quote_contains,
                           _label_occurs, _unit_matches)
from .page_evidence import _validate_box
from .source_links import open_exact_pdf


def numeric(row):
    p = row["proof"]
    return bool(p.get("measurement") or p.get("table") or is_measurement(row["value"]))


def _clean(text):
    return re.sub(r"(?<=\w)[\x02\u00ad]\s*(?=\w)","",text)


def _check_box(page, box, expected, native=False):
    if native:
        rect = table_pdf_rect(page, box)
    else:
        _validate_box(box,list(page.get_size()))
        left, top, right, bottom = box
        h = page.get_height()
        rect = left,h-bottom,right,h-top
    with closing(page.get_textpage()) as tp:
        actual = tp.get_text_bounded(*rect)
    if literal(_clean(actual)) != literal(_clean(expected)):
        raise ValueError("原页行列标签或单元格与保存的文字不符")


def _table(paper,row):
    p = row["proof"]
    pg = p["physical_page"]
    if not p.get("row_labels") or not p.get("column_labels") or not p.get("bbox"):
        raise ValueError("表格缺少原页行名、列头或单元格位置，请重读原表")
    labels = [*p["row_labels"],*p["column_labels"]]
    if any(not x.get("text") or not x.get("bbox") for x in labels):
        raise ValueError("行列标题无法定位，请先复核原表")
    order = [pg,*[x.get("physical_page") or pg for x in labels]]
    hits = []
    with open_exact_pdf(paper.index,p) as (path,stream,_), closing(pdfium.PdfDocument(stream)) as pdf:
        for n in dict.fromkeys(order):
            boxes, parts = [], []
            if not 1 <= n <= len(pdf):
                raise ValueError("缺少原表页或续表标题页")
            with closing(pdf[n-1]) as page:
                if n == pg:
                    _check_box(page,p["bbox"],p["quote"],p.get("native_table"))
                    boxes.append(p["bbox"])
                    parts.append(p["quote"])
                for label in labels:
                    if (label.get("physical_page") or pg) == n:
                        _check_box(page,label["bbox"],label["text"],p.get("native_table"))
                        boxes.append(label["bbox"])
                        parts.append(label["text"])
                # Attach a page-local table note only when its association is unambiguous.
                note = ""
                if n == pg:
                    with closing(page.get_textpage()) as tp:
                        full = tp.get_text_range()
                    notes = re.findall(r"(?mi)^(?:notes?\s*[:.]|注[：:])\s*[^\r\n]{4,280}",full)
                    if len(notes)==1 and len(re.findall(r"(?im)^\s*T\s*A\s*B\s*L\s*E\s+\d+",full))<=1:
                        rects = _quote_rects(page,notes[0],"")
                        if rects and page.get_height()-rects[0][3] > p["bbox"][1]:
                            note = notes[0]
                            parts.append(note)
                hits.append({"quote":" | ".join(parts), "physical_page":n,"searched":n!=pg,
                             "uri":path.as_uri()+"#page="+str(n),"boxes":boxes,"table_note":note})
    return hits


def _axis_matches(label, path):
    """A printed group and its subgroup occupy separate, ordered rectangles."""
    parts = [_clean(part.strip()) for part in label.split("›")]
    if len(parts) < 2 or not all(parts):
        return False
    remaining = iter(path)
    return all(any(_label_occurs(part, _clean(p["text"])) for p in remaining) for part in parts)


def measure(paper,row):
    p = row["proof"]
    value = row["value"]
    w = p.get("measurement") or {}
    issue = measurement_issue(row,p,w or None)
    if issue:
        raise ValueError(issue)
    if p.get("table"):
        hits = _table(paper,row)
    else:
        seed = w.get("excerpt") or value
        hit = paper.resolve(seed,p["physical_page"],number=value)
        if not hit or hit["physical_page"]!=p["physical_page"]:
            raise ValueError("无法在原页唯一还原含数值的完整句，请补读并缩小数值证据范围")
        hits = [hit]
    text = _clean(" ".join(h["quote"] for h in hits))
    if not quote_contains(value,text):
        raise ValueError("原句或单元格缺少完整数值")
    if not p.get("table") and not re.search(r"[a-zA-Z]{2,}|[\u3400-\u9fff]{2,}",text):
        raise ValueError("数值缺少指标及组别语境")
    for label, axis in ((w.get("metric_label") or row.get("field"), "column_labels"),
                        (w.get("group_label") or row.get("group"), "row_labels")):
        if label and p.get("table") and "›" in label:
            if not _axis_matches(label, p[axis]):
                raise ValueError("原表的分组或列名与所选单元格不匹配，请核对各级标签。")
        elif label and not _label_occurs(_clean(label),text):
            raise ValueError("原文高亮区域缺少所问指标或组别，请核对原件。")
    if row.get("unit") and not _unit_matches(text,row["unit"]):
        raise ValueError("缺少与数值一致的原始单位")
    return hits

