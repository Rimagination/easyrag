"""Independent checks on the final wording, even if the agent omitted a required term.

Search hints come from the same paper. Only original PDF witnesses can discharge a
requirement. Neither a candidate nor a p-value alone decides scientific meaning.
"""
from dataclasses import dataclass
import re

from .support_context import _words


def _clean(s):
    return " ".join(re.sub(r"(?<=\w)(?:[\xad\x02]\s*|[-‐]\s*\r?\n\s*)(?=\w)", "", s).split())


@dataclass(frozen=True)
class Check:
    code: str
    issue: str
    wording: str
    proof: str
    search: str = ""


_COMPARE = (r"显著(?:高|低|增加|减少|相关|上升|下降|差异)|差异显著|"
            r"\bsignificant(?:ly)?\b|\bdiffer(?:ed|ent)\b|(?:higher|lower|greater|more|less) than")
_NULL = (r"无显著|不显著|未达显著|未检出.{0,15}差异|"
         r"\b(?:not (?:statistically )?significant\w*|no (?:significant )?difference|did not differ|did not detect a difference)\b")
_TEST = r"(?:\bp\s*[<=>≤≥]\s*(?:\d*\.)?\d+|\bsignificant(?:ly)?\b|差异显著|" + _NULL + ")"
_TIME_SERIES = (r"(?:\d+(?:\.\d+)?\s*[,、，]\s*){2,}(?:(?:and|和|及)\s*)?\d+(?:\.\d+)?\s*"
                r"(?:min(?:ute)?s?\b|hours?\b|h\b|days?\b|s\b|秒|分钟|小时|天)|"
                r"(?:at|every)\s+\d+\s+(?:fixed |different )?time points|在.{1,8}个时间点")
_COUNT = r"(?:counted|counts?\b|included|sampled|selected|enrolled|eligible|analysed|analyzed|统计|计数|计入|纳入|入组|抽样)"
_BEHAVIOR = r"observed|recorded|filmed|tracked|monitored|行为|记录|观察|跟踪"
_EXPOSURE = r"treatments?|expos\w+|harden\w*|acclim\w*|pretreat\w*|处理|暴露|驯化"
_SHORT = r"short[ -]?(?:term|duration)|brief(?:ly)?|短时|短期|短暂"
_RATE = r"(?:as (?:a|the) (?:percentage|fraction|proportion) of|divided by|in relation to|relative to|out of|分母|除以|占.{2,24}的比例)"
_RULES = (
    Check("duration", "短时处理缺少原文时长或短时限定",
          r"(?:短时|短期|短暂|brief|short.term).{0,18}(?:预处理|处理|暴露|驯化|treatment|exposure|hardening)",
          rf"(?:{_SHORT}).{{0,45}}(?:{_EXPOSURE})|(?:{_EXPOSURE}).{{0,85}}(?:{_SHORT}|\d+\s*(?:min(?:utes?)?\b|hours?\b|h\b|秒|分钟|小时))",
          rf"(?:{_SHORT}).{{0,45}}(?:{_EXPOSURE})"),
    Check("distance", "缺距离的极值定义，不能用一般行程代替",
          r"(?:最远|最大|最短|最小).{0,5}距离|距离.{0,5}(?:最大|最小)值|(?:maximum|minimum|farthest|furthest) (?:travel )?distance",
          r"(?:maxim(?:um|al)|furth(?:er|est)|farthest|longest|最远|最大).{0,18}(?:distanc|离开|距离)|距离.{0,6}最大值|distance.{0,16}maximum"),
    Check("analysis_set", "缺少实际进入分析的样本限定，请区分招募、监测和有效样本",
          r"(?:在|按|以)(?:纳入分析|实际分析|有效|完成随访|有明确结局)(?:的)?(?:样本|病例|个体|受试者)|"
          r"among (?:the )?(?:analysed|analyzed|eligible|evaluable|complete.case) (?:subjects|patients|samples)",
          r"(?:included in|entered|available for).{0,20}analys|"
          r"(?:evaluable|eligible|analysed|analyzed|assigned (?:fates?|outcomes?)|completed follow.up|"
          r"纳入分析|实际分析|有效样本|完成随访|明确结局)"),
    Check("time_share", "缺时间占比的分母或计算定义",
          r"时间(?:的)?占比|(?:活动|停留|觅食|暴露|睡眠)时间(?:的)?比例|(?:percentage|proportion|fraction) of (?:available |activity )?time",
          rf"(?:{_RATE}).{{0,125}}(?:time|hours?|duration|时间|时长)|(?:time|duration|时间|时长).{{0,90}}(?:{_RATE})",
          rf"(?:defined|calculated|estimated|计算|定义).{{0,120}}(?:{_RATE})"),
)
_CONTINUOUS = r"(?:持续|连续|不间断|实时)(?:地)?(?:记录|采集|测量|监测)|continuously (?:recorded|monitored|measured)|continuous (?:recording|measurement|monitoring)"
_SIMILAR = r"相近|近似相等|没有差别|无差别|没有差异|无差异|完全相同|\b(?:similar|equivalent|identical|indistinguishable)\b"
_ABSOLUTE_NULL = r"(?<!显著)(?:没有差异|无差异|完全相同|没有差别|无差别)|\b(?:identical|equivalent|no difference)\b"


def _has(pattern, s):
    return bool(re.search(pattern, s, re.I))


def _sex_checks(point):
    for name, zh, en in (("male", "雄|男性", "male"), ("female", "雌|女性", "female")):
        who = rf"(?:{zh}|\b{en}s?\b)"
        if not _has(who, point):
            continue
        if _has(rf"(?:统计|纳入|计入|计数)(?:的)?[^。，；]{{0,10}}{who}|{who}[^。，；]{{0,10}}中的?(?:比例|占比)|only {en}s? (?:were )?(?:counted|included|sampled)", point):
            cue = rf"{who}.{{0,85}}(?:{_COUNT})|(?:{_COUNT}).{{0,65}}{who}"
            yield Check(name + "_sample", "缺少计数对象或样本性别的限定", "", cue, cue)
        elif _has(rf"(?:录像|观测|观察|跟踪|记录)(?:了|到)?[^。，；]{{0,10}}{who}|{who}[^。，；]{{0,10}}(?:录像|行为观察)|\b{en}s?\b.{{0,28}}(?:filmed|observed|tracked)", point):
            cue = rf"{who}.{{0,85}}(?:{_BEHAVIOR})|(?:{_BEHAVIOR}).{{0,65}}{who}"
            yield Check(name + "_observation", "缺少观察或跟踪对象的性别限定", "", cue, cue)


def _sentences(chunk):
    # Drop heading lines before splitting. "A." can introduce a taxon, while
    # a period after a unit such as °C normally closes a sentence.
    body = re.sub(r"(?m)^[^\S\r\n]*\d+(?:\.\d+)*\s*\|[^\r\n]{1,90}"
                  r"(?:\r?\n[a-z][^\r\n.!?]{0,27}(?=\r?\n[A-Z]))?\r?\n", "", chunk)
    return re.split(r"(?<=[。！？])|(?<!(?<!°)\b[A-Z]\.)(?<=[.!?])\s+(?=[A-Z])", _clean(body))


def _suggest(paper, check, witnesses):
    """Rank a few short follow-ups without exposing an entire paper."""
    words = _words(" ".join(witnesses))
    hits = []
    cue = re.compile(check.search or check.proof, re.I)
    # Prefer adjoining tests on pages already verified by the PDF reader.
    # Indexed chunks alone may split a comparison and its point estimates.
    if check.code in {"comparison", "test"}:
        pages = getattr(paper, "pages", {})
        for page, body in pages.items():
            lines = _sentences(body)
            for i, line in enumerate(lines):
                if not cue.search(line) or len(line) > 500 or not (_words(line) & words):
                    continue
                adjacent = lines[max(0,i-1):i] + lines[i+1:i+2]
                if any(s[:60] in part for part in adjacent + [line] for s in witnesses):
                    hits.append((1000, (page, line)))
    for page, chunk in paper.chunks:
        if re.match(r"^\s*(references|bibliography|参考文献)\s", chunk, re.I):
            break
        for part in _sentences(chunk):
            if re.search(r"(?:doi\.org|https?://|10\.\d{4,}/)", part):
                continue
            match = cue.search(part)
            if not match:
                continue
            overlap = _words(part) & words
            if check.code in {"comparison", "test"} and not overlap:
                continue
            start = max(0, match.start()-110)
            text = part[start:match.end()+120]
            key = (page, text)
            score = len(overlap) + 2 * bool(re.search(r"\bp\s*[=<>]", text, re.I))
            if re.match(r"(?:fig(?:ure)?|table)\s*\.?\s*\d", part, re.I):
                score -= 12
            if re.search(r"\b(?:defined|calculated|measured|observed|exposed|only|counted)\b", part, re.I):
                score += 2
            if check.code in {"comparison", "test"}:
                score += 4 * bool(re.search(r"differ\w*|significant\w*|差异|显著", text, re.I))
            hits.append((score, key))
    selected = dict.fromkeys(pair for _, pair in sorted(hits, key=lambda h: -h[0]))
    return [{"page": page, "quote": text} for page, text in list(selected)[:2]]


def gaps(point, highlights, paper):
    """Assess one paper within one claim. Never pool evidence from different papers."""
    witnesses = list(dict.fromkeys(_clean(h) for h in highlights if h))
    if not witnesses:
        return []
    checks = [c for c in _RULES if _has(c.wording, point)]
    checks.extend(_sex_checks(point))
    for label, stated, needed, opposite in (
        ("median", r"中位数|\bmedian\b", r"中位数|\bmedian\b", r"均值|平均值|\bmean\b"),
        ("mean", r"均值|平均值|\bmean\b", r"均值|平均值|\bmean\b", r"中位数|\bmedian\b"),
    ):
        if _has(stated, point) and any(_has(opposite, s) for s in witnesses):
            checks.append(Check(label, "请区分均值与中位数，补入对应的统计量", stated, needed))
    if _has(r"最短|最小|minimum", point):
        checks = [c if c.code != "distance" else Check("distance", c.issue, c.wording,
                  r"(?:minimum|shortest|最短|最小).{0,18}(?:distance|距离)|距离.{0,6}最小值") for c in checks]
    findings = []
    for check in checks:
        if not any(_has(check.proof, s) for s in witnesses):
            findings.append((check, _suggest(paper, check, witnesses)))
    if _has(_CONTINUOUS, point) and not _has(r"没有连续|未连续|并非连续|not continuously", point) and any(_has(_TIME_SERIES, s) for s in witnesses) and not any(
            _has(_CONTINUOUS, s) for s in witnesses):
        findings.append((Check("schedule", "原文列出离散时点，请改为分时测量或补出连续采集的方法", "", ""), []))
    if _has(r"显著|significant(?:ly)?\b", point) and not any(
            _has(_TEST + r"|\b(?:did not|not associated|neither|no effect|non.?significant\w*)\b|未检出|不显著", s)
            for s in witnesses):
        check = Check("test", "仅有描述性数值，缺少显著性检验或作者对检验的明确表述", "", _TEST)
        findings.append((check, _suggest(paper, check, witnesses)))
    if _has(_SIMILAR, point) and not _has(r"未(?:见|检出|发现|观察到)(?:明显|显著)?(?:差异|区别)|差异不显著|无显著差异|差异显著|显著高于|显著低于|未能证明|不能据此|并不意味着|does not imply|等效性检验|equivalence test|statistically significant", point):
        if any(_has(_COMPARE + "|" + _NULL + r"|±|\bp\s*[=<>≤≥]", s) for s in witnesses):
            check = Check("comparison", "相近或无差异可能混淆均值、统计检验与等效性。请报告方向或保留检验限定", "", _TEST)
            alternatives = _suggest(paper, check, witnesses)
            if (_has(_ABSOLUTE_NULL, point) or any(_has(_COMPARE + "|" + _NULL, s) for s in witnesses)
                    or (alternatives and not _has(r"不能判断|无法判断|不代表|未报告", point))):
                findings.append((check, alternatives))
    # A null result is not evidence of equivalence. A numeric p-value has
    # no universal cutoff, so this check uses the authors' explicit words.
    if _has(_ABSOLUTE_NULL, point) and not _has(r"等效性检验|equivalence test|未能证明|不能据此|并不意味着|does not imply", point):
        if any(_has(_NULL, s) for s in witnesses) and not any(c.code == "comparison" for c, _ in findings):
            findings.append((Check("comparison", "未检出差异不能直接写成相同或等效", "", ""), []))
    return [{"code": c.code, "issue": c.issue, "candidates": more} for c, more in findings]

