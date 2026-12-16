"""Local, bounded expansion for mixed-language scientific questions.

These are search terms, never translations of the evidence. Keep the original
question for verification and leave explicit user variants in control.
"""
from __future__ import annotations

import re

# Prefer longer compounds. Separate words here are independent FTS tokens.
_TERMS = {
    "光伏电站": "photovoltaic solar parks", "光伏板": "photovoltaic panels",
    "光伏组件": "photovoltaic modules", "太阳能板": "solar panels", "光伏": "photovoltaic",
    "太阳能": "solar energy", "农光互补": "agrivoltaic agrivoltaics",
    "农光伏": "agrivoltaic", "水面光伏": "floating photovoltaic", "风力发电": "wind farms",
    "发电量": "electricity generation", "装机容量": "installed capacity", "可再生能源": "renewable energy",
    "土地利用": "land use", "土地覆盖": "land cover", "太阳辐射": "solar radiation",
    "辐照度": "irradiance", "绿度": "greenness", "反照率": "albedo", "植被指数": "vegetation index NDVI",
    "生物多样性": "biodiversity", "多样性": "diversity", "丰富度": "richness",
    "物种": "species", "群落": "community composition", "丰度": "abundance",
    "生物量": "biomass", "生产力": "productivity", "植物": "plant", "植被": "vegetation",
    "生态服务": "ecosystem services", "生态系统": "ecosystem", "恢复": "restoration",
    "草原": "steppe grassland", "草地": "grassland", "森林": "forest", "湿地": "wetland",
    "农田": "farmland", "荒漠": "desert", "沙漠": "desert", "水库": "reservoir",
    "栖息地": "habitat", "生境": "habitat", "鸟类": "birds avian", "蝙蝠": "bats",
    "传粉者": "pollinators", "授粉昆虫": "pollinators", "开花": "flowering bloom",
    "蜜蜂": "bees", "昆虫": "insects", "线虫": "nematode", "微生物": "microbial",
    "细菌": "bacterial", "真菌": "fungal", "功能群": "functional groups",
    "营养级": "trophic levels", "杂食": "omnivores", "碳预算": "carbon budget",
    "碳收支": "carbon budget", "有机碳": "organic carbon", "碳储量": "carbon stocks",
    "固碳": "carbon sequestration", "碳排放": "carbon emissions", "温室气体": "greenhouse gas",
    "土壤": "soil", "侵蚀": "erosion", "坡面": "slope", "泥沙": "sediment",
    "降雨": "rainfall", "降水": "precipitation", "径流": "runoff", "模拟": "simulated",
    "水质": "water quality", "水分": "moisture", "含水量": "water content", "蒸散": "evapotranspiration",
    "蒸发": "evaporation", "水分利用效率": "water use efficiency", "气温": "air temperature",
    "地表温度": "surface temperature", "温度": "temperature", "湿度": "humidity",
    "微气候": "microclimate", "小气候": "microclimate", "气候": "climate", "干旱": "arid drought",
    "遮阴": "shading shade", "遮荫": "shading shade", "光照": "light", "日光": "sunlight",
    "光合作用": "photosynthesis", "产量": "yield", "作物": "crop", "灌溉": "irrigation",
    "氮": "nitrogen", "海拔": "elevation", "坡度": "slope", "面积": "area",
    "地下水": "groundwater", "土壤呼吸": "soil respiration", "养分": "nutrients",
    "地上": "aboveground", "地表": "surface", "地下": "belowground", "根系": "root",
    "幼苗": "seedling", "灌木": "shrub", "放牧": "grazing", "蒸腾": "transpiration",
    "反射率": "reflectance", "叶面积": "leaf area", "覆盖度": "cover",
    "风速": "wind speed", "叶绿素": "chlorophyll", "碳汇": "carbon sink",
    "温室": "greenhouse", "花期": "flowering phenology", "丰产": "yield",
    "人类活动": "human activity", "景观": "landscape", "破碎化": "fragmentation",
    "监测": "monitoring", "丰水期": "wet season", "枯水期": "dry season",
    "水稻": "rice", "玉米": "maize corn", "小麦": "wheat", "番茄": "tomato",
    "样方": "quadrat", "样线": "transect", "太阳能电池": "solar cells",
    "系统评价": "systematic review", "生命周期": "life cycle", "气候变化": "climate change",
    "中国": "China", "全球": "global", "美国": "United States", "欧洲": "Europe",
    "黄土高原": "Loess Plateau", "青藏高原": "Tibetan Plateau", "内蒙古": "Inner Mongolia",
    "缓冲区": "buffer", "缓冲带": "buffer", "建设期": "construction", "运行期": "operation",
    "遥感": "remote sensing", "卫星": "satellite", "无人机": "UAV drone",
    "机器学习": "machine learning", "深度学习": "deep learning", "随机森林": "random forest",
    "样地": "plots", "重采样": "resampling", "网格": "grid", "变量": "variables",
    "荟萃分析": "meta analysis", "系统综述": "systematic review", "数据集": "dataset",
    "春季": "spring", "夏季": "summer", "秋季": "autumn", "冬季": "winter",
    "生长季": "growing season", "年均": "annual mean", "月均": "monthly mean",
    "最大值": "maximum", "最小值": "minimum", "区间": "interval", "置信区间": "confidence interval",
}
_CONCEPT = re.compile("|".join(sorted(_TERMS, key=len, reverse=True)))
_LATIN = re.compile(r"[a-zA-Z][a-zA-Z0-9]{2,39}")
_LATIN_PAIR = re.compile(r"\b[A-Z][a-z]{3,}\s+[a-z]{4,}\b")
_HAN = re.compile(r"[\u3400-\u9fff]")
_ENGLISH = re.compile(r"(?<!中)英文(?!摘要翻译)|英语论文|英语文献")
_TABLE = re.compile(r"原表|表格|表\s*[0-9一二三四五]|表中|表内|\btable\b", re.I)
_METHOD = re.compile(r"方法|试验设计|实验设计|样[地方]设置|监测方案|采样设计|\bmethods?\b|\bexperimental design\b", re.I)
_ABSTRACT = re.compile(r"摘要|\babstract\b", re.I)


def focus_for(query):
    for pattern, focus in ((_TABLE, "table"), (_ABSTRACT, "abstract"), (_METHOD, "methods")):
        if pattern.search(query):
            return focus
    return "best"


def identifiers(query):
    """Preserve case within dataset names, model numbers and long acronyms."""
    candidates = [s.lower() for s in _LATIN.findall(query)
                  if len(s) >= 4 and (any(c.isupper() or c.isdigit() for c in s[1:]))]
    # Binomials need both parts. Single capitalized words are weak identifiers.
    if _HAN.search(query):
        candidates.extend(" ".join(s.lower().split()) for s in _LATIN_PAIR.findall(query))
    return tuple(dict.fromkeys(candidates))[:5]


def expansion(query):
    if len(_HAN.findall(query)) < 4 or len(query) > 1000:
        return ""
    matches = list(dict.fromkeys(m[0] for m in _CONCEPT.finditer(query)))
    if len(matches) < 2 and not (_ENGLISH.search(query) and matches):
        return ""
    words = [word for key in matches for word in _TERMS[key].split()]
    words.extend(_LATIN.findall(query))
    return " ".join(list(dict.fromkeys(words))[:32])


def quoted_phrases(query):
    return tuple(dict.fromkeys(re.findall(r'[“「"]([^”」"\n]{3,60})[”」"]', query)))[:3]


def weights(query, aliases, labels, *, strong_literal=False):
    """Relative ranks of literal, dense and translated passages."""
    if aliases and _ENGLISH.search(query):
        return 0.65, 1.0, 1.4
    if quoted_phrases(query):
        return 1.25, 0.65, 0.35
    if strong_literal and aliases:
        # Broad synonyms should not unseat a well-supported match in the
        # question's language. Keep the other language in the candidate pool.
        return 1.25, 0.8, 0.3
    if labels or _TABLE.search(query) or re.search(r'\d+(?:\.\d+)?\s*(?:%|mg|kg|km|mm|℃)', query):
        return 1.15, 0.65, 0.85
    if aliases:
        return 1.0, 0.9, 0.80
    return 1.0, 0.8, 0.0
