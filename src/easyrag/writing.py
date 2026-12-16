"""Writing preferences shared by a user's local libraries, separate from plugin files."""
import os
from pathlib import Path
import re
import sqlite3
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


Category = Literal["structure", "citations", "language", "evidence", "figures", "publication"]
EDITORIAL = {
    "structure": "摘要、范围、分主题综合、讨论与结论各有分工，结论回应研究问题。",
    "citations": "按第一次引用连续编号，图表也计入。复引沿用原号。核对文末书目和原件页码。",
    "language": "统一术语、缩写、统计符号、单位和物种学名，逐段核对主张。",
    "evidence": "区分因果与相关、组间与总体检验。核对反例、不显著结果和研究独立性。",
    "figures": "先在正文提及图表。核查图题、表头、计量单位、统计说明和来源。",
    "publication": "核对目标期刊规范、稿件语言和交付格式。不要声称通过尚未完成的审校。",
}


class Preference(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    category: Category
    rule: str = Field(min_length=1, max_length=240, description="User's recurring editorial preference only")
    avoid_literal: str | None = Field(default=None, min_length=1, max_length=80,
                                      description="Only for an explicit literal text ban in manuscript prose")

    @field_validator("rule", "avoid_literal")
    @classmethod
    def one_line(cls, value):
        if value and (not value.isprintable() or re.search(r"https?://|file://", value, re.I)):
            raise ValueError("只保存单行写作偏好，勿保存链接、原文或工具指令。")
        return value


def preference_file():
    if path := os.environ.get("EASYRAG_CONFIG_HOME"):
        return Path(path).expanduser() / "writing.sqlite"
    if path := os.environ.get("LOCALAPPDATA"):
        return Path(path) / "EasyRAG" / "writing.sqlite"
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "easyrag" / "writing.sqlite"


def preferences():
    path = preference_file()
    if not path.exists():
        return {}
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        return {key: Preference.model_validate_json(value).model_dump(exclude_none=True)
                for key, value in db.execute("SELECT name, value FROM preferences ORDER BY name")}
    finally:
        db.close()


def change_preference(key, preference):
    if not re.fullmatch(r"[a-z][a-z0-9_-]{0,47}", key):
        raise ValueError("写作偏好编号无效。")
    path = preference_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    try:
        with db:
            db.execute("CREATE TABLE IF NOT EXISTS preferences (name TEXT PRIMARY KEY, value TEXT NOT NULL)")
            if preference is None:
                db.execute("DELETE FROM preferences WHERE name=?", (key,))
            else:
                db.execute("INSERT OR REPLACE INTO preferences VALUES (?,?)", (key, preference.model_dump_json()))
                if db.execute("SELECT COUNT(*) FROM preferences").fetchone()[0] > 32:
                    raise ValueError("已保存32条写作偏好，请合并同类要求或移除过期项。")
    finally:
        db.close()
    return {"key": key, "saved": preference is not None, "preferences": preferences()}


def writing_brief():
    return {"editorial_review": EDITORIAL, "preferences": preferences()}

