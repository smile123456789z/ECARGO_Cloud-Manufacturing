"""支持从名为 ECARGO 的仓库父目录直接运行旧模块。"""
from pathlib import Path

__path__.insert(0, str(Path(__file__).resolve().parent / "src" / "ECARGO"))

from ._compat import register_case_study_alias

register_case_study_alias()
