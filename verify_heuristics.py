"""旧回归检查入口。"""
from pathlib import Path
from runpy import run_path
import sys

if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    sys.path.insert(0, str(root / "src"))
    run_path(str(root / "tests/test_heuristics.py"), run_name="__main__")
