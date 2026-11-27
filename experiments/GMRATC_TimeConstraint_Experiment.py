"""旧入口；实现见 ECARGO 安装包。"""
from pathlib import Path
import sys

if not __package__ or not __package__.startswith("ECARGO"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

if __name__ == "__main__":
    from runpy import run_module

    run_module("ECARGO.experiments.GMRATC_TimeConstraint_Experiment", run_name="__main__", alter_sys=True)
else:
    from importlib import import_module

    sys.modules[__name__] = import_module("ECARGO.experiments.GMRATC_TimeConstraint_Experiment")
