"""旧制式机床案例入口。"""
from ECARGO._compat import forward
from ECARGO.runtime import PROJECT_DIR

forward(__name__, "ECARGO.case_study.machine_tool",
        default_output=PROJECT_DIR / "Case_study" / "SCOS1234_T.csv")
