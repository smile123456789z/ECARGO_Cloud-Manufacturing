"""Forward the former module names to the single implementation."""
from importlib import import_module
import sys


def register_case_study_alias():
    # Two directory names differing only by case cannot coexist on Windows.
    package = sys.modules["ECARGO"]
    case_study = import_module("ECARGO.case_study")
    sys.modules["ECARGO.Case_study"] = case_study
    package.Case_study = case_study


def forward(caller, target, **kwargs):
    implementation = import_module(target)
    if caller == "__main__":
        implementation.main(**kwargs)
    else:
        sys.modules[caller] = implementation
