# -*- coding: utf-8 -*-
"""
00_pilot_exact.py - pilot runs of Gurobi, HiGHS and SCIP on the strong formulation
The implementation lives in common/pilot_exact.py (it is also imported by other steps);
this numbered file only runs it. All command-line options are those of common/pilot_exact.py.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # Python/
import paths  # noqa: E402  (also puts common/ on sys.path)
from pilot_exact import main  # noqa: E402

if __name__ == "__main__":
    main()
