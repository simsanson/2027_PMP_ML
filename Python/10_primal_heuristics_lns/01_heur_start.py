# -*- coding: utf-8 -*-
"""
01_heur_start.py - learning-free start solutions (greedy + fast swap + GRASP restarts) for the MIP-start experiments
The implementation lives in common/heur_start.py (it is also imported by other steps);
this numbered file only runs it. All command-line options are those of common/heur_start.py.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # Python/
import paths  # noqa: E402  (also puts common/ on sys.path)
from heur_start import main  # noqa: E402

if __name__ == "__main__":
    main()
