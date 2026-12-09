# -*- coding: utf-8 -*-
"""
01_radius_benders.py - exact reference optima for large instances (radius formulation, Benders)
The implementation lives in common/radius_benders.py (it is also imported by other steps);
this numbered file only runs it. All command-line options are those of common/radius_benders.py.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # Python/
import paths  # noqa: E402  (also puts common/ on sys.path)
from radius_benders import main  # noqa: E402

if __name__ == "__main__":
    main()
