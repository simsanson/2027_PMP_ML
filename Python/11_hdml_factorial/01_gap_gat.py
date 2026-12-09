# -*- coding: utf-8 -*-
"""
01_gap_gat.py - Gap-adapted GAT-RL: training (--train) and start solutions for the 90 original Gap instances (--infer)
The implementation lives in common/gap_gat.py (it is also imported by other steps);
this numbered file only runs it. All command-line options are those of common/gap_gat.py.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # Python/
import paths  # noqa: E402  (also puts common/ on sys.path)
from gap_gat import main  # noqa: E402

if __name__ == "__main__":
    main()
