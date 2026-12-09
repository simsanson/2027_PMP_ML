# -*- coding: utf-8 -*-
"""
02_train_aiam.py - n-step PPO training of AIAM (stage A pmp50, stage B benchmark model)
The implementation lives in common/train_aiam.py (it is also imported by other steps);
this numbered file only runs it. All command-line options are those of common/train_aiam.py.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # Python/
import paths  # noqa: E402  (also puts common/ on sys.path)
from train_aiam import main  # noqa: E402

if __name__ == "__main__":
    main()
