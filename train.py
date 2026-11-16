#!/usr/bin/env python3
"""Entry point -> src/helmet_det/train.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from helmet_det.train import main

if __name__ == "__main__":
    main()
