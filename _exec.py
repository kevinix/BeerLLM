#!/usr/bin/env python3
"""Run analysis via subprocess of host Python."""
import sys, os
sys.path.insert(0, "/Users/kevinix/Documents/Code/BeerLLM")
exec(open("/Users/kevinix/Documents/Code/BeerLLM/analyze.py").read())
