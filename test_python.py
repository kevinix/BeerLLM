#!/usr/bin/env python3
"""Quick test - can this file be imported/executed?"""
import sys, os
print(f"Python version: {sys.version}")
print(f"Executable: {sys.executable}")
print(f"Current dir: {os.getcwd()}")
print(f"sys.path: {sys.path[:5]}")
print("SUCCESS: Python script executed")
