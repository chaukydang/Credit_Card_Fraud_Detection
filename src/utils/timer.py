# src/utils/timer.py
import time
from contextlib import contextmanager

@contextmanager
def timer(name: str):
    """Context manager for timing code blocks"""
    start = time.time()
    yield
    elapsed = time.time() - start
    print(f"⏱️  {name}: {elapsed:.2f}s")