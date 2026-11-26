"""Direct-run entry point for the PDH / PDL strategy backtest.

Open this file in VS Code and click the triangular Run Python File button.
"""
from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path


def install_requirements_if_needed() -> None:
    """Install first-run dependencies into the Python interpreter running this file."""
    required_modules = ("pandas", "numpy", "yfinance", "matplotlib", "lxml")
    missing = [name for name in required_modules if importlib.util.find_spec(name) is None]
    if not missing:
        return
    requirements = Path(__file__).with_name("requirements.txt")
    print(f"Installing required packages for this Python environment: {', '.join(missing)}")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", str(requirements)])


def main():
    install_requirements_if_needed()
    from example_notebook import main as run_single_backtest

    return run_single_backtest()


if __name__ == "__main__":
    main()
