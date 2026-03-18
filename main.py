#!/usr/bin/env python3
"""
Pixortify — Entry Point
======================
  python main.py          → launch GUI
  python main.py --cli    → CLI mode (see --help)
"""
import sys
from pathlib import Path

def main():
    if "--cli" in sys.argv or "--src" in sys.argv or "--batch" in sys.argv:
        # Strip --cli flag and pass rest to CLI
        sys.argv = [a for a in sys.argv if a != "--cli"]
        from cli import main as cli_main
        cli_main()
    else:
        from gui.app import main as gui_main
        gui_main()

if __name__ == "__main__":
    main()
