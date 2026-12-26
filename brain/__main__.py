"""Allow `python -m brain ...`."""
import sys

from brain.cli import main

sys.exit(main())