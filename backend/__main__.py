"""Allow running the CLI via ``python -m backend`` (delegates to backend.cli)."""
from backend.cli import main
import sys

sys.exit(main())
