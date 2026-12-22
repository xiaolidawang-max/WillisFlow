"""Willis 1D + GNN + CNN."""
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from WillisFlow.__main__ import main
    main()
