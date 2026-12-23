"""Resume the 50-epoch experiment only if a fold 1 checkpoint exists."""
from pathlib import Path
import sys

from .folds import HERE
from .pipeline import train_all


if __name__ == "__main__":
    root = (Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() /
            "Desktop/Mini Project IRM/Mini Project IRM Prostate/Mini Project IRM Prostate/Task05_Prostate")
    path = HERE / "runs" / "1" / "last.pt"
    if not path.is_file():
        raise FileNotFoundError(f"Cannot resume without {path}")
    print(train_all(root, epochs=50, batch_size=2, confirm=True))
