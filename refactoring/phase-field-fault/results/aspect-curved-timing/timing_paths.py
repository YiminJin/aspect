"""Use the Stage 20C.4 independent plane and unchanged coupled equations."""
from pathlib import Path
import os
import sys

here = Path(__file__).resolve().parent
baseline = here.parent/"aspect-curved-trbdf2"
sys.path.insert(0,str(baseline))
root = Path(os.environ["t"])
prior = Path(os.environ["prior"])
data = here/"data"
