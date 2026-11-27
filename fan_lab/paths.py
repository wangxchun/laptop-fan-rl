"""Repository paths: trained weights in models/, experiment outputs in results/, charts in figures/."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
for _d in (MODELS, RESULTS, FIGURES):
    _d.mkdir(exist_ok=True)
