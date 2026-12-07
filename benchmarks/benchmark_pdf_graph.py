"""Run the six-PDF stage timing evaluation with idempotence verification."""
from pathlib import Path
from runpy import run_path

if __name__ == '__main__':
    module = run_path(str(Path(__file__).resolve().parents[1]/'examples'/'22_pdf_graph_evaluation.py'))
    module['evaluate'](Path('data/uploads'), repeat=True)
