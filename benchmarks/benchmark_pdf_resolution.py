"""Run paired PDF resolution evaluation with persistence/idempotence checks."""
import argparse
from pathlib import Path
from runpy import run_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('data/uploads'))
    args = parser.parse_args()
    example = Path(__file__).resolve().parents[1]/'examples'/'27_pdf_resolution_evaluation.py'
    run_path(str(example))['evaluate'](args.root,repeat=True)


if __name__ == '__main__':
    main()
