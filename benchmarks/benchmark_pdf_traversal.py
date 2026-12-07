"""Repeated six-PDF structured traversal benchmark; pinned tokenizer by default."""
from argparse import ArgumentParser
from pathlib import Path
from runpy import run_path


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('data/uploads'))
    parser.add_argument('--rounds',type=int,default=20)
    args=parser.parse_args()
    evaluate=run_path(str(Path(__file__).resolve().parents[1]/'examples'/'29_pdf_traversal_evaluation.py'))['evaluate']
    evaluate(args.root,rounds=args.rounds)


if __name__=='__main__':
    main()
