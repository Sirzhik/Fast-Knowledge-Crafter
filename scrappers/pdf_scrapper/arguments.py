import argparse


def parameter() -> list[str]:
    return ['-rw', '-cl', '-d', '--docs']


def create_parser() -> argparse.ArgumentParser:
    flags = parameter()
    parser = argparse.ArgumentParser(prog='uv run --all-packages main.py cli pdf')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(flags[0], action='store_true', help='rewrite existing PDF documents')
    modes.add_argument(flags[1], action='store_true', help='remove records for missing PDF documents')
    modes.add_argument(flags[2], action='store_true', help='delete all records belonging to the PDF scrapper')
    parser.add_argument(flags[3], default='./docs', help='directory containing PDF documents')
    return parser
