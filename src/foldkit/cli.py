# PYTHON_ARGCOMPLETE_OK
"""
foldkit.cli
Command-line interface for FoldKit.
"""

import argparse
import sys
from pathlib import Path

import argcomplete
from argcomplete.completers import DirectoriesCompleter

from .af3_compress import compress_single


EPILOG = """\
examples:
  foldkit export -i raw/my_job -o compressed/my_job
  foldkit export -i raw/my_job -o compressed/my_job --verify
  foldkit export -i raw/my_job -o compressed/my_job --verify --delete

To export many directories in parallel, run this command once per directory
from a Slurm/LSF job array, GNU parallel, or a shell loop.
"""


def export_result(
    input_directory: str | Path,
    output_directory: str | Path,
    overwrite: bool = False,
    verify: bool = False,
    delete: bool = False,
) -> None:
    """Export one AlphaFold3 result (all seeds/samples) to compressed format."""
    compress_single(
        input_directory,
        output_directory,
        overwrite,
        verify,
        delete,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="foldkit",
        description="Toolkit for working with and storing AlphaFold3 results.",
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
    )

    # ---------------------------------------------------------
    # Export subcommand
    # ---------------------------------------------------------
    export_parser = subparsers.add_parser(
        "export",
        description=(
            "Export one AlphaFold3 result directory (all seeds and samples) "
            "into compressed format: confidences are merged into a single "
            "confidences.h5, and each model .cif is compressed with zstd."
        ),
        help="Export an AlphaFold3 result to compressed format.",
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    export_parser.add_argument(
        "-i",
        "--input-directory",
        required=True,
        help=(
            "AF3 result directory (or .zip) containing the seed/sample "
            "subdirectories, or the webserver output files."
        ),
    ).completer = DirectoriesCompleter()

    export_parser.add_argument(
        "-o",
        "--output-directory",
        required=True,
        help="Directory to write the compressed result to (created if missing).",
    ).completer = DirectoriesCompleter()

    export_parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output in the output directory.",
    )

    export_parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify the compressed output against the original files.",
    )

    export_parser.add_argument(
        "--delete",
        action="store_true",
        help=(
            "Delete the original files after a successful export. "
            "Note: data that is not stored in the h5 or cif is kept, such as the input JSON. If you don't need them, they can be deleted as well manually."
        ),
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()

    argcomplete.autocomplete(parser)
    args = parser.parse_args(argv)

    if args.command == "export":
        input_path = Path(args.input_directory)

        if not (
            input_path.is_dir()
            or (input_path.is_file() and input_path.suffix == ".zip")
        ):
            parser.error(f"input is not a directory or .zip file: {input_path}")

        export_result(
            args.input_directory,
            args.output_directory,
            overwrite=args.overwrite,
            verify=args.verify,
            delete=args.delete,
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
