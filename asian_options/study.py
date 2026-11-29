"""Regenerate the benchmark evidence and execute the research notebook."""

import argparse
import os
import sys
from pathlib import Path
from subprocess import run

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = (
    ("sampling_convergence",),
    ("grid_refinement",),
    ("price_reference",),
    ("otm_reference",),
    ("price_benchmark",),
    ("price_benchmark", "--strike", "120"),
    ("bump_check",),
    ("delta_reference",),
    ("delta_benchmark",),
)


def execute_notebook() -> None:
    """Retain executed outputs from a fresh IPython namespace."""
    import matplotlib
    import nbformat
    from IPython.core.interactiveshell import InteractiveShell
    from IPython.utils.capture import capture_output
    from matplotlib_inline.backend_inline import configure_inline_support

    backend = "module://matplotlib_inline.backend_inline"
    matplotlib.use(backend)
    shell = InteractiveShell.instance()
    configure_inline_support(shell, backend)
    path = ROOT / "notebooks/asian_option_benchmarks.ipynb"
    book = nbformat.read(path, as_version=4)
    cells = (cell for cell in book.cells if cell.cell_type == "code")
    for number, cell in enumerate(cells, start=1):
        with capture_output() as capture:
            result = shell.run_cell(cell.source)
        result.raise_error()
        cell.execution_count = number
        cell.outputs = [
            nbformat.v4.new_output("display_data", data=output.data, metadata=output.metadata)
            for output in capture.outputs
        ]
        if capture.stdout:
            cell.outputs.insert(0, nbformat.v4.new_output("stream", name="stdout", text=capture.stdout))
        if capture.stderr:
            print(capture.stderr, file=sys.stderr, end="")
    nbformat.validate(book)
    nbformat.write(book, path)
    print(f"Executed {path.relative_to(ROOT)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render-only", action="store_true",
                        help="Execute the notebook using the existing full-run CSVs.")
    args = parser.parse_args()
    os.chdir(ROOT)
    cache = ROOT / "scratch/cache"
    for variable, directory in (("IPYTHONDIR", "ipython"), ("MPLCONFIGDIR", "matplotlib")):
        path = cache / directory
        path.mkdir(parents=True, exist_ok=True)
        os.environ[variable] = str(path)
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

    if not args.render_only:
        for name, *options in EXPERIMENTS:
            run([sys.executable, "-B", "-m", f"asian_options.experiments.{name}", *options], check=True)
    execute_notebook()


if __name__ == "__main__":
    main()
