"""Build notebooks/*.ipynb from their plain-text sources in notebooks/src/*.py.

The sources use '# %%' (code) and '# %% [markdown]' (text) cell markers, so they diff
cleanly in git. Usage: python scripts/build_notebooks.py [--execute]
"""
import pathlib
import sys

import nbformat

ROOT = pathlib.Path(__file__).resolve().parents[1]


def convert(src: pathlib.Path) -> nbformat.NotebookNode:
    cells, kind, buf = [], None, []

    def flush():
        if kind is None:
            return
        text = "\n".join(buf).strip("\n")
        if kind == "md":
            text = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in text.split("\n"))
            cells.append(nbformat.v4.new_markdown_cell(text))
        else:
            cells.append(nbformat.v4.new_code_cell(text))

    for line in src.read_text().split("\n"):
        if line.startswith("# %% [markdown]"):
            flush(); kind, buf = "md", []
        elif line.startswith("# %%"):
            flush(); kind, buf = "code", []
        else:
            buf.append(line)
    flush()
    nb = nbformat.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"name": "python3", "display_name": "Python 3"}, "colab": {"provenance": []}})
    nbformat.validate(nb)
    return nb


if __name__ == "__main__":
    for src in sorted((ROOT / "notebooks/src").glob("*.py")):
        out = ROOT / "notebooks" / (src.stem + ".ipynb")
        nb = convert(src)
        if "--execute" in sys.argv:
            from nbconvert.preprocessors import ExecutePreprocessor
            ExecutePreprocessor(timeout=None, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(out.parent)}})
        nbformat.write(nb, out)
        print("wrote", out.relative_to(ROOT))
