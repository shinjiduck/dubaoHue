"""Sinh .ipynb từ file .py dạng percent (# %% / # %% [markdown]); dòng '# COLAB: x' → 'x' trong notebook."""
import json, sys

src, dst = sys.argv[1], sys.argv[2]
lines = open(src, encoding="utf-8").read().split("\n")
cells, cur, kind = [], [], None


def flush():
    if kind is None:
        return
    body = cur[:]
    while body and body[-1].strip() == "":
        body.pop()
    while body and body[0].strip() == "":
        body.pop(0)
    if kind == "markdown":
        body = [l[2:] if l.startswith("# ") else (l[1:] if l.startswith("#") else l) for l in body]
        cells.append({"cell_type": "markdown", "metadata": {}, "source": [l + "\n" for l in body[:-1]] + body[-1:]})
    else:
        body = [l.replace("# COLAB: ", "", 1) if l.lstrip().startswith("# COLAB: ") else l for l in body]
        cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                      "source": [l + "\n" for l in body[:-1]] + body[-1:]})


for l in lines:
    if l.startswith("# %%"):
        flush()
        kind, cur = ("markdown" if "[markdown]" in l else "code"), []
    else:
        cur.append(l)
flush()
nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
      "kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open(dst, "w", encoding="utf-8", newline="\n"), ensure_ascii=False, indent=1)
print(len(cells), "cell →", dst)
