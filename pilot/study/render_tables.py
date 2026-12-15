import argparse
import shutil
from pathlib import Path

from run import EVIDENCE, HERE, read_json


def table(path, columns, header, rows):
    lines = [fr"\begin{{tabular}}{{{columns}}}", r"\toprule", " & ".join(header) + r"\\", r"\midrule"]
    lines.extend(" & ".join(map(str, row)) + r"\\" for row in rows)
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def render(out):
    out.mkdir(parents=True, exist_ok=True)
    for phase in ("pilot", "heldout"):
        shutil.copyfile(HERE / "tables" / f"{phase}-table.tex", out / f"{phase}-table.tex")
    sources = read_json(EVIDENCE / "cases.json")["datasets"]
    table(out / "retrieval-table.tex", "lrrrrrr",
          ["Dataset", "Queries", "Qrels", "Grade(s)", "Self IDs", "BM25", "+ TF--IDF"],
          [(s["dataset"], s["test_queries"], s["qrels"], ", ".join(map(str, s["grades"])),
            s["self_matches"], *s["full_test_means"].values()) for s in sources])
    verifier = read_json(EVIDENCE / "verifier-evaluation.json")["summary"]
    names = {"numeric": "Numeric match", "fields": "Number and fields", "logistic": "Logistic",
             "logistic_matched": "Logistic (coverage target)"}
    table(out / "verifier-table.tex", "lrrr", ["Verifier", "Accepted / tested", "Wrong / accepted", "Wrong / tested"],
          [(names[name], f'{row["accepted"]}/{row["evaluated"]}',
            f'{row["wrong_accepted"]}/{row["accepted"]}' if row["accepted"] else "--",
            f'{row["wrong_accepted"]}/{row["evaluated"]}') for name, row in verifier.items()])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=HERE / "paper/generated")
    render(parser.parse_args().out)
