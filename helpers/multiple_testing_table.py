"""
MS&E 226 project -- the Part 2 (d) multiple-testing table for the report, as a Word file.

Run after re-executing inference/inference_multiple_testing.ipynb:  python helpers/multiple_testing_table.py

Writes reports/table_multiple_testing.docx from results/multiple_testing.csv: the 15 slope
coefficients ranked by p-value, with the unadjusted p-value, the Benjamini-Hochberg threshold and
the Bonferroni- and BH-adjusted p-values. Same layout as Tables 1 and 2; the WordprocessingML
helpers are shared with helpers/bootstrap_report.py.
"""
import zipfile
from pathlib import Path

import pandas as pd

from bootstrap_report import LABELS, PACKAGE, cell, num, row, run

ROOT = Path(__file__).resolve().parents[1]     # repo root, whatever folder this is run from
SRC = ROOT / "results/multiple_testing.csv"
OUT = ROOT / "reports/table_multiple_testing.docx"

WIDTHS = [640, 2780, 1000, 1150, 1050, 1440, 1300]     # sums to 9360, the 6.5-inch text width
SZ = 20                                                 # 10 pt


def pval(p, sig):
    s = "<0.001" if p < 0.001 else ("1.000" if p >= 1 else f"{p:.3f}")
    return s + ("*" if sig == "*" else "")


def build(tab):
    w = WIDTHS
    names = [("Rank", "center"), ("Coefficient", "left"), ("Estimate", "center"), ("Unadjusted p-value", "center"),
             ("BH threshold", "center"), ("Bonferroni-adjusted p-value", "center"), ("BH-adjusted p-value", "center")]
    head = row([cell(run(n, bold=True, sz=SZ), w[i], align=a, top=8, bottom=8)
                for i, (n, a) in enumerate(names)], header=True)

    body = []
    for i, (k, r) in enumerate(tab.iterrows()):
        last = 8 if i == len(tab) - 1 else None
        d = 5 if k == "traffic" else 3
        vals = [(str(int(r["rank"])), "center"), (LABELS[k], "left"), (num(r.coef, d), "center"),
                (pval(r.p, r.sig_raw), "center"), (f"{r.bh_threshold:.4f}", "center"),
                (pval(r.p_bonf, r.sig_bonf), "center"), (pval(r.p_bh, r.sig_bh), "center")]
        body.append(row([cell(run(v, sz=SZ), w[j], align=a, bottom=last) for j, (v, a) in enumerate(vals)]))

    grid = "".join(f'<w:gridCol w:w="{x}"/>' for x in w)
    tblpr = ('<w:tblW w:w="9360" w:type="dxa"/><w:jc w:val="center"/><w:tblLayout w:type="fixed"/>'
             '<w:tblBorders><w:top w:val="nil"/><w:left w:val="nil"/><w:bottom w:val="nil"/><w:right w:val="nil"/>'
             '<w:insideH w:val="nil"/><w:insideV w:val="nil"/></w:tblBorders>'
             '<w:tblCellMar><w:top w:w="25" w:type="dxa"/><w:left w:w="80" w:type="dxa"/>'
             '<w:bottom w:w="25" w:type="dxa"/><w:right w:w="80" w:type="dxa"/></w:tblCellMar>')
    table = f"<w:tbl><w:tblPr>{tblpr}</w:tblPr><w:tblGrid>{grid}</w:tblGrid>{head}{''.join(body)}</w:tbl>"

    p_title = ('<w:p><w:pPr><w:keepNext/><w:spacing w:before="0" w:after="100" w:line="240" w:lineRule="auto"/>'
               '<w:jc w:val="left"/></w:pPr>' + run("Table 4. ", bold=True, sz=22) +
               run("Development-sample p-values before and after multiple-testing corrections", sz=22) + "</w:p>")
    note = "† Entered as log(1 + x). * Significant at the 5% level under that method."
    p_note = ('<w:p><w:pPr><w:spacing w:before="80" w:after="0" w:line="240" w:lineRule="auto"/><w:jc w:val="both"/></w:pPr>'
              + run("Note. ", italic=True) + run(note) + "</w:p>")
    sect = ('<w:sectPr><w:pgSz w:w="12240" w:h="15840"/><w:pgMar w:top="1440" w:right="1440" w:bottom="1440" '
            'w:left="1440" w:header="720" w:footer="720" w:gutter="0"/></w:sectPr>')
    return ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'
            f"{p_title}{table}{p_note}{sect}</w:body></w:document>")


def main():
    tab = pd.read_csv(SRC, index_col=0, keep_default_na=False, na_values=[""]).sort_values("rank")
    for c in ("sig_raw", "sig_bonf", "sig_bh"):
        tab[c] = tab[c].fillna("")
    missing = set(tab.index) - set(LABELS)
    if missing:
        raise SystemExit(f"no label for: {sorted(missing)}")
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for name, xml in PACKAGE.items():
            z.writestr(name, xml)
        z.writestr("word/document.xml", build(tab))
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
