"""
MS&E 226 project -- the Part 2 (c) bootstrap table and figure for the report.

Run after re-executing inference/inference_bootstrap.ipynb:  python helpers/bootstrap_report.py

Both are drawn from results/bootstrap_ci.csv, so they always match the notebook:
  reports/table_bootstrap_ci.docx   for every coefficient, the estimate, the robust and bootstrap
      standard errors, and the three 95% intervals (standard, normal bootstrap, percentile bootstrap).
      Same layout and fonts as reports/table_inference_dev_vs_holdout.docx (Table 1), written
      directly as WordprocessingML so no extra package is needed.
  figures/14_bootstrap_ci.png       the three intervals side by side, with the table's row labels.
"""
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]     # repo root, whatever folder this is run from
SRC = ROOT / "results/bootstrap_ci.csv"
OUT = ROOT / "reports/table_bootstrap_ci.docx"
FIG = ROOT / "figures/14_bootstrap_ci.png"
# The report refers to this figure as Figure 1 (Part 2 (c)); change the number here if that moves.
FIG_TITLE = "Figure 1: Standard and bootstrap 95% confidence intervals for the logistic regression coefficients"

# Same row labels and order as Table 1.
LABELS = {
    "const": "Intercept",
    "pop_density_km2": "Population density†",
    "land_km2": "Tract area†",
    "diesel_pm": "Diesel PM†",
    "traffic": "Traffic",
    "median_hh_income": "Median household income†",
    "sb535_dac": "SB 535 disadvantaged community",
    "zero_vehicle_share": "Zero-vehicle share†",
    "sf_detached_share": "Single-family detached share",
    "dist_highway_km": "Distance to highway†",
    "no_household": "No housing units (flag)",
    "income_suppressed": "Income suppressed (flag)",
    "urban_class_suburban": "Suburban (vs. rural)",
    "urban_class_urban": "Urban (vs. rural)",
    "density_x_urban_class_suburban": "Density × suburban†",
    "density_x_urban_class_urban": "Density × urban†",
}
# Column widths in twentieths of a point; they sum to the 6.5-inch text width (9360), as in Table 1.
WIDTHS = [2000, 900, 820, 900, 1580, 1580, 1580]
SZ = 19          # 9.5 pt: seven columns do not fit at Table 1's 11 pt
FONT = '<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman" w:eastAsia="Times New Roman"/>'
RULE = '<w:{side} w:val="single" w:sz="{sz}" w:space="0" w:color="000000"/>'


def num(x, d):
    s = f"{x:.{d}f}"
    return s.replace("-", "−")                 # a real minus sign, as in Table 1


def run(text, bold=False, italic=False, sz=SZ):
    rpr = FONT + ("<w:b/>" if bold else "") + ("<w:i/>" if italic else "") + f'<w:sz w:val="{sz}"/><w:szCs w:val="{sz}"/>'
    return f'<w:r><w:rPr>{rpr}</w:rPr><w:t xml:space="preserve">{escape(text)}</w:t></w:r>'


def cell(runs, width, align="right", span=1, top=None, bottom=None):
    borders = "".join(RULE.format(side=s, sz=w) for s, w in (("top", top), ("bottom", bottom)) if w)
    tcpr = f'<w:tcW w:w="{width}" w:type="dxa"/>' + (f'<w:gridSpan w:val="{span}"/>' if span > 1 else "")
    tcpr += (f"<w:tcBorders>{borders}</w:tcBorders>" if borders else "") + '<w:vAlign w:val="center"/>'
    ppr = f'<w:spacing w:before="0" w:after="0" w:line="240" w:lineRule="auto"/><w:jc w:val="{align}"/>'
    return f"<w:tc><w:tcPr>{tcpr}</w:tcPr><w:p><w:pPr>{ppr}</w:pPr>{runs}</w:p></w:tc>"


def row(cells, header=False):
    trpr = "<w:cantSplit/>" + ("<w:tblHeader/>" if header else "")
    return f"<w:tr><w:trPr>{trpr}</w:trPr>{''.join(cells)}</w:tr>"


def interval(lo, hi, d, sig):
    return f"[{num(lo, d)}, {num(hi, d)}]" + ("*" if sig == "*" else "")


def build(ci):
    w = WIDTHS
    # Header row 1: group labels over the SE pair and the interval triple.
    head1 = row([
        cell(run(""), w[0], top=8),
        cell(run(""), w[1], top=8),
        cell(run("Standard error", bold=True), w[2] + w[3], align="center", span=2, top=8, bottom=4),
        cell(run("95% confidence interval", bold=True), sum(w[4:]), align="center", span=3, top=8, bottom=4),
    ], header=True)
    names = ["Coefficient", "Estimate", "Robust", "Bootstrap", "Standard", "Normal bootstrap", "Percentile bootstrap"]
    head2 = row([cell(run(n, bold=True), w[i], align="left" if i == 0 else ("right" if i < 4 else "center"), bottom=8)
                 for i, n in enumerate(names)], header=True)

    body = []
    keys = list(LABELS)
    for k_i, k in enumerate(keys):
        r = ci.loc[k]
        d = 5 if k == "traffic" else 3          # traffic's coefficient is per vehicle, so it is tiny
        dci = 4 if k == "traffic" else 2         # 4, not 5: a 5-decimal interval wraps in its column
        vals = [num(r.coef, d), num(r.se_std, d), num(r.se_boot, d),
                interval(r.std_lo, r.std_hi, dci, r.sig_std),
                interval(r.norm_lo, r.norm_hi, dci, r.sig_norm),
                interval(r.pct_lo, r.pct_hi, dci, r.sig_pct)]
        last = 8 if k_i == len(keys) - 1 else None
        body.append(row([cell(run(LABELS[k]), w[0], align="left", bottom=last)] +
                        [cell(run(v), w[i + 1], align="right" if i < 3 else "center", bottom=last)
                         for i, v in enumerate(vals)]))

    grid = "".join(f'<w:gridCol w:w="{x}"/>' for x in w)
    tblpr = ('<w:tblW w:w="9360" w:type="dxa"/><w:jc w:val="center"/><w:tblLayout w:type="fixed"/>'
             '<w:tblBorders><w:top w:val="nil"/><w:left w:val="nil"/><w:bottom w:val="nil"/><w:right w:val="nil"/>'
             '<w:insideH w:val="nil"/><w:insideV w:val="nil"/></w:tblBorders>'
             '<w:tblCellMar><w:top w:w="25" w:type="dxa"/><w:left w:w="80" w:type="dxa"/>'
             '<w:bottom w:w="25" w:type="dxa"/><w:right w:w="80" w:type="dxa"/></w:tblCellMar>')
    table = f"<w:tbl><w:tblPr>{tblpr}</w:tblPr><w:tblGrid>{grid}</w:tblGrid>{head1}{head2}{''.join(body)}</w:tbl>"

    p_title = ('<w:p><w:pPr><w:keepNext/><w:spacing w:before="0" w:after="100" w:line="240" w:lineRule="auto"/>'
               '<w:jc w:val="left"/></w:pPr>' + run("Table 3. ", bold=True, sz=22) +
               run("95% confidence intervals for the development-sample coefficients: standard vs. bootstrap", sz=22) + "</w:p>")
    note = "† Entered as log(1 + x). * Interval excludes zero."
    p_note = ('<w:p><w:pPr><w:spacing w:before="80" w:after="0" w:line="240" w:lineRule="auto"/><w:jc w:val="both"/></w:pPr>'
              + run("Note. ", italic=True) + run(note) + "</w:p>")
    sect = ('<w:sectPr><w:pgSz w:w="12240" w:h="15840"/><w:pgMar w:top="1440" w:right="1440" w:bottom="1440" '
            'w:left="1440" w:header="720" w:footer="720" w:gutter="0"/></w:sectPr>')
    return ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'
            f"{p_title}{table}{p_note}{sect}</w:body></w:document>")


PACKAGE = {
    "[Content_Types].xml": (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        '<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/></Types>'),
    "_rels/.rels": (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>'),
    "word/_rels/document.xml.rels": (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/></Relationships>'),
    "word/styles.xml": (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f'<w:docDefaults><w:rPrDefault><w:rPr>{FONT}<w:sz w:val="22"/><w:szCs w:val="22"/><w:lang w:val="en-US"/></w:rPr></w:rPrDefault>'
        '<w:pPrDefault><w:pPr><w:spacing w:after="0" w:line="240" w:lineRule="auto"/></w:pPr></w:pPrDefault></w:docDefaults>'
        '<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/></w:style></w:styles>'),
}


def main():
    ci = pd.read_csv(SRC, index_col=0, keep_default_na=False, na_values=[""])
    ci[["sig_std", "sig_norm", "sig_pct"]] = ci[["sig_std", "sig_norm", "sig_pct"]].fillna("")
    missing = set(LABELS) - set(ci.index)
    if missing:
        raise SystemExit(f"{SRC.name} is missing rows: {sorted(missing)}")
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for name, xml in PACKAGE.items():
            z.writestr(name, xml)
        z.writestr("word/document.xml", build(ci))
    print(f"wrote {OUT.relative_to(ROOT)}")
    figure(ci)
    print(f"wrote {FIG.relative_to(ROOT)}")


def figure(ci):
    """The three intervals per slope coefficient; the intercept is left out, as in the notebook."""
    plt.rcParams["font.family"] = ["Times New Roman", "DejaVu Serif"]
    order = [k for k in LABELS if k != "const"][::-1]          # Table order, top to bottom
    xlim = (-4.5, 3.2)
    methods = [(0.25, "std", "Standard (robust SE)", "#4C72B0"),
               (0.0, "norm", "Normal bootstrap", "#55A868"),
               (-0.25, "pct", "Percentile bootstrap", "#DD8452")]
    fig, ax = plt.subplots(figsize=(7.5, 7))
    for off, m, lab, col in methods:
        for y, k in enumerate(order):
            lo, hi = ci.loc[k, f"{m}_lo"], ci.loc[k, f"{m}_hi"]
            ax.hlines(y + off, max(lo, xlim[0]), min(hi, xlim[1]), color=col, lw=2.2,
                      label=lab if y == 0 else None)
            ax.plot(ci.loc[k, "coef"], y + off, "o", color=col, ms=3.5)
            for end, edge, mark in ((lo, xlim[0], "<"), (hi, xlim[1], ">")):
                if (end < edge) if mark == "<" else (end > edge):
                    ax.plot(edge, y + off, mark, color=col, ms=6, clip_on=False)
    ax.axvline(0, color="grey", lw=0.8, ls="--")
    ax.set_xlim(*xlim)
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([LABELS[k] for k in order])
    ax.set_xlabel("Coefficient (log-odds) with 95% confidence interval")
    ax.legend(loc="lower right", frameon=False)
    ax.set_title(FIG_TITLE, fontsize=12, fontweight="bold", loc="left", x=-0.40, pad=12)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
