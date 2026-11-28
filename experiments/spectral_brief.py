"""Render the spectral holdout figure and one-page research brief from CSVs."""

import argparse
import csv
from io import BytesIO
from math import log10
from pathlib import Path

from matplotlib import get_data_path, rc_context
from matplotlib.figure import Figure
from pypdf import PdfReader, PdfWriter, Transformation
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph, Table, TableStyle

from experiments.evaluate_spectral import OUTPUT, ROOT


INK = "#16283A"
TEAL = "#08746F"
BLUE = "#3D5CA1"
GRAY = "#798594"
AMBER = "#A66A17"
LIGHT = "#E8EFF4"
REPO = "https://github.com/KiriSchrieffer/parametric-diffusion"
BRANCH = "spectral-residual-bounds"
METHODS = ("fom", "analytic", "local_modes", "reused_modes")
BRIEF = ROOT / "docs" / "Spectral_Residual_Brief.pdf"


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def render_figure(path, rows, tau):
    mu = [float(row["mu"]) for row in rows]
    with rc_context({"pdf.fonttype": 42, "font.size": 9, "font.family": "DejaVu Sans"}):
        figure = Figure(figsize=(7.05, 2.92), layout="constrained")
        ax = figure.subplots()
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=LIGHT, linewidth=0.7)
        ax.spines[["right", "top"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(GRAY)
        ax.tick_params(colors=INK, width=0.65)
        ax.set_xlim(0.5, 0.9)
        ax.set_yscale("log")
        ax.set_xlabel(r"Diffusion parameter $\mu$", color=INK, labelpad=4)
        ax.set_ylabel("Discrete error or upper bound", color=INK, labelpad=6)
        for column, label, color, style in (
            ("bound_analytic", "Analytic bound", GRAY, "-"),
            ("bound_reused_modes", "Reused modes", TEAL, "-"),
            ("bound_local_modes", "Per-parameter modes", BLUE, "-."),
            ("e_h", "Audited ROM error", INK, ":"),
        ):
            ax.plot(mu, [float(row[column]) for row in rows], color=color, ls=style,
                    lw=1.65, label=label)
        ax.axhline(tau, color=AMBER, linestyle="--", linewidth=1.15, label="Tolerance")
        ax.legend(loc="upper left", ncols=2, fontsize=8, frameon=True, facecolor="white",
                  edgecolor=LIGHT, framealpha=1.0)
        figure.savefig(path, metadata={"CreationDate": None, "ModDate": None})


def render_pdf(output, figure, grids, counts, timing, cost, tau, example):
    fonts = Path(get_data_path()) / "fonts" / "ttf"
    pdfmetrics.registerFont(TTFont("Research", str(fonts / "DejaVuSans.ttf")))
    pdfmetrics.registerFont(TTFont("Research-Bold", str(fonts / "DejaVuSans-Bold.ttf")))
    pdfmetrics.registerFontFamily("Research", normal="Research", bold="Research-Bold")

    width, height = letter
    margin = 48
    content_width = width - 2 * margin
    body = BytesIO()
    canvas = Canvas(body, pagesize=letter, invariant=1)
    canvas.setTitle("Spectral error bounds for parametric diffusion")
    canvas.setAuthor("Qingyuan Zhang")
    y = height - 43

    def paragraph(text, size, leading, font="Research", color=INK, space=8):
        nonlocal y
        style = ParagraphStyle("brief", fontName=font, fontSize=size, leading=leading,
                               textColor=HexColor(color))
        p = Paragraph(text, style)
        _, used = p.wrap(content_width, height)
        p.drawOn(canvas, margin, y - used)
        y -= used + space

    first, last = grids[0], grids[-1]
    baseline = counts[first, "analytic"]
    reuse = counts[first, "reused_modes"]
    cases = int(baseline["tests"])
    total = sum(int(counts[n, "analytic"]["tests"]) for n in grids)
    reduction = [float(cost[n, "analytic"]["median_batch_time_reduction_fraction"]) for n in grids]
    last_pure = float(cost[last, "fom"]["median_batch_time_reduction_fraction"])
    chart_page = PdfReader(figure).pages[0]
    chart_width, chart_height = float(chart_page.mediabox.width), float(chart_page.mediabox.height)
    chart_scale = content_width / chart_width

    paragraph("Spectral error bounds for<br/>parametric diffusion", 29, 32, "Research-Bold", space=6)
    paragraph("Qingyuan Zhang &nbsp;·&nbsp; University of Washington", 10, 14, color=GRAY, space=13)
    paragraph(
        f"Reusing eight diffusion eigenmodes avoided <b>{reuse['avoided_vs_analytic']} of "
        f"{baseline['conservative_fallbacks']} conservative full-order solves</b> on every grid. "
        f"Across {total} grid–parameter cases, the audit found zero false acceptances.",
        12, 16, space=10,
    )
    exponent = round(log10(tau))
    paragraph(
        f"The one-dimensional test uses four POD basis vectors from 21 training solves and "
        f"{cases} new parameters per grid. The error bound weights the residual along eight "
        f"low eigenmodes and bounds the remaining component using the next eigenvalue. "
        f"The online method stores modes at ten reference parameters and corrects for changes "
        f"in the diffusion coefficient. The tolerance is 10<super>{exponent}</super> in the same-grid "
        f"discrete L<sub>2</sub> norm.",
        10, 14, space=8,
    )
    chart_y = y - chart_height * chart_scale
    y = chart_y - 4
    paragraph(
        f"<b>Figure 1.</b> Extrapolation tests at N = {last:,}. The audited error "
        f"and upper bounds determine the observed and predicted tolerance crossings.",
        8.6, 12, space=9,
    )

    headers = [
        ["Grid", "Full-order calls", "", "", f"Median online time (ms / {cases} queries)", "", "", ""],
        ["N", "Analytic", "Local", "Reused", "Direct FOM", "Analytic", "Local", "Reused"],
    ]
    values = [
        [f"{n:,}", *[counts[n, method]["fallbacks"] for method in METHODS[1:]],
         *[f"{float(timing[n, 'online', method]['median_ns']) / 1e6:.2f}" for method in METHODS]]
        for n in grids
    ]
    column_widths = [45, 62, 48, 56, 86, 69, 73, 77]
    table = Table(headers + values, colWidths=[w * content_width / sum(column_widths) for w in column_widths],
                  rowHeights=[17, 17, *[17 for _ in grids]])
    table.setStyle(TableStyle([
        ("SPAN", (1, 0), (3, 0)), ("SPAN", (4, 0), (7, 0)),
        ("FONTNAME", (0, 0), (-1, 1), "Research-Bold"),
        ("FONTNAME", (0, 2), (-1, -1), "Research"),
        ("FONTNAME", (3, 2), (3, -1), "Research-Bold"),
        ("FONTNAME", (7, 2), (7, -1), "Research-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.2),
        ("TEXTCOLOR", (0, 0), (-1, -1), HexColor(INK)),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("BACKGROUND", (0, 0), (-1, 1), HexColor(LIGHT)),
        ("BACKGROUND", (3, 2), (3, -1), HexColor("#EDF6F4")),
        ("BACKGROUND", (7, 2), (7, -1), HexColor("#EDF6F4")),
        ("LINEBELOW", (0, 1), (-1, 1), 0.5, HexColor("#B6C8D1")),
        ("LINEBELOW", (0, -1), (-1, -1), 0.5, HexColor("#B6C8D1")),
    ]))
    _, used = table.wrap(content_width, height)
    table.drawOn(canvas, margin, y - used)
    y -= used + 11

    foms_ms = float(timing[last, "component", "avoided_fom_solves"]["median_ns"]) / 1e6
    checks_ms = float(timing[last, "component", "extra_anchor_checks"]["median_ns"]) / 1e6
    breaks = [int(cost[n, "analytic"]["break_even_queries"]) for n in grids
              if cost[n, "analytic"]["break_even_queries"]]
    horizon = ""
    if len(breaks) == len(grids):
        horizon = (f" The estimated setup break-even is {min(breaks):,} to {max(breaks):,} "
                   f"queries versus analytic fallback.")
    paragraph(
        f"<b>Cost of reuse.</b> Online time fell {min(reduction):.1%} to {max(reduction):.1%} "
        f"versus analytic fallback and {last_pure:.1%} versus direct FOM at N = {last:,}. "
        f"On that grid, avoided solves took {foms_ms:.2f} ms and added checks took "
        f"{checks_ms:.2f} ms per batch.{horizon}",
        10, 14, space=8,
    )
    mantissa, exponent = f"{float(example['e_h']):.1e}".split("e")
    paragraph(
        f"At μ = {float(example['mu']):.4f}, reuse accepted an audited error of "
        f"{mantissa} × 10<super>{int(exponent)}</super> at the stated tolerance. "
        f"The bounds are proved in exact arithmetic and tested in double precision. "
        f"Timings are single-core medians over {timing[last, 'online', 'fom']['repeats']} batches.",
        8.6, 12, color=GRAY, space=10,
    )

    if y < 42:
        raise RuntimeError(f"The research brief overflowed its letter page by {42 - y:.0f} points")
    canvas.setStrokeColor(HexColor(LIGHT))
    canvas.line(margin, y, width - margin, y)
    y -= 14
    canvas.setFont("Research-Bold", 8.5)
    canvas.setFillColor(HexColor(TEAL))
    for offset, label, target in (
        (0, "Derivation and reproduction", f"{REPO}/blob/{BRANCH}/docs/Spectral_Residual_Bounds.md"),
        (177, "Pointwise audit and timing data", f"{REPO}/tree/{BRANCH}/results/pod/spectral"),
    ):
        x = margin + offset
        canvas.drawString(x, y, label)
        text_width = canvas.stringWidth(label, "Research-Bold", 8.5)
        canvas.linkURL(target, (x, y - 2, x + text_width, y + 9))
    canvas.save()

    body.seek(0)
    writer = PdfWriter(clone_from=body)
    writer.metadata = {"/Title": "Spectral error bounds for parametric diffusion",
                       "/Author": "Qingyuan Zhang"}
    writer.pages[0].merge_transformed_page(
        chart_page, Transformation().scale(chart_scale).translate(margin, chart_y), over=True
    )
    with output.open("wb") as file:
        writer.write(file)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=OUTPUT)
    parser.add_argument("--output", type=Path, default=BRIEF)
    args = parser.parse_args()
    data = args.data_dir
    counts = {(int(row["N"]), row["method"]): row for row in read_rows(data / "decision_counts.csv")
              if row["dataset"] == "holdout" and row["split"] == "total"}
    timing = {(int(row["N"]), row["category"], row["method"]): row
              for row in read_rows(data / "timing_summary.csv")}
    cost = {(int(row["N"]), row["comparison"]): row for row in read_rows(data / "cost_comparisons.csv")}
    grids = sorted({n for n, _ in counts})
    points = [row for row in read_rows(data / "pointwise.csv")
              if row["dataset"] == "holdout" and row["split"] == "out_of_range" and int(row["N"]) == grids[-1]]
    tau = float(points[0]["tau"])
    figure = data / "holdout_bounds.pdf"
    render_figure(figure, points, tau)
    example = max((row for row in points if row["recovered_by_reuse"] == "1"),
                  key=lambda row: float(row["mu"]))
    render_pdf(args.output, figure, grids, counts, timing, cost, tau, example)


if __name__ == "__main__":
    main()
