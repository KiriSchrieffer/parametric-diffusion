"""Generate an editable HTML brief and lay it out as a one-page PDF."""

from html import escape
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree

from matplotlib import get_data_path
from pypdf import PdfReader, PdfWriter, Transformation
from reportlab.lib.colors import HexColor
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph, Table, TableStyle


def scientific_html(value):
    mantissa, exponent = f"{value:.4e}".split("e")
    mantissa = mantissa.rstrip("0").rstrip(".")
    power = f"10<sup>{int(exponent)}</sup>"
    return power if mantissa == "1" else f"{mantissa} × {power}"


def example_sentence(row):
    error = scientific_html(row["e_ROM"])
    bound = scientific_html(row["Delta"])
    bound_relation = "≤" if row["Delta"] <= row["tau"] else "&gt;"
    error_relation = "≤" if row["e_ROM"] <= row["tau"] else "&gt;"
    outcomes = {
        "unnecessary_fallback": "a conservative fallback",
        "necessary_fallback": "a necessary fallback",
        "correct_accept": "a correct acceptance",
        "false_accept": "a false acceptance",
    }
    return (
        f"At μ = {row['mu']:g}, Δ = {bound} {bound_relation} τ and "
        f"e<sub>ROM</sub> = {error} {error_relation} τ indicate {outcomes[row['audit_class']]}."
    )


def render_brief(config, rows, totals):
    _, outside, overall = totals
    groups = ("In range", "Out of range", "Total")
    count_fields = (
        "tests", "accepted", "fallbacks", "false_accepts",
        "necessary_fallbacks", "unnecessary_fallbacks",
    )
    table_rows = "\n".join(
        f"<tr><td>{group}</td>"
        + "".join(f"<td>{total[field]}</td>" for field in count_fields)
        + "</tr>"
        for group, total in zip(groups, totals, strict=True)
    )
    by_mu = {row["mu"]: row for row in rows}
    training = config["parameters"]["training"]
    tau = scientific_html(config["tau"])
    conservative = outside["unnecessary_fallbacks"]
    fallbacks = outside["fallbacks"]
    percentage = f" ({conservative / fallbacks:.0%} of those fallbacks)" if fallbacks else ""
    passed = sum(row["final_within_tolerance"] for row in rows)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Residual-based fallback for parametric diffusion</title>
  <style>
    @page {{ size: letter; margin: 0.6in; }}
    body {{ margin: 2.5rem auto; max-width: 7.3in; padding: 0 1rem;
            color: #152632; font: 11pt/1.4 Georgia, serif; }}
    h1 {{ font: bold 20pt/1.2 system-ui, sans-serif; margin: 0 0 0.6rem; }}
    p {{ margin: 0 0 0.55rem; }}
    .byline {{ font: 11pt/1.3 system-ui, sans-serif; color: #475863; margin-bottom: 0.9rem; }}
    .equation {{ text-align: center; }}
    figure {{ margin: 0.8rem 0; }}
    object {{ display: block; width: 100%; aspect-ratio: 7.2 / 3.8; }}
    figcaption {{ margin-top: 0.2rem; font-size: 9pt; }}
    table {{ width: 100%; border-collapse: collapse; margin: 0.6rem 0 0.8rem;
             font: 9pt/1.2 system-ui, sans-serif; }}
    caption {{ text-align: left; font-weight: bold; margin-bottom: 0.3rem; }}
    th, td {{ text-align: center; padding: 0.4rem 0.18rem; }}
    th {{ background: #eaf0f4; }}
    th:first-child, td:first-child {{ text-align: left; padding-left: 0.5rem; }}
    tbody tr:last-child {{ border-top: 1px solid #aab6c0; font-weight: bold; }}
    @media print {{ body {{ margin: 0; max-width: none; padding: 0; }} }}
  </style>
</head>
<body>
  <h1>Residual-based fallback for parametric diffusion</h1>
  <p class="byline">Qingyuan Zhang</p>
  <p>Can a residual bound certify a reduced solution at an unseen parameter?
     I study steady diffusion on 0 &lt; x &lt; 1 with unit forcing and zero boundary values.</p>
  <p class="equation">−(a u′)′ = 1, &#160; a(x; μ) = 1 + μ sin(2πx), &#160; u(0) = u(1) = 0.</p>
  <p>Conservative finite differences give a full-order model (FOM) A<sub>h</sub>u = b
     on N = {config['N']} equal subintervals with h = 1/{config['N']}.
     Proper orthogonal decomposition (POD) of {len(training)}
     FOM snapshots over μ ∈ [{min(training):g}, {max(training):g}] supplies {config['k']} modes for
     a Galerkin reduced-order model (ROM). The policy accepts the ROM when the residual bound
     Δ = √h ‖b − A<sub>h</sub>u<sub>ROM</sub>‖<sub>2</sub>/α<sub>h</sub> satisfies Δ ≤ τ = {tau}
     and solves the FOM otherwise. Here α<sub>h</sub> lower-bounds the smallest eigenvalue of
     A<sub>h</sub>. I compare the ROM and the returned solution with the same-grid FOM
     using the absolute discrete error
     e = √h ‖u<sub>FOM</sub> − u<sub>candidate</sub>‖<sub>2</sub>.</p>
  <figure>
    <object data="../results/pod/fallback/fallback_decisions.pdf" type="application/pdf">
      <a href="../results/pod/fallback/fallback_decisions.pdf">Open the decision figure</a>
    </object>
    <figcaption><b>Figure 1.</b> Filled markers show the ROM error before fallback and identify
      the online decision. Hollow diamonds show Δ. The dashed line is τ, and the dotted line
      marks the training boundary.</figcaption>
  </figure>
  <table>
    <caption>Decision audit by test split</caption>
    <thead><tr>
      <th>Test split</th><th>Tested</th><th>Accepted</th><th>Fallbacks</th>
      <th>False<br />accepts</th><th>Necessary<br />fallbacks</th>
      <th>Conservative<br />fallbacks</th>
    </tr></thead>
    <tbody>
{table_rows}
    </tbody>
  </table>
  <p>Of the {fallbacks} out-of-range fallbacks, {outside['necessary_fallbacks']} were necessary
     and <b>{conservative}{percentage}</b> were conservative because the ROM already met tolerance.
     The returned solution met the tolerance at {passed} of {overall['tests']} held-out points.</p>
  <p>{example_sentence(by_mu[0.74])} {example_sentence(by_mu[0.76])}</p>
</body>
</html>
"""


def markup(element):
    return escape(element.text or "") + "".join(
        ElementTree.tostring(child, encoding="unicode") for child in element
    )


def compile_brief(source):
    """Typeset the saved HTML source and embed its figure as vector PDF content."""
    body = ElementTree.parse(source).find("body")
    fonts = Path(get_data_path()) / "fonts" / "ttf"
    for name, filename in (
        ("BriefSerif", "DejaVuSerif.ttf"),
        ("BriefSerifBold", "DejaVuSerif-Bold.ttf"),
        ("BriefSans", "DejaVuSans.ttf"),
        ("BriefSansBold", "DejaVuSans-Bold.ttf"),
    ):
        pdfmetrics.registerFont(TTFont(name, str(fonts / filename)))
    pdfmetrics.registerFontFamily("BriefSerif", normal="BriefSerif", bold="BriefSerifBold")

    ink = HexColor("#152632")
    base = ParagraphStyle("body", fontName="BriefSerif", fontSize=10.2, leading=14, textColor=ink)
    title = ParagraphStyle("title", parent=base, fontName="BriefSansBold", fontSize=19, leading=24)
    byline = ParagraphStyle("byline", parent=base, fontName="BriefSans", textColor=HexColor("#475863"))
    equation = ParagraphStyle("equation", parent=base, alignment=TA_CENTER)
    caption = ParagraphStyle("caption", parent=base, fontSize=8.7, leading=11.3)
    table_text = ParagraphStyle("table", parent=caption, fontName="BriefSans")
    table_bold = ParagraphStyle("table bold", parent=table_text, fontName="BriefSansBold")
    table_number = ParagraphStyle("table number", parent=table_text, alignment=TA_CENTER)
    table_heading = ParagraphStyle("table heading", parent=table_bold, alignment=TA_CENTER)

    margin = 43
    width = letter[0] - 2 * margin
    cursor = letter[1] - margin
    buffer = BytesIO()
    canvas = Canvas(buffer, pagesize=letter, invariant=1)
    chart_page = None
    chart_position = None

    def place_paragraph(element, style, space_after):
        nonlocal cursor
        paragraph = Paragraph(markup(element), style)
        _, height = paragraph.wrap(width, cursor - margin)
        cursor -= height
        paragraph.drawOn(canvas, margin, cursor)
        cursor -= space_after

    for block in body:
        if block.tag == "h1":
            place_paragraph(block, title, 4)
        elif block.tag == "p":
            styles = {"byline": byline, "equation": equation}
            place_paragraph(block, styles.get(block.get("class"), base), 5)
        elif block.tag == "figure":
            chart_path = source.parent / block.find("object").get("data")
            chart_page = PdfReader(chart_path).pages[0]
            scale = width / float(chart_page.mediabox.width)
            cursor -= 3 + scale * float(chart_page.mediabox.height)
            chart_position = Transformation().scale(scale).translate(margin, cursor)
            cursor -= 4
            place_paragraph(block.find("figcaption"), caption, 9)
        elif block.tag == "table":
            place_paragraph(block.find("caption"), table_bold, 4)
            table_rows = block.findall("./thead/tr") + block.findall("./tbody/tr")
            cells = []
            for index, row in enumerate(table_rows):
                bold = index in (0, len(table_rows) - 1)
                text_style, number_style = (table_bold, table_heading) if bold else (table_text, table_number)
                cells.append([
                    Paragraph(markup(cell), text_style if column == 0 else number_style)
                    for column, cell in enumerate(row)
                ])
            fractions = (0.17, 0.10, 0.12, 0.13, 0.13, 0.17, 0.18)
            table = Table(cells, colWidths=[width * fraction for fraction in fractions])
            edge = HexColor("#aab6c0")
            table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), HexColor("#eaf0f4")),
                ("LINEBELOW", (0, 0), (-1, 0), 0.5, edge),
                ("LINEABOVE", (0, -1), (-1, -1), 0.5, edge),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]))
            _, height = table.wrap(width, cursor - margin)
            cursor -= height
            table.drawOn(canvas, margin, cursor)
            cursor -= 9

    if cursor < margin or chart_page is None:
        raise RuntimeError("The research brief must fit on one page and include the main figure")
    canvas.showPage()
    canvas.save()
    document = PdfWriter()
    first_page = document.add_page(PdfReader(buffer).pages[0])
    first_page.merge_transformed_page(chart_page, chart_position)
    first_page.compress_content_streams()
    document.add_metadata({
        "/Title": body.findtext("h1"), "/Author": body.findtext("p[@class='byline']", default=""),
    })
    with source.with_suffix(".pdf").open("wb") as handle:
        document.write(handle)


if __name__ == "__main__":
    compile_brief(Path(__file__).resolve().parents[1] / "docs" / "POD_Fallback_Brief.html")
