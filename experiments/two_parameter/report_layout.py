"""Printable research reports with embedded scientific figures and local CJK fonts."""

import base64
import csv
import html
import io
import os
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/"results/two_parameter"
FONT = Path(os.environ.get("WINDIR","C:/Windows"))/"Fonts/msyh.ttc"
if FONT.is_file():
    font_manager.fontManager.addfont(str(FONT))
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(FONT)).get_name()
plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.edgecolor":"#74858a","axes.labelcolor":"#283b41",
                     "xtick.color":"#46595f","ytick.color":"#46595f","svg.fonttype":"path"})
COLORS = {"A":"#146564","B":"#385782","AB":"#b04c2e"}


def rows(name):
    with (OUT/name).open(encoding="utf-8-sig",newline="") as stream:
        return list(csv.DictReader(stream))


def table(head, body):
    header = "".join(f"<th>{v}</th>" for v in head)
    data = "".join("<tr>"+"".join(f"<td>{v}</td>" for v in row)+"</tr>" for row in body)
    return f"<table><thead><tr>{header}</tr></thead><tbody>{data}</tbody></table>"


def svg_image(fig, alt):
    buf = io.BytesIO()
    fig.savefig(buf, format="svg", bbox_inches="tight", pad_inches=0.05, dpi=170)
    plt.close(fig)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f'<img class="plot" alt="{html.escape(alt)}" src="data:image/svg+xml;base64,{encoded}">'


def page(title, body, short, ix, total):
    return (f'<section class="page"><header><b>Parametric Diffusion</b><span>{short}　·　2026.12.08</span></header>'
            f'<main><h1>{title}</h1>{body}</main><footer><span>一维参数化扩散研究</span>'
            f'<span>{ix} / {total}</span></footer></section>')


CSS = """
@page { size:A4; margin:0 }
* { box-sizing:border-box }
body { margin:0; color:#162e32; font-family:'Microsoft YaHei','Noto Sans CJK SC',sans-serif;
       font-size:10pt; font-weight:400; line-height:1.62; font-variant-numeric:tabular-nums }
.page { width:210mm; height:297mm; padding:12mm 16mm 15mm; position:relative; break-after:page }
.page:last-child { break-after:auto }
header,footer { display:flex; justify-content:space-between; align-items:center; font-size:8.5pt; color:#46636a }
header { border-bottom:0.75pt solid #52787b; padding-bottom:2.8mm; margin-bottom:5mm }
header b { font-family:'Segoe UI',sans-serif; font-size:11pt; color:#145d5d; letter-spacing:.025em }
footer { position:absolute; bottom:9mm; left:16mm; right:16mm; border-top:.6pt solid #b8c8c6; padding-top:2mm }
h1 { margin:0 0 3mm; font-size:24pt; font-weight:700; letter-spacing:-.04em; line-height:1.32 }
h2 { margin:5mm 0 1.4mm; font-size:13.5pt; line-height:1.4; color:#145d5d }
p { margin:1.3mm 0 2.2mm }
.lead { font-size:12.3pt; line-height:1.62; margin:2mm 0 4mm }
.note, .caption { font-size:8.5pt; color:#445d63; line-height:1.54; }
.caption {margin:1mm 0 2.5mm}
.formula { font-family:'Cambria Math','Segoe UI','Microsoft YaHei',sans-serif; font-size:12pt;
           line-height:1.6; padding:2mm 3.5mm; margin:2mm 0; border-left:2pt solid #4c8c86; background:#f0f6f4 }
table { border-collapse:collapse; width:100%; font-size:9.1pt; line-height:1.45; margin:1.5mm 0 2.2mm }
th,td { vertical-align:middle; padding:1.8mm 1.6mm; border-bottom:.5pt solid #d4dfdd; text-align:right; }
th:first-child,td:first-child {text-align:left}
th { background:#edf3f2; color:#2e5659; font-weight:600; border-top:.8pt solid #93b0ac }
.compact table {font-size:8.6pt} .compact th,.compact td {padding:1.2mm 1.3mm}
b {font-weight:700} .plot {display:block; max-width:100%; width:100%; margin:2mm auto}
.map .plot { width:auto; height:91mm; max-width:100% }
code { font-family:Consolas,monospace; font-size:.91em; overflow-wrap:anywhere; }
.file {color:#234f55}
"""


def render(filename, title, pages):
    from playwright.sync_api import sync_playwright
    tmp = ROOT/"tmp/pdfs"
    tmp.mkdir(parents=True,exist_ok=True)
    output = ROOT/"output/pdf"
    output.mkdir(parents=True,exist_ok=True)
    content = '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><title>'+title+'</title><style>'+CSS+'</style></head><body>'+"".join(pages)+'</body></html>'
    (tmp/f"{filename}.html").write_text(content,encoding="utf-8")
    choices = [os.environ.get("PD_BROWSER"),shutil.which("msedge"),shutil.which("chromium"),
               r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"]
    executable = next((p for p in choices if p and Path(p).is_file()),None)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=executable,headless=True,
                                     args=["--disable-background-networking", "--disable-gpu"])
        tab = browser.new_page()
        tab.set_content(content,wait_until="load")
        tab.emulate_media(media="print")
        tab.evaluate("document.fonts.ready")
        gaps = tab.locator(".page").evaluate_all(
            "els => els.map(e => e.querySelector('footer').getBoundingClientRect().top - "
            "e.querySelector('main').getBoundingClientRect().bottom)")
        if min(gaps)<5:
            raise ValueError(f"Report content reaches the footer: {gaps}")
        tab.pdf(path=str(output/f"{filename}.pdf"),print_background=True,prefer_css_page_size=True)
        browser.close()
    print(filename, "footer clearances in pixels", [round(x) for x in gaps])
