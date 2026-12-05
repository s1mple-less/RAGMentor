"""Assemble report chapters into a print-ready HTML and PDF.

Chapters are plain Markdown files under chapters/, concatenated in filename
order. The Markdown subset supported here is the one the report uses:
headings, paragraphs, bullet/numbered lists, tables, fenced code, blockquotes,
horizontal rules, images and inline bold/code/links. PDF printing uses the
locally installed Edge in headless mode, so no extra Python packages are needed.
"""

import argparse
import html
import re
import shutil
import subprocess
import sys
from pathlib import Path

PRINT_CSS = """
@page { size: A4; margin: 18mm 16mm 16mm 16mm; }
body { font-family: "Microsoft YaHei", "SimSun", sans-serif; font-size: 10.5pt;
       line-height: 1.55; color: #1a1a1a; max-width: 180mm; margin: 0 auto; }
h1 { font-size: 17pt; margin: 16pt 0 8pt; }
h2 { font-size: 13pt; margin: 14pt 0 6pt; }
h3 { font-size: 11.5pt; margin: 10pt 0 4pt; }
.pagebreak { page-break-after: always; }
p { margin: 0 0 6pt; text-align: justify; }
ul, ol { margin: 0 0 6pt; padding-left: 18pt; }
li { margin-bottom: 2pt; }
table { border-collapse: collapse; width: 100%; margin: 6pt 0 10pt; font-size: 9pt; }
th, td { border: 0.5pt solid #999; padding: 3pt 5pt; text-align: left; vertical-align: top; }
th { background: #f0f0f0; }
code { font-family: Consolas, "Courier New", monospace; font-size: 9pt;
       background: #f4f4f4; padding: 0 2pt; }
pre { background: #f4f4f4; padding: 6pt; overflow-x: auto; font-size: 9pt; }
pre code { background: none; padding: 0; }
blockquote { margin: 0 0 6pt; padding-left: 8pt; border-left: 2pt solid #bbb; color: #444; }
img { max-width: 100%; display: block; margin: 6pt auto; }
hr { border: none; border-top: 0.5pt solid #ccc; margin: 10pt 0; }
.meta { color: #666; font-size: 9pt; }
"""

INLINE_CODE = re.compile(r"`([^`]+)`")
BOLD = re.compile(r"\*\*([^*]+)\*\*")
LINK = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
IMAGE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")


def inline(text):
    escaped = html.escape(text)
    escaped = IMAGE.sub(lambda m: '<img alt="{}" src="{}"/>'.format(m.group(1), m.group(2)), escaped)
    escaped = LINK.sub(lambda m: '<a href="{}">{}</a>'.format(m.group(2), m.group(1)), escaped)
    escaped = BOLD.sub(lambda m: "<strong>{}</strong>".format(m.group(1)), escaped)
    return INLINE_CODE.sub(lambda m: "<code>{}</code>".format(m.group(1)), escaped)


def split_row(line):
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def convert(markdown):
    lines = markdown.splitlines()
    output = []
    index = 0
    while index < len(lines):
        line = lines[index]
        stripped = line.strip()
        if not stripped:
            index += 1
            continue
        if stripped == "<!-- pagebreak -->":
            output.append('<div class="pagebreak"></div>')
            index += 1
            continue
        if stripped.startswith("```"):
            block = []
            index += 1
            while index < len(lines) and not lines[index].strip().startswith("```"):
                block.append(html.escape(lines[index]))
                index += 1
            index += 1
            output.append("<pre><code>{}</code></pre>".format("\n".join(block)))
            continue
        if stripped.startswith("#"):
            level = len(stripped) - len(stripped.lstrip("#"))
            text = stripped[level:].strip()
            output.append("<h{0}>{1}</h{0}>".format(level, inline(text)))
            index += 1
            continue
        if stripped in ("---", "***"):
            output.append("<hr/>")
            index += 1
            continue
        if stripped.startswith("|") and index + 1 < len(lines) and set(
                lines[index + 1].strip()) <= set("|-: "):
            header = split_row(stripped)
            index += 2
            body = []
            while index < len(lines) and lines[index].strip().startswith("|"):
                body.append(split_row(lines[index]))
                index += 1
            table = ["<table><thead><tr>"]
            table += ["<th>{}</th>".format(inline(cell)) for cell in header]
            table.append("</tr></thead><tbody>")
            for row in body:
                table.append("<tr>" + "".join(
                    "<td>{}</td>".format(inline(cell)) for cell in row) + "</tr>")
            table.append("</tbody></table>")
            output.append("".join(table))
            continue
        if stripped.startswith(("- ", "* ")):
            items = []
            while index < len(lines) and lines[index].strip().startswith(("- ", "* ")):
                items.append("<li>{}</li>".format(inline(lines[index].strip()[2:])))
                index += 1
            output.append("<ul>{}</ul>".format("".join(items)))
            continue
        if re.match(r"^\d+\.\s", stripped):
            items = []
            while index < len(lines) and re.match(r"^\d+\.\s", lines[index].strip()):
                items.append("<li>{}</li>".format(
                    inline(re.sub(r"^\d+\.\s", "", lines[index].strip()))))
                index += 1
            output.append("<ol>{}</ol>".format("".join(items)))
            continue
        if stripped.startswith(">"):
            items = []
            while index < len(lines) and lines[index].strip().startswith(">"):
                items.append(inline(lines[index].strip().lstrip(">").strip()))
                index += 1
            output.append("<blockquote>{}</blockquote>".format("<br/>".join(items)))
            continue
        paragraph = []
        while index < len(lines) and lines[index].strip() and not lines[index].strip().startswith(
                ("#", "|", "```", "- ", "* ", ">", "---")) and not re.match(
                    r"^\d+\.\s", lines[index].strip()):
            paragraph.append(inline(lines[index].strip()))
            index += 1
        output.append("<p>{}</p>".format(" ".join(paragraph)))
    return "\n".join(output)


def resolve_images(markdown, base_dir):
    def replace(match):
        target = match.group(2)
        if target.startswith(("http://", "https://", "data:")):
            return match.group(0)
        path = (base_dir / target).resolve()
        return "![{}]({})".format(match.group(1), path.as_uri())

    return IMAGE.sub(replace, markdown)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report-dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--no-pdf", action="store_true")
    args = parser.parse_args()
    report_dir = (args.report_dir or Path(__file__).resolve().parent).resolve()
    chapters_dir = report_dir / "chapters"
    chapters = sorted(chapters_dir.glob("*.md"))
    if not chapters:
        raise RuntimeError("No chapters found in " + str(chapters_dir))
    output_html = (args.output or report_dir / "report.html").resolve()

    body = []
    for chapter in chapters:
        markdown = chapter.read_text(encoding="utf-8")
        body.append(convert(resolve_images(markdown, chapter.parent)))
    document = "<!doctype html><html lang=\"zh-CN\"><head><meta charset=\"utf-8\"/>" \
               "<title>课程报告</title><style>{}</style></head><body>{}</body></html>".format(
                   PRINT_CSS, "\n".join(body))
    output_html.write_text(document, encoding="utf-8")
    print("HTML:", output_html)

    if args.no_pdf:
        return
    edge = Path("C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe")
    if not edge.is_file():
        edge = Path("C:/Program Files/Microsoft/Edge/Application/msedge.exe")
    if not edge.is_file():
        print("Edge not found; PDF step skipped", file=sys.stderr)
        return
    pdf_path = output_html.with_suffix(".pdf")
    if pdf_path.exists():
        pdf_path.unlink()
    profile = report_dir / ".edge-profile"
    result = subprocess.run(
        [str(edge), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
         "--user-data-dir=" + str(profile),
         "--print-to-pdf=" + str(pdf_path), output_html.as_uri()],
        capture_output=True, text=True, timeout=180)
    if not pdf_path.is_file():
        raise RuntimeError("PDF not produced: " + (result.stderr or result.stdout))
    shutil.rmtree(profile, ignore_errors=True)
    print("PDF:", pdf_path, pdf_path.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
