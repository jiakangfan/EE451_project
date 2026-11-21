"""Export a Markdown report to PDF (via HTML + headless Chrome).

    venv/bin/python tools/export_report.py docs/REPORT.md          # -> docs/REPORT.pdf
    venv/bin/python tools/export_report.py docs/REPORT_full.md

The HTML is written next to the Markdown file so relative image paths keep working.
"""
import os
import subprocess
import sys

import markdown

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
CSS = """
body { font-family: -apple-system, "PingFang SC", "Helvetica Neue", Arial, sans-serif; font-size: 11pt;
       line-height: 1.55; color: #1f1f1e; max-width: 760px; margin: 0 auto; }
h1 { font-size: 20pt; margin-bottom: 4px; } h2 { font-size: 14pt; margin-top: 22px; border-bottom: 1px solid #ddd; }
h3 { font-size: 12pt; }
table { border-collapse: collapse; margin: 10px 0; font-size: 10pt; }
th, td { border: 1px solid #ccc; padding: 4px 8px; text-align: left; vertical-align: top; }
th { background: #f2f2ee; }
img { max-width: 100%; display: block; margin: 8px auto; }
code { background: #f2f2ee; padding: 0 3px; border-radius: 3px; font-size: 9.5pt; }
blockquote { color: #555; border-left: 3px solid #ccc; margin: 8px 0; padding-left: 10px; }
@page { size: A4; margin: 16mm 14mm; }
"""


def main(md_path):
    md_path = os.path.abspath(md_path)
    base = os.path.splitext(md_path)[0]
    with open(md_path, encoding="utf-8") as f:
        lines = f.read().split("\n")
    # python-markdown needs a blank line before a list that follows a paragraph line
    fixed = []
    for ln in lines:
        is_item = ln.lstrip().startswith(("- ", "* ")) or ln.lstrip()[:3].rstrip(".").isdigit() and ". " in ln[:5]
        if is_item and fixed and fixed[-1].strip() and not fixed[-1].lstrip().startswith(("- ", "* ", "|")) \
                and not fixed[-1].lstrip()[:1].isdigit() and not ln.startswith(" "):
            fixed.append("")
        fixed.append(ln)
    body = markdown.markdown("\n".join(fixed), extensions=["tables", "fenced_code", "sane_lists"])
    html_path = base + ".export.html"
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(f"<!doctype html><html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{body}</body></html>")
    pdf_path = base + ".pdf"
    subprocess.run([CHROME, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf_path}", "file://" + html_path],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    os.remove(html_path)
    print(pdf_path)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "docs/REPORT.md")
