"""Build paper/worried_doctors.pdf from paper/worried_doctors.md.

No TeX toolchain is assumed. Markdown -> HTML (python-markdown) -> PDF (headless Chrome).

    pip install markdown
    python paper/build.py
"""
import pathlib
import subprocess
import sys

import markdown

HERE = pathlib.Path(__file__).resolve().parent
SRC = HERE / "worried_doctors.md"
HTML = HERE / "worried_doctors.html"
PDF = HERE / "worried_doctors.pdf"
CHROME_CANDIDATES = [
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
    "google-chrome",
    "chromium",
]

CSS = """
@page { size: Letter; margin: 0.7in 0.8in 0.7in 0.8in;
        @bottom-center { content: counter(page); font: 9pt 'Times New Roman', serif; } }
html { font-family: 'Times New Roman', Times, 'Nimbus Roman', serif; font-size: 10pt;
       line-height: 1.28; color: #111; }
body { margin: 0; }
p { margin: 0 0 0.55em 0; text-align: justify; hyphens: auto; }
h1 { font-size: 15pt; line-height: 1.22; text-align: center; margin: 0 0 0.5em 0; font-weight: bold; }
h2 { font-size: 12pt; margin: 1.0em 0 0.4em 0; break-after: avoid; }
h3 { font-size: 10.8pt; margin: 0.8em 0 0.35em 0; font-style: italic; break-after: avoid; }
.title-block { text-align: center; margin-bottom: 0.8em; padding-bottom: 0.6em; border-bottom: 0.6px solid #999; }
.author { text-align: center; font-size: 11pt; margin: 0.3em 0; }
.affil { font-style: italic; }
.note { text-align: center; font-size: 8.5pt; color: #444; }
.abstract { margin: 0 0.3in 0.4em 0.3in; font-size: 9.5pt; line-height: 1.3; }
.kw { font-size: 8.8pt; text-align: left !important; color: #333; margin-top: 0.3em; }
.abstract p { text-align: justify; }
ol, ul { margin: 0 0 0.6em 0; padding-left: 1.4em; }
li { margin-bottom: 0.2em; text-align: justify; }
code { font-family: Menlo, 'Courier New', monospace; font-size: 0.86em; }
.tbl { break-inside: avoid; margin: 0.7em 0 0.9em 0; }
.tbl p { font-size: 9pt; text-align: left; margin-bottom: 0.3em; }
table { border-collapse: collapse; width: 100%; font-size: 8.3pt; line-height: 1.25; }
thead th { border-top: 1.2px solid #000; border-bottom: 0.8px solid #000; text-align: left;
           padding: 2.5px 4px; font-weight: bold; }
tbody td { padding: 2px 4px; vertical-align: top; }
tbody tr:last-child td { border-bottom: 1.2px solid #000; }
figure { margin: 0.8em 0 1em 0; break-inside: avoid; text-align: center; }
figure img { max-width: 100%; width: 80%; }
figure.wide img { width: 100%; }
figure.teaser { margin: 0.6em 0 0.9em 0; padding: 0.5em 0 0.4em 0;
                border-top: 0.6px solid #999; border-bottom: 0.6px solid #999; }
h2 { border-bottom: 0.4px solid #ccc; padding-bottom: 1px; }
a { color: #1a4d8f; text-decoration: none; }
figcaption { font-size: 9pt; text-align: left; margin-top: 0.3em; line-height: 1.28; }
.refs p { font-size: 8.8pt; text-align: left; padding-left: 1.8em; text-indent: -1.8em;
          margin-bottom: 0.3em; line-height: 1.26; }
"""


def main() -> None:
    body = markdown.markdown(SRC.read_text(encoding="utf-8"),
                             extensions=["tables", "md_in_html", "sane_lists"])
    HTML.write_text(
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<title>Sepsis or Worried Doctors?</title>"
        f"<style>{CSS}</style></head><body>{body}</body></html>",
        encoding="utf-8")
    chrome = next((c for c in CHROME_CANDIDATES
                   if pathlib.Path(c).exists() or "/" not in c), None)
    if chrome is None:
        sys.exit("No Chrome/Chromium found; open worried_doctors.html and print to PDF.")
    subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    "--allow-file-access-from-files", f"--print-to-pdf={PDF}",
                    HTML.as_uri()], check=True, capture_output=True)
    print(f"wrote {PDF}")


if __name__ == "__main__":
    main()
