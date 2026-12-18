import html
import os
import re
import subprocess

import markdown
from pygments.formatters import HtmlFormatter


def _extract_mermaid_blocks(md_text: str) -> tuple[str, list[str]]:
    """Replace ```mermaid fenced blocks with placeholders before Pygments/Markdown runs."""
    blocks: list[str] = []
    pattern = re.compile(r"```mermaid\s*\n(.*?)```", re.DOTALL)

    def _repl(match: re.Match[str]) -> str:
        idx = len(blocks)
        blocks.append(match.group(1).strip())
        return f"\n\n@@MERMAID_BLOCK_{idx}@@\n\n"

    return pattern.sub(_repl, md_text), blocks


def _inject_mermaid_divs(html_body: str, blocks: list[str]) -> str:
    """Restore Mermaid blocks as escaped <pre class='mermaid'> elements."""
    for idx, code in enumerate(blocks):
        token = f"@@MERMAID_BLOCK_{idx}@@"
        escaped = html.escape(code, quote=False)
        div = f'<div class="mermaid-wrapper">\n<pre class="mermaid">\n{escaped}\n</pre>\n</div>'
        html_body = html_body.replace(f"<p>{token}</p>", div)
        html_body = html_body.replace(token, div)
    return html_body


def _render_pdf_with_playwright(html_file: str, pdf_file: str) -> bool:
    """Render HTML (including Mermaid SVGs) to PDF using headless Chromium via Playwright."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        return False

    uri = f"file:///{html_file.replace(os.sep, '/')}"
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1280, "height": 900})
        page.goto(uri, wait_until="networkidle", timeout=45000)
        try:
            page.wait_for_function(
                """() => {
                    const m = document.querySelectorAll('.mermaid');
                    if (!m.length) return true;
                    return Array.from(m).every(el => Boolean(el.querySelector('svg')));
                }""",
                timeout=30000,
            )
            page.wait_for_timeout(800)
        except Exception as exc:
            print(f"[WARN] Mermaid wait timed out: {exc}")
        page.pdf(
            path=pdf_file,
            format="A4",
            print_background=True,
            margin={"top": "14mm", "right": "14mm", "bottom": "14mm", "left": "14mm"},
        )
        browser.close()
    return os.path.exists(pdf_file) and os.path.getsize(pdf_file) > 0


def _render_pdf_with_edge(html_file: str, pdf_file: str) -> bool:
    """Fallback PDF generation using Microsoft Edge headless."""
    edge_exe = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
    if not os.path.exists(edge_exe):
        edge_exe = r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"
    if not os.path.exists(edge_exe):
        return False
    cmd = [
        edge_exe,
        "--headless",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_file}",
        f"file:///{html_file.replace(os.sep, '/')}",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        print("Edge stderr:", result.stderr)
    return os.path.exists(pdf_file) and os.path.getsize(pdf_file) > 0


def convert_md_to_pdf() -> None:
    workspace_dir = os.path.dirname(os.path.abspath(__file__))
    md_file = os.path.join(workspace_dir, "football_project_book.md")
    html_file = os.path.join(workspace_dir, "football_project_book.html")
    pdf_file = os.path.join(workspace_dir, "football_project_book.pdf")

    with open(md_file, "r", encoding="utf-8") as f:
        md_text = f.read()

    md_clean, mermaid_blocks = _extract_mermaid_blocks(md_text)
    pygments_css = HtmlFormatter(style="monokai").get_style_defs(".codehilite")

    html_body = markdown.markdown(
        md_clean,
        extensions=[
            "fenced_code",
            "codehilite",
            "tables",
            "toc",
            "attr_list",
            "def_list",
        ],
    )
    html_body = _inject_mermaid_divs(html_body, mermaid_blocks)

    full_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Football Analysis Platform — Technical Book & Architecture Manual (v3.0)</title>
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Fira+Code:wght@400;500;600&display=swap');

@page {{
    size: A4;
    margin: 14mm 14mm 14mm 14mm;
}}

* {{
    box-sizing: border-box;
}}

body {{
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
    background-color: #0d1117;
    color: #c9d1d9;
    line-height: 1.6;
    padding: 25px 35px;
    font-size: 13px;
    -webkit-print-color-adjust: exact !important;
    print-color-adjust: exact !important;
}}

h1, h2, h3, h4, h5, h6 {{
    color: #58a6ff;
    font-weight: 600;
    margin-top: 1.8em;
    margin-bottom: 0.6em;
    line-height: 1.25;
}}

h1 {{
    font-size: 25px;
    color: #79c0ff;
    border-bottom: 2px solid #00ff66;
    padding-bottom: 12px;
    margin-top: 0;
    text-align: center;
}}

h2 {{
    font-size: 18px;
    color: #58a6ff;
    border-bottom: 1px solid #30363d;
    padding-bottom: 6px;
    margin-top: 30px;
    page-break-after: avoid;
}}

h3 {{
    font-size: 15px;
    color: #39d353;
    margin-top: 22px;
    page-break-after: avoid;
}}

h4 {{
    font-size: 13.5px;
    color: #f0883e;
    margin-top: 16px;
}}

p {{
    margin-top: 0;
    margin-bottom: 11px;
}}

code {{
    font-family: 'Fira Code', Consolas, 'Courier New', monospace;
    background-color: rgba(110, 118, 129, 0.25);
    color: #f0883e;
    padding: 0.18em 0.38em;
    border-radius: 4px;
    font-size: 86%;
}}

pre {{
    background-color: #161b22;
    border: 1px solid #30363d;
    border-radius: 8px;
    padding: 13px;
    overflow-x: auto;
    line-height: 1.45;
    margin: 12px 0;
    page-break-inside: avoid;
}}

pre code {{
    background: transparent;
    color: #c9d1d9;
    padding: 0;
    font-size: 11px;
}}

blockquote {{
    border-left: 4px solid #00ff66;
    background-color: #161b22;
    color: #8b949e;
    padding: 12px 18px;
    margin: 16px 0;
    border-radius: 0 6px 6px 0;
    page-break-inside: avoid;
}}

blockquote p:last-child {{
    margin-bottom: 0;
}}

table {{
    border-collapse: collapse;
    width: 100%;
    margin: 16px 0;
    background-color: #161b22;
    border-radius: 6px;
    overflow: hidden;
    border: 1px solid #30363d;
    page-break-inside: avoid;
}}

th, td {{
    padding: 8px 12px;
    border: 1px solid #30363d;
    text-align: left;
}}

th {{
    background-color: #21262d;
    color: #f0f6fc;
    font-weight: 600;
    font-size: 12px;
}}

td {{
    font-size: 12px;
}}

tr:nth-child(even) {{
    background-color: #0d1117;
}}

hr {{
    height: 1px;
    background-color: #30363d;
    border: none;
    margin: 28px 0;
}}

ul, ol {{
    padding-left: 22px;
    margin-top: 0;
    margin-bottom: 12px;
}}

li {{
    margin-bottom: 5px;
}}

a {{
    color: #58a6ff;
    text-decoration: none;
}}

.mermaid-wrapper {{
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 8px;
    padding: 14px;
    margin: 16px 0;
    text-align: center;
    page-break-inside: avoid;
}}

.mermaid {{
    background: transparent !important;
    border: none !important;
    margin: 0 !important;
    padding: 0 !important;
    text-align: center;
}}

.mermaid svg {{
    max-width: 100% !important;
    height: auto !important;
}}

/* Pygments Syntax Highlighting */
{pygments_css}

.codehilite {{
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 8px;
    padding: 12px 15px;
    margin: 14px 0;
    page-break-inside: avoid;
}}

.codehilite pre {{
    border: none;
    padding: 0;
    margin: 0;
    background: transparent;
}}

.codehilite .k {{ color: #ff7b72; font-weight: bold; }}
.codehilite .nf {{ color: #79c0ff; font-weight: bold; }}
.codehilite .nc {{ color: #f0883e; font-weight: bold; }}
.codehilite .s {{ color: #a5d6ff; }}
.codehilite .c1 {{ color: #8b949e; font-style: italic; }}
.codehilite .mi {{ color: #79c0ff; }}

@media print {{
    body {{
        background-color: #0d1117 !important;
        color: #c9d1d9 !important;
        -webkit-print-color-adjust: exact !important;
        print-color-adjust: exact !important;
    }}
    .codehilite, pre, blockquote, table, .mermaid-wrapper {{
        page-break-inside: avoid;
    }}
    h1, h2, h3 {{
        page-break-after: avoid;
    }}
}}
</style>
<script src="https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.min.js"></script>
<script>
document.addEventListener('DOMContentLoaded', () => {{
    if (window.mermaid) {{
        mermaid.initialize({{
            startOnLoad: true,
            theme: 'dark',
            securityLevel: 'loose',
            flowchart: {{ useMaxWidth: true, htmlLabels: false, curve: 'basis' }},
            themeVariables: {{
                primaryColor: '#161b22',
                primaryTextColor: '#e6edf3',
                primaryBorderColor: '#00ff66',
                lineColor: '#58a6ff',
                secondaryColor: '#1f242d',
                tertiaryColor: '#0d1117'
            }}
        }});
    }}
}});
</script>
</head>
<body>
{html_body}
</body>
</html>
"""

    with open(html_file, "w", encoding="utf-8") as f:
        f.write(full_html)

    print(f"[OK] Generated styled HTML ({len(mermaid_blocks)} Mermaid diagrams): {html_file}")

    if _render_pdf_with_playwright(html_file, pdf_file):
        print(f"[SUCCESS] PDF created via Playwright Chromium: {pdf_file} ({os.path.getsize(pdf_file):,} bytes)")
    elif _render_pdf_with_edge(html_file, pdf_file):
        print(f"[SUCCESS] PDF created via Edge fallback: {pdf_file} ({os.path.getsize(pdf_file):,} bytes)")
    else:
        print("[ERROR] PDF generation failed cleanly in both Playwright and Edge.")


if __name__ == "__main__":
    convert_md_to_pdf()
