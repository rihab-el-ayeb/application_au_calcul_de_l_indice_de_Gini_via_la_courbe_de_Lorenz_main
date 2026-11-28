#!/usr/bin/env python3
"""
Convert the markdown report to PDF using reportlab (if available)
or generate a clean HTML that can be printed to PDF.
"""

import os
import sys

# Read the markdown file
md_path = "/home/alil/Documents/ENSTAB/CALC SC/the presentation/project_report.md"
with open(md_path, 'r', encoding='utf-8') as f:
    content = f.read()

# Try reportlab first
try:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.lib.colors import HexColor
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Preformatted, KeepTogether
    from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_JUSTIFY
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    import markdown
    HAS_REPORTLAB = True
except ImportError:
    HAS_REPORTLAB = False

# Try weasyprint
try:
    from weasyprint import HTML, CSS
    HAS_WEASYPRINT = True
except ImportError:
    HAS_WEASYPRINT = False

# Try fpdf2
try:
    from fpdf import FPDF
    HAS_FPDF = True
except ImportError:
    HAS_FPDF = False

output_pdf = "/home/alil/Documents/ENSTAB/CALC SC/the presentation/Rapport_Gini_Interpolation_Integration.pdf"

def generate_with_weasyprint():
    """Generate PDF using weasyprint from HTML"""
    import markdown

    # Convert markdown to HTML
    md = markdown.Markdown(extensions=['tables', 'fenced_code', 'codehilite', 'toc'])
    html_content = md.convert(content)

    # Add CSS styling
    css = CSS(string="""
        @page { size: A4; margin: 2.5cm; }
        body { font-family: 'DejaVu Sans', sans-serif; font-size: 11pt; line-height: 1.5; }
        h1 { color: #1a3c5e; border-bottom: 2px solid #1a3c5e; padding-bottom: 0.3em; }
        h2 { color: #2c5f8a; margin-top: 1.5em; }
        h3 { color: #3a7ab5; }
        table { border-collapse: collapse; width: 100%; margin: 1em 0; }
        th, td { border: 1px solid #ccc; padding: 0.5em; text-align: left; }
        th { background-color: #1a3c5e; color: white; }
        tr:nth-child(even) { background-color: #f5f5f5; }
        code { background-color: #f0f0f0; padding: 0.1em 0.3em; font-family: monospace; }
        pre { background-color: #f5f5f5; padding: 1em; overflow-x: auto; border: 1px solid #ddd; }
        pre code { background: none; padding: 0; }
        .math { font-style: italic; }
        hr { border: none; border-top: 1px solid #ccc; margin: 2em 0; }
    """)

    html_doc = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="utf-8">
        <title>Rapport Gini - Interpolation et Intégration Numérique</title>
    </head>
    <body>
        {html_content}
    </body>
    </html>
    """

    HTML(string=html_doc).write_pdf(output_pdf, stylesheets=[css])
    print(f"PDF généré avec WeasyPrint : {output_pdf}")

def generate_with_fpdf():
    """Generate PDF using fpdf2"""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=2.5*cm)
    pdf.add_page()
    pdf.set_font("DejaVu", "", 11)

    # Simple markdown parsing for fpdf
    lines = content.split('\n')
    in_code = False
    code_buffer = []

    for line in lines:
        if line.startswith('```'):
            if in_code:
                # Output code block
                pdf.set_font("DejaVu", "", 8)
                pdf.set_fill_color(240, 240, 240)
                for codeline in code_buffer:
                    pdf.cell(0, 4, codeline, new_x="LMARGIN", new_y="NEXT", fill=True)
                pdf.ln(4)
                code_buffer = []
                in_code = False
                pdf.set_font("DejaVu", "", 11)
            else:
                in_code = True
            continue

        if in_code:
            code_buffer.append(line)
            continue

        # Headers
        if line.startswith('# '):
            pdf.set_font("DejaVu", "B", 18)
            pdf.set_text_color(26, 60, 94)
            pdf.cell(0, 10, line[2:], new_x="LMARGIN", new_y="NEXT")
            pdf.ln(4)
        elif line.startswith('## '):
            pdf.set_font("DejaVu", "B", 14)
            pdf.set_text_color(44, 95, 138)
            pdf.cell(0, 8, line[3:], new_x="LMARGIN", new_y="NEXT")
            pdf.ln(3)
        elif line.startswith('### '):
            pdf.set_font("DejaVu", "B", 12)
            pdf.set_text_color(58, 122, 181)
            pdf.cell(0, 7, line[4:], new_x="LMARGIN", new_y="NEXT")
            pdf.ln(2)
        elif line.startswith('|') and '|' in line[1:]:
            # Table - simplified handling
            pdf.set_font("DejaVu", "", 9)
            parts = [p.strip() for p in line.split('|') if p.strip()]
            if parts:
                col_width = 180 / len(parts)
                for p in parts:
                    pdf.cell(col_width, 6, p[:30], border=1, new_x="RIGHT", new_y="TOP")
                pdf.ln(6)
        elif line.strip() == '' or line.startswith('---'):
            pdf.ln(4)
        else:
            # Regular text
            pdf.set_font("DejaVu", "", 11)
            pdf.set_text_color(0, 0, 0)
            # Handle inline math $...$
            text = line.replace('$', '')
            pdf.multi_cell(0, 5, text)

    pdf.output(output_pdf)
    print(f"PDF généré avec fpdf2 : {output_pdf}")

def generate_html_for_printing():
    """Generate a clean HTML file that can be printed to PDF from browser"""
    import markdown

    md = markdown.Markdown(extensions=['tables', 'fenced_code', 'codehilite', 'toc'])
    html_content = md.convert(content)

    html_doc = f"""<!DOCTYPE html>
<html lang="fr">
<head>
    <meta charset="UTF-8">
    <title>Rapport Gini - Interpolation et Intégration Numérique</title>
    <style>
        @page {{ size: A4; margin: 2.5cm; }}
        body {{ font-family: 'DejaVu Sans', 'Liberation Sans', Arial, sans-serif; font-size: 11pt; line-height: 1.6; color: #333; }}
        h1 {{ color: #1a3c5e; border-bottom: 3px solid #1a3c5e; padding-bottom: 0.3em; margin-top: 2em; page-break-after: avoid; }}
        h2 {{ color: #2c5f8a; margin-top: 1.8em; page-break-after: avoid; }}
        h3 {{ color: #3a7ab5; margin-top: 1.4em; page-break-after: avoid; }}
        h4 {{ color: #4a8bc5; margin-top: 1.2em; }}
        table {{ border-collapse: collapse; width: 100%; margin: 1em 0; page-break-inside: avoid; }}
        th, td {{ border: 1px solid #ccc; padding: 0.6em 0.8em; text-align: left; }}
        th {{ background-color: #1a3c5e; color: white; font-weight: 600; }}
        tr:nth-child(even) {{ background-color: #f8f9fa; }}
        code {{ background-color: #f0f0f0; padding: 0.15em 0.4em; border-radius: 3px; font-family: 'DejaVu Sans Mono', 'Consolas', monospace; font-size: 0.9em; }}
        pre {{ background-color: #f5f5f5; padding: 1em; border: 1px solid #ddd; border-radius: 4px; overflow-x: auto; page-break-inside: avoid; }}
        pre code {{ background: none; padding: 0; font-size: 0.85em; }}
        .math {{ font-style: italic; }}
        hr {{ border: none; border-top: 1px solid #ccc; margin: 2em 0; }}
        blockquote {{ border-left: 4px solid #1a3c5e; padding-left: 1em; margin: 1em 0; color: #555; }}
        ul, ol {{ margin: 0.5em 0 0.5em 2em; }}
        li {{ margin: 0.3em 0; }}
        p {{ margin: 0.6em 0; text-align: justify; }}
        @media print {{
            body {{ font-size: 10pt; }}
            h1, h2, h3 {{ page-break-after: avoid; }}
            table, pre {{ page-break-inside: avoid; }}
        }}
    </style>
</head>
<body>
    {html_content}
</body>
</html>"""

    html_path = output_pdf.replace('.pdf', '.html')
    with open(html_path, 'w', encoding='utf-8') as f:
        f.write(html_doc)
    print(f"HTML généré pour impression : {html_path}")
    print("Ouvrez ce fichier dans un navigateur et imprimez en PDF (Ctrl+P)")

if __name__ == "__main__":
    if HAS_WEASYPRINT:
        print("Utilisation de WeasyPrint...")
        generate_with_weasyprint()
    elif HAS_FPDF:
        print("Utilisation de fpdf2...")
        generate_with_fpdf()
    else:
        print("Génération HTML pour impression navigateur...")
        generate_html_for_printing()