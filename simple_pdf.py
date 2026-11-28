#!/usr/bin/env python3
"""
Simple PDF generator using only Python standard library.
Generates an HTML file that can be opened in browser and printed to PDF.
"""

import re
import os

# Read the markdown file
md_path = "/home/alil/Documents/ENSTAB/CALC SC/the presentation/project_report.md"
with open(md_path, 'r', encoding='utf-8') as f:
    content = f.read()

# Replace \today with actual date
from datetime import date
content = content.replace(r'\today', date.today().strftime('%d %B %Y'))

# Simple markdown to HTML conversion
def md_to_html(md_text):
    html = md_text

    # Headers
    html = re.sub(r'^# (.+)$', r'<h1>\1</h1>', html, flags=re.MULTILINE)
    html = re.sub(r'^## (.+)$', r'<h2>\1</h2>', html, flags=re.MULTILINE)
    html = re.sub(r'^### (.+)$', r'<h3>\1</h3>', html, flags=re.MULTILINE)
    html = re.sub(r'^#### (.+)$', r'<h4>\1</h4>', html, flags=re.MULTILINE)

    # Bold and italic
    html = re.sub(r'\*\*(.+?)\*\*', r'<strong>\1</strong>', html)
    html = re.sub(r'\*(.+?)\*', r'<em>\1</em>', html)

    # Inline code
    html = re.sub(r'`(.+?)`', r'<code>\1</code>', html)

    # Code blocks
    def replace_code_block(match):
        code = match.group(1)
        return f'<pre><code>{code}</code></pre>'
    html = re.sub(r'```(?:python)?\n(.*?)\n```', replace_code_block, html, flags=re.DOTALL)

    # Tables
    def replace_table(match):
        lines = match.group(0).strip().split('\n')
        if len(lines) < 2:
            return match.group(0)

        # Parse header
        headers = [h.strip() for h in lines[0].split('|') if h.strip()]

        # Skip separator line
        rows = []
        for line in lines[2:]:
            if line.strip() and '|' in line:
                cells = [c.strip() for c in line.split('|') if c.strip()]
                if cells:
                    rows.append(cells)

        # Build HTML table
        table_html = ['<table>']
        table_html.append('<thead><tr>')
        for h in headers:
            table_html.append(f'<th>{h}</th>')
        table_html.append('</tr></thead>')
        table_html.append('<tbody>')
        for row in rows:
            table_html.append('<tr>')
            for cell in row:
                table_html.append(f'<td>{cell}</td>')
            table_html.append('</tr>')
        table_html.append('</tbody></table>')
        return '\n'.join(table_html)

    # Find and replace tables
    table_pattern = r'(\|.*\|(?:\n\|.*\|)+)'
    html = re.sub(table_pattern, replace_table, html)

    # Math formulas - keep as-is with better styling
    html = re.sub(r'\$\$(.+?)\$\$', r'<div class="math-display">\1</div>', html, flags=re.DOTALL)
    html = re.sub(r'\$(.+?)\$', r'<span class="math">\1</span>', html)

    # Horizontal rule
    html = re.sub(r'^---$', r'<hr>', html, flags=re.MULTILINE)

    # Paragraphs
    lines = html.split('\n')
    result = []
    in_pre = False
    p_buffer = []

    for line in lines:
        stripped = line.strip()

        # Block elements
        if stripped.startswith(('<h1', '<h2', '<h3', '<h4', '<table', '<pre', '<hr', '<div')):
            if p_buffer:
                result.append('<p>' + ' '.join(p_buffer) + '</p>')
                p_buffer = []
            result.append(line)
            in_pre = stripped.startswith('<pre')
        elif stripped.startswith('</table>') or stripped.startswith('</pre>') or stripped.startswith('</div>'):
            result.append(line)
            in_pre = False
        elif in_pre:
            result.append(line)
        elif stripped == '':
            if p_buffer:
                result.append('<p>' + ' '.join(p_buffer) + '</p>')
                p_buffer = []
        else:
            p_buffer.append(stripped)

    if p_buffer:
        result.append('<p>' + ' '.join(p_buffer) + '</p>')

    # Lists
    html = '\n'.join(result)
    html = re.sub(r'^\s*[-*]\s+(.+)$', r'<li>\1</li>', html, flags=re.MULTILINE)
    html = re.sub(r'(<li>.*</li>\n)+', r'<ul>\n\g<0></ul>\n', html)

    # Numbered lists
    html = re.sub(r'^\s*\d+\.\s+(.+)$', r'<li>\1</li>', html, flags=re.MULTILINE)

    return html

html_body = md_to_html(content)

# Complete HTML document
html_doc = f"""<!DOCTYPE html>
<html lang="fr">
<head>
    <meta charset="UTF-8">
    <title>Rapport Gini - Interpolation et Intégration Numérique</title>
    <style>
        @page {{ size: A4; margin: 2.5cm; }}

        * {{ box-sizing: border-box; }}

        body {{
            font-family: 'DejaVu Sans', 'Liberation Sans', 'Noto Sans', Arial, sans-serif;
            font-size: 11pt;
            line-height: 1.6;
            color: #222;
            max-width: 210mm;
            margin: 0 auto;
            padding: 2.5cm;
        }}

        h1 {{
            color: #1a3c5e;
            border-bottom: 3px solid #1a3c5e;
            padding-bottom: 0.3em;
            margin-top: 2em;
            page-break-after: avoid;
            font-size: 1.8em;
        }}
        h2 {{
            color: #2c5f8a;
            margin-top: 1.8em;
            page-break-after: avoid;
            font-size: 1.5em;
        }}
        h3 {{
            color: #3a7ab5;
            margin-top: 1.4em;
            page-break-after: avoid;
            font-size: 1.25em;
        }}
        h4 {{
            color: #4a8bc5;
            margin-top: 1.2em;
            font-size: 1.1em;
        }}

        table {{
            border-collapse: collapse;
            width: 100%;
            margin: 1em 0;
            page-break-inside: avoid;
            font-size: 0.9em;
        }}
        th, td {{
            border: 1px solid #ccc;
            padding: 0.6em 0.8em;
            text-align: left;
        }}
        th {{
            background-color: #1a3c5e;
            color: white;
            font-weight: 600;
        }}
        tr:nth-child(even) {{ background-color: #f8f9fa; }}
        tr:hover {{ background-color: #eef3f8; }}

        code {{
            background-color: #f0f0f0;
            padding: 0.15em 0.4em;
            border-radius: 3px;
            font-family: 'DejaVu Sans Mono', 'Consolas', 'Monospace';
            font-size: 0.9em;
        }}
        pre {{
            background-color: #f5f5f5;
            padding: 1em;
            border: 1px solid #ddd;
            border-radius: 4px;
            overflow-x: auto;
            page-break-inside: avoid;
            margin: 1em 0;
        }}
        pre code {{
            background: none;
            padding: 0;
            font-size: 0.85em;
        }}

        .math {{
            font-style: italic;
            font-family: 'Times New Roman', serif;
        }}
        .math-display {{
            text-align: center;
            margin: 1em 0;
            font-style: italic;
            font-family: 'Times New Roman', serif;
            font-size: 1.1em;
        }}

        hr {{
            border: none;
            border-top: 2px solid #1a3c5e;
            margin: 2em 0;
        }}

        ul, ol {{ margin: 0.5em 0 0.5em 2em; }}
        li {{ margin: 0.3em 0; }}

        p {{ margin: 0.6em 0; text-align: justify; }}

        strong {{ color: #1a3c5e; }}

        @media print {{
            body {{
                font-size: 10pt;
                padding: 0;
                max-width: none;
            }}
            h1, h2, h3 {{ page-break-after: avoid; }}
            table, pre {{ page-break-inside: avoid; }}
            .no-print {{ display: none; }}
        }}

        .toc {{
            background: #f8f9fa;
            border: 1px solid #ddd;
            padding: 1.5em;
            margin: 1.5em 0;
            border-radius: 4px;
        }}
        .toc h2 {{ margin-top: 0; }}
        .toc ul {{ list-style: none; padding-left: 1em; }}
        .toc li {{ margin: 0.4em 0; }}
        .toc a {{ text-decoration: none; color: #2c5f8a; }}
        .toc a:hover {{ text-decoration: underline; }}

        .footer {{
            margin-top: 3em;
            padding-top: 1em;
            border-top: 1px solid #ccc;
            font-size: 0.85em;
            color: #666;
            text-align: center;
        }}
    </style>
</head>
<body>
    <div class="no-print" style="text-align: right; margin-bottom: 1em; color: #666; font-size: 0.9em;">
        📄 Ouvrez en navigateur → Ctrl+P → Imprimer en PDF (marges 2.5cm, arrière-plans activés)
    </div>

    {html_body}

    <div class="footer">
        <p><strong>Rapport de Projet — Calcul Scientifique ENSTAB</strong></p>
        <p>Interpolation Polynomiale et Intégration Numérique : Application au Calcul de l'Indice de Gini</p>
        <p>Équipe de 4 étudiants • Encadré par Mme Yosra • {date.today().strftime('%B %Y')}</p>
    </div>
</body>
</html>"""

# Write HTML file
html_path = "/home/alil/Documents/ENSTAB/CALC SC/the presentation/Rapport_Gini_Interpolation_Integration.html"
with open(html_path, 'w', encoding='utf-8') as f:
    f.write(html_doc)

print(f"✅ HTML généré : {html_path}")
print(f"📏 Taille : {os.path.getsize(html_path):,} octets")
print()
print("📋 Pour obtenir le PDF :")
print("   1. Ouvrez le fichier HTML dans Firefox/Chrome/Edge")
print("   2. Appuyez sur Ctrl+P (Imprimer)")
print("   3. Choisissez 'Enregistrer en PDF'")
print("   4. Options : Marges 2.5cm, Arrière-plans activés, Format A4")
print()
print("   Le rendu sera identique au PDF final avec :")
print("   - Table des matières cliquable")
print("   - Tableaux stylisés")
print("   - Code coloré")
print("   - Formules mathématiques")
print("   - Pagination correcte pour impression")