"""
PDF Generator - Converts markdown reports to PDF.

This utility converts the markdown research reports into
professionally formatted PDF documents.
"""

import os
from datetime import datetime
from pathlib import Path
from typing import Optional

import markdown

from deep_research.models import PDFGenerationResult

# WeasyPrint is optional - gracefully handle if not installed
try:
    import weasyprint
    WEASYPRINT_AVAILABLE = True
except (ImportError, OSError) as e:
    weasyprint = None
    WEASYPRINT_AVAILABLE = False
    print(f"WeasyPrint not available: {e}")


def generate_pdf(
    markdown_content: str,
    title: str = "Research Report",
    output_dir: str = "pdf_output",
) -> PDFGenerationResult:
    """
    Generate a PDF from markdown content.

    Args:
        markdown_content: The markdown content to convert
        title: Title for the PDF document
        output_dir: Directory to save the PDF

    Returns:
        PDFGenerationResult with the file path and status
    """
    if not WEASYPRINT_AVAILABLE or weasyprint is None:
        return PDFGenerationResult(
            pdf_file_path="",
            success=False,
            error_message="WeasyPrint library not available. Install with: pip install weasyprint",
        )

    try:
        # Convert markdown to HTML
        html_content = markdown.markdown(
            markdown_content,
            extensions=["tables", "fenced_code", "toc"],
        )

        # Create full HTML document with styling
        full_html = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <meta charset="UTF-8">
            <title>{title}</title>
            <style>
            {_get_pdf_styles()}
            </style>
        </head>
        <body>
            <div class="container">
                <h1 class="document-title">{title}</h1>
                <div class="content">
                    {html_content}
                </div>
            </div>
        </body>
        </html>
        """

        # Create output directory
        pdf_output_dir = Path(output_dir)
        pdf_output_dir.mkdir(exist_ok=True)

        # Generate unique filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"research_report_{timestamp}.pdf"
        pdf_path = pdf_output_dir / filename

        # Generate PDF
        weasyprint.HTML(string=full_html).write_pdf(str(pdf_path))

        return PDFGenerationResult(
            pdf_file_path=str(pdf_path),
            success=True,
        )

    except Exception as e:
        return PDFGenerationResult(
            pdf_file_path="",
            success=False,
            error_message=str(e),
        )


def _get_pdf_styles() -> str:
    """Get CSS styles for the PDF document."""
    return """
    body {
        font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        line-height: 1.6;
        color: #333;
        max-width: 800px;
        margin: 0 auto;
        padding: 20px;
    }

    .document-title {
        color: #2c3e50;
        border-bottom: 3px solid #3498db;
        padding-bottom: 10px;
        margin-bottom: 30px;
        font-size: 28px;
    }

    .content h1 { color: #2c3e50; margin-top: 30px; font-size: 24px; }
    .content h2 { color: #34495e; margin-top: 25px; font-size: 20px; }
    .content h3 { color: #34495e; margin-top: 20px; font-size: 18px; }

    .content p {
        margin-bottom: 15px;
        text-align: justify;
    }

    .content ul, .content ol {
        margin-bottom: 15px;
        padding-left: 30px;
    }

    .content li { margin-bottom: 8px; }

    .content blockquote {
        border-left: 4px solid #3498db;
        padding-left: 20px;
        margin: 20px 0;
        font-style: italic;
        color: #555;
    }

    .content code {
        background-color: #f8f9fa;
        padding: 2px 6px;
        border-radius: 3px;
        font-family: monospace;
        font-size: 0.9em;
    }

    .content pre {
        background-color: #f8f9fa;
        padding: 15px;
        border-radius: 5px;
        overflow-x: auto;
    }

    .content table {
        width: 100%;
        border-collapse: collapse;
        margin: 15px 0;
    }

    .content th, .content td {
        border: 1px solid #ddd;
        padding: 12px;
        text-align: left;
    }

    .content th {
        background-color: #f8f9fa;
        font-weight: bold;
    }

    @page {
        margin: 1in;
        @bottom-center {
            content: counter(page);
            font-size: 12px;
            color: #666;
        }
    }
    """
