"""
Report Generation Module
Generates analysis reports in multiple formats: TXT, JSON, CSV, PDF.
"""

import json
import csv
import io
from datetime import datetime


def _safe_str(value) -> str:
    """Convert any value to a safe string representation."""
    if isinstance(value, (list, tuple)):
        return "; ".join(str(v) for v in value)
    if isinstance(value, dict):
        return json.dumps(value, default=str)
    return str(value)


def generate_txt_report(analysis: dict) -> str:
    """
    Generate a formatted plain text report from analysis results.
    
    Includes sections for summary, keywords, statistics, and metadata.
    
    Args:
        analysis: Dictionary containing all analysis results
        
    Returns:
        Formatted plain text report as string
    """
    lines = []
    sep = "=" * 60
    thin_sep = "-" * 60

    # Header
    lines.append(sep)
    lines.append("       AUTOMATIC TEXT SUMMARIZER — ANALYSIS REPORT")
    lines.append(sep)
    lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("")

    # Input Preview section
    lines.append("SECTION 1: INPUT TEXT PREVIEW")
    lines.append(thin_sep)
    input_text = analysis.get("input_text", "")
    preview = input_text[:300] + "..." if len(input_text) > 300 else input_text
    lines.append(preview)
    lines.append("")

    # Summary section
    lines.append("SECTION 2: SUMMARY")
    lines.append(thin_sep)
    summary_result = analysis.get("summary_result")
    if summary_result:
        lines.append(f"Method Used:       {summary_result.method}")
        lines.append(f"Length Setting:    {summary_result.length_setting.capitalize()}")
        lines.append(f"Original Words:    {summary_result.original_word_count}")
        lines.append(f"Summary Words:     {summary_result.summary_word_count}")
        lines.append(f"Compression Ratio: {summary_result.compression_ratio}%")
        lines.append("")
        lines.append("Summary Text:")
        lines.append(summary_result.summary)
        lines.append("")
        lines.append("Key Sentences:")
        for i, sent in enumerate(summary_result.key_sentences, 1):
            lines.append(f"  {i}. {sent}")
    else:
        lines.append("No summary available.")
    lines.append("")

    # Keywords section
    lines.append("SECTION 3: KEYWORDS & TOPIC TAGS")
    lines.append(thin_sep)
    keyword_result = analysis.get("keyword_result")
    if keyword_result:
        lines.append(f"Topic Tags: {', '.join(keyword_result.topic_tags)}")
        lines.append("")
        lines.append("Top Keywords (keyword: score):")
        for kw, score in keyword_result.keywords[:10]:
            lines.append(f"  {kw:<20} {score:.4f}")
        lines.append("")
        lines.append("Top Bigrams:")
        for bg, count in keyword_result.bigrams[:5]:
            lines.append(f"  {bg:<30} (count: {count})")
    else:
        lines.append("No keyword data available.")
    lines.append("")

    # Statistics section
    lines.append("SECTION 4: TEXT STATISTICS")
    lines.append(thin_sep)
    stats = analysis.get("stats")
    if stats:
        lines.append(f"Characters:          {stats.char_count}")
        lines.append(f"Words:               {stats.word_count}")
        lines.append(f"Unique Words:        {stats.unique_word_count}")
        lines.append(f"Sentences:           {stats.sentence_count}")
        lines.append(f"Avg Word Length:     {stats.avg_word_length} chars")
        lines.append(f"Avg Sentence Length: {stats.avg_sentence_length} words")
        lines.append(f"Lexical Diversity:   {stats.lexical_diversity:.3f}")
        lines.append(f"Stopword %:          {stats.stopword_percentage}%")
        lines.append(f"Reading Time:        {stats.reading_time_minutes} min")
        lines.append("")
        lines.append("Top 10 Words:")
        for word, count in stats.top_10_words:
            lines.append(f"  {word:<20} {count}")
    else:
        lines.append("No statistics available.")
    lines.append("")

    # Footer
    lines.append(sep)
    lines.append("End of Report — Auto Text Summarizer | B.Tech AIML Project")
    lines.append(sep)

    return "\n".join(lines)


def generate_json_report(analysis: dict) -> str:
    """
    Generate a JSON report from analysis results.
    
    Handles non-serializable types (dataclasses, custom objects) by
    converting them to dictionaries or strings.
    
    Args:
        analysis: Dictionary containing all analysis results
        
    Returns:
        JSON string with indent=2 formatting
    """
    def make_serializable(obj):
        """Recursively convert objects to JSON-serializable types."""
        if hasattr(obj, '__dataclass_fields__'):
            # Convert dataclass to dict
            import dataclasses
            return dataclasses.asdict(obj)
        elif isinstance(obj, dict):
            return {k: make_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [make_serializable(item) for item in obj]
        elif isinstance(obj, (int, float, str, bool, type(None))):
            return obj
        else:
            # Convert unknown types to string
            return str(obj)

    # Build serializable report structure
    report = {
        "metadata": {
            "generated_at": datetime.now().isoformat(),
            "tool": "Auto Text Summarizer",
            "version": "1.0.0"
        },
        "input_preview": analysis.get("input_text", "")[:500],
        "summary": make_serializable(analysis.get("summary_result")),
        "keywords": make_serializable(analysis.get("keyword_result")),
        "statistics": make_serializable(analysis.get("stats")),
        "preprocessing": {
            "steps_applied": analysis.get("preprocess_steps", [])
        }
    }

    return json.dumps(report, indent=2, ensure_ascii=False)


def generate_csv_report(analysis: dict) -> str:
    """
    Generate a CSV report by flattening key analysis fields.
    
    Creates a flat CSV with headers for easy spreadsheet import.
    
    Args:
        analysis: Dictionary containing all analysis results
        
    Returns:
        CSV formatted string with headers
    """
    output = io.StringIO()
    writer = csv.writer(output)

    # Write header row
    writer.writerow([
        "Field", "Value"
    ])

    # Metadata
    writer.writerow(["Generated At", datetime.now().strftime('%Y-%m-%d %H:%M:%S')])
    writer.writerow([""])

    # Summary fields
    summary_result = analysis.get("summary_result")
    if summary_result:
        writer.writerow(["--- SUMMARY ---", ""])
        writer.writerow(["Method", summary_result.method])
        writer.writerow(["Length Setting", summary_result.length_setting])
        writer.writerow(["Original Word Count", summary_result.original_word_count])
        writer.writerow(["Summary Word Count", summary_result.summary_word_count])
        writer.writerow(["Compression Ratio (%)", summary_result.compression_ratio])
        writer.writerow(["Summary Text", summary_result.summary[:500]])
        writer.writerow([""])

    # Statistics fields
    stats = analysis.get("stats")
    if stats:
        writer.writerow(["--- STATISTICS ---", ""])
        writer.writerow(["Character Count", stats.char_count])
        writer.writerow(["Word Count", stats.word_count])
        writer.writerow(["Unique Word Count", stats.unique_word_count])
        writer.writerow(["Sentence Count", stats.sentence_count])
        writer.writerow(["Avg Word Length", stats.avg_word_length])
        writer.writerow(["Avg Sentence Length", stats.avg_sentence_length])
        writer.writerow(["Lexical Diversity", stats.lexical_diversity])
        writer.writerow(["Stopword Percentage (%)", stats.stopword_percentage])
        writer.writerow(["Reading Time (min)", stats.reading_time_minutes])
        writer.writerow([""])

    # Keywords
    keyword_result = analysis.get("keyword_result")
    if keyword_result:
        writer.writerow(["--- KEYWORDS ---", ""])
        writer.writerow(["Topic Tags", ", ".join(keyword_result.topic_tags)])
        writer.writerow([""])
        writer.writerow(["Keyword", "Score"])
        for kw, score in keyword_result.keywords[:15]:
            writer.writerow([kw, f"{score:.4f}"])
        writer.writerow([""])
        writer.writerow(["Bigram", "Count"])
        for bg, count in keyword_result.bigrams[:5]:
            writer.writerow([bg, count])

    return output.getvalue()


def generate_pdf_report(analysis: dict) -> bytes:
    """
    Generate a PDF report using fpdf2.
    
    Renders a professional multi-section PDF with title, summary,
    keywords, and statistics sections.
    
    Args:
        analysis: Dictionary containing all analysis results
        
    Returns:
        PDF content as bytes
    """
    try:
        from fpdf import FPDF

        class ReportPDF(FPDF):
            """Custom PDF class with header and footer."""

            def header(self):
                """Render page header with title."""
                self.set_font('Helvetica', 'B', 14)
                self.set_fill_color(30, 80, 140)   # Dark blue
                self.set_text_color(255, 255, 255)  # White text
                self.cell(0, 12, 'Auto Text Summarizer — Analysis Report', align='C', fill=True)
                self.ln(5)
                self.set_text_color(0, 0, 0)        # Reset to black

            def footer(self):
                """Render page footer with page number."""
                self.set_y(-15)
                self.set_font('Helvetica', 'I', 8)
                self.set_text_color(128, 128, 128)
                self.cell(0, 10, f'Page {self.page_no()} | B.Tech AIML Project', align='C')
                self.set_text_color(0, 0, 0)

        # Initialize PDF
        pdf = ReportPDF()
        pdf.set_auto_page_break(auto=True, margin=15)
        pdf.add_page()

        # Helper: add a section heading
        def section_heading(title: str):
            pdf.set_font('Helvetica', 'B', 12)
            pdf.set_fill_color(220, 235, 255)  # Light blue background
            pdf.cell(0, 8, title, fill=True, ln=True)
            pdf.ln(2)
            pdf.set_font('Helvetica', '', 10)

        # Helper: add a key-value row
        def kv_row(key: str, value: str):
            pdf.set_font('Helvetica', 'B', 10)
            pdf.cell(55, 6, f"{key}:", ln=False)
            pdf.set_font('Helvetica', '', 10)
            # Truncate long values
            val_str = str(value)[:80]
            pdf.cell(0, 6, val_str, ln=True)

        # Helper: add body text (multi-line)
        def body_text(text: str, max_chars: int = 800):
            pdf.set_font('Helvetica', '', 10)
            truncated = text[:max_chars] + ("..." if len(text) > max_chars else "")
            # Replace non-latin characters to avoid encoding issues
            safe_text = truncated.encode('latin-1', errors='replace').decode('latin-1')
            pdf.multi_cell(0, 5, safe_text)
            pdf.ln(2)

        # Metadata
        pdf.set_font('Helvetica', '', 9)
        pdf.set_text_color(100, 100, 100)
        pdf.cell(0, 5, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", ln=True)
        pdf.set_text_color(0, 0, 0)
        pdf.ln(3)

        # Section 1: Summary
        section_heading("1. Summary")
        summary_result = analysis.get("summary_result")
        if summary_result:
            kv_row("Method", summary_result.method)
            kv_row("Length Setting", summary_result.length_setting.capitalize())
            kv_row("Original Words", str(summary_result.original_word_count))
            kv_row("Summary Words", str(summary_result.summary_word_count))
            kv_row("Compression Ratio", f"{summary_result.compression_ratio}%")
            pdf.ln(2)
            pdf.set_font('Helvetica', 'B', 10)
            pdf.cell(0, 6, "Summary Text:", ln=True)
            body_text(summary_result.summary)

            # Key sentences
            pdf.set_font('Helvetica', 'B', 10)
            pdf.cell(0, 6, "Key Sentences:", ln=True)
            pdf.set_font('Helvetica', '', 10)
            for i, sent in enumerate(summary_result.key_sentences[:5], 1):
                safe_sent = sent[:150].encode('latin-1', errors='replace').decode('latin-1')
                pdf.multi_cell(0, 5, f"  {i}. {safe_sent}")
            pdf.ln(3)

        # Section 2: Keywords
        section_heading("2. Keywords & Topic Tags")
        keyword_result = analysis.get("keyword_result")
        if keyword_result:
            kv_row("Topic Tags", ", ".join(keyword_result.topic_tags))
            pdf.ln(2)
            pdf.set_font('Helvetica', 'B', 10)
            pdf.cell(0, 6, "Top Keywords:", ln=True)
            pdf.set_font('Helvetica', '', 10)
            for kw, score in keyword_result.keywords[:10]:
                pdf.cell(0, 5, f"  • {kw}  ({score:.4f})", ln=True)
            pdf.ln(3)

        # Section 3: Statistics
        section_heading("3. Text Statistics")
        stats = analysis.get("stats")
        if stats:
            kv_row("Characters", str(stats.char_count))
            kv_row("Words", str(stats.word_count))
            kv_row("Unique Words", str(stats.unique_word_count))
            kv_row("Sentences", str(stats.sentence_count))
            kv_row("Avg Word Length", f"{stats.avg_word_length} chars")
            kv_row("Avg Sentence Length", f"{stats.avg_sentence_length} words")
            kv_row("Lexical Diversity", f"{stats.lexical_diversity:.3f}")
            kv_row("Stopword %", f"{stats.stopword_percentage}%")
            kv_row("Reading Time", f"{stats.reading_time_minutes} min")
            pdf.ln(3)

        # Output PDF as bytes
        return bytes(pdf.output())

    except ImportError:
        # fpdf2 not installed — return a plain text fallback as bytes
        print("Warning: fpdf2 not installed. Returning plain text report.")
        txt = generate_txt_report(analysis)
        return txt.encode('utf-8')
    except Exception as e:
        print(f"Warning: PDF generation failed: {e}")
        txt = generate_txt_report(analysis)
        return txt.encode('utf-8')


def generate_summary_txt(analysis: dict) -> str:
    """
    Generate a plain text file containing only the summary.
    
    Args:
        analysis: Dictionary containing all analysis results
        
    Returns:
        Summary text as plain string
    """
    summary_result = analysis.get("summary_result")
    if not summary_result:
        return "No summary available."

    lines = [
        "SUMMARY",
        "=" * 40,
        f"Method: {summary_result.method}",
        f"Length: {summary_result.length_setting.capitalize()}",
        f"Compression: {summary_result.compression_ratio}% of original",
        "",
        summary_result.summary,
        "",
        "KEY POINTS:",
    ]
    for point in summary_result.bullet_points:
        lines.append(point)

    return "\n".join(lines)
