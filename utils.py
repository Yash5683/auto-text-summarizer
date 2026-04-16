"""
Utility Module
Text statistics, file loading, and helper functions.
"""

from dataclasses import dataclass, field
from typing import List, Tuple
import re
import string


@dataclass
class TextStats:
    """
    Statistical analysis of a text document.
    
    Attributes:
        char_count: Total number of characters
        word_count: Total number of words
        unique_word_count: Number of distinct words
        sentence_count: Number of sentences
        avg_word_length: Average characters per word
        avg_sentence_length: Average words per sentence
        lexical_diversity: Ratio of unique words to total words (0-1)
        top_10_words: Most frequent words with counts
        stopword_percentage: Percentage of text that is stopwords
        reading_time_minutes: Estimated reading time at 200 wpm
    """
    char_count: int
    word_count: int
    unique_word_count: int
    sentence_count: int
    avg_word_length: float
    avg_sentence_length: float
    lexical_diversity: float
    top_10_words: List[Tuple[str, int]]
    stopword_percentage: float
    reading_time_minutes: float


def reading_time(word_count: int, wpm: int = 200) -> float:
    """
    Estimate reading time based on word count.
    
    Args:
        word_count: Number of words in the text
        wpm: Words per minute reading speed (default: 200)
        
    Returns:
        Reading time in minutes (rounded to 1 decimal)
    """
    if wpm <= 0:
        return 0.0
    return round(word_count / wpm, 1)


def compute_stats(text: str) -> TextStats:
    """
    Compute comprehensive statistics for a text document.
    
    Args:
        text: Input text to analyze
        
    Returns:
        TextStats dataclass with all computed metrics
    """
    from collections import Counter

    # Character count (including spaces)
    char_count = len(text)

    # Tokenize into words (simple split)
    raw_words = text.split()
    word_count = len(raw_words)

    # Clean words for analysis (lowercase, no punctuation)
    translator = str.maketrans('', '', string.punctuation)
    clean_words = [w.lower().translate(translator) for w in raw_words if w.translate(translator)]

    # Unique word count
    unique_word_count = len(set(clean_words))

    # Sentence count using regex
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    sentences = [s for s in sentences if s.strip()]
    sentence_count = max(len(sentences), 1)  # At least 1

    # Average word length (characters per word)
    if clean_words:
        avg_word_length = round(sum(len(w) for w in clean_words) / len(clean_words), 1)
    else:
        avg_word_length = 0.0

    # Average sentence length (words per sentence)
    avg_sentence_length = round(word_count / sentence_count, 1) if sentence_count > 0 else 0.0

    # Lexical diversity (type-token ratio)
    lexical_diversity = round(unique_word_count / len(clean_words), 3) if clean_words else 0.0

    # Top 10 most frequent words (excluding stopwords)
    try:
        import nltk
        from nltk.corpus import stopwords
        try:
            stop_words = set(stopwords.words('english'))
        except LookupError:
            nltk.download('stopwords', quiet=True)
            stop_words = set(stopwords.words('english'))
        content_words = [w for w in clean_words if w not in stop_words and len(w) > 2]
    except Exception:
        # Fallback: basic stopword list
        basic_stops = {'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been',
                       'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would',
                       'could', 'should', 'to', 'of', 'in', 'for', 'on', 'with',
                       'at', 'by', 'from', 'and', 'or', 'but', 'not', 'this', 'that'}
        content_words = [w for w in clean_words if w not in basic_stops and len(w) > 2]

    freq_counter = Counter(content_words)
    top_10_words = freq_counter.most_common(10)

    # Stopword percentage
    try:
        import nltk
        from nltk.corpus import stopwords
        stop_words = set(stopwords.words('english'))
        stopword_count = sum(1 for w in clean_words if w in stop_words)
    except Exception:
        stopword_count = 0
    stopword_percentage = round((stopword_count / len(clean_words)) * 100, 1) if clean_words else 0.0

    # Reading time
    read_time = reading_time(word_count)

    return TextStats(
        char_count=char_count,
        word_count=word_count,
        unique_word_count=unique_word_count,
        sentence_count=sentence_count,
        avg_word_length=avg_word_length,
        avg_sentence_length=avg_sentence_length,
        lexical_diversity=lexical_diversity,
        top_10_words=top_10_words,
        stopword_percentage=stopword_percentage,
        reading_time_minutes=read_time
    )


def load_sample_text(kind: str) -> str:
    """
    Load a sample text from sample_inputs.txt by section label.
    
    Reads the file and extracts the section matching the given label.
    Sections are delimited by ### LABEL markers.
    
    Args:
        kind: Section label to load — "PRODUCT_REVIEW", "NEWS_ARTICLE", or "MOVIE_REVIEW"
        
    Returns:
        The text content of the requested section, or empty string if not found
    """
    import os

    # Determine path relative to this file's location
    base_dir = os.path.dirname(os.path.abspath(__file__))
    sample_file = os.path.join(base_dir, "sample_inputs.txt")

    try:
        with open(sample_file, 'r', encoding='utf-8') as f:
            content = f.read()

        # Split by section markers
        sections = {}
        # Pattern: ### LABEL followed by content until next ### or end of file
        pattern = r'###\s+(\w+)\s*\n(.*?)(?=###|\Z)'
        matches = re.findall(pattern, content, re.DOTALL)

        for label, text in matches:
            sections[label.strip().upper()] = text.strip()

        # Return the requested section
        return sections.get(kind.upper(), "")

    except FileNotFoundError:
        print(f"Warning: sample_inputs.txt not found at {sample_file}")
        return ""
    except Exception as e:
        print(f"Warning: Could not load sample text: {e}")
        return ""


def extract_text_from_file(uploaded_file) -> str:
    """
    Extract text content from an uploaded file.
    
    Supports:
    - .txt files (UTF-8 decoded)
    - .pdf files (using PyPDF2)
    - .docx files (using python-docx)
    
    Args:
        uploaded_file: Streamlit UploadedFile object
        
    Returns:
        Extracted text as string, or empty string on failure
    """
    filename = uploaded_file.name.lower()

    # Handle plain text files
    if filename.endswith('.txt'):
        try:
            return uploaded_file.read().decode('utf-8')
        except UnicodeDecodeError:
            try:
                # Try latin-1 as fallback encoding
                uploaded_file.seek(0)
                return uploaded_file.read().decode('latin-1')
            except Exception as e:
                print(f"Warning: Could not decode text file: {e}")
                return ""

    # Handle PDF files
    elif filename.endswith('.pdf'):
        try:
            import PyPDF2
            import io
            
            # Read file bytes into memory buffer
            pdf_bytes = uploaded_file.read()
            pdf_reader = PyPDF2.PdfReader(io.BytesIO(pdf_bytes))
            
            # Extract text from all pages
            text_parts = []
            for page in pdf_reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text_parts.append(page_text)
            
            return "\n".join(text_parts)

        except ImportError:
            print("Warning: PyPDF2 not installed. Cannot read PDF files.")
            return ""
        except Exception as e:
            print(f"Warning: Could not extract text from PDF: {e}")
            return ""

    # Handle Word documents
    elif filename.endswith('.docx'):
        try:
            import docx
            import io
            
            # Read file bytes into memory buffer
            docx_bytes = uploaded_file.read()
            doc = docx.Document(io.BytesIO(docx_bytes))
            
            # Extract text from all paragraphs
            text_parts = [paragraph.text for paragraph in doc.paragraphs if paragraph.text.strip()]
            
            return "\n".join(text_parts)

        except ImportError:
            print("Warning: python-docx not installed. Cannot read DOCX files.")
            return ""
        except Exception as e:
            print(f"Warning: Could not extract text from DOCX: {e}")
            return ""

    else:
        print(f"Warning: Unsupported file format: {filename}")
        return ""


def color_keywords_html(text: str, keywords: list) -> str:
    """
    Highlight top keywords in text with yellow background HTML spans.
    
    Wraps each occurrence of a keyword in a <span> with yellow background.
    Case-insensitive matching, preserves original case in output.
    
    Args:
        text: Original text to highlight
        keywords: List of (keyword, score) tuples — top keywords to highlight
        
    Returns:
        HTML string with keywords wrapped in highlight spans
    """
    if not keywords or not text:
        return text

    # Take top 10 keywords for highlighting
    top_keywords = [kw for kw, _ in keywords[:10]]

    # Escape HTML special characters in the text first
    import html
    highlighted = html.escape(text)

    # Sort keywords by length (longest first) to avoid partial replacements
    top_keywords_sorted = sorted(top_keywords, key=len, reverse=True)

    for keyword in top_keywords_sorted:
        # Case-insensitive replacement with highlight span
        escaped_keyword = re.escape(html.escape(keyword))
        pattern = re.compile(f'({escaped_keyword})', re.IGNORECASE)
        highlighted = pattern.sub(
            r'<span style="background-color: #FFD700; padding: 1px 3px; '
            r'border-radius: 3px; font-weight: bold;">\1</span>',
            highlighted
        )

    return highlighted
