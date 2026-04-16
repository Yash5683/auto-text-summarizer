"""
Text Summarization Module
Implements multiple summarization strategies:
- Frequency-based (TF-style word scoring)
- Extractive using Sumy LexRank
- Transformer-based (distilbart, with fallback)
"""

# Suppress ALL warnings before any imports — prevents tokenizer/transformer
# messages from leaking into the Streamlit frontend
import warnings
import logging
import os

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"

# Suppress transformers library logging specifically
try:
    from transformers.utils import logging as hf_logging
    hf_logging.set_verbosity_error()
    hf_logging.disable_progress_bar()
except Exception:
    pass

from dataclasses import dataclass, field
from typing import List, Tuple
import re


@dataclass
class SummaryResult:
    """
    Result of a summarization operation.
    
    Attributes:
        summary: The generated summary as a paragraph
        key_sentences: List of the most important sentences
        original_word_count: Word count of the input text
        summary_word_count: Word count of the generated summary
        compression_ratio: Percentage of original text retained
        method: Summarization method used
        bullet_points: Summary formatted as bullet points
        length_setting: The length setting used (short/medium/long)
    """
    summary: str
    key_sentences: List[str]
    original_word_count: int
    summary_word_count: int
    compression_ratio: float
    method: str
    bullet_points: List[str]
    length_setting: str


# Length mapping: setting -> (percentage of sentences, minimum sentences)
LENGTH_MAP = {
    "short":  (0.20, 1),
    "medium": (0.35, 2),
    "long":   (0.50, 3),
}


def _sentence_tokenize(text: str) -> List[str]:
    """
    Split text into sentences using NLTK or regex fallback.
    
    Args:
        text: Input text
        
    Returns:
        List of sentence strings
    """
    try:
        import nltk
        # Ensure punkt is available
        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            nltk.download('punkt', quiet=True)
        try:
            nltk.data.find('tokenizers/punkt_tab')
        except LookupError:
            nltk.download('punkt_tab', quiet=True)
        return nltk.sent_tokenize(text)
    except Exception:
        # Fallback: split on period/exclamation/question mark
        sentences = re.split(r'(?<=[.!?])\s+', text.strip())
        return [s for s in sentences if s.strip()]


def _compute_num_sentences(total_sentences: int, length: str) -> int:
    """
    Compute how many sentences to include in the summary.
    
    Args:
        total_sentences: Total number of sentences in the text
        length: Length setting (short/medium/long)
        
    Returns:
        Number of sentences for the summary
    """
    ratio, min_sents = LENGTH_MAP.get(length, (0.35, 2))
    # Calculate based on ratio, enforce minimum
    num = max(min_sents, round(total_sentences * ratio))
    # Never exceed total sentences
    return min(num, total_sentences)


def _frequency_summarize(text: str, num_sentences: int) -> Tuple[str, List[str]]:
    """
    Frequency-based summarization using TF-style word scoring.
    
    Algorithm:
    1. Tokenize text into sentences and words
    2. Compute word frequency (normalized)
    3. Score each sentence by summing word frequencies
    4. Select top-N sentences, preserving original order
    
    Args:
        text: Input text to summarize
        num_sentences: Number of sentences to include
        
    Returns:
        Tuple of (summary_string, list_of_key_sentences)
    """
    import string
    from collections import Counter

    # Tokenize into sentences
    sentences = _sentence_tokenize(text)
    if len(sentences) <= num_sentences:
        return text, sentences

    # Build word frequency table (lowercase, no punctuation)
    words = text.lower().split()
    # Remove punctuation from words
    translator = str.maketrans('', '', string.punctuation)
    words = [w.translate(translator) for w in words if w.translate(translator)]
    
    # Try to remove stopwords for better scoring
    try:
        import nltk
        from nltk.corpus import stopwords
        try:
            stop_words = set(stopwords.words('english'))
        except LookupError:
            nltk.download('stopwords', quiet=True)
            stop_words = set(stopwords.words('english'))
        words = [w for w in words if w not in stop_words]
    except Exception:
        pass  # Proceed without stopword removal

    # Count word frequencies
    freq = Counter(words)
    
    # Normalize frequencies by max frequency
    max_freq = max(freq.values()) if freq else 1
    freq_normalized = {word: count / max_freq for word, count in freq.items()}

    # Score each sentence by summing normalized word frequencies
    sentence_scores = {}
    for i, sentence in enumerate(sentences):
        score = 0.0
        # Tokenize sentence words
        sent_words = sentence.lower().split()
        sent_words = [w.translate(translator) for w in sent_words]
        for word in sent_words:
            if word in freq_normalized:
                score += freq_normalized[word]
        # Normalize by sentence length to avoid bias toward long sentences
        if len(sent_words) > 0:
            score = score / len(sent_words)
        sentence_scores[i] = score

    # Select top-N sentence indices by score
    top_indices = sorted(
        sorted(sentence_scores, key=sentence_scores.get, reverse=True)[:num_sentences]
    )

    # Reconstruct summary in original sentence order
    key_sentences = [sentences[i] for i in top_indices]
    summary = " ".join(key_sentences)

    return summary, key_sentences


def _sumy_summarize(text: str, num_sentences: int) -> Tuple[str, List[str]]:
    """
    Extractive summarization using Sumy's LexRank algorithm.
    
    LexRank uses graph-based sentence similarity (cosine similarity of TF-IDF vectors)
    to identify the most central/important sentences.
    
    Args:
        text: Input text to summarize
        num_sentences: Number of sentences to include
        
    Returns:
        Tuple of (summary_string, list_of_key_sentences)
    """
    try:
        from sumy.parsers.plaintext import PlaintextParser
        from sumy.nlp.tokenizers import Tokenizer
        from sumy.summarizers.lex_rank import LexRankSummarizer

        # Parse the input text
        parser = PlaintextParser.from_string(text, Tokenizer("english"))
        
        # Initialize LexRank summarizer
        summarizer = LexRankSummarizer()
        
        # Generate summary with specified number of sentences
        summary_sentences = summarizer(parser.document, num_sentences)
        
        # Convert sumy sentence objects to strings
        key_sentences = [str(sentence) for sentence in summary_sentences]
        summary = " ".join(key_sentences)
        
        if not summary.strip():
            # Fallback if sumy returns empty
            return _frequency_summarize(text, num_sentences)
        
        return summary, key_sentences

    except ImportError:
        # Sumy not installed, fall back to frequency method
        print("Warning: sumy not available, falling back to frequency method")
        return _frequency_summarize(text, num_sentences)
    except Exception as e:
        print(f"Warning: Sumy summarization failed ({e}), falling back to frequency method")
        return _frequency_summarize(text, num_sentences)


def _transformer_summarize(text: str, length: str) -> Tuple[str, List[str]]:
    """
    Abstractive summarization using HuggingFace transformers.
    
    Uses sshleifer/distilbart-cnn-12-6 model for abstractive summarization.
    Falls back to sumy if transformers is not installed.
    
    Args:
        text: Input text to summarize
        length: Length setting (short/medium/long) for max_length tuning
        
    Returns:
        Tuple of (summary_string, list_of_key_sentences)
    """
    # Map length setting to token limits
    length_tokens = {
        "short":  (30,  80),
        "medium": (60,  150),
        "long":   (100, 250),
    }
    min_len, max_len = length_tokens.get(length, (60, 150))

    try:
        # Lazy import — only load if available
        from transformers import pipeline
        
        # Load the summarization pipeline with distilbart
        summarizer_pipeline = pipeline(
            "summarization",
            model="sshleifer/distilbart-cnn-12-6",
            # Suppress verbose output
        )
        
        # Truncate input to avoid token limit issues (distilbart max ~1024 tokens)
        # Rough estimate: 1 token ≈ 0.75 words
        max_input_words = 700
        words = text.split()
        if len(words) > max_input_words:
            text = " ".join(words[:max_input_words])
        
        # Run summarization
        result = summarizer_pipeline(
            text,
            max_length=max_len,
            min_length=min_len,
            do_sample=False
        )
        
        summary = result[0]['summary_text'].strip()
        
        # Split summary into sentences for key_sentences
        key_sentences = _sentence_tokenize(summary)
        
        return summary, key_sentences

    except ImportError:
        # transformers not installed
        print("Warning: transformers not available, falling back to sumy")
        sentences = _sentence_tokenize(text)
        num = _compute_num_sentences(len(sentences), length)
        return _sumy_summarize(text, num)
    except Exception as e:
        print(f"Warning: Transformer summarization failed ({e}), falling back to sumy")
        sentences = _sentence_tokenize(text)
        num = _compute_num_sentences(len(sentences), length)
        return _sumy_summarize(text, num)


def summarize(text: str, method: str = "frequency", length: str = "medium") -> SummaryResult:
    """
    Main summarization function. Dispatches to the appropriate method.
    
    Args:
        text: Input text to summarize (must have at least 30 words)
        method: Summarization method — "frequency", "sumy", or "transformer"
        length: Summary length — "short", "medium", or "long"
        
    Returns:
        SummaryResult with summary, metrics, and metadata
        
    Raises:
        ValueError: If text has fewer than 30 words
    """
    # Validate minimum text length
    word_count = len(text.split())
    if word_count < 30:
        raise ValueError(
            f"Text too short for summarization ({word_count} words). "
            "Please provide at least 30 words."
        )

    # Tokenize into sentences
    sentences = _sentence_tokenize(text)
    total_sentences = len(sentences)
    
    # Compute target number of sentences
    num_sentences = _compute_num_sentences(total_sentences, length)

    # Dispatch to the appropriate summarization method
    if method == "frequency":
        summary, key_sentences = _frequency_summarize(text, num_sentences)
        method_label = "Frequency-Based"
    elif method == "sumy":
        summary, key_sentences = _sumy_summarize(text, num_sentences)
        method_label = "Extractive (LexRank)"
    elif method == "transformer":
        summary, key_sentences = _transformer_summarize(text, length)
        method_label = "Transformer (DistilBART)"
    else:
        # Default to frequency if unknown method
        summary, key_sentences = _frequency_summarize(text, num_sentences)
        method_label = "Frequency-Based"

    # Compute summary word count
    summary_word_count = len(summary.split())

    # Enforce compression invariant: summary should be shorter than original
    # If not (e.g., transformer generated more), truncate to original
    if summary_word_count >= word_count:
        # Fall back to frequency method
        summary, key_sentences = _frequency_summarize(text, num_sentences)
        summary_word_count = len(summary.split())
        method_label += " (compressed)"

    # Compute compression ratio (percentage of original retained)
    compression_ratio = round((summary_word_count / word_count) * 100, 1) if word_count > 0 else 0.0

    # Build bullet points from key sentences
    bullet_points = [f"• {sentence.strip()}" for sentence in key_sentences if sentence.strip()]

    return SummaryResult(
        summary=summary,
        key_sentences=key_sentences,
        original_word_count=word_count,
        summary_word_count=summary_word_count,
        compression_ratio=compression_ratio,
        method=method_label,
        bullet_points=bullet_points,
        length_setting=length
    )
