"""
Text Preprocessing Module
Handles tokenization, cleaning, stopword removal, and lemmatization
"""

from dataclasses import dataclass, field
from typing import List
import string
import nltk

# Global flag to track if NLTK resources are downloaded
_nltk_downloaded = False


def _ensure_nltk_resources():
    """
    Download required NLTK resources on first call.
    Uses a global flag to avoid repeated downloads.
    """
    global _nltk_downloaded
    if not _nltk_downloaded:
        resources = ['punkt', 'stopwords', 'wordnet', 'vader_lexicon', 'punkt_tab']
        for resource in resources:
            try:
                nltk.data.find(f'tokenizers/{resource}')
            except LookupError:
                try:
                    nltk.download(resource, quiet=True)
                except Exception as e:
                    print(f"Warning: Could not download {resource}: {e}")
        _nltk_downloaded = True


@dataclass
class PreprocessConfig:
    """
    Configuration for text preprocessing steps.
    
    Attributes:
        lowercase: Convert all text to lowercase
        remove_punctuation: Remove punctuation marks
        remove_stopwords: Remove common stopwords (the, is, at, etc.)
        lemmatization: Reduce words to their base form (running -> run)
        language: Language for stopwords (default: english)
    """
    lowercase: bool = True
    remove_punctuation: bool = True
    remove_stopwords: bool = True
    lemmatization: bool = True
    language: str = "english"


@dataclass
class PreprocessResult:
    """
    Result of preprocessing operation.
    
    Attributes:
        tokens: List of processed tokens
        steps_applied: Human-readable descriptions of applied steps
        original_text: The input text before processing
        cleaned_text: The processed text as a string
    """
    tokens: List[str]
    steps_applied: List[str]
    original_text: str
    cleaned_text: str


def preprocess(text: str, config: PreprocessConfig) -> PreprocessResult:
    """
    Preprocess text according to the provided configuration.
    
    Steps are applied in order:
    1. Tokenization (split into words)
    2. Lowercase conversion
    3. Punctuation removal
    4. Stopword removal
    5. Lemmatization
    
    Args:
        text: Input text to preprocess
        config: PreprocessConfig object specifying which steps to apply
        
    Returns:
        PreprocessResult containing tokens and metadata
    """
    # Ensure NLTK resources are available
    _ensure_nltk_resources()
    
    # Track which steps were applied
    steps_applied = []
    original_text = text
    
    # Step 1: Tokenization - split text into words
    from nltk.tokenize import word_tokenize
    tokens = word_tokenize(text)
    steps_applied.append("Tokenization (split into words)")
    
    # Step 2: Lowercase conversion
    if config.lowercase:
        tokens = [token.lower() for token in tokens]
        steps_applied.append("Converted to lowercase")
    
    # Step 3: Remove punctuation
    if config.remove_punctuation:
        # Keep only alphanumeric tokens
        tokens = [token for token in tokens if token.isalnum()]
        steps_applied.append("Removed punctuation marks")
    
    # Step 4: Remove stopwords
    if config.remove_stopwords:
        from nltk.corpus import stopwords
        try:
            stop_words = set(stopwords.words(config.language))
            tokens = [token for token in tokens if token not in stop_words]
            steps_applied.append(f"Removed {config.language} stopwords")
        except Exception as e:
            print(f"Warning: Could not load stopwords: {e}")
    
    # Step 5: Lemmatization - reduce words to base form
    if config.lemmatization:
        from nltk.stem import WordNetLemmatizer
        try:
            lemmatizer = WordNetLemmatizer()
            tokens = [lemmatizer.lemmatize(token) for token in tokens]
            steps_applied.append("Applied lemmatization (word base forms)")
        except Exception as e:
            print(f"Warning: Could not apply lemmatization: {e}")
    
    # Reconstruct cleaned text from tokens
    cleaned_text = " ".join(tokens)
    
    return PreprocessResult(
        tokens=tokens,
        steps_applied=steps_applied,
        original_text=original_text,
        cleaned_text=cleaned_text
    )
