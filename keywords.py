"""
Keyword Extraction Module
Extracts keywords, n-grams, and infers topic tags from text.
Supports TF-IDF and optional KeyBERT extraction.
"""

from dataclasses import dataclass, field
from typing import List, Tuple
from preprocess import PreprocessResult


@dataclass
class KeywordResult:
    """
    Result of keyword extraction.
    
    Attributes:
        keywords: List of (keyword, score) tuples sorted by relevance
        frequency_table: Dict mapping word to frequency count
        unigrams: Top single-word terms with counts
        bigrams: Top two-word phrases with counts
        trigrams: Top three-word phrases with counts
        topic_tags: Inferred topic categories for the text
    """
    keywords: List[Tuple[str, float]]
    frequency_table: dict
    unigrams: List[Tuple[str, int]]
    bigrams: List[Tuple[str, int]]
    trigrams: List[Tuple[str, int]]
    topic_tags: List[str]


# Topic taxonomy: keyword patterns -> topic label
TOPIC_TAXONOMY = {
    "Product Review":     ["product", "quality", "price", "buy", "purchase", "review",
                           "battery", "camera", "display", "performance", "value", "brand",
                           "shipping", "delivery", "recommend", "rating", "stars"],
    "Movie Review":       ["film", "movie", "actor", "actress", "director", "plot",
                           "scene", "character", "cinema", "watch", "story", "cast",
                           "visual", "soundtrack", "effects", "sequel", "genre"],
    "Technology":         ["technology", "software", "data", "algorithm", "computer",
                           "internet", "digital", "system", "network", "code", "program",
                           "artificial", "intelligence", "machine", "learning", "model",
                           "cloud", "database", "api", "framework"],
    "Health & Medicine":  ["health", "medical", "disease", "patient", "doctor", "hospital",
                           "treatment", "diagnosis", "medicine", "drug", "clinical",
                           "symptom", "therapy", "surgery", "vaccine", "research"],
    "Politics":           ["politics", "government", "election", "policy", "president",
                           "minister", "parliament", "vote", "party", "democracy",
                           "law", "senate", "congress", "campaign", "candidate"],
}


def _tfidf_keywords(text: str, top_n: int = 15) -> List[Tuple[str, float]]:
    """
    Extract keywords using TF-IDF scoring.
    
    Uses scikit-learn's TfidfVectorizer on the single document.
    Words are ranked by their TF-IDF score.
    
    Args:
        text: Input text
        top_n: Number of top keywords to return
        
    Returns:
        List of (keyword, score) tuples sorted by score descending
    """
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        import numpy as np

        # Fit TF-IDF on the single document
        # Use sublinear_tf to dampen high-frequency terms
        vectorizer = TfidfVectorizer(
            max_features=200,
            stop_words='english',
            ngram_range=(1, 1),
            sublinear_tf=True,
            min_df=1
        )
        
        # TF-IDF needs at least one document
        tfidf_matrix = vectorizer.fit_transform([text])
        
        # Get feature names and their scores
        feature_names = vectorizer.get_feature_names_out()
        scores = tfidf_matrix.toarray()[0]
        
        # Create (word, score) pairs and sort by score
        word_scores = [(feature_names[i], float(scores[i]))
                       for i in range(len(feature_names)) if scores[i] > 0]
        word_scores.sort(key=lambda x: x[1], reverse=True)
        
        return word_scores[:top_n]

    except Exception as e:
        print(f"Warning: TF-IDF keyword extraction failed: {e}")
        # Fallback: simple word frequency
        from collections import Counter
        import string
        words = text.lower().split()
        translator = str.maketrans('', '', string.punctuation)
        words = [w.translate(translator) for w in words if w.translate(translator)]
        # Remove common stopwords manually
        basic_stops = {'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been',
                       'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will',
                       'would', 'could', 'should', 'may', 'might', 'shall', 'can',
                       'to', 'of', 'in', 'for', 'on', 'with', 'at', 'by', 'from',
                       'and', 'or', 'but', 'not', 'this', 'that', 'it', 'its'}
        words = [w for w in words if w not in basic_stops and len(w) > 2]
        freq = Counter(words)
        max_freq = max(freq.values()) if freq else 1
        return [(w, c / max_freq) for w, c in freq.most_common(top_n)]


def _keybert_keywords(text: str, top_n: int = 15) -> List[Tuple[str, float]]:
    """
    Extract keywords using KeyBERT (BERT-based semantic keyword extraction).
    
    Falls back to TF-IDF if KeyBERT is not installed.
    
    Args:
        text: Input text
        top_n: Number of top keywords to return
        
    Returns:
        List of (keyword, score) tuples sorted by score descending
    """
    try:
        # Lazy import — only load if available
        from keybert import KeyBERT
        
        # Initialize KeyBERT model (uses sentence-transformers under the hood)
        kw_model = KeyBERT()
        
        # Extract keywords with diversity (MMR algorithm)
        keywords = kw_model.extract_keywords(
            text,
            keyphrase_ngram_range=(1, 2),  # Allow unigrams and bigrams
            stop_words='english',
            use_mmr=True,           # Maximal Marginal Relevance for diversity
            diversity=0.5,
            top_n=top_n
        )
        
        return keywords  # Already (keyword, score) format

    except ImportError:
        # KeyBERT not installed, fall back to TF-IDF
        print("Info: KeyBERT not available, using TF-IDF for keyword extraction")
        return _tfidf_keywords(text, top_n)
    except Exception as e:
        print(f"Warning: KeyBERT extraction failed ({e}), falling back to TF-IDF")
        return _tfidf_keywords(text, top_n)


def _extract_ngrams(text: str, n: int, top_n: int = 5) -> List[Tuple[str, int]]:
    """
    Extract top N-grams from text using CountVectorizer.
    
    Args:
        text: Input text
        n: N-gram size (1=unigram, 2=bigram, 3=trigram)
        top_n: Number of top n-grams to return
        
    Returns:
        List of (ngram_string, count) tuples sorted by count descending
    """
    try:
        from sklearn.feature_extraction.text import CountVectorizer
        import numpy as np

        # Configure vectorizer for the specified n-gram range
        vectorizer = CountVectorizer(
            ngram_range=(n, n),
            stop_words='english',
            min_df=1,
            max_features=100
        )
        
        # Fit and transform the single document
        count_matrix = vectorizer.fit_transform([text])
        
        # Get feature names and counts
        feature_names = vectorizer.get_feature_names_out()
        counts = count_matrix.toarray()[0]
        
        # Create (ngram, count) pairs and sort
        ngram_counts = [(feature_names[i], int(counts[i]))
                        for i in range(len(feature_names)) if counts[i] > 0]
        ngram_counts.sort(key=lambda x: x[1], reverse=True)
        
        return ngram_counts[:top_n]

    except Exception as e:
        print(f"Warning: N-gram extraction failed for n={n}: {e}")
        return []


def _infer_topic_tags(keywords: List[Tuple[str, float]]) -> List[str]:
    """
    Infer topic tags by matching keywords against a predefined taxonomy.
    
    Scoring: each keyword match adds its TF-IDF score to the topic's total.
    Topics with score > 0 are returned, sorted by score.
    
    Args:
        keywords: List of (keyword, score) tuples
        
    Returns:
        List of matched topic tag strings (e.g., ["Technology", "Health & Medicine"])
    """
    # Build a set of keyword strings for fast lookup
    keyword_set = {kw.lower() for kw, _ in keywords}
    keyword_scores = {kw.lower(): score for kw, score in keywords}
    
    # Score each topic based on keyword matches
    topic_scores = {}
    for topic, topic_keywords in TOPIC_TAXONOMY.items():
        score = 0.0
        for tk in topic_keywords:
            if tk in keyword_set:
                # Add the keyword's TF-IDF score to topic score
                score += keyword_scores.get(tk, 0.1)
        if score > 0:
            topic_scores[topic] = score
    
    if not topic_scores:
        return ["General Text"]
    
    # Sort topics by score and return top matches
    sorted_topics = sorted(topic_scores, key=topic_scores.get, reverse=True)
    
    # Return top 2 topics maximum, or "General Text" if none matched
    return sorted_topics[:2] if sorted_topics else ["General Text"]


def extract_keywords(
    text: str,
    preprocess_result: PreprocessResult,
    use_keybert: bool = True
) -> KeywordResult:
    """
    Main keyword extraction function.
    
    Extracts keywords, n-grams, builds frequency table, and infers topic tags.
    
    Args:
        text: Original (unprocessed) text for n-gram extraction
        preprocess_result: Result from preprocess() for frequency table
        use_keybert: Whether to attempt KeyBERT extraction (falls back to TF-IDF)
        
    Returns:
        KeywordResult with all extracted information
    """
    # Extract keywords using the selected method
    if use_keybert:
        keywords = _keybert_keywords(text, top_n=15)
    else:
        keywords = _tfidf_keywords(text, top_n=15)
    
    # Build frequency table from preprocessed tokens
    from collections import Counter
    freq_table = dict(Counter(preprocess_result.tokens).most_common(50))
    
    # Extract n-grams from original text (better context than preprocessed)
    unigrams = _extract_ngrams(text, n=1, top_n=5)
    bigrams = _extract_ngrams(text, n=2, top_n=5)
    trigrams = _extract_ngrams(text, n=3, top_n=5)
    
    # Infer topic tags from extracted keywords
    topic_tags = _infer_topic_tags(keywords)
    
    return KeywordResult(
        keywords=keywords,
        frequency_table=freq_table,
        unigrams=unigrams,
        bigrams=bigrams,
        trigrams=trigrams,
        topic_tags=topic_tags
    )
