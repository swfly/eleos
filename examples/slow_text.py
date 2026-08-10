"""Slow text analyzer — deliberately unoptimized.

Reads a text, finds word frequencies, computes similarity scores between
all pairs of sentences using a naive approach.

Optimization opportunities:
1. Rebuilds word list from scratch for every sentence comparison
2. Uses nested loops with string concatenation
3. Recomputes word frequencies repeatedly instead of caching
4. Naive O(n*m) string matching where better algorithms exist

Usage:
    python slow_text.py [num_sentences]

Default: 200 sentences
"""

import sys
import random
import time


def generate_text(num_sentences):
    """Generate random text with repeated words for analysis."""
    random.seed(42)
    vocabulary = [
        "the", "quick", "brown", "fox", "jumps", "over", "lazy", "dog",
        "a", "fast", "red", "cat", "runs", "under", "slow", "fish",
        "an", "old", "blue", "bird", "flies", "above", "young", "tree",
        "one", "big", "green", "snake", "crawls", "beside", "small", "rock",
        "this", "new", "black", "horse", "gallops", "through", "tall", "grass",
        "that", "wild", "white", "deer", "leaps", "across", "wide", "river",
        "some", "tiny", "gray", "mouse", "scurries", "behind", "dark", "wall",
        "every", "large", "pink", "whale", "swims", "below", "deep", "ocean",
    ]
    sentences = []
    for _ in range(num_sentences):
        length = random.randint(5, 15)
        words = [random.choice(vocabulary) for _ in range(length)]
        sentences.append(" ".join(words))
    return sentences


def get_word_freq(sentence):
    """Get word frequency map for a sentence — deliberately slow."""
    freq = {}
    words = sentence.split()
    for word in words:
        lower_word = word.lower()
        if lower_word in freq:
            freq[lower_word] = freq[lower_word] + 1
        else:
            freq[lower_word] = 1
    return freq


def similarity(freq1, freq2, total1, total2):
    """Compute naive similarity between two sentences using pre-computed frequencies and totals."""

    # Find common words by checking every word in freq1 against every word in freq2
    common_score = 0
    for word in freq1:
        if word in freq2:
            common_score += freq1[word] * freq2[word]

    if total1 == 0 or total2 == 0:
        return 0.0
    return common_score / (total1 * total2)


def find_most_similar_and_stats(sentences, freq_cache, totals_cache):
    """Find the pair of most similar sentences and compute average similarity in one pass."""
    best_score = -1
    best_pair = (0, 1)
    total_score = 0.0
    count = 0

    for i in range(len(sentences)):
        for j in range(i + 1, len(sentences)):
            score = similarity(freq_cache[i], freq_cache[j], totals_cache[i], totals_cache[j])
            total_score += score
            count += 1
            if score > best_score:
                best_score = score
                best_pair = (i, j)

    avg_score = total_score / count if count > 0 else 0.0
    return best_pair, best_score, avg_score


if __name__ == "__main__":
    num_sentences = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    start = time.time()

    sentences = generate_text(num_sentences)
    # Pre-compute word frequencies for all sentences
    freq_cache = [get_word_freq(sent) for sent in sentences]
    # Pre-compute word totals for all sentences
    totals_cache = [sum(freq.values()) for freq in freq_cache]
    pair, score, avg = find_most_similar_and_stats(sentences, freq_cache, totals_cache)

    elapsed = time.time() - start
    print(f"Sentences: {num_sentences}")
    print(f"Most similar: ({pair[0]}, {pair[1]}) score={score:.4f}")
    print(f"Average similarity: {avg:.4f}")
    print(f"Time: {elapsed:.3f}s")
