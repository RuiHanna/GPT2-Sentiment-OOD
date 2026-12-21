"""Local word-order perturbations for supervised sentiment training."""

import re


WORD = re.compile(
    r"-(?:lrb|rrb|lsb|rsb|lcb|rcb)-|"
    r"(?P<word>[^\W_]+(?:[-'’][^\W_]+)*(?:\s+(?:n['’]t|['’](?:s|re|ve|d|ll|m))\b)?)",
    re.IGNORECASE,
)
PROTECTED_WORDS = {
    "although", "barely", "but", "cannot", "despite", "except", "hardly", "however", "neither",
    "never", "no", "nor", "not", "though", "unless", "whereas", "while", "without", "yet",
}


def shuffle_words(sentence, max_span, rng):
    """Return a shuffled view or None if no eligible local change was made."""
    clauses = []
    clause = []
    previous_end = 0
    for match in WORD.finditer(sentence):
        if match["word"] is None or sentence[previous_end:match.start()].strip():
            clauses.append(clause)
            clause = []
        if match["word"] is not None:
            clause.append(match)
        previous_end = match.end()
    clauses.append(clause)

    def is_protected(match):
        word = match[0].casefold().replace("’", "'")
        return word in PROTECTED_WORDS or word.endswith("n't")

    eligible = [words for words in clauses if len(words) >= 3 and not any(map(is_protected, words))]
    if not eligible:
        return None
    words = rng.choice(eligible)
    width = min(max_span, len(words))
    start = rng.randrange(len(words) - width + 1)
    span = words[start:start + width]
    original = [match[0] for match in span]
    shuffled = original.copy()
    rng.shuffle(shuffled)
    if shuffled == original:
        return None
    return sentence[:span[0].start()] + " ".join(shuffled) + sentence[span[-1].end():]
