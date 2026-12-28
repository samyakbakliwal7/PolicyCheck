"""Remove an insurer and plan name that the search filter already enforces."""
import re


def name_variants(insurer, product):
    """Full names only, longest first, so ordinary words such as Health are never removed alone."""
    names = {product, re.sub(r"\s*\(.*?\)", "", product), *re.findall(r"\((.*?)\)", product)}
    for name in list(names):
        for prefix in (insurer, insurer.split()[0]):
            if name.startswith(prefix + " ") and len(name.split()) > 2:
                names.add(name[len(prefix) + 1:])
        names.add(re.sub(r"\s+Policy$", "", name))
    names = {n for n in names if len(n.split()) > 1 or n == product}
    return sorted(names, key=len, reverse=True) + [insurer]


def strip_plan(question, insurer, product):
    text = question
    for name in name_variants(insurer, product):
        text = re.sub(rf"(?<!\w){re.escape(name)}(?!\w)", "\0", text, flags=re.I)
    if "\0" not in text:
        return question
    # Merge neighbouring names, brackets and the word policy into one marker.
    text = re.sub(r"\0(?:(?:'s)?[\s()]*\0)*\)?(?:\s+(?:policy|plan)\b)?", "\0", text, flags=re.I)
    # Drop phrases that only introduce the plan: "Under the X policy," or "X mein,".
    text = re.sub(r"^(?:(?:under|in|for)\s+(?:the\s+)?)?\0(?:\s+(?:mein|ke|ki|ka)\b)?\s*,?", "", text, flags=re.I)
    text = re.sub(r"\s+(?:under|with)\s+(?:the\s+|my\s+|his\s+)?\0(?=\s*[,.]|\s+(?:has|what|and need)\b)", "", text, flags=re.I)
    # Elsewhere the sentence needs a noun.
    text = re.sub(r"(?:\b(?:the|my|his|her|a)\s+)?\0", "this policy", text, flags=re.I)
    text = re.sub(r"\s+([,.?:;])", r"\1", re.sub(r"\s+", " ", text)).strip(" ,:;")
    return text[:1].upper() + text[1:] if len(text.split()) >= 2 else question
