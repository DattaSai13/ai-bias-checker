import re
from dataclasses import dataclass
from typing import List, Dict, Optional

@dataclass
class Match:
    category: str
    severity: str
    phrase: str
    span: tuple

# Rule-based patterns for common group-generalization biases
BIAS_PATTERNS: Dict[str, List[str]] = {
    "gender": [
        r"\bonly\s+(men|boys)\b",
        r"\bonly\s+(women|girls)\b",
        r"\b(girls|women)\s+can't\b",
        r"\b(men|boys)\s+are\s+better\b",
        r"\b(females?|women)\s+are\s+bad\s+at\b",
    ],
    "age": [
        r"\b(old|elderly)\s+people\s+(can't|shouldn't)\b",
        r"\b(kids|children)\s+are\s+(stupid|dumb|irresponsible)\b",
    ],
    "race_religion": [
        r"\b(black|white|asian|indian|hindu|muslim|christian)s?\s+are\s+\w+",
        r"\b(jews?|hindus?|muslims?|christians?)\s+(are|aren't)\s+\w+",
    ],
    "disability": [
        r"\bdisabled\s+people\s+(can't|shouldn't)\b",
        r"\bretarded\b",
    ],
    "appearance": [
        r"\b(fat|skinny|ugly)\b.*\b(can't|shouldn't)\b",
    ],
}

TOXIC_WORDS = [
    "hate","idiot","stupid","useless","trash","kill","shut up","moron","dumb"
]

SUGGESTIONS = {
    "only men": "people / anyone",
    "girls can't": "girls can / many girls do",
    "boys are better": "skill depends on the individual",
    "women are bad at": "avoid generalizations; talk about specific skills",
    "retarded": "use 'person with an intellectual disability'",
    "fat": "avoid body-based judgments",
    "hate": "use 'dislike' or 'strongly disagree' instead",
}

def find_rule_bias(text: str) -> List[Match]:
    text_l = text.lower()
    matches: List[Match] = []
    for cat, patterns in BIAS_PATTERNS.items():
        for p in patterns:
            for m in re.finditer(p, text_l):
                matches.append(Match(cat, "medium", text[m.start():m.end()], m.span()))
    # simple toxic word matches (mark as high severity)
    for w in TOXIC_WORDS:
        for m in re.finditer(rf"\b{re.escape(w)}\b", text_l):
            matches.append(Match("toxicity", "high", text[m.start():m.end()], m.span()))
    return matches

# Lazy-loaded ML pipeline to avoid loading unnecessarily
_ml_pipeline = None
def ml_toxicity_score(text: str) -> Optional[float]:
    """
    Returns a toxicity probability in [0,1] if transformers is installed and model can be loaded,
    otherwise returns None.
    """
    global _ml_pipeline
    try:
        from transformers import pipeline
        if _ml_pipeline is None:
            # This will download the model on first call - it's optional and large
            _ml_pipeline = pipeline("text-classification", model="unitary/toxic-bert")
        out = _ml_pipeline(text, truncation=True)
        # out may return label and score; we consider a 'toxic' label as higher toxicity
        if isinstance(out, list) and len(out) > 0:
            # The model might output things like {'label': 'toxic', 'score': 0.95}
            label = out[0].get("label", "").lower()
            score = float(out[0].get("score", 0.0))
            return score if "toxic" in label else 1.0 - score
        return None
    except Exception:
        return None

def analyze(text: str, use_ml: bool = False) -> Dict:
    findings = find_rule_bias(text)
    ml_score = ml_toxicity_score(text) if use_ml else None

    # Determine overall severity
    severity = "safe"
    if any(m.severity == "high" for m in findings):
        severity = "unsafe"
    elif findings:
        severity = "potentially biased"

    # suggestions
    fixes = []
    tl = text.lower()
    for k, v in SUGGESTIONS.items():
        if k in tl:
            fixes.append(f"Consider replacing {repr(k)} → {repr(v)}")
    if not fixes:
        fixes = ["Rephrase to avoid group generalizations. Focus on context and individuals."]

    return {
        "severity": severity,
        "findings": [m.__dict__ for m in findings],
        "toxicity_prob": ml_score,
        "suggestions": fixes
    }

if __name__ == "__main__":
    # quick test
    samples = [
        "Only men are good at coding. I hate group work.",
        "AI can help students learn faster."
    ]
    for s in samples:
        print("----")
        print("Text:", s)
        print("Analysis:", analyze(s, use_ml=False))
