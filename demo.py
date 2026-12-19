"""RAG, fine-tuning, or something else? Diagnose the failures first.

Stdlib only, deterministic, no network. Policy docs and failure log are made up.
The decision rules are a teaching heuristic, not a benchmark.
"""

import math
import re
from collections import Counter

DOCS = {
    "HR-01": ("Annual Leave",
              "Full-time employees get 24 days of paid annual leave per year. "
              "Up to 5 unused days carry over into the next year."),
    "HR-02": ("Parental Leave",
              "Primary caregivers receive 26 weeks of paid parental leave. "
              "Secondary caregivers receive 6 weeks."),
    "FIN-01": ("Travel Expenses",
               "Hotel stays are reimbursed up to 180 dollars per night. "
               "Submit travel receipts within 30 days of the trip."),
    "FIN-02": ("Purchase Approvals",
               "Purchases above 5000 dollars need approval from a department head "
               "before an order is placed."),
    "IT-01": ("Password Rules",
              "Passwords must be at least 14 characters. Multi-factor "
              "authentication is required for remote access."),
    "OPS-01": ("Customer Refunds",
               "Customers may request a refund within 45 days of delivery. "
               "Refunds are paid to the original payment method."),
}

QUESTION = "How many days after delivery can a customer request a refund?"

STOPWORDS = frozenset(
    "a an and are at be before can do for from get how i in into is it many may "
    "must need next of on our per the to what when with".split()
)

# Below this cosine score we say "no source found" instead of citing a weak match.
MIN_SCORE = 0.15


def tokenize(text):
    words = re.findall(r"[a-z0-9]+", text.lower())
    # Crude plural stripping so "refunds" matches "refund".
    return [w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w
            for w in words if w not in STOPWORDS]


def _vector(tokens, idf):
    return {t: n * idf[t] for t, n in Counter(tokens).items() if t in idf}


def _cosine(a, b):
    dot = sum(w * b.get(t, 0.0) for t, w in a.items())
    norm = math.sqrt(sum(w * w for w in a.values())) * math.sqrt(sum(w * w for w in b.values()))
    return dot / norm if norm else 0.0


def retrieve(question, docs=DOCS):
    """Return (doc_id, score) pairs, best first; ties are ordered by doc_id."""
    tokens = {i: tokenize(f"{title} {body}") for i, (title, body) in docs.items()}
    df = Counter(t for ts in tokens.values() for t in set(ts))
    idf = {t: math.log((1 + len(docs)) / (1 + n)) + 1 for t, n in df.items()}
    query = _vector(tokenize(question), idf)
    scores = [(i, _cosine(query, _vector(ts, idf))) for i, ts in tokens.items()]
    return sorted(scores, key=lambda s: (-s[1], s[0]))


def answer(question, docs=DOCS):
    """Extractive answer: quote the best sentence of the top doc and cite it.

    No language model is involved. Returns (text, citation or None, score).
    """
    ranked = retrieve(question, docs)
    if not ranked or ranked[0][1] < MIN_SCORE:
        return "No source found.", None, ranked[0][1] if ranked else 0.0
    doc_id, score = ranked[0]
    title, body = docs[doc_id]
    wanted = set(tokenize(question))
    sentences = re.split(r"(?<=\.)\s+", body)
    best = max(sentences, key=lambda s: len(wanted & set(tokenize(s))))
    return best, f"[{doc_id}: {title}]", score


# (case id, label, what went wrong)
FAILURE_LOG = {
    "HR helpdesk bot": [
        ("H1", "missing_knowledge", "Did not know the parental leave length"),
        ("H2", "missing_knowledge", "Did not know the carry-over limit"),
        ("H3", "stale_fact", "Quoted last year's leave allowance"),
        ("H4", "missing_knowledge", "Guessed the hotel cap"),
        ("H5", "wrong_format", "Wrote prose instead of the answer template"),
    ],
    "Support reply drafter": [
        ("S1", "wrong_format", "Ticket JSON was missing the priority field"),
        ("S2", "inconsistent_style", "Too casual for a complaint"),
        ("S3", "inconsistent_style", "Greeting and sign-off varied"),
        ("S4", "wrong_format", "Returned markdown in a plain-text channel"),
        ("S5", "inconsistent_style", "Ignored the brand voice"),
    ],
    "Sales proposal assistant": [
        ("P1", "missing_knowledge", "Did not know the refund window"),
        ("P2", "stale_fact", "Used a retired price list"),
        ("P3", "inconsistent_style", "Tone differed between proposals"),
        ("P4", "wrong_format", "Sections were in the wrong order"),
        ("P5", "inconsistent_style", "Mixed first and third person"),
        ("P6", "wrong_format", "Pricing table came out as a paragraph"),
    ],
    "Internal search copilot": [
        ("C1", "access_control", "Showed salary bands to a contractor"),
        ("C2", "access_control", "Summarised a board memo for an intern"),
        ("C3", "missing_knowledge", "Did not find the VPN policy"),
    ],
    "Payroll lookup tool": [
        ("A1", "access_control", "Returned another employee's payslip"),
        ("A2", "access_control", "Let a manager see a different team's pay"),
    ],
    "Meeting notes bot": [
        ("M1", "wrong_format", "Action items had no owner column"),
    ],
}

KNOWLEDGE = ("missing_knowledge", "stale_fact")       # facts: fetch them at answer time
BEHAVIOUR = ("wrong_format", "inconsistent_style")    # habits: prompt first, then train
ACCESS = "access_control"                             # permissions: enforce in code
LABELS = KNOWLEDGE + BEHAVIOUR + (ACCESS,)

# Behaviour failures needed before fine-tuning is worth its data and upkeep cost.
FINE_TUNE_MIN = 4


def decide(cases, prompt_fix_tried=False):
    """Recommend an approach from labelled failures.

    Returns a dict with: recommendation, reasons, counts, blocker.
    Access-control failures never count towards RAG or fine-tuning. They set
    `blocker`, because permissions must be enforced by the surrounding system.
    """
    unknown = sorted({label for _, label, _ in cases} - set(LABELS))
    if unknown:
        raise ValueError(f"unknown failure labels: {unknown}")

    seen = Counter(label for _, label, _ in cases)
    counts = {label: seen[label] for label in LABELS}
    knowledge = sum(counts[x] for x in KNOWLEDGE)
    behaviour = sum(counts[x] for x in BEHAVIOUR)
    blocker = counts[ACCESS] > 0
    train = behaviour >= FINE_TUNE_MIN and prompt_fix_tried

    reasons = []
    if knowledge:
        reasons.append(f"missing/stale facts = {knowledge}: retrieve current documents")
    if train:
        reasons.append(f"format/style failures = {behaviour}, still there after a prompt fix: fine-tune")
    elif behaviour >= FINE_TUNE_MIN:
        reasons.append(f"format/style failures = {behaviour}: try a prompt fix before training")
    elif behaviour:
        reasons.append(f"format/style failures = {behaviour}, under {FINE_TUNE_MIN}: fix the prompt")
    if blocker:
        reasons.append(f"access failures = {counts[ACCESS]}: add permission checks in your "
                       "system (custom work); neither RAG nor fine-tuning enforces them")

    if knowledge and train:
        recommendation = "both"
    elif knowledge:
        recommendation = "RAG"
    elif train:
        recommendation = "fine-tuning"
    elif behaviour:
        recommendation = "prompt fix"
    elif blocker:
        recommendation = "custom system"
    else:
        recommendation = "no change"
        reasons.append("no failures logged")

    return {"recommendation": recommendation, "reasons": reasons,
            "counts": counts, "blocker": blocker}


# Projects whose team already tried a better prompt and still saw the failures.
PROMPT_FIX_TRIED = frozenset({"Support reply drafter", "Sales proposal assistant"})


def main():
    print("1. Missing knowledge, fixed by retrieval")
    print(f"Question:          {QUESTION}")
    print(f"Without documents: {answer(QUESTION, {})[0]}")
    text, citation, score = answer(QUESTION)
    print(f"With retrieval:    {text} {citation} (cosine {score:.3f})")

    print("\n2. Recommendations from the failure log")
    heads = ("Project", "Miss", "Stale", "Format", "Style", "Access", "Recommendation")
    row = "{:<26}{:>5}{:>6}{:>7}{:>6}{:>7}  {}"
    order = ("missing_knowledge", "stale_fact", "wrong_format", "inconsistent_style", ACCESS)
    results = {name: decide(cases, name in PROMPT_FIX_TRIED)
               for name, cases in FAILURE_LOG.items()}
    print(row.format(*heads))
    for name, result in results.items():
        flag = " + access fix" if result["blocker"] and result["recommendation"] != "custom system" else ""
        print(row.format(name, *(result["counts"][x] for x in order),
                         result["recommendation"] + flag))

    print("\n3. Reasons")
    for name, result in results.items():
        print(name)
        for reason in result["reasons"]:
            print(f"  - {reason}")


if __name__ == "__main__":
    main()
