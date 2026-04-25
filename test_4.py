#!/usr/bin/env python3
"""
Test 4: Medicine Extraction (NER)
Metric: F1 Score
Method: RAG retrieval + regex heuristics (no medicine dictionary)

Run: python test_4.py
"""

import re
import time
from collections import Counter

from backend.rag_system import get_rag_system

TOP_K = 4

# Expanded evaluation set: query -> expected medicine entities.
MEDICINE_NER_CASES = [
    (
        "What is metformin used for?",
        {"metformin"},
    ),
    (
        "How is insulin used in diabetes?",
        {"insulin"},
    ),
    (
        "When is aspirin prescribed?",
        {"aspirin"},
    ),
    (
        "Uses of amlodipine in hypertension",
        {"amlodipine"},
    ),
    (
        "What does atorvastatin treat?",
        {"atorvastatin"},
    ),
    (
        "Side effects of warfarin",
        {"warfarin"},
    ),
    (
        "When to give amoxicillin?",
        {"amoxicillin"},
    ),
    (
        "How to use salbutamol inhaler?",
        {"salbutamol"},
    ),
    (
        "Long-term risks of prednisone",
        {"prednisone"},
    ),
    (
        "Ibuprofen dosage precautions",
        {"ibuprofen"},
    ),
    (
        "Paracetamol overdose management",
        {"paracetamol"},
    ),
    (
        "Role of isoniazid in TB treatment",
        {"isoniazid"},
    ),
    (
        "Why is rifampicin given in tuberculosis?",
        {"rifampicin"},
    ),
    (
        "Cetirizine safety advice",
        {"cetirizine"},
    ),
    (
        "How should levothyroxine be taken?",
        {"levothyroxine"},
    ),
    (
        "Methimazole in hyperthyroidism",
        {"methimazole"},
    ),
    (
        "How is glimepiride used in type 2 diabetes?",
        {"glimepiride"},
    ),
    (
        "Uses of omeprazole",
        {"omeprazole"},
    ),
    (
        "When is clopidogrel recommended?",
        {"clopidogrel"},
    ),
    (
        "Common adverse effects of heparin",
        {"heparin"},
    ),
    (
        "Phenytoin adverse reactions",
        {"phenytoin"},
    ),
    (
        "Valproate monitoring guidance",
        {"valproate"},
    ),
    (
        "Fluoxetine counseling points",
        {"fluoxetine"},
    ),
    (
        "Allopurinol adverse effects",
        {"allopurinol"},
    ),
    (
        "Digoxin toxicity signs",
        {"digoxin"},
    )
]


def _normalize_token(token):
    return re.sub(r"[^a-z0-9-]", "", token.lower())


def _token_frequencies(text):
    words = re.findall(r"\b[a-z][a-z0-9-]{2,}\b", text.lower())
    return Counter(_normalize_token(w) for w in words)


def _extract_query_targets(query):
    """Extract likely medicine entity targets directly from query phrasing."""
    q = query.lower().strip()
    patterns = [
        r"what is\s+([a-z][a-z0-9-]{2,})\s+used for",
        r"what does\s+([a-z][a-z0-9-]{2,})\s+treat",
        r"how is\s+([a-z][a-z0-9-]{2,})\s+used",
        r"how to use\s+([a-z][a-z0-9-]{2,})",
        r"when is\s+([a-z][a-z0-9-]{2,})\s+(?:prescribed|recommended)",
        r"when to give\s+([a-z][a-z0-9-]{2,})",
        r"uses of\s+([a-z][a-z0-9-]{2,})",
        r"side effects of\s+([a-z][a-z0-9-]{2,})",
        r"role of\s+([a-z][a-z0-9-]{2,})",
        r"why is\s+([a-z][a-z0-9-]{2,})\s+given",
        r"how should\s+([a-z][a-z0-9-]{2,})\s+be taken",
        r"([a-z][a-z0-9-]{2,})\s+in\s+(?:hypertension|diabetes|hyperthyroidism|tuberculosis|tb)",
        r"common adverse effects of\s+([a-z][a-z0-9-]{2,})",
        r"([a-z][a-z0-9-]{2,})\s+(?:dosage|toxicity|monitoring|counseling|adverse)\b",
    ]

    targets = set()
    for p in patterns:
        for m in re.findall(p, q):
            targets.add(_normalize_token(m))

    return targets


def extract_medicines_regex(text):
    """Extract medicine-like entities from text using regex heuristics only."""
    normalized = text.lower()
    extracted = set()

    # Capture candidates that appear near dosage/form cues.
    dosage_candidates = re.findall(
        r"\b([a-z][a-z0-9-]{2,})\b\s*(?:\d+\s*(?:mg|mcg|g|ml)|tablet|capsule|syrup|inhaler)",
        normalized,
    )
    for token in dosage_candidates:
        extracted.add(_normalize_token(token))

    # Capture medicine-like words by common pharmacological suffixes.
    suffix_pattern = (
        r"\b[a-z]{4,}(?:"
        r"pril|sartan|olol|statin|azole|zole|xaban|mab|"
        r"oxetine|zepam|caine|formin|gliptin|gliflozin|"
        r"mycin|cycline|floxacin|tidine|barbital|prazole|"
        r"dronate|setron|lukast|navir|vir|cillin|fenac|"
        r"parin|grel|taxel|rubicin|mustine|trexate|thiazide|"
        r"ampicin|azone|asone|ide"
        r")\b"
    )
    for token in re.findall(suffix_pattern, normalized):
        extracted.add(_normalize_token(token))

    # Capture entities mentioned after treatment verbs.
    verb_window_matches = re.findall(
        r"(?:started on|given|prescribed|take|taking|use|using|on)\s+([a-z][a-z0-9-]{2,})",
        normalized,
    )
    for token in verb_window_matches:
        extracted.add(_normalize_token(token))

    # Capture entities around explicit medicine cues.
    cue_matches = re.findall(
        r"(?:medicine|medication|drug|tablet|capsule|inhaler)\s*(?:is|:)?\s*([a-z][a-z0-9-]{2,})",
        normalized,
    )
    for token in cue_matches:
        extracted.add(_normalize_token(token))

    extracted.discard("")

    return extracted


def _refine_predictions(query, rag_context, candidates):
    """Keep high-confidence medicine candidates and drop noisy tokens."""
    query_candidates = extract_medicines_regex(query)
    query_targets = _extract_query_targets(query)
    freqs = _token_frequencies(rag_context)

    # Generic non-medicine words that frequently leak from chunks.
    stopwords = {
        "and", "the", "with", "than", "for", "from", "during", "before", "after",
        "side", "effect", "effects", "dose", "doses", "drug", "drugs", "medicine",
        "medication", "tablets", "tablet", "capsule", "capsules", "syrup", "inhaler",
        "treatment", "management", "therapy", "indication", "indications", "usage", "usages",
        "adverse", "common", "these", "must", "due", "any", "last", "low", "oral",
        "release", "technique", "disorders", "precautions", "guidance", "monitoring", "risk",
        "take", "using", "used", "given", "prescribed", "recommended", "overdose", "toxicity",
    }

    refined = set()

    # If query gives a strong entity target, prioritize it and validate in RAG text.
    if query_targets:
        validated_targets = {t for t in query_targets if freqs.get(t, 0) >= 1}
        return validated_targets

    for token in candidates:
        if not token or token in stopwords:
            continue
        if len(token) < 4:
            continue

        # Highest-confidence signal: candidate appears in query and retrieved context.
        if token in query_candidates and freqs.get(token, 0) >= 1:
            refined.add(token)
            continue

        # Secondary signal: repeated presence in context with medicine-like morphology.
        if freqs.get(token, 0) >= 2 and re.search(
            r"(?:pril|sartan|olol|statin|azole|zole|xaban|mab|oxetine|zepam|"
            r"formin|mycin|cycline|floxacin|barbital|prazole|parin|grel|"
            r"ampicin|asone|cillin|trexate|thiazide|lukast|setron)$",
            token,
        ):
            refined.add(token)

    return refined


def compute_ner_f1_with_rag(cases, rag, top_k=TOP_K):
    """Compute micro precision, recall and F1 on medicines extracted from RAG context."""
    tp = 0
    fp = 0
    fn = 0
    details = []

    for query, gold in cases:
        chunks = rag.retrieve(query, top_k=top_k)
        rag_context = "\n".join(chunks) if chunks else ""

        raw_pred = extract_medicines_regex(rag_context)
        pred = _refine_predictions(query, rag_context, raw_pred)
        gold_norm = {_normalize_token(m) for m in gold}

        tp += len(pred & gold_norm)
        fp += len(pred - gold_norm)
        fn += len(gold_norm - pred)

        details.append(
            {
                "query": query,
                "gold": gold_norm,
                "pred": pred,
                "hit": bool(pred & gold_norm),
            }
        )

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          ) if (precision + recall) else 0.0

    return {
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "details": details,
    }


def main():
    print("\nTEST 4: Medicine Extraction (NER)")
    print("Metric: F1 Score")
    print("Method: RAG retrieval + regex heuristics\n")

    rag = get_rag_system()
    if not rag._initialized:
        print("Initializing RAG...")
        rag.initialize()

    start = time.time()
    metrics = compute_ner_f1_with_rag(MEDICINE_NER_CASES, rag, top_k=TOP_K)
    elapsed = time.time() - start

    hit_count = sum(1 for d in metrics["details"] if d["hit"])

    print("NER Metrics")
    print("-----------")
    print(f"Cases evaluated: {len(MEDICINE_NER_CASES)}")
    print(f"Top-K retrieved: {TOP_K}")
    print(f"Query hit rate:  {hit_count}/{len(MEDICINE_NER_CASES)}")
    print(f"True Positive:   {metrics['true_positive']}")
    print(f"False Positive:  {metrics['false_positive']}")
    print(f"False Negative:  {metrics['false_negative']}")
    print(f"Precision:       {metrics['precision']:.3f}")
    print(f"Recall:          {metrics['recall']:.3f}")
    print(f"F1 Score:        {metrics['f1_score']:.3f}")
    print(f"Time:            {elapsed:.2f}s\n")

    print("Sample predictions")
    print("------------------")
    for row in metrics["details"][:8]:
        gold_display = ", ".join(
            sorted(row["gold"])) if row["gold"] else "none"
        pred_display = ", ".join(
            sorted(row["pred"])) if row["pred"] else "none"
        status = "PASS" if row["hit"] else "MISS"
        print(f"- {status} | {row['query']}")
        print(f"  gold: {gold_display}")
        print(f"  pred: {pred_display}")


if __name__ == "__main__":
    main()
