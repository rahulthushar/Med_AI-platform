#!/usr/bin/env python3

"""
Research-Grade RAG Evaluation Script

Features:
- Semantic similarity scoring (embedding-based)
- MRR, Recall@K, Precision@K
- Batched evaluation (fast)
"""

from backend.rag_system import get_rag_system
from sentence_transformers import util
import numpy as np
import time

# ─────────────────────────────────────────────
# Test Cases (Query + Ideal Answer Concept)
# ─────────────────────────────────────────────

TEST_CASES = [
    ("Treatment for hypertension", "amlodipine blood pressure hypertension"),
    ("Management of diabetes mellitus", "insulin glucose metformin diabetes"),
    ("Asthma treatment options", "bronchodilator inhaler asthma"),
    ("Tuberculosis drugs", "rifampicin isoniazid tuberculosis"),
    ("Hypothyroidism management", "levothyroxine thyroid"),
    ("Paracetamol side effects", "liver toxicity paracetamol"),
    ("Epilepsy treatment", "phenytoin antiepileptic seizure"),
    ("Chronic kidney disease treatment", "renal dialysis kidney"),
    ("Depression medications", "ssri fluoxetine depression"),
    ("Gastric ulcer treatment", "omeprazole proton pump ulcer"),

]
"""
TEST_CASES = [
    ("What is the treatment for hypertension?", [
     "hypertension", "amlodipine", "blood pressure"]),
    ("Symptoms and management of diabetes mellitus",
     ["diabetes", "insulin", "glucose"]),
    ("How is asthma treated?", ["asthma", "bronchodilator", "inhaler"]),
    ("Drugs used for treating tuberculosis", [
     "tuberculosis", "rifampicin", "isoniazid"]),
    ("Management of hypothyroidism", ["hypothyroidism", "levothyroxine"]),
    ("What are the side effects of paracetamol?",
     ["paracetamol", "liver", "toxicity"]),
    ("Treatment options for epilepsy", [
     "epilepsy", "phenytoin", "antiepileptic"]),
    ("How to manage chronic kidney disease?", ["kidney", "renal", "dialysis"]),
    ("Medications used in depression", ["depression", "ssri", "fluoxetine"]),
    ("Treatment for gastric ulcer", ["ulcer", "omeprazole", "proton pump"]),
    ("Patient with chest pain and shortness of breath diagnosis",
     ["myocardial infarction", "angina", "heart attack"]),
    ("Symptoms of hyperthyroidism", [
     "hyperthyroidism", "weight loss", "tachycardia"]),
    ("Signs of liver failure", ["liver failure", "jaundice", "ascites"]),
    ("Early symptoms of Parkinson disease",
     ["parkinson", "tremor", "rigidity"]),
    ("Management of chronic obstructive pulmonary disease",
     ["copd", "bronchodilator", "inhaler"]),
    ("Treatment for rheumatoid arthritis", [
     "rheumatoid arthritis", "methotrexate", "inflammation"]),
    ("What is metformin used for?",
     ["metformin", "diabetes", "glucose"]),

    ("Uses of amlodipine",
        ["amlodipine", "hypertension", "blood pressure"]),

    ("Why is rifampicin prescribed?",
        ["rifampicin", "tuberculosis"]),

    ("What is omeprazole used for?",
        ["omeprazole", "acid", "ulcer"]),
    ("What is metformin used for?",
     ["metformin", "diabetes", "glucose"]),

    ("Uses of amlodipine",
        ["amlodipine", "hypertension", "blood pressure"]),

    ("Why is rifampicin prescribed?",
        ["rifampicin", "tuberculosis"]),

    ("What is omeprazole used for?",
        ["omeprazole", "acid", "ulcer"]),
    ("Side effects of insulin therapy",
     ["insulin", "hypoglycemia"]),

    ("Adverse effects of aspirin",
        ["aspirin", "bleeding", "gastric"]),

    ("Complications of long-term steroid use",
        ["steroid", "immunosuppression", "osteoporosis"]),

    ("Side effects of chemotherapy drugs",
        ["chemotherapy", "nausea", "hair loss"]),
    ("First line treatment for hypertension",
     ["hypertension", "amlodipine", "ace inhibitor"]),

    ("Management of acute asthma attack",
        ["asthma", "bronchodilator", "salbutamol"]),

    ("Treatment for bacterial pneumonia",
        ["pneumonia", "antibiotic"]),

    ("How is type 2 diabetes managed?",
        ["diabetes", "metformin", "lifestyle"]),
    ("Difference between type 1 and type 2 diabetes",
     ["type 1", "type 2", "insulin"]),

    ("When should dialysis be started in kidney disease?",
        ["dialysis", "kidney", "renal failure"]),

    ("Drug interactions of warfarin",
        ["warfarin", "bleeding", "interaction"]),

    ("How does insulin lower blood glucose?",
        ["insulin", "glucose", "mechanism"]),
]
"""
TOP_K = 3
SIM_THRESHOLD = 0.5  # relevance threshold


# ─────────────────────────────────────────────
# Semantic Relevance Function
# ─────────────────────────────────────────────
def compute_similarity(model, query, chunks):
    query_emb = model.encode(query, convert_to_tensor=True)
    chunk_embs = model.encode(chunks, convert_to_tensor=True)

    scores = util.cos_sim(query_emb, chunk_embs)[0]
    return scores.cpu().numpy()


# ─────────────────────────────────────────────
# Evaluation Function
# ─────────────────────────────────────────────
def evaluate_rag(rag):
    model = rag.model

    recall_hits = 0
    precision_total = 0
    rr_sum = 0

    for query, ideal_text in TEST_CASES:
        chunks = rag.retrieve(query, top_k=TOP_K)

        if not chunks:
            continue

        scores = compute_similarity(model, ideal_text, chunks)

        # Determine relevance
        relevant = scores > SIM_THRESHOLD

        # Recall@K
        if any(relevant):
            recall_hits += 1

        # Precision@K
        precision_total += np.sum(relevant) / TOP_K

        # MRR
        for rank, is_rel in enumerate(relevant, start=1):
            if is_rel:
                rr_sum += 1 / rank
                break

    n = len(TEST_CASES)

    return {
        "MRR@3": rr_sum / n,
        "Recall@3": recall_hits / n,
        "Precision@3": precision_total / n
    }


# ─────────────────────────────────────────────
# Main Runner
# ─────────────────────────────────────────────
def main():
    print("\n🚀 Research-Grade RAG Evaluation\n")

    rag = get_rag_system()

    if not rag._initialized:
        print("Initializing RAG...")
        rag.initialize()

    start = time.time()

    metrics = evaluate_rag(rag)

    total_time = time.time() - start

    print("\n📊 RESULTS")
    print("=" * 40)
    for k, v in metrics.items():
        print(f"{k}: {v:.3f}")

    print(f"\n⏱ Time: {total_time:.2f}s\n")


if __name__ == "__main__":
    main()
