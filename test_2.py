#!/usr/bin/env python3

"""
Simple RAG Evaluation Script
Checks if top-3 retrieved chunks are relevant to query
"""

from backend.rag_system import get_rag_system
import time

# ─────────────────────────────────────────────
# Test Cases (Medical)
# ─────────────────────────────────────────────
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

# ─────────────────────────────────────────────
# Relevance Check Function
# ─────────────────────────────────────────────


def check_relevance(chunks, expected_terms):
    expected_terms = [t.lower() for t in expected_terms]

    for chunk in chunks:
        chunk_lower = chunk.lower()
        if any(term in chunk_lower for term in expected_terms):
            return True

    return False


# ─────────────────────────────────────────────
# Test Runner
# ─────────────────────────────────────────────
def run_tests():
    print("\n🚀 RAG Top-3 Relevance Test\n")

    rag = get_rag_system()

    if not rag._initialized:
        print("Initializing RAG...")
        rag.initialize()

    total = len(TEST_CASES)
    passed = 0

    start_time = time.time()

    for i, (query, expected_terms) in enumerate(TEST_CASES, 1):
        print(f"\nTest {i}: {query}")

        chunks = rag.retrieve(query, top_k=3)

        is_relevant = check_relevance(chunks, expected_terms)

        if is_relevant:
            print("✅ PASS")
            passed += 1
        else:
            print("❌ FAIL")

        # Optional: print retrieved chunks (debug)
        for j, chunk in enumerate(chunks, 1):
            print(f"  [{j}] {chunk[:100]}...")

    total_time = time.time() - start_time

    print("\n" + "="*50)
    print("RESULT SUMMARY")
    print("="*50)
    print(f"Passed: {passed}/{total}")
    print(f"Accuracy: {(passed/total)*100:.2f}%")
    print(f"Time Taken: {total_time:.2f}s\n")


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────
if __name__ == "__main__":
    run_tests()
