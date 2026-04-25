import matplotlib.pyplot as plt
import numpy as np
from backend.rag_system import get_rag_system
from sentence_transformers import util

TOP_K = 3
SIM_THRESHOLD = 0.5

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


def compute_similarity(model, query, chunks):
    q_emb = model.encode(query, convert_to_tensor=True)
    c_emb = model.encode(chunks, convert_to_tensor=True)
    scores = util.cos_sim(q_emb, c_emb)[0]
    return scores.cpu().numpy()


def evaluate_with_details(rag):
    model = rag.model

    recall_hits = 0
    precision_list = []
    rr_list = []
    per_query_scores = []

    for query, ideal in TEST_CASES:
        chunks = rag.retrieve(query, top_k=TOP_K)

        if not chunks:
            continue

        scores = compute_similarity(model, ideal, chunks)
        relevant = scores > SIM_THRESHOLD

        # Recall
        recall_hits += int(any(relevant))

        # Precision
        precision_list.append(np.sum(relevant) / TOP_K)

        # MRR
        rr = 0
        for rank, rel in enumerate(relevant, start=1):
            if rel:
                rr = 1 / rank
                break
        rr_list.append(rr)

        per_query_scores.append(np.mean(scores))

    n = len(TEST_CASES)

    return {
        "MRR": np.mean(rr_list),
        "Recall": recall_hits / n,
        "Precision": np.mean(precision_list),
        "per_query_scores": per_query_scores,
        "rr_list": rr_list,
        "precision_list": precision_list
    }


# ─────────────────────────────────────────────
# Plot Functions
# ─────────────────────────────────────────────
def plot_metrics(metrics):
    names = ["MRR", "Recall", "Precision"]
    values = [metrics["MRR"], metrics["Recall"], metrics["Precision"]]

    plt.figure()
    plt.bar(names, values)
    plt.title("Overall RAG Metrics")
    plt.xlabel("Metrics")
    plt.ylabel("Score")
    plt.show()


def plot_per_query(metrics):
    plt.figure()
    plt.plot(metrics["rr_list"])
    plt.title("MRR per Query")
    plt.xlabel("Query Index")
    plt.ylabel("Reciprocal Rank")
    plt.show()


def plot_similarity_distribution(metrics):
    plt.figure()
    plt.hist(metrics["per_query_scores"], bins=10)
    plt.title("Similarity Score Distribution")
    plt.xlabel("Similarity")
    plt.ylabel("Frequency")
    plt.show()


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────
def main():
    print("\n📊 RAG Evaluation with Plots\n")

    rag = get_rag_system()

    if not rag._initialized:
        rag.initialize()

    metrics = evaluate_with_details(rag)

    print("\nResults:")
    print(f"MRR: {metrics['MRR']:.3f}")
    print(f"Recall: {metrics['Recall']:.3f}")
    print(f"Precision: {metrics['Precision']:.3f}")

    # Generate plots
    plot_metrics(metrics)
    plot_per_query(metrics)
    plot_similarity_distribution(metrics)


if __name__ == "__main__":
    main()
