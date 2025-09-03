# integrated_pipeline_simple.py

import disease_classifier_module as clf_mod
import rag_module as rag_mod

def predict_diseases(symptoms: str, top_k: int = 3):
    """Wrapper for classifier"""
    preds = clf_mod.predict_diseases(symptoms)  # <-- make sure this exists
    # normalize format
    if isinstance(preds, dict):
        preds = sorted(preds.items(), key=lambda x: x[1], reverse=True)
    return preds[:top_k]

def retrieve_treatments(disease: str) -> str:
    """Wrapper for RAG"""
    if hasattr(rag_mod, "retrieve_treatments"):
        return rag_mod.retrieve_treatments(disease)
    elif hasattr(rag_mod, "rag"):  # chain-like object
        return rag_mod.rag.run(f"What are the treatments and details for {disease}?")
    return "No retriever available."

def get_disease_and_treatments(symptoms: str, top_k: int = 3):
    preds = predict_diseases(symptoms, top_k)
    results = []
    for disease, conf in preds:
        info = retrieve_treatments(disease)
        results.append({
            "disease": disease,
            "confidence": conf,
            "info": info
        })
    return {"input": symptoms, "results": results}
