# %%
import numpy as np
import pandas as pd
from scipy.stats import mode
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from imblearn.over_sampling import RandomOverSampler

# %%
data = pd.read_csv('disease_dataset.csv')

encoder = LabelEncoder()
data["disease"] = encoder.fit_transform(data["disease"])

X = data.iloc[:, :-1]
y = data.iloc[:, -1]

plt.figure(figsize=(18, 8))
sns.countplot(x=y)
plt.title("Disease Class Distribution Before Resampling")
plt.xticks(rotation=90)
plt.show()

ros = RandomOverSampler(random_state=42)
X_resampled, y_resampled = ros.fit_resample(X, y)
print(data.shape)

# %%
data.head()

# %%
if 'gender' in X_resampled.columns:
    le = LabelEncoder()
    X_resampled['gender'] = le.fit_transform(X_resampled['gender'])

X_resampled = X_resampled.fillna(0)

if len(y_resampled.shape) > 1:
    y_resampled = y_resampled.values.ravel()

models = {
    "Random Forest": RandomForestClassifier(),
    "SVM": SVC()
}

cv_scoring = 'accuracy'
stratified_kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for model_name, model in models.items():
    try:
        scores = cross_val_score(
            model,
            X_resampled,
            y_resampled,
            cv=stratified_kfold,
            scoring=cv_scoring,
            n_jobs=-1,
            error_score='raise'
        )
        print("=" * 50)
        print(f"Model: {model_name}")
        print(f"Scores: {scores}")
        print(f"Mean Accuracy: {scores.mean():.4f}")
    except Exception as e:
        print("=" * 50)
        print(f"Model: {model_name} failed with error:")
        print(e)

# %%
svm_model = SVC()
svm_model.fit(X_resampled, y_resampled)
svm_preds = svm_model.predict(X_resampled)

cf_matrix_svm = confusion_matrix(y_resampled, svm_preds)
plt.figure(figsize=(12, 8))
sns.heatmap(cf_matrix_svm, annot=True, fmt="d")
plt.title("Confusion Matrix for SVM Classifier")
plt.show()

print(f"SVM Accuracy: {accuracy_score(y_resampled, svm_preds) * 100:.2f}%")

# %%
nb_model = GaussianNB()
nb_model.fit(X_resampled, y_resampled)
nb_preds = nb_model.predict(X_resampled)

cf_matrix_nb = confusion_matrix(y_resampled, nb_preds)
plt.figure(figsize=(12, 8))
sns.heatmap(cf_matrix_nb, annot=True, fmt="d")
plt.title("Confusion Matrix for Naive Bayes Classifier")
plt.show()

print(f"Naive Bayes Accuracy: {accuracy_score(y_resampled, nb_preds) * 100:.2f}%")

# %%
rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(X_resampled, y_resampled)
rf_preds = rf_model.predict(X_resampled)

cf_matrix_rf = confusion_matrix(y_resampled, rf_preds)
plt.figure(figsize=(12, 8))
sns.heatmap(cf_matrix_rf, annot=True, fmt="d")
plt.title("Confusion Matrix for Random Forest Classifier")
plt.show()

print(f"Random Forest Accuracy: {accuracy_score(y_resampled, rf_preds) * 100:.2f}%")

# %%
from statistics import mode

final_preds = [mode([i, j, k]) for i, j, k in zip(svm_preds, nb_preds, rf_preds)]
cf_matrix_combined = confusion_matrix(y_resampled, final_preds)
plt.figure(figsize=(12, 8))
sns.heatmap(cf_matrix_combined, annot=True, fmt="d")
plt.title("Confusion Matrix for Combined Model")
plt.show()

print(f"Combined Model Accuracy: {accuracy_score(y_resampled, final_preds) * 100:.2f}%")

# %%
symptoms = X.columns.values
symptom_index = {symptom: idx for idx, symptom in enumerate(symptoms)}

def predict_disease(input_symptoms: str):
    """
    Predict disease based on input symptoms string (comma-separated).
    """
    input_symptoms = input_symptoms.split(",")
    input_data = [0] * len(symptom_index)

    for symptom in input_symptoms:
        symptom = symptom.strip()
        if symptom in symptom_index:
            input_data[symptom_index[symptom]] = 1

    input_df = pd.DataFrame([input_data], columns=symptoms)

    rf_pred = encoder.classes_[rf_model.predict(input_df)[0]]
    nb_pred = encoder.classes_[nb_model.predict(input_df)[0]]
    svm_pred = encoder.classes_[svm_model.predict(input_df)[0]]

    final_pred = mode([rf_pred, nb_pred, svm_pred])

    return {
        "Random Forest Prediction": rf_pred,
        "Naive Bayes Prediction": nb_pred,
        "SVM Prediction": svm_pred,
        "Final Prediction": final_pred
    }

# Example check
print(predict_disease("skin_rash,fever,headache")['Final Prediction'])

# --- Wrapper for integration with pipeline ---
def predict_diseases(symptoms: str):
    """
    Unified wrapper for the chatbot pipeline.
    Returns list of (disease, confidence) tuples.
    Currently confidence=1.0 for Final Prediction.
    """
    result = predict_disease(symptoms)
    final_pred = result["Final Prediction"]
    return [(final_pred, 1.0)]


# -------------------------
# Robust prediction helpers
# -------------------------
from difflib import get_close_matches
import joblib  # optional for saving models later

# Example synonyms mapping: expand this to your needs
_SYNONYMS = {
    "high fever": "fever",
    "feverish": "fever",
    "pyrexia": "fever",
    "stomach ache": "abdominal_pain",
    "stomach pain": "abdominal_pain",
    "abdo pain": "abdominal_pain",
    # add more symptom synonyms here...
}

# Helper: show what tokens exist in your dataset
def show_available_symptoms():
    print("Available symptom tokens (sample):")
    print(list(symptom_index.keys())[:200])  # print first 200 for brevity

# Normalization + fuzzy matching
def _normalize_and_match(raw_symptom, cutoff=0.6):
    s = raw_symptom.strip().lower()
    if not s:
        return None
    # apply synonyms first
    if s in _SYNONYMS:
        s = _SYNONYMS[s]
    # variants to test against column names
    variants = [s, s.replace(" ", "_")]
    for v in variants:
        if v in symptom_index:
            return v
    # fuzzy match against available tokens
    matches = get_close_matches(s, list(symptom_index.keys()), n=1, cutoff=cutoff)
    if matches:
        return matches[0]
    return None

# Build model weights from in-memory accuracies (computed earlier)
try:
    rf_acc = accuracy_score(y_resampled, rf_preds)
    nb_acc = accuracy_score(y_resampled, nb_preds)
    svm_acc = accuracy_score(y_resampled, svm_preds)
except Exception:
    # fallback default weights
    rf_acc, nb_acc, svm_acc = 0.6, 0.4, 0.5

_weights = np.array([rf_acc, nb_acc, svm_acc], dtype=float)
if _weights.sum() == 0:
    _weights = np.array([1.0, 1.0, 1.0])
_weights = _weights / _weights.sum()
_rf_w, _nb_w, _svm_w = _weights.tolist()


def _model_probs_to_named_dict(prob_vector, model):
    """
    Convert a model's probability vector to a dict of {disease_name: prob}
    Handles mapping model.classes_ (encoded ints) -> encoder.classes_ (original labels).
    """
    model_class_indices = np.array(model.classes_, dtype=int)
    name_array = encoder.classes_[model_class_indices]  # original labels
    return dict(zip(name_array, prob_vector))


def predict_disease_improved(input_symptoms: str, fuzzy_cutoff=0.6):
    """
    Robust prediction:
    - maps free-text symptoms (comma separated) to tokens using synonyms + fuzzy matching
    - computes per-model probabilities (where available), combines them with accuracy-based weights
    - returns dict with matched tokens and sorted list of (disease, score)
    """
    tokens = [t.strip() for t in input_symptoms.split(",") if t.strip()]
    if not tokens:
        return {"error": "No symptoms provided", "matched": []}

    input_data = [0] * len(symptom_index)
    matched_tokens = []
    for tok in tokens:
        match = _normalize_and_match(tok, cutoff=fuzzy_cutoff)
        if match:
            input_data[symptom_index[match]] = 1
            matched_tokens.append(match)

    input_df = pd.DataFrame([input_data], columns=symptoms)

    if not any(input_data):
        # nothing matched — return helpful message so caller can ask user to rephrase
        return {
            "error": "No symptoms recognized. Try simpler tokens (e.g. 'fever', 'headache').",
            "matched": matched_tokens,
            "predictions": []
        }

    combined = {}  # name -> aggregated weighted score

    # Random Forest (has predict_proba)
    try:
        rf_prob = rf_model.predict_proba(input_df)[0]
        rf_named = _model_probs_to_named_dict(rf_prob, rf_model)
        for k, v in rf_named.items():
            combined[k] = combined.get(k, 0.0) + v * _rf_w
    except Exception:
        pass

    # Naive Bayes
    try:
        nb_prob = nb_model.predict_proba(input_df)[0]
        nb_named = _model_probs_to_named_dict(nb_prob, nb_model)
        for k, v in nb_named.items():
            combined[k] = combined.get(k, 0.0) + v * _nb_w
    except Exception:
        pass

    # SVM: if trained with probability=True we can use predict_proba otherwise convert hard vote to one-hot
    try:
        if hasattr(svm_model, "predict_proba"):
            svm_prob = svm_model.predict_proba(input_df)[0]
            svm_named = _model_probs_to_named_dict(svm_prob, svm_model)
            for k, v in svm_named.items():
                combined[k] = combined.get(k, 0.0) + v * _svm_w
        else:
            svmp = svm_model.predict(input_df)[0]
            svmp_name = encoder.classes_[int(svmp)]
            combined[svmp_name] = combined.get(svmp_name, 0.0) + (1.0 * _svm_w)
    except Exception:
        pass

    # normalize combined scores
    total = sum(combined.values()) or 1.0
    normalized = {k: v / total for k, v in combined.items()}
    sorted_preds = sorted(normalized.items(), key=lambda x: x[1], reverse=True)

    return {
        "matched": matched_tokens,
        "predictions": sorted_preds  # list of (disease_name, score)
    }


def predict_diseases(symptoms_text: str, top_k: int = 3):
    """
    Pipeline-compatible function expected by the chatbot.
    Returns list of (disease_name, score) tuples (top_k).
    """
    out = predict_disease_improved(symptoms_text)
    if out.get("error"):
        # safe fallback: return empty result with message
        return []
    preds = out.get("predictions", [])[:top_k]
    return [(name, float(score)) for name, score in preds]


# -------------------------
# Evaluation helpers
# -------------------------
from sklearn.metrics import classification_report, accuracy_score

def _row_to_symptom_string(row):
    # convert one-hot row to comma-separated symptom token string (used to simulate user input)
    present = [col for col, val in row.items() if int(val) == 1]
    return ", ".join(present)

def evaluate_on_dataset(X_df, y_series, top_k=3, n_samples=None):
    """
    Evaluate top-k accuracy on a dataset (X_df of binary symptom columns).
    Prints classification report for top-1 and top-k accuracy.
    """
    N = len(X_df) if n_samples is None else min(n_samples, len(X_df))
    top1_preds = []
    true_labels = []
    topk_hits = 0

    for i, (_, row) in enumerate(X_df.iterrows()):
        if i >= N:
            break
        s = _row_to_symptom_string(row)
        preds = predict_diseases(s, top_k=top_k)
        topk_names = [p[0] for p in preds]
        # true label name from encoded y value
        true_val = y_series.iloc[i]
        true_name = encoder.classes_[int(true_val)]
        true_labels.append(true_name)
        # top-1
        top1_preds.append(topk_names[0] if topk_names else "NONE")
        if true_name in topk_names:
            topk_hits += 1

    print("Top-1 classification report:")
    print(classification_report(true_labels, top1_preds, zero_division=0))
    print(f"Top-{top_k} accuracy: {topk_hits / N:.4f} ({topk_hits}/{N})")


# -------------------------
# Simple treatment retriever stub (place into rag_module.py OR keep as demo)
# -------------------------
_TREATMENT_DB = {
    "Peptic ulcer disease": "Common treatments: PPIs (omeprazole), H. pylori eradication, avoid NSAIDs, dietary advice. Consult physician.",
    "Typhoid": "Treatments: antibiotics (azithromycin, ceftriaxone), fluids, rest. Visit a clinician.",
    "Heart attack": "Emergency: call emergency services. Treatments include aspirin, reperfusion therapy, etc.",
    # add common disease->treatment text here (or load from file)
}

def retrieve_treatments_stub(disease_name: str) -> str:
    return _TREATMENT_DB.get(disease_name, "No treatment information found locally. Please consult a medical professional.")
