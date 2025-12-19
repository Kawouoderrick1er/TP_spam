
# TP : DÉTECTION DE SPAM AVEC MACHINE LEARNING


import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import re
import string

print("="*70)
print("TP - DÉTECTION DE SPAM AVEC MACHINE LEARNING")
print("="*70)


# ÉTAPE 1 : TÉLÉCHARGER UN ENSEMBLE DE DONNÉES


print("\n" + "="*70)
print("ÉTAPE 1 : CHARGEMENT DES DONNÉES")
print("="*70)

# Création du dataset d'exemple
data = {
    'text': [
        'Congratulations! You won $1000. Click here now!',
        'Hi, can we schedule a meeting tomorrow?',
        'URGENT: Your account will be closed. Verify now!',
        'Thanks for your email. I will review the document.',
        'FREE MONEY!!! Act now, limited time offer!!!',
        'Meeting minutes from today are attached.',
        'You have been selected for a special promotion',
        'Please find the quarterly report in the attachment',
        'WINNER! Claim your prize by calling this number',
        'Could you please send me the latest version?',
        'Get rich quick! No experience needed!!!',
        'The project deadline is next Friday',
        'Exclusive offer just for you! Buy now!',
        'Let me know if you have any questions',
        'Your loan has been approved! Contact us immediately',
        'Thank you for your contribution to the project',
        'LIMITED TIME: 50% discount on all products!',
        'Can you join the conference call at 2pm?',
        'CLICK NOW! Amazing prizes waiting for you!',
        'I have completed the task you assigned me'
    ],
    'label': [
        'spam', 'ham', 'spam', 'ham', 'spam', 'ham', 'spam', 'ham',
        'spam', 'ham', 'spam', 'ham', 'spam', 'ham', 'spam', 'ham',
        'spam', 'ham', 'spam', 'ham'
    ]
}

df = pd.DataFrame(data)

print(f"\n✓ Dataset chargé avec succès")
print(f"  - Nombre total d'emails: {len(df)}")
print(f"  - Nombre de SPAM: {sum(df['label'] == 'spam')}")
print(f"  - Nombre de HAM (légitimes): {sum(df['label'] == 'ham')}")

print("\n Aperçu des données:")
print(df.head(5))


# ÉTAPE 2 : PRÉTRAITEMENT DES DONNÉES


print("\n" + "="*70)
print("ÉTAPE 2 : PRÉTRAITEMENT DES DONNÉES")
print("="*70)

def preprocess_text(text):
    """Nettoie et normalise le texte"""
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'\S+@\S+', '', text)
    text = re.sub(r'\d+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = ' '.join(text.split())
    return text

# Nettoyage des textes
df['cleaned_text'] = df['text'].apply(preprocess_text)
print("\n✓ Textes nettoyés")

# Encodage des labels
df['label_encoded'] = df['label'].map({'spam': 1, 'ham': 0})
print("✓ Labels encodés (spam=1, ham=0)")

# Vectorisation TF-IDF
vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
X = vectorizer.fit_transform(df['cleaned_text'])
y = df['label_encoded']

print(f"\n✓ Vectorisation TF-IDF effectuée")
print(f"  - Dimensions de la matrice: {X.shape}")
print(f"  - Nombre de mots (features): {X.shape[1]}")


# ÉTAPE 3 : ENTRAÎNER LES MODÈLES


print("\n" + "="*70)
print("ÉTAPE 3 : ENTRAÎNEMENT DES MODÈLES")
print("="*70)

# Division des données
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

print(f"\n Division des données:")
print(f"  - Ensemble d'entraînement: {X_train.shape[0]} emails")
print(f"  - Ensemble de test: {X_test.shape[0]} emails")

# Modèle 1: SVM
print("\n Entraînement du modèle SVM...")
svm_model = SVC(kernel='linear', probability=True, random_state=42)
svm_model.fit(X_train, y_train)
print("✓ Modèle SVM entraîné avec succès")

# Modèle 2: Random Forest
print("\n Entraînement du modèle Random Forest...")
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
# Certaines versions/estimators préfèrent un tableau dense. On convertit
# uniquement pour l'entraînement du Random Forest si X_train est une matrice creuse.
if hasattr(X_train, 'toarray'):
    X_train_rf = X_train.toarray()
else:
    X_train_rf = X_train

rf_model.fit(X_train_rf, y_train)
print("✓ Modèle Random Forest entraîné avec succès")


# ÉTAPE 4 : ÉVALUER LES MODÈLES


print("\n" + "="*70)
print("ÉTAPE 4 : ÉVALUATION DES MODÈLES")
print("="*70)

def evaluate_model(model, X_test, y_test, model_name):
    """Évalue un modèle et affiche les métriques"""
    y_pred = model.predict(X_test)
    
    print(f"\n{'*'*70}")
    print(f"  MODÈLE: {model_name}")
    print('*'*70)
    
    # Accuracy
    acc = accuracy_score(y_test, y_pred)
    print(f"\n ACCURACY: {acc:.4f} ({acc*100:.2f}%)")
    
    # Matrice de confusion — forcer les labels [0,1] pour obtenir une matrice 2x2
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    print(f"\n MATRICE DE CONFUSION:")
    print(f"                    Prédit Ham    Prédit Spam")
    print(f"  Vrai Ham              {cm[0][0]:3d}           {cm[0][1]:3d}")
    print(f"  Vrai Spam             {cm[1][0]:3d}           {cm[1][1]:3d}")
    
    print(f"\n  Interprétation:")
    print(f"  • Vrais Négatifs (VN) = {cm[0][0]} : Ham correctement classé")
    print(f"  • Faux Positifs (FP)  = {cm[0][1]} : Ham classé comme Spam (ERREUR)")
    print(f"  • Faux Négatifs (FN)  = {cm[1][0]} : Spam classé comme Ham (ERREUR)")
    print(f"  • Vrais Positifs (VP) = {cm[1][1]} : Spam correctement classé")
    
    # Rapport détaillé
    print(f"\n RAPPORT DE CLASSIFICATION:")
    print(classification_report(y_test, y_pred, target_names=['Ham', 'Spam']))
    
    return y_pred

# Évaluer SVM
svm_pred = evaluate_model(svm_model, X_test, y_test, "SVM (Support Vector Machine)")

# Évaluer Random Forest
# Préparer X_test pour RandomForest si nécessaire
if hasattr(X_test, 'toarray'):
    X_test_rf = X_test.toarray()
else:
    X_test_rf = X_test

rf_pred = evaluate_model(rf_model, X_test_rf, y_test, "Random Forest")

# Comparaison
print("\n" + "="*70)
print("COMPARAISON DES MODÈLES")
print("="*70)

svm_acc = accuracy_score(y_test, svm_pred)
rf_acc = accuracy_score(y_test, rf_pred)

print(f"\n Résultats:")
print(f"  • SVM Accuracy:          {svm_acc:.4f} ({svm_acc*100:.2f}%)")
print(f"  • Random Forest Accuracy: {rf_acc:.4f} ({rf_acc*100:.2f}%)")

if svm_acc > rf_acc:
    print(f"\n Le modèle SVM est MEILLEUR")
elif rf_acc > svm_acc:
    print(f"\n Le modèle Random Forest est MEILLEUR")
else:
    print(f"\n Les deux modèles ont des performances ÉQUIVALENTES")


# ÉTAPE 5 : TESTER AVEC DE NOUVEAUX EMAILS


print("\n" + "="*70)
print("ÉTAPE 5 : TEST SUR DE NOUVEAUX EMAILS")
print("="*70)

def predict_spam(text, model, vectorizer):
    """Prédit si un email est spam"""
    cleaned = preprocess_text(text)
    vectorized = vectorizer.transform([cleaned])
    # Certains modèles (ex: RandomForest entraîné sur des tableaux denses)
    # peuvent nécessiter un tableau dense pour la prédiction. On convertit
    # uniquement si l'objet est capable de le faire.
    try:
        # Si le modèle est un RandomForest entraîné sur dense, convertir
        if hasattr(vectorized, "toarray") and isinstance(model, RandomForestClassifier):
            vectorized_use = vectorized.toarray()
        else:
            vectorized_use = vectorized

        prediction = model.predict(vectorized_use)[0]

        proba = None
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(vectorized_use)[0]

        result = "SPAM " if prediction == 1 else "HAM (Légitime) ✓"
        confidence = (proba[prediction] * 100) if proba is not None else None

        return result, confidence
    except Exception as e:
        # En cas d'erreur inattendue lors de la prédiction, renvoyer une valeur neutre
        return "Erreur de prédiction", None

# Tests
test_emails = [
    "WIN FREE PRIZES NOW! Click here immediately!",
    "Hi, please review the attached document for our meeting.",
    "Your account has been compromised. Verify your identity now!",
    "Can we schedule a call for next week to discuss the project?"
]

print("\n Prédictions avec le modèle SVM:\n")
for i, email in enumerate(test_emails, 1):
    result, conf = predict_spam(email, svm_model, vectorizer)
    print(f"Test {i}:")
    print(f"  Email: {email}")
    print(f"  → Prédiction: {result}")
    if conf is None:
        print(f"  → Confiance: N/A")
    else:
        print(f"  → Confiance: {conf:.1f}%")
    print()

print("="*70)
print(" TP TERMINÉ AVEC SUCCÈS !")
print("="*70)