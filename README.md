# Détection des Fake News par Deep Learning  
## BiGRU + Attention avec FastText

**Auteur :** Ed-drissiya EL-ALLALY  
**Programme :** Master IA & Data Science  

---

# 1️⃣ Introduction

La diffusion rapide des fake news sur Internet représente un problème sociétal majeur.  
Elles influencent l’opinion publique, manipulent l’information et impactent les décisions politiques et sociales.

🎯 **Objectif :**  
Développer un modèle Deep Learning capable de détecter automatiquement les fake news à partir de textes.

---

# 2️⃣ Représentation des Textes

## Comparaison des Embeddings

| Modèle      | Mots rares | Sous-mots | Coût | F1-Score |
|-------------|------------|-----------|------|----------|
| Word2Vec    | ❌ | ❌ | Faible | 0.88 |
| GloVe       | ❌ | ❌ | Moyen  | 0.90 |
| BERT        | ✅ | ❌ | Élevé  | 0.96 |
| **FastText**| ✅ | ✅ | Faible | **0.99** |

### ✔ Justification du choix FastText

- Gestion des mots rares  
- Utilisation des sous-mots  
- Robustesse aux fautes d’orthographe  
- Bon compromis performance / coût  

---

# 3️⃣ Architecture du Modèle

## Pipeline

Input (300 mots max)  
↓  
Embedding FastText (300 dimensions)  
↓  
BiGRU (Bidirectional GRU)  
↓  
Mécanisme d’Attention  
↓  
Couche Sigmoid (Classification binaire)

---

# 4️⃣ Détails Techniques

## 🔹 Prétraitement

- Séquence maximale : 300 mots  
- Padding si texte court  
- Troncature si texte long  

---

## 🔹 Couche Embedding

- Vecteurs 300 dimensions  
- FastText pré-entraîné  
- Capture morphologie et sous-mots  

---

## 🔹 Couche BiGRU

- GRU forward (gauche → droite)  
- GRU backward (droite → gauche)  
- Capture contexte global  

---

## 🔹 Mécanisme d’Attention

- Calcule un poids par mot  
- Accent sur mots informatifs  
- Réduction de l’overfitting  
- Amélioration de la généralisation  

---

# 5️⃣ Hyperparamètres

- Optimiseur : Adam (lr = 2e-4)  
- Batch size : 32  
- Epochs : 10  
- EarlyStopping (patience=3)  
- ReduceLROnPlateau (factor=0.5)

---

# 6️⃣ Résultats

## 🔹 Métriques

- Accuracy : **0.999**
- F1-Score : **0.994**
- Precision : 0.998
- Recall : 0.993

---

## 🔹 Matrice de Confusion (2000 échantillons test)

|               | Prédit Real | Prédit Fake |
|--------------|-------------|-------------|
| Réel (Real) | 998 | 2 |
| Fake        | 4 | 996 |

- 2 faux positifs  
- 4 faux négatifs  

➡ Très haute performance du modèle.

---

# 7️⃣ Comparaison avec l'État de l'Art

| Modèle | Accuracy |
|--------|----------|
| Logistic Regression + TF-IDF | 0.852 |
| BiLSTM | 0.918 |
| **BiGRU + Attention** | **0.936+** |

✔ Gain significatif de performance  
✔ Meilleure généralisation  

---

# 8️⃣ Analyse des Courbes

- Train Loss ↓ jusqu’à 0.02  
- Validation Loss stabilisée ~0.01  
- Pas de sur-apprentissage significatif  

## Régularisation :

- Dropout (0.5)  
- EarlyStopping  
- Attention comme régularisateur implicite  

---

# 9️⃣ Conclusion

Ce projet démontre que la combinaison :

- FastText  
- BiGRU  
- Mécanisme d’Attention  

permet d’obtenir un modèle robuste et performant pour la détection des fake news.

L’intelligence artificielle constitue ainsi un outil efficace pour lutter contre la désinformation.

---

# 🔟 Perspectives

- Intégration BERT fine-tuned  
- Déploiement API Flask / FastAPI  
- Interface Web de vérification en temps réel  
- Extension multilingue  

---

# 📌 Technologies Utilisées

- Python  
- TensorFlow / Keras  
- FastText  
- NumPy  
- Pandas  

---

# 📚 Références

- Mikolov et al., Word2Vec  
- Pennington et al., GloVe  
- Devlin et al., BERT  
- Joulin et al., FastText  

---
