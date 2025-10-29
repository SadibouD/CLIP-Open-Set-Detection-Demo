# Démonstration de la Classification Zero-Shot pour la Détection Open-Set avec VLM (CLIP)

## Contexte et Problématique

Ce projet vise à explorer la **généralisation en Milieu Ouvert (Open-Set)**.

Traditionnellement, les systèmes de Deep Learning sont limités aux classes observées durant l'entraînement. L'enjeu est de développer des modèles robustes, capables de **détecter, localiser et caractériser des objets inconnus** par le biais de descriptions sémantiques.

Nous démontrons ici la capacité d'un **Visual Language Model (VLM)** à simuler cette fonctionnalité essentielle : attribuer une **super-classe textuelle pertinente** à un objet n'appartenant à aucune classe étiquetée.

Nous démontrons ici, via le Visual Language Model **CLIP**, la faisabilité de l'inférence en **Open-Set** : la capacité à attribuer la **super-classe textuelle** la plus pertinente à un objet n'appartenant à aucune des classes d'entraînement.

---

## 🛠️ Méthodologie

Nous utilisons le modèle **CLIP** (Contrastive Language-Image Pre-training) pour évaluer la similarité sémantique entre une image d'entrée et un ensemble de descriptions textuelles (*prompts*).

### 1. Entrées

* **Image de Test :** Une **roue dentée** (`./data/roue_dentee.jpg`), choisie pour représenter un objet **hors contexte** pour les jeux de données classiques (simulant l'inconnu).
* **Prompts Closed-Set :** Classes connues (e.g., `car`, `person`, `bicycle`).
* **Prompts Open-Set :** Descriptions génériques pour l'inconnu (e.g., `unidentified object`, `industrial or mechanical system`).

### 2. Implémentation

Le script `clip_zero_shot.py` (développé en PyTorch et Transformers) calcule la **Similitude Cosinus** entre le vecteur de caractéristiques de l'image et ceux de chaque prompt, fournissant une probabilité de correspondance.

---

## 📈 Résultats et Conclusion

### Classification de la Roue Dentée

L'analyse des scores de similarité confirme l'efficacité du VLM à caractériser l'inconnu par le texte :

| Type de Prompt | Description | Score de Similarité |
| :--- | :--- | :--- |
| **OPEN** | a photo of an industrial or mechanical system | **87.38%** |
| **OPEN** | a photo of an unidentified object | 5.45% |
| **CLOSED** | a photo of a car | 3.73% |
| **CLOSED** | a photo of a bicycle | 2.17% |
| **CLOSED** | a photo of a person | 1.15% |

### Interprétation

Le modèle **rejette fortement** toutes les classes connues (max. 3.73% pour 'car'). Au lieu de cela, il attribue une confiance très élevée (87.38%) à la description générique **"a photo of an industrial or mechanical system"**.

**Ce résultat valide directement l'objectif du stage : démontrer la capacité d'un VLM à caractériser l'inconnu (un objet sans étiquette spécifique) par sa super-classe descriptive, une étape fondamentale pour un système de perception en milieu ouvert.**

Le graphique des résultats et le résumé complet sont disponibles dans le dossier `results/`.

---
