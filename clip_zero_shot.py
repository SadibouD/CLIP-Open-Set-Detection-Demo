# clip_zero_shot.py
#.\venv\Scripts\Activate.ps1
import os
import torch
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np

# --- 1. CONFIGURATION ET CHEMINS D'ACCÈS ---
os.makedirs("results", exist_ok=True)
IMAGE_PATH = "./data/roue_dentee.jpg" 

# --- 2. DÉFINITION DES PROMPTS (CLASSES) ---
# Les classes (prompts) que nous voulons tester.

#Définition des Prompts

    #CLOSED-SET
closed_set_prompts = [
    "a photo of a bicycle",
    "a photo of a car",
    "a photo of a person",
]

    #OPEN-SET 

open_set_prompts = [
    "a photo of an aerial image of a city",
    "a photo of an industrial or mechanical system",
    "a photo of an unidentified object",
]

    #Fusion de tous les prompts
candidate_prompts = closed_set_prompts + open_set_prompts

# --- 3. CHARGEMENT DU MODÈLE ET DES DONNÉES ---
try:
    print("Chargement du modèle CLIP...")
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    
    #image de test
    image = Image.open(IMAGE_PATH)
    print(f"Image chargée : {IMAGE_PATH}")

except FileNotFoundError:
    print(f"\nERREUR : Le fichier image est introuvable à {IMAGE_PATH}")
    exit()
except Exception as e:
    print(f"\nUne erreur est survenue lors du chargement du modèle/processeur : {e}")
    exit()


# --- 4. PRÉTRAITEMENT ET INFÉRENCE ---

# Préparation des entrées pour le modèle (Image et Prompts)
inputs = processor(
    text=candidate_prompts, 
    images=image, 
    return_tensors="pt", 
    padding=True
)


with torch.no_grad():
    outputs = model(**inputs)

# Calcul des probabilités de classification
logits_per_image = outputs.logits_per_image  #Logits de similarité (Image vs Texte)
probs = logits_per_image.softmax(dim=1)  # Conversion  en probabilités (somme à 1)


# --- 5. AFFICHAGE DES RÉSULTATS ET ANALYSE OPEN-SET ---

print("\n--- RÉSULTATS DE LA CLASSIFICATION ZERO-SHOT ---")

# Obtenir les 5 meilleures prédictions
sorted_indices = torch.argsort(probs[0], descending=True)
top_5 = [(candidate_prompts[i], probs[0, i].item() * 100) for i in sorted_indices[:5]]
best_prompt, best_score = top_5[0]
print(f">>> Prédiction la plus probable : {best_prompt} ({best_score:.2f}%)\n")

print(f"\nClassement des 5 meilleures similarités pour l'image :")
for prompt, score in top_5:

    category = "CLOSED" if prompt in closed_set_prompts else "**OPEN**"
    print(f"- [{category:<6}] {prompt:<40}: {score:.2f}%")

#Visualisation

fig, ax = plt.subplots(figsize=(10, 6))
scores = [p  for _, p in top_5]
labels = [p.replace("a photo of ", "") for p, _ in top_5]
colors = ['green' if p in closed_set_prompts else 'red' for p, _ in top_5]

ax.barh(labels[::-1], scores[::-1], color=colors[::-1])
ax.set_xlabel("Probabilité de Similarité (%)")
ax.set_title("CLIP Zero-Shot : Comparaison Image-Prompts (Closed vs. Open-Set)")
plt.tight_layout()


plt.savefig("./results/results_clip_zero_shot.png")
print("\nGraphique des résultats sauvegardé sous 'results_clip_zero_shot.png'")

summary_path = "./results/results_summary.txt"
with open(summary_path, "w") as f:
    f.write("CLIP Zero-Shot Object Recognition\n")
    f.write(f"Image : {IMAGE_PATH}\n\n")
    f.write(f"Prédiction principale : {best_prompt} ({best_score:.2f}%)\n\n")
    f.write("Top-5 similarités :\n")
    for prompt, score in top_5:
        tag = "CLOSED" if prompt in closed_set_prompts else "OPEN"
        f.write(f"[{tag:<6}] {prompt:<45}: {score:.2f}%\n")

print(f" Résumé des résultats sauvegardé sous '{summary_path}'")