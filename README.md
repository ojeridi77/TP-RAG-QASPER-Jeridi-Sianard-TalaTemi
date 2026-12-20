# TP RAG : répondre et citer les preuves dans QASPER

Master 2 NLP, ESIEA. Compétition Kaggle privée `tp-rag-m-2-esiea`.

**Groupe :** Oualid Jeridi, Ethan Sianard, Loïc Tala Temi
**Équipe Kaggle :** HackerRag

Système RAG qui, pour une question posée sur un article de recherche en NLP, retrouve les paragraphes utiles de l'article, génère une réponse courte avec un LLM open-weights (≤ 4 milliards de paramètres) et renvoie les identifiants des paragraphes cités comme preuves. Données dérivées de QASPER (Dasigi et al., NAACL 2021, CC BY 4.0).

## Contenu du repo

| Fichier | Description |
|---|---|
| `TP_RAG_Jeridi_Sianard_TalaTemi.ipynb` | Notebook complet avec les sorties, qui reproduit la soumission finale |
| `Rapport_RAG_Jeridi_Sianard_TalaTemi.pdf` | Rapport (2 pages), lisible directement sur GitHub |
| `Rapport_RAG_Jeridi_Sianard_TalaTemi.docx` | Rapport, version Word |
| `docs/architecture.png` | Schéma d'architecture |

## Résultats

| | Score |
|---|---|
| Baseline TF-IDF + LLM (150 questions de dev) | 0,190 |
| Système final (mêmes 150 questions de dev) | 0,530 |
| Système final (958 questions de dev) | 0,560 (Answer-F1 0,502, Evidence-F1 0,618) |
| **Kaggle, classement public** | **0,63201** |

Score = 0,5 × Answer-F1 + 0,5 × Evidence-F1. Le détail de chaque expérience (gains et échecs) est dans le rapport et dans le tableau `show_results()` du notebook.

## Architecture

![Architecture](docs/architecture.png)

1. **Recherche des passages** : BM25 + bi-encodeur `BAAI/bge-small-en-v1.5`, puis classement par un cross-encodeur `BAAI/bge-reranker-v2-m3` affiné sur `train`.
2. **Génération** : `Qwen/Qwen2.5-3B-Instruct` affiné par LoRA sur `train`, contexte de 2 600 tokens au plus, consigne de réponse courte. Six réponses échantillonnées, choix final par vote MBR.
3. **Preuves** : nombre de paragraphes cités variable (1 à 6), choisi à partir des scores du cross-encodeur, du texte et des indices donnés par le LLM.
4. **Abstention** : un modèle appris décide de répondre ou de renvoyer `Unanswerable` + `NONE`.

## Reproduire

1. Ouvrir le notebook sur Kaggle avec la compétition `tp-rag-m-2-esiea` en Input.
2. Activer 2 GPU T4 et Internet (téléchargement des poids de modèles uniquement).
3. Tout exécuter. L'exécution complète enregistrée a pris environ 8 h et produit `submission.csv` (601 prédictions).

Pour un test rapide de bout en bout (20 questions, quelques minutes) : variable d'environnement `DRY_RUN=1`, ou mettre `DRY_RUN = True` dans la première cellule de code.
