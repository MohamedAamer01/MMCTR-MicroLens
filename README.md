# MM-CTR : prédire le clic sur MicroLens, du contenu au comportement

Projet réalisé dans le cadre du cours du Pr. El Habib Nfaoui (FSDM, Université Sidi Mohamed Ben Abdellah, Fès) : compétition **MM-CTR (Multimodal CTR Prediction)** sur [Codabench #5372](https://www.codabench.org/competitions/5372/), **Task 2**.

![Graphical abstract](figures/graphical_abstract.png)

| | |
|---|---|
| **Tâche** | Task 2 : prédiction du taux de clic (CTR) avec l'embedding multimodal fourni |
| **Métrique** | AUC |
| **Meilleur modèle** | SASRec + CTR multimodal (Transformer, DIN, DCNv2) + classement listwise |
| **AUC validation** | **0.847** (référence simple : 0.701) |
| **AUC test (Codabench)** | *[à remplir]* |
| **Environnement** | Kaggle, GPU T4, PyTorch |

---

## 1. Le problème

MicroLens est une plateforme de courtes vidéos. Chaque ligne du dataset décrit un **affichage** : un utilisateur, son historique de vidéos regardées et une vidéo candidate. Il faut prédire la probabilité qu'il clique dessus.

![Pipeline](figures/pipeline.png)

*Pipeline général : le texte (BERT), l'image (CLIP) et l'historique de l'utilisateur sont combinés, puis passent dans le modèle, qui prédit le clic sur la vidéo.*

## 2. Le dataset

| Élément | Contenu |
|---|---|
| **Vidéos** | 91 717 vidéos : titre (EN / CN), jusqu'à 5 tags, niveaux de likes et de vues (0–10) |
| **Représentations du contenu** | texte du titre → **BERT** (768-d) · image de couverture → **CLIP RN50** (1024-d) · version compressée fournie (PCA, **128-d**) |
| **Affichages** | historique (≤ 50 clics, 11 en moyenne) + vidéo candidate + label (1 = clic) |
| **Train / validation / test** | 6 155 540 / 340 220 / 343 025 lignes (test sans label) |

### Ce que l'analyse des données a révélé

Ces trois observations ont guidé toute l'architecture :

1. **Chaque affichage propose 5 vidéos, et exactement 1 est cliquée.** C'est vérifié sur les 68 044 groupes de validation et les 68 605 du test, et ça explique les 20 % de clics. Le vrai problème est donc : *laquelle des 5 ?*
2. **Les utilisateurs de validation et de test n'apparaissent jamais dans le train.** Le modèle ne peut pas « connaître » l'utilisateur : il doit tout déduire de son historique.
3. **La popularité ne permet pas de deviner le clic** (AUC de la popularité seule : 0.48). Les vidéos non cliquées sont aussi populaires que les cliquées.

---

## 3. L'architecture finale

![Architecture en 3 étapes](figures/architecture_overview.png)

*L'architecture en 3 étapes : SASRec apprend les habitudes, le modèle CTR note chaque candidate, puis le listwise choisit la meilleure des 5.*

### Étape 1 : SASRec, apprendre les habitudes

![Étape 1](figures/etape1_sasrec.png)

Un Transformer **causal** (Kang & McAuley, 2018) est pré-entraîné à prédire **le prochain clic** dans chaque historique du train. Il apprend sans aucun label, sans aucune vidéo cible, avec une softmax échantillonnée sur les vidéos du batch. Il fournit trois signaux au modèle CTR :

- une **identité comportementale** de chaque vidéo (64-d), qui sert d'initialisation aux embeddings d'ID ;
- un **profil utilisateur** (64-d), calculé à partir de son historique ;
- le **score et le rang** de la vidéo candidate parmi les 91 717 vidéos.

**Contrôle de fuite :** l'AUC du seul rang SASRec est comparée entre le train et la validation. Des valeurs proches montrent que le modèle n'a pas mémorisé les cibles.

### Étape 2 : modèle CTR, noter chaque vidéo

![Étape 2](figures/etape2_ctr.png)

| Bloc | Rôle |
|---|---|
| **Représentation d'une vidéo** | `[ID (init. SASRec) ‖ moyenne des tags ‖ projection de (128-d fourni ‖ BERT ‖ CLIP)]`, avec les embeddings de contenu **gelés** |
| **Transformer (2 couches)** | lit l'historique, chaque clic étant concaténé à la vidéo candidate. On en tire l'intérêt **récent** (moyenne des 16 derniers clics) et l'intérêt **général** (max-pooling) |
| **Attention ciblée (DIN)** | pondère chaque clic passé selon sa ressemblance avec la candidate |
| **Similarités** | max, moyenne, dernier clic, top-3 et part des clics similaires, entre la candidate et l'historique, dans 3 espaces : 128-d, BERT et CLIP |
| **Signaux SASRec** | profil utilisateur, score et rang de la candidate |
| **DCNv2 parallèle** | Cross Network à 3 couches (croisements explicites) ‖ MLP [1024, 512, 256], puis une tête MLP [64, 32] |

### Étape 3 : classement listwise des 5 candidates

![Étape 3](figures/etape3_listwise.png)

Les 5 vidéos d'un même affichage passent ensemble dans un Transformer **sans encodage de position**. Chacune « voit » ses concurrentes, et l'ordre des lignes dans le fichier ne peut pas servir d'indice. La perte est une **softmax sur les 5 candidates** (laquelle est cliquée ?), à laquelle s'ajoute 0.3 × une BCE individuelle. La prédiction est la probabilité de chaque candidate dans son groupe, et les 5 probabilités somment à 1.

Cette étape n'utilise **aucun label** à la prédiction, seulement les autres vidéos proposées au même moment. C'est le principe du *reranking* d'une liste de recommandations.

### Entraînement

Adam, warmup puis décroissance cosinus, précision mixte FP16, gradient clipping, early stopping sur l'AUC de validation. Le modèle CTR est entraîné 2 époques avec un batch de 1024. Au-delà, l'AUC baisse dès le début de chaque nouvelle époque : les embeddings d'ID commencent à mémoriser le train (*one-epoch phenomenon*). Le listwise est ensuite affiné pendant 1 époque.

---

## 4. Résultats

### Progression (AUC validation, 340 220 lignes)

![AUC validation des modèles](figures/auc_validation.png)

*AUC de validation de chaque modèle entraîné. La ligne pointillée correspond à la référence simple (0.7011).*

| # | Modèle | AUC | Gain |
|---|---|---|---|
| 0 | Référence simple : taux de clic moyen de la vidéo | 0.7011 | – |
| 1 | Transformer + DIN + similarité + DCNv2 (embedding 128-d) | 0.7428 | +4.2 pts |
| 2 | + BERT/CLIP complets + ID pré-entraînés sur les co-clics | 0.8009 | +5.8 pts |
| 3 | + pré-entraînement SASRec (ID, profil, score, rang), 2 époques | 0.8107 | +1.0 pt |
| 4 | + renormalisation des prédictions dans chaque affichage de 5 | 0.8460 | +3.5 pts |
| 5 | **+ classement listwise (affinage)** | **0.8471** | +0.1 pt |
| – | Listwise entraîné de bout en bout (variante) | 0.8465 | – |

Avec 340 000 lignes de validation, l'incertitude sur l'AUC est d'environ ±0.001.

### Ce qui retrouve le mieux les vidéos regardées ensemble (Recall@50 sur les co-clics de validation)

| Représentation | Recall@50 |
|---|---|
| Texte (BERT) | 0.024 |
| Image (CLIP) | 0.029 |
| Embedding multimodal fourni (128-d) | 0.031 |
| **Identifiants appris sur les co-clics** | **0.124** (×4) |

### Enseignements

1. **Le comportement prédit mieux le clic que le contenu.** Les identifiants appris à partir des co-clics retrouvent 4 fois mieux les vidéos regardées ensemble que le texte ou l'image, et ce sont eux qui ont apporté le plus gros gain.
2. **Reformuler le problème a rapporté plus que complexifier le modèle.** Passer de « cette vidéo sera-t-elle cliquée ? » à « laquelle des 5 ? » a apporté +3.6 points.
3. **On a atteint un plafond.** Trois approches différentes (renormalisation, listwise affiné, listwise de bout en bout) convergent vers 0.846–0.847. C'est la limite de l'information exploitable par cette famille de modèles.

---

## 5. Analyse critique : fuite de données repérée

Dans **5.3 % des lignes de validation**, la vidéo candidate apparaît dans un **autre** historique du même utilisateur, c'est-à-dire un affichage plus tardif. Elle est alors **cliquée dans 100 % des cas**, contre 15.5 % sinon. La vidéo cliquée lors d'un affichage réapparaît simplement dans l'historique suivant.

| | AUC validation |
|---|---|
| Modèle final, sans la fuite | 0.8470 |
| Avec la fuite exploitée (post-traitement) | 0.9134 |

Ce n'est **pas** une capacité de prédiction : c'est une information du futur, laissée par la construction du dataset et indisponible dans un vrai système de recommandation. Le post-traitement est fourni dans le notebook (section 6), **désactivé par défaut** (`USE_HISTORY_LEAK = False`).

**Décision :** *[non utilisée pour la soumission / utilisée avec l'accord de l'enseignant]*.

---

## 6. Reproduire les résultats

1. Créer un dataset Kaggle avec les fichiers de la compétition : `train.parquet`, `valid.parquet`, `test_unlabeled.parquet`, `item_info.parquet`, `item_raw_feature.parquet`.
2. Importer `notebooks/MMCTR_Task2_kaggle_v5.ipynb` (**File → Import Notebook**), ajouter le dataset (**Add Input**) et choisir **Accelerator → GPU T4**.
3. **Run All**, ou **Save Version → Save & Run All** pour une exécution en arrière-plan (~2 h 30 au total). Garder `TRAIN_FRAC = 1.0`, faute de quoi les groupes de 5 seraient cassés.
4. Télécharger `submission_<modèle>.zip` depuis l'onglet **Output** et le déposer sur Codabench. Le fichier `prediction.csv` contient les colonnes `ID` et `Task1` et prédit **toutes** les lignes du test.

| Étape du notebook | Durée indicative (T4) |
|---|---|
| Chargement et analyse des données | ~5 min |
| Pré-entraînement des ID (co-clics) et SASRec, calcul des signaux | ~25 min |
| Modèle CTR `sas_full` (2 époques) | ~30 min |
| Listwise (1 époque) | ~15 min |
| Listwise de bout en bout (2 époques, facultatif) | ~35 min |

Les résultats sont enregistrés au fur et à mesure dans `results_task2.json`.

---

## 7. Structure du dépôt

```
.
├── README.md
├── notebooks/
│   └── MMCTR_Task2_kaggle_v5.ipynb   # pipeline complet : données → SASRec → CTR → listwise → soumission
├── figures/
│   ├── graphical_abstract.png / .svg   # résumé visuel du projet
│   ├── pipeline.png                    # pipeline général (présentation)
│   ├── architecture_overview.png       # architecture en 3 étapes (présentation)
│   ├── etape1_sasrec.png               # détail de l'étape 1
│   ├── etape2_ctr.png                  # détail de l'étape 2
│   ├── etape3_listwise.png             # détail de l'étape 3
│   └── auc_validation.png              # AUC de validation de tous les modèles
└── results/                          # à ajouter depuis l'onglet Output de Kaggle
    ├── results_task2.json
    ├── results_task2.png
    └── eda.png
```

## 8. Respect des règles

- **Task 2** : l'embedding multimodal fourni est utilisé **gelé**, de même que les embeddings BERT et CLIP complets de `item_raw_feature.parquet` (dont l'usage a été validé avec l'enseignant).
- **Un seul réseau de neurones** à la prédiction : ni ensemble, ni modèle à base d'arbres. SASRec est une étape de pré-entraînement dont les sorties sont des entrées du modèle.
- **Aucune donnée externe.**
- **Le test set est prédit en entier**, ce qui est vérifié par un `assert`.
- **Aucun label** de validation ou de test n'est utilisé pour l'entraînement. Le pré-entraînement SASRec n'utilise que les historiques du train.

## 9. Limites et perspectives

- **Quota GPU limité** (Kaggle) : peu d'hyperparamètres explorés.
- **BERT et CLIP gelés** : les affiner sur les co-clics pourrait rapprocher le contenu du comportement.
- **Pistes :** un SASRec plus grand ou entraîné plus longtemps ; l'apprentissage sur les historiques de validation et de test sans leurs labels (*transductif*, à valider avec l'enseignant) ; la quantification sémantique des embeddings.

## 10. Références

- Kang & McAuley, *Self-Attentive Sequential Recommendation (SASRec)*, ICDM 2018
- Zhou et al., *Deep Interest Network for Click-Through Rate Prediction*, KDD 2018
- Wang et al., *DCN V2: Improved Deep & Cross Network*, WWW 2021
- Barkan & Koenigstein, *Item2Vec: Neural Item Embedding for Collaborative Filtering*, 2016
- Ni et al., *A Content-Driven Micro-Video Recommendation Dataset at Scale (MicroLens)*, 2023
- Baseline officiel : <https://github.com/reczoo/WWW2025_MMCTR_Challenge>
