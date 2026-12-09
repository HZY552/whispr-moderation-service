# Whispr — Service de modération d'images (classifieur alimentaire, MobileNetV2)

Brique de modération d'images de **Whispr**, une messagerie chiffrée de bout en bout développée en équipe à Epitech (MSc Pro, 2025 – 2026). Ce dépôt contient la chaîne complète d'un classifieur d'images léger destiné à tourner **sur l'appareil (edge)** : préparation du dataset, entraînement, export TFLite / TFJS, validation des exports et rapports.

> Projet d'équipe : ce dépôt est un extrait du service `moderation-service` de Whispr, publié avec l'historique de ses contributeurs (adresses e-mail anonymisées). Dans l'historique importé de la branche `main`, **53 des 116 commits sont les miens** (Zeyu HOU).

## Résultat en bref

Passage d'EfficientNet-B0 à **MobileNetV2 (α = 0,35)** pour viser une taille de modèle compatible avec un déploiement edge :

| | EfficientNet-B0 | MobileNetV2-0,35 | Écart |
|---|---|---|---|
| Accuracy (test) | 91,40 % | 84,95 % | −6,45 pts |
| Taille du modèle | ≈ 17 MB (Keras) | **0,5 MB** (TFLite int) / **0,8 MB** (TFLite fp16, format déployé) | ≈ 34× / ≈ 21× plus léger |
| Classes | 8 | 9 (dont `Other`) | +1 classe de rejet |

- Classe de rejet `Other` (non-nourriture) pour éviter les prédictions très confiantes sur des entrées hors distribution : F1 = 93,6 %.
- Dataset de 6 424 images (4 497 / 963 / 964), **fuite entre splits vérifiée par hash SHA-256 : 0**.
- Format déployé : TFLite fp16, 356 img/s en inférence CPU, **99,69 %** d'accord de prédictions avec le modèle Keras.
- Limites documentées dans le rapport (classe `Sandwich` sous-représentée, F1 = 70,1 %, avec les pistes pour la corriger).

Détails, chiffres et analyse : [`documentation/RAPPORT_ENTRAINEMENT_MOBILENETV2.md`](documentation/RAPPORT_ENTRAINEMENT_MOBILENETV2.md).

## Ma contribution (Zeyu HOU)

- **Modèle et entraînement** : bascule du backbone vers MobileNetV2-0,35 avec label smoothing, régularisation L2 et augmentation réglée ; entraînement en deux phases (backbone gelé puis fine-tuning) ; fusion des labels `Donut`.
- **Données** : outillage de préparation sans fuite entre splits (nettoyage des doublons inter-classes, découpage train/val/test), téléchargement de la classe `Other` depuis Caltech-101.
- **Export et validation** : conversion Keras → TFLite (int8 et fp16) et TFJS, script de validation des exports (accord de prédictions, taille, débit), générateurs de rapports d'entraînement et de validation, utilitaire de publication sur Hugging Face Hub.
- **Documentation** : rapport d'entraînement (en français), guides de pipeline de bout en bout, de préparation du dataset, de balayage d'hyperparamètres et d'installation GPU (NVIDIA / CUDA et AMD / ROCm). J'ai aussi relu et corrigé de la documentation générée par IA pour la réaligner sur le code réel.
- **Organisation du projet** : restructuration du dépôt et renommage `efficientnet_lite_gpu` → `mobilenet_v2_small`.

## Structure

```
src/mobilenet_v2_small/   entraînement, config, outils (dataset, export, validation, rapports)
src/common/               utilitaires partagés
scripts/                  génération de notebooks Colab
documentation/            rapports d'entraînement, guides pipeline / dataset / GPU
docs/                     documentation du service (inférence, export TFLite, API FastAPI)
app_mockup_demo/          démo d'application
dashboard/                tableau de bord des métriques du modèle
```

L'ancienne fiche modèle (MobileNetV3, historique du projet) est conservée dans [`docs/MODEL_CARD_MOBILENETV3_historique.md`](docs/MODEL_CARD_MOBILENETV3_historique.md).
