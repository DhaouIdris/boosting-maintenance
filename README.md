# Maintenance prédictive sur le parc municipal de Mesa

Ce projet rejoue chaque lundi de 2025 et classe les équipements selon le délai avant le prochain ordre de réparation. La cible mesure une entrée en atelier. Les données ne permettent pas d'identifier toutes les pannes imprévues immobilisantes.

## Reproduire les calculs

Depuis le répertoire du projet, dans un environnement Python 3.12 isolé, exécuter les commandes suivantes.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python benchmark.py
python compare_horizons.py
```

Le notebook [Mesa.ipynb](Mesa.ipynb) lit les résultats agrégés hors ligne si les dépendances sont installées. Pour le réexécuter dans un environnement neuf, installer également Jupyter ou sélectionner le noyau Python du projet dans VS Code. Passer recalculer à True pour reconstruire les résultats. Le notebook suppose pour dossier de travail le dossier qui le contient.

La première exécution de benchmark.py récupère les données municipales dans data/mesa.csv. Le traitement peut également partir d’un export local.

```bash
python benchmark.py --csv data/mesa.csv --out runs/latest
```

Le dossier results contient les agrégats de référence. Les exécutions suivantes écrivent par défaut dans runs/latest. Les temps d'ajustement sont indicatifs. Le traitement utilise le CPU et limite les bibliothèques de calcul à deux fils. Aucun GPU ni service d'inférence n'est requis.

## Données

[City of Mesa, Fleet Services – Repair](https://data.mesaaz.gov/Fleet-Services/Fleet-Services-Repair/dxp5-uzjy) · [Dictionnaire](https://data.mesaaz.gov/api/views/dxp5-uzjy.json) · [Conditions de réutilisation](https://data.mesaaz.gov/stories/s/2dcd-j2nx/)

L'extraction de référence comporte 320 397 ordres parmi 3 031 identifiants. Le code vérifie l'unicité de l'ordre et retire deux dates de fin antérieures au début. Les données source évoluent. Comparer les empreintes SHA-256 de run.json avant d’expliquer un écart. La requête s'arrête explicitement au seuil de 500 000 lignes pour éviter de traiter une extraction possiblement tronquée. Le CSV brut et les scores individuels restent hors du dépôt.

## Cohorte, prédicteurs et cibles

- Lundi à minuit, retenir un équipement ayant eu au moins un ordre commencé dans les 180 jours précédents, y compris au jour 180, sans ordre encore ouvert. Cette règle exclut certains équipements qui roulent sans problème. Les remorques restent possibles.
- Une ligne correspond à un équipement et un lundi. Les compteurs de réparations sur 30, 90 et 180 jours et d'entretiens sur 180 jours excluent la borne gauche. Ajouter le temps depuis le dernier début de réparation, de maintenance préventive et d'ordre quelconque, puis la durée du dernier ordre commencé, déjà clos. Ni l'identifiant ni les attributs du futur ne rentrent dans le modèle.
- T mesure le délai au premier début REPAIR strictement futur. La cible à 30 jours vaut 1 si T ≤ 30. L'absence de registre de réforme impose l'hypothèse de suivi individuel complet sur 30 jours. En exploitation, il faudra distinguer une censure d'une sortie définitive de flotte et reconstituer la date de disponibilité de chaque saisie.
- Entraînement du 6 janvier 2020 au 25 novembre 2024, soit 388 825 observations. Les cinq lundis de décembre 2024 sont écartés. Le test porte sur 87 610 observations de 2 171 équipements entre le 6 janvier et le 29 décembre 2025. Les 30 derniers jours de suivi utilisent janvier 2026.
- Les mêmes équipements peuvent apparaître dans les deux périodes. La simulation mesure le suivi de la flotte existante. Pour tester une nouvelle flotte, réserver des identifiants ou des sites entiers.

## Expériences

1. La règle classe les équipements par nombre de réparations sur 90 jours avec tirage reproductible des ex æquo. La logistique impute la médiane apprise et ajoute des indicateurs de manque.
2. HistGradientBoostingClassifier utilise 80 itérations, 15 feuilles maximum, 100 lignes minimum par feuille et un taux de 0,06. Aucun arrêt précoce ou ajustement sur 2025.
3. Le modèle discret estime le risque dans les intervalles (0,7], (7,14], (14,21] et (21,30] à partir de la borne de fin et des huit variables gelées au lundi. Le dernier intervalle dure neuf jours. La survie cumulée est le produit des compléments des risques conditionnels. Une ligne censurée en milieu de période ne contribue pas au reste de cette période. Dans le protocole de référence, la censure administrative a lieu à 30 jours.
4. Le test de préavis compare les classements initiaux, la différence S(7) − S(30) et un boosting spécialisé sur 7 < T ≤ 30. L'analyse de préavis a été choisie après lecture du test. La confirmer sur une période distincte avant toute décision.

## Résultats à capacité égale

Les chiffres correspondent à la moyenne des 52 métriques hebdomadaires, avec 5 % d’équipements retenus chaque lundi, arrondis à l’entier supérieur. Chaque ligne de la seconde colonne mesure le même événement à 30 jours. La troisième colonne impose un délai supérieur à sept jours.

| Classement | Précision à 30 jours | Précision sur (7,30] |
|---|---:|---:|
| Fréquence à 90 jours | 79,85 % | 26,94 % |
| Boosting à 30 jours | 86,67 % | 30,67 % |
| Survie à 30 jours | 86,65 % | 30,59 % |
| Survie sur la fenêtre | Non évalué | 46,33 % |
| Boosting spécialisé | Non évalué | 46,50 % |

Dans results, summary.csv et weekly.csv mesurent quatre budgets. lead.csv isole le préavis. horizons.csv et calibration.csv agrègent les observations individuelles, avec un poids égal pour chaque ligne. Les noms rule, logistic, boost et hazard désignent les quatre méthodes à 30 jours. window classe par différence de risques et direct_window réapprend une cible à préavis fixe.

Des fenêtres chevauchantes peuvent désigner plusieurs fois le même retour. Les 4 405 sélections simulées ne sont ni des véhicules uniques ni des interventions réalisées. Avant un pilote, simuler une suspension des alertes répétées, mesurer le rappel par événement unique, réserver une période de validation chronologique et tester l'effet des inspections sur les arrêts au moyen d'un groupe de comparaison.

## Lectures

- [Prytz et al., prédiction des réparations de compresseurs](https://www.sciencedirect.com/science/article/pii/S0952197615000391).
- [Survie discrète et apprentissage supervisé](https://doi.org/10.1186/s12874-022-01679-6).
- [Évaluation en présence de censure](https://scikit-survival.readthedocs.io/en/v0.25.0/user_guide/evaluating-survival-models.html).
- [Cox et modèles AFT](https://lifelines.readthedocs.io/en/latest/Survival%20Regression.html).
- [Événements récurrents](https://academic.oup.com/ije/article-abstract/44/1/324/654595).


## Comparaison des horizons de 30, 60 et 90 jours

La commande `python compare_horizons.py` reproduit le second protocole. Avec un fichier local, utiliser `python compare_horizons.py --csv data/mesa.csv --out runs/latest`. Le jeu doit couvrir au moins le 29 mars 2026 pour observer les 90 jours suivant le dernier lundi de test. L'absence de sorties de flotte documentées reste une limite.

Les six modèles utilisent les mêmes 375 654 observations d’apprentissage jusqu’au 30 septembre 2024 inclus. Une marge commune de 90 jours protège la séparation temporelle. Le test et les huit variables sont identiques au premier protocole. Le résultat à 30 jours diffère légèrement du premier entraînement, qui disposait de huit lundis de plus.

Chaque horizon H a deux modèles de boosting distincts. Le premier prédit le prochain retour dans (0,H]. Le second prédit un premier retour dans (7,H], avec sept jours de préavis. Un retour à J5 suivi d’un autre à J15 est négatif dans cette seconde expérience.

| H | Prévalence | Précision à 5 % | Rappel à 5 % | Lift moyen | Précision à 5 % avec préavis |
|---|---:|---:|---:|---:|---:|
| 30 jours | 33,97 % | 86,71 % | 12,87 % | 2,56 | 46,06 % |
| 60 jours | 52,13 % | 94,84 % | 9,16 % | 1,82 | 65,22 % |
| 90 jours | 62,90 % | 97,63 % | 7,81 % | 1,55 | 73,18 % |

Le lift hebdomadaire divise la précision à capacité fixe par la fréquence de l'événement. La table en donne la moyenne. La dernière colonne porte sur une cible différente. Quand H augmente, davantage de véhicules reviennent et le gain relatif du classement diminue. Ces mesures n’identifient pas un horizon économiquement optimal.

Les sorties horizon_comparison.csv, horizon_weekly.csv et horizon_run.json donnent les agrégats, le détail hebdomadaire et la configuration. Les comparaisons sont exploratoires. Les modèles indépendants n'imposent pas de monotonie des probabilités par équipement. Les courbes de survie empiriques de curves.csv distinguent les groupes ayant 0 ou 1, 2 et au moins 3 réparations dans les 90 jours passés.
