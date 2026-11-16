Relecture indépendante et adversariale, en lecture seule (ne modifie aucun fichier, aucun commit).

Document à relire : docs/jalon1/PROTOCOLE_JALON_1_2026-11-16.md (théorie et protocole du « jalon 1 : lire la règle » du projet CTE ; copie d'un document en ligne, une coquille isolée peut venir de la copie). Les 4 décisions de la section « Décisions de Captain » (D1-D4) sont prises : ne les rediscute pas sur le fond, mais signale si une décision crée un défaut concret.

Contexte utile, à lire seulement si besoin : src/constrained_trace_ebm/oracle.py (sémantique exacte du juge), properties.py, specs.py, features.py, model.py, losses.py, census.py, build.py, intervention.py ; docs/jalon0/RAPPORT_JALON_0_2026-11-16.md (jalon précédent).

Ce que je veux : trouver les trous avant d'écrire le code.
1. Théorie : chaque énoncé (1 à 4) est-il juste, avec des hypothèses complètes ? Contre-exemple s'il y en a un (vérifie contre oracle.py, par exemple obligations multiples, déclencheur au dernier pas, réponse dans l'état du déclencheur, interaction avec Never et Reach).
2. Mesure : la « bascule au bon endroit » peut-elle être réussie sans lire la règle (raccourci, fuite par le corpus, par le seuil de verdict, par la grille, par la distribution de k*, par les horizons 22/30, par les étiquettes) ? Les niveaux des contrôles (0, 1/m, 1/6) sont-ils exacts ?
3. Protocole : contrôles manquants, confusions, effectifs, analyse statistique (bootstrap par machine, plusieurs comparaisons, graines), porte trop facile ou trop dure, ce qui est flou au point de laisser un choix à l'exécutant.
4. Faisabilité : ce qui ne marchera pas avec le code actuel (par exemple traces dont k* atteint 12 avec les horizons et machines existants, encodage du délai en k marques dans le modèle v2, délais au-delà de K_MAX = 10).
5. Ce qui est solide (court).

Forme de la réponse, en français, au plus 1 200 mots : une liste numérotée de constats, chacun avec gravité (bloquant / important / mineur), la preuve (fichier:ligne ou raisonnement court), et la correction proposée. Puis « Solide : » en 3 à 5 lignes. N'invente pas de fait : si tu n'as pas vérifié, dis « non vérifié ».
