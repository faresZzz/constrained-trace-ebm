# CTE, jalon 1 : rapport

24 novembre 2026 · Farès Zaghouane. Jalon 1, « lire la règle », selon le protocole du 16 novembre
(`PROTOCOLE_JALON_1_2026-11-16.md`) et sa révision R1 du 23 novembre (`PROTOCOLE_JALON_1_R1_2026-11-23.md`), qui
fait foi. Le seul résultat citable est celui de `test_structural`, lu une seule fois le 23/11 pour le modèle retenu
(`results/jalon1/r1_train/eval_test/combined_r1_test_structural.json`, `combined_test_structural.json`,
`report_r1_test_structural.json`). Chaque chiffre de tête est la moyenne des trois graines par trace, puis des
traces par machine, avec entre crochets la borne basse de l'intervalle à 95 % par bootstrap sur les machines
(2 000 tirages). Les chiffres de dev sont rapportés à part : ils sont optimistes, la famille M3 ayant été choisie
après avoir lu dev.

## En bref

- **La porte du jalon 1 est franchie, sur la partie scellée.** Le petit M3 (M3-S, 10 377 paramètres) passe les
  trois clauses sur 6 760 traces de 60 machines qu'il n'a jamais vues. Phrase autorisée par le protocole : « le
  modèle lit la règle : il relie, compte et compare » (H3 : A).
- **Les trois chiffres de tête.** Comparer : il bascule au bon endroit sur 98,6 % des traces [98,1]. Relier : quand
  on échange le déclencheur ou la réponse de la règle, il bascule juste sous les deux règles 97,5 % [96,6] et
  97,4 % [96,7] des fois. Compter : à délai égal, il range juste deux traces voisines 100 fois sur 100, contre 54
  pour le même réseau privé de la règle (écart +0,456 [0,444]).
- **Apprendre le lien coûte peu.** Le plafond (même réseau à qui l'on donne le résultat des tests d'égalité sur les
  noms) fait 99,9 % sur « comparer » et 99,5 à 99,6 % sur « relier » : le lien appris coûte environ 1,3 point.
- **Résultat négatif gardé.** Le 18/11, aucun des six modèles du protocole d'origine (M1, M2 et leurs contrôles)
  n'a dépassé le tricheur « délai seul » : 20,0 % au mieux, pour un tricheur à 20 %. M1 et M2 sont arrêtés (D8).
- **Ce n'est pas une table de 36 couples.** Réentraîné sans jamais voir 6 couples (déclencheur, réponse), M3-S
  les juge quand même : 97,3 % contre 99,0 % sur les couples vus (dev, section 6). L'écart, petit, vient d'une
  graine sur trois.
- **Ce que le jalon ne prouve pas.** Les délais longs ne sont pas tenus (44 % à k\* 10 à 12, limite déclarée D9) ;
  la clause « compter » est franchie contre le contrôle sans règle, mais un contrôle qui ne voit pas le délai fait
  déjà 0,87 sur dev au même test ; aucun nom nouveau (hors des 6) n'est testé.
- **Ce que cela vaut scientifiquement.** C'est un résultat de structure sur un banc synthétique et facile : un
  petit réseau générique, sans lien donné, apprend à lire une règle de délai et à l'appliquer à des machines
  nouvelles, y compris à un délai jamais vu à l'entraînement (k = 7). Ce n'est pas encore une énergie utile pour
  réparer ou planifier : c'est l'objet du jalon 2.

**Les deux chiffres.** 10 points trouvés : 1 résultat négatif, 9 limites ou trous (section 7). 7 encore ouverts,
chacun avec sa raison en section 7 ; 3 réglés (points 1, 4 et 5).

## 1. La question et la porte

« Lire la règle » demande trois choses. Pour la règle « après le bouton, le café sort en au plus k gestes », il faut
**relier** (quel geste est le bouton, quel état porte le café), **compter** (combien de gestes entre chaque bouton et
le café qui suit) et **comparer** ce compte à k. Pour une trace fixe, le juge exact dit « conforme » dès que k
atteint k\*, le plus long délai que la trace impose, et « faute » avant. Le verdict en fonction de k est une marche.

La porte R1 a une mesure par partie, chacune avec son tricheur :

| Mesure | Ce qu'on regarde | Tricheur et son niveau | Barre |
| --- | --- | --- | --- |
| Comparer | la bascule au bon endroit, sur la grille k = 4 à 9 | délai seul : 1/5 (1/2 sur k\* 7-8) ; sans délai : 0 | borne basse au-dessus du tricheur |
| Relier | J : juste sous la règle d'origine **et** sous la règle où l'on a échangé le déclencheur (ou la réponse) | aveugle au champ échangé : 0, démontré (énoncé 6) ; délai seul : son niveau calculé | borne basse de J au-dessus de 0, et bascule sous la règle échangée au-dessus du délai seul |
| Compter | deux traces au même délai et de k\* voisins : le modèle range-t-il la bonne plus bas ? | hasard 0,5 ; réseau sans règle 0,55 environ | borne basse de M3 moins M3-sans-règle au-dessus de 0 |

Ces barres sont celles des tricheurs : les franchir dit que le modèle n'en est pas un, pas qu'il est bon. Le chiffre
à citer est la mesure elle-même, à côté du plafond.

## 2. Le résultat citable (test_structural, lu une fois)

M3-S, seeds 0, 1, 2 ; à côté, son plafond (même taille, égalité imposée) et son contrôle sans règle, lus sous le même
verrou. 6 760 traces, 60 machines. Échanges gardés : 8 588 sur le déclencheur, 3 659 sur la réponse.

| Mesure | M3-S | Plafond | Sans règle | Tricheur |
| --- | ---: | ---: | ---: | ---: |
| Comparer : bascule au bon endroit, toutes traces | 0,986 [0,981] | 0,999 [0,998] | 0 | 0,2 (délai seul) |
| Comparer : traces de k\* 7 ou 8 | 0,989 [0,982] | 0,999 [0,998] | 0 | 0,5 |
| Relier : J, déclencheur échangé | 0,975 [0,966] | 0,995 [0,994] | — | 0 |
| Relier : J, réponse échangée | 0,974 [0,967] | 0,996 [0,994] | — | 0 |
| Relier : bascule juste sous la règle échangée (déclencheur / réponse) | 0,986 [0,980] / 0,986 [0,982] | 0,997 / 0,997 | — | 0,221 / 0,231 |
| Compter : note « même délai » | 1,000 | 1,000 | 0,544 | 0,5 |
| Compter : M3 moins sans règle | +0,456 [0,444] | +0,456 [0,444] | — | 0 |

**Ventilations de M3-S** (aucun agrégat sans elles) :

- par k\* de 5 à 9 : 0,978, 0,984, 0,987, 0,989, 0,987. Le délai 7, jamais vu à l'entraînement, est tenu comme
  les autres ;
- par longueur de trace 22 / 30 : 0,990 / 0,980 ;
- par graine : 0,993, 0,997, 0,965. La graine 2 est la plus faible, aussi sur J (0,946 et 0,927), comme sur dev ;
  la moyenne des trois graines est le chiffre du protocole.

**Ce que dit l'écart au plafond.** Sur « compter », M3-S et le plafond sont tous deux à 1,000 : la mesure sature et
ne les sépare pas. Sur « comparer » et « relier », l'écart est de 1,3 à 2,2 points : c'est ce que coûte d'apprendre
le lien à partir des noms mélangés plutôt que de le recevoir.

## 3. Rapporté sans être exigé

| Mesure (test_structural sauf mention) | M3-S | Plafond | Lecture |
| --- | ---: | ---: | --- |
| Extrapolation, k\* 10 à 12 (grille 4 à 12) | 0,443 [0,435] | 0,641 [0,630] | limite déclarée (D9) : non tenue, plafond compris |
| Fin de trace (obligation encore ouverte au dernier geste) | 0,960 [0,950] | 0,989 [0,985] | tenue ; cette strate a été ajoutée à l'entraînement par R1 |
| Détection, AUROC par sorte de faute (t1, t2, t3) | 1,000 ; 0,999 ; 0,998 | 0,999 ; 1,000 ; 1,000 | le modèle repère aussi les fautes de transition et « jamais » |
| Accord des verdicts quand on renomme les noms à l'évaluation (dev, 3 graines) | 0,999 ; 0,998 ; 0,989 | — | la symétrie de renommage est apprise, pas garantie ; elle tient presque |

Sur dev (2 080 traces, 19 machines), M3-S faisait 0,983 [0,973] sur « comparer », J 0,970 [0,955] et 0,982 [0,971] :
la partie scellée confirme dev, sans écart notable. Le grand M3 (M3-L) passait aussi sur dev (1,000) ; il n'a pas été
lu sur la partie scellée, le protocole retenant la plus petite taille qui passe.

## 4. Les résultats négatifs

**Le 18 novembre, le protocole d'origine a échoué** (dev, `results/jalon1/combined_dev.json`). Bascule au bon endroit,
moyenne puis borne basse, toutes traces puis k\* 7-8 :

| Bras | Toutes traces | k\* 7-8 | Lecture |
| --- | ---: | ---: | --- |
| M2-nombre | 0,200 [0,182] | 0,264 [0,228] | au niveau du tricheur « délai seul » (0,2 / 0,5) |
| C2 | 0,188 [0,168] | 0,250 [0,214] | idem |
| M2-marques | 0,187 [0,165] | 0,225 [0,177] | idem |
| M1 | 0,146 [0,129] | 0,185 [0,144] | sous le tricheur |
| C1' | 0,050 [0,038] | 0,057 [0,032] | — |
| C0 (aveugle au délai) | 0 | 0 | niveau démontré |

Réponse du protocole d'origine : H3 : B, et `test_structural` n'a pas été ouvert pour eux. Deux causes sont
établies, une seule est démontrée :

- **M1 ne peut pas représenter la réponse** (démontré) : son énergie est une somme d'un terme par champ de la règle
  (`model.py`, lignes 327 à 336) ; elle ne peut pas exprimer « ce geste est le déclencheur **et** la réponse arrive
  après plus de k gestes ».
- **M2 n'a pas ajusté ses paires « même délai »** (constaté) : 13 % des paires, apprises en dernier, diluées dans le
  reste. La cause précise de son échec n'a pas été isolée sur M2 lui-même ; elle est déduite de petits réseaux
  (exploratoire du 19/11), et la décision D8 dit qu'on ne la cherchera plus.

Les essais exploratoires des 18 et 19 novembre (lus sur dev, hors protocole) ont orienté R1 et ne sont pas des
résultats : un transformer à qui l'on donne le lien échoue (0,39 / 0,42), un petit réseau récurrent le passe ; le
lien s'apprend sur l'entrée brute quand les noms sont mélangés (0,74 / 0,75).

## 5. Ce qui a changé entre l'échec et la réussite

R1 a changé cinq choses à la fois : le modèle (un réseau récurrent générique au lieu d'une somme ou d'un
transformer), les noms mélangés à l'entraînement, la strate « fin de trace », les fautes de transition et « jamais »
dans le même entraînement, et le nombre de pas (20 000, fixé sur fit). Le passage de 0,74 (exploratoire du 19/11)
à 0,98 n'est donc attribué à aucune d'elles en particulier. Le rapport ne revendique aucun effet isolé.

## 6. Le test « noms tenus hors » (rapporté, pas une porte)

Plan écrit au journal le 24/11 avant tout calcul. Le banc a 6 noms d'événements et 6 de propositions, et les 36
couples (déclencheur, réponse) sont tous dans fit : la porte ne distingue pas un modèle qui relie chaque nom d'un
modèle qui aurait appris une table de 36 couples. M3-S est réentraîné sans jamais voir 6 couples (un par
déclencheur, un par réponse), puis chaque trace de dev est lue deux fois, renommée vers un couple caché et vers un
couple vu. Le M3-S de R1 sert de référence.

**Résultat** (dev, 2 080 traces, 19 machines ; `results/jalon1/holdout/`). Sur les six couples qu'il n'a jamais vus,
le réseau bascule au bon endroit sur 97,3 % des traces [96,6 ; 97,9], contre 99,0 % sur des couples vus. Il relie
aussi les deux champs : J 96,4 % [95,1 ; 97,6] sur le déclencheur, 97,1 % [96,1 ; 98,1] sur la réponse.

| Modèle | Écart « couple caché » moins « couple vu » : comparer | J déclencheur | J réponse |
| --- | ---: | ---: | ---: |
| M3-S entraîné sans 6 couples | −0,017 [−0,022 ; −0,012] | −0,017 [−0,027 ; −0,010] | −0,016 [−0,023 ; −0,009] |
| M3-S de R1 (référence, tout vu) | −0,002 [−0,005 ; 0,000] | −0,001 [−0,006 ; 0,004] | −0,001 [−0,007 ; 0,004] |

Par graine (comparer, caché / vu) : 1,000 / 0,997, puis 0,994 / 0,991, puis 0,925 / 0,981. L'écart vient de la
graine 2 ; les deux autres n'en montrent pas.

**Lecture, celle écrite avant le calcul.** Une table de couples tomberait loin sous « vu » sur les couples cachés ;
le réseau non. Il relie chaque nom pour l'essentiel ; avoir vu un couple aide un peu une graine sur trois (−1,7
point, intervalle qui ne touche pas 0). La référence montre que le renommage seul ne coûte rien. Ce que le test ne dit
pas : il ne présente aucun nom nouveau (un septième événement), que des entrées « une case par nom » ne peuvent pas
représenter.

## 7. Limites et trous

| # | Point | État | Raison |
| --- | --- | --- | --- |
| 1 | M1 et M2 échouent (résultat négatif) | réglé | arrêtés par D8, gardés au rapport (section 4) |
| 2 | Délais 10 à 12 : 0,443 (plafond 0,641) | ouvert | limite déclarée (D9) ; rien n'a été réglé pour elle |
| 3 | « Compter » : le contrôle délai caché fait déjà 0,87 sur dev au même test ; M3 et plafond saturent à 1,000 | ouvert | la clause compare au contrôle sans règle, comme écrit ; savoir qui déclenche et qui répond fait l'essentiel du test. Une mesure « compter » qui sépare compter de relier n'existe pas encore |
| 4 | Banc à 6 noms : égalité apprise ou table de 36 couples | réglé | test « noms tenus hors » (section 6) : pas une table ; −1,7 point sur les couples jamais vus, porté par une graine |
| 5 | Chiffres de dev optimistes (famille M3 choisie après lecture de dev) | réglé par le protocole | seul `test_structural` est cité, et il confirme dev |
| 6 | La graine 2 est plus faible (0,965 ; J 0,946 / 0,927) | ouvert | rapporté ; le protocole moyenne les graines ; pas de cause cherchée |
| 7 | Les trois précisions de R1 (barres au niveau des tricheurs, part de la strate fin de trace, M3 sans identité des états) | ouvert | valeurs par défaut appliquées, toujours à confirmer par Captain |
| 8 | Cause de l'échec de M2 déduite de petits réseaux, pas isolée | ouvert | D8 : on ne la cherchera plus |
| 9 | Sens de la marque « toutes les propositions de la case tiennent » du plafond sur des traces floues | ouvert | question du jalon 2, non définie ici |
| 10 | Aucun nom nouveau (un septième événement ou une septième proposition) n'est testé | ouvert | les entrées « une case par nom » ne peuvent pas le représenter ; question d'architecture pour la suite |

Les points ouverts (2, 3 et 6 à 10) sont portés au registre des trous par le coordinateur. Les points 2 et 3 pèsent sur le jalon 2 : une
énergie qu'on descend devra juger des délais longs, et rien ici ne montre que M3 compte au-delà de ce qu'il a vu.

## 8. Démonstration

La page du projet (section 16, « le verdict qui bascule ») montre trois traces de dev avec un curseur sur k : à chaque
k, le verdict du juge exact, celui des trois graines de M3-S et celui du contrôle sans règle, avec la courbe de
l'énergie moins le seuil. Les chiffres sont ceux des tableaux d'évaluation déjà calculés ; le script
`pages_projet/cte_calculs/jalon1_curseur.py` les vérifie contre le juge et échoue sur une version fausse exprès (k\*
décalé d'un geste). Les trois traces : un délai jamais vu à l'entraînement (k\* = 7, juste pour les trois graines),
une trace où une graine se trompe (k\* = 5, la graine 2 dit « conforme » à k = 4), et une trace de la limite déclarée
(k\* = 11, la graine 0 bascule à 10).

## Sources

- Protocole, révision, journal et portes : `docs/jalon1/` (`JOURNAL.md`, entrées du 23/11 au soir et de la nuit, et
  du 24/11 ; `GATES.md`, R1-0 à R1-7 et G11).
- Résultats : `results/jalon1/combined_dev.json` (18/11), `results/jalon1/r1_train/eval_dev/` et
  `results/jalon1/r1_train/eval_test/`.
- Commits locaux : 759bc1b (R1), e74e572 (étapes 5-6), fd7d324 (plan de lecture de la partie scellée), 9376538
  (lecture de la partie scellée).
