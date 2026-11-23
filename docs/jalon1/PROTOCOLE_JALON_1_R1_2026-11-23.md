# CTE — Jalon 1 : révision R1 du protocole (lire la règle, en trois parties)

23 novembre 2026 · Captain

Cette révision complète `PROTOCOLE_JALON_1_2026-11-16.md`. Là où les deux textes diffèrent, celui-ci fait foi.
Tout ce qu'il ne mentionne pas reste comme dans le protocole du 16 novembre.

## En bref

Le 18 novembre, aucun des six modèles du protocole n'a passé la porte : tous sont restés au niveau du tricheur
« délai seul ». Cette révision fait quatre choses, décidées par Captain le 23 novembre.

- **Un nouveau modèle officiel, M3** : un petit réseau générique à état, entraîné avec les noms mélangés.
  On ne lui donne aucun lien entre la règle et la trace.
- **Une porte en trois mesures** : relier, compter, comparer. Chacune a son tricheur et son niveau.
- **M1 et M2 sont arrêtés** et restent au rapport comme résultat négatif.
- **Les délais 10 à 12 sont une limite déclarée** : rapportés, jamais exigés, et on ne règle rien pour eux.

Elle comble aussi un trou des données (les obligations ouvertes en fin de trace) et fixe deux règles de méthode.

Constats de ce document : 3 précisions à confirmer par Captain (section « Précisions »), 3 ouvertes. Les valeurs par
défaut qui y sont écrites s'appliquent tant qu'il ne dit pas autre chose.

## Pourquoi une révision

**Le problème.** « Lire la règle » demande trois choses, et la porte du 16 novembre n'en vérifie qu'une.

**Exemple.** Un distributeur, et la règle « après le bouton, le café sort en au plus k gestes ». Pour juger une
trace, il faut :

1. **relier** : savoir quel geste de la trace est « le bouton » de la règle, et quel état porte « le café » ;
2. **compter** : mesurer le nombre de gestes entre chaque bouton et le café qui le suit ;
3. **comparer** : mettre ce compte en face de k.

La porte D2-bis (la bascule au bon endroit) certifie la troisième partie : un modèle qui ne lit pas k y vaut 0.
Mais un modèle à qui on donnerait à la main « ce geste est le bouton » la passerait sans rien avoir appris de la
première partie.

**Ce que les tests exploratoires ont montré** (hors protocole, lus sur dev ; journal, entrées des 18 et 19 novembre).

- M1 ne peut pas représenter la réponse : son énergie est une somme d'un terme par champ de la règle
  (`model.py`, lignes 327 à 336).
- Un transformer à qui on donne le lien échoue (0,39 / 0,42) ; un réseau récurrent de 32 unités le passe
  (0,90 / 0,93).
- Le lien s'apprend : une couche par geste puis un réseau récurrent de 32 unités (6 345 paramètres), sur l'entrée
  brute et avec les noms mélangés, passe la porte sans aucun lien donné (0,74 / 0,75, trois graines). Délai caché :
  0. Déclencheur échangé : bascule au nouvel endroit 0,79 à 0,81, à l'ancien 0,05 à 0,06.

Ces chiffres orientent la révision. Ils ne sont pas des résultats du protocole.

## Ce que cette révision reconnaît

- Elle est écrite **après** plusieurs lectures de dev (une dizaine de réglages le 18 novembre, huit le 19).
  La famille de M3 a été choisie en regardant dev. Un score de M3 sur dev est donc optimiste.
- Le seul résultat citable sera celui de `test_structural`, lu une seule fois, avec les bornes de cette révision.
- Les réseaux exploratoires n'ont vu que la règle de délai, sur des traces où tout le reste est juste. M3 doit
  aussi juger les fautes de transition et les fautes « jamais » : cette partie n'a jamais été essayée.

## Ce qui ne change pas

- Le corpus `data/corpus_j1`, le partage par machine (fit, dev, test_structural), le verdict W.
- Les délais vus (4, 5, 6, 8, 9) et tenus hors de l'entraînement (7, puis 10 à 12).
- Les registres d'évaluation : principal (k* 5 à 9, grille 4 à 9), extrapolation (k* 10 à 12, grille 4 à 12),
  fin de trace.
- Le seuil : un seul seuil scalaire sur l'énergie par modèle et par graine, choisi par exactitude équilibrée sur fit
  aux délais vus, gelé avant dev. Une égalité d'énergies compte comme un échec ; zéro ou plusieurs bascules aussi.
- L'analyse : trois graines moyennées par trace, intervalles à 95 % par bootstrap sur les machines (2 000 tirages),
  graines et bras rééchantillonnés ensemble pour les comparaisons appariées.
- La perte : la marge actuelle (`losses.py`).
- `test_structural` reste scellé et n'est lu qu'une fois, pour le modèle retenu.

## Décisions de Captain (23 novembre, 16:11 UTC)

Captain a retenu les quatre recommandations du diagnostic indépendant du 19 novembre. Seul Captain les change.

| # | Décision | Ce que cela change |
| --- | --- | --- |
| D6 | Le modèle officiel devient M3 : un réseau générique à état, entraîné avec les noms mélangés. Le modèle à égalité imposée sert de plafond | Remplace M1 et M2 comme candidats. « Le plus petit modèle qui passe » se cherche dans la famille M3 |
| D7 | La porte unique devient trois mesures : relier, compter, comparer | D2-bis reste la mesure « comparer ». Deux mesures s'ajoutent, chacune avec le niveau de son tricheur |
| D8 | M1 et M2 sont arrêtés | Plus d'entraînement ni d'évaluation. Leurs chiffres du 18 novembre restent au rapport, comme résultat négatif |
| D9 | Les délais 10 à 12 sont déclarés comme une limite | Rapportés, jamais exigés. Aucun réglage du modèle ou des données pour les améliorer |

## Théorie ajoutée

Les énoncés 1 à 4 du protocole du 16 novembre restent. Deux s'ajoutent.

**Énoncé 5 (le verdict ne dépend pas des noms).** Soit σ une permutation des noms d'événements et π une permutation
des noms de propositions, appliquées à la fois à la trace, à la machine et à la règle. Le verdict du juge exact ne
change pas. De plus, toute fonction d'un événement e de la trace et du déclencheur e\* de la règle qui ne change pas
sous ces permutations ne dépend que de l'égalité e = e\*.

*Démonstration.* Le juge ne fait sur les noms que des tests d'égalité et d'appartenance (l'événement du pas est-il
le déclencheur ; la réponse, ou les propositions d'un « jamais », sont-elles parmi les étiquettes de l'état). Une
bijection les conserve. Pour la seconde partie : sous une permutation, une paire (e, e\*) ne peut être envoyée que
sur une paire du même type, « égaux » ou « différents », et toute paire d'un type s'envoie sur toute autre du même
type ; une fonction invariante prend donc une valeur par type. ∎

Conséquence : mélanger les noms à l'entraînement (la même permutation sur la trace et sur la règle) ne change aucune
étiquette, et ne laisse au modèle que l'égalité des noms comme lien entre la règle et la trace.

**Énoncé 6 (le niveau du tricheur aveugle à un champ).** Soit un modèle dont l'énergie ne dépend pas du déclencheur
de la règle. Soit une trace τ et deux règles S et S' qui ne diffèrent que par le déclencheur, avec des points de
bascule k\*(τ, S) ≠ k\*(τ, S') tous deux entre 5 et 9. Ce modèle ne peut pas basculer au bon endroit pour les deux
règles. Il en va de même pour un modèle aveugle à la réponse.

*Démonstration.* Le modèle rend la même table de verdicts sur la grille 4 à 9 pour S et pour S'. Soit
k = min(k\*(τ, S), k\*(τ, S')) : ce délai est dans la grille, et le vrai verdict y vaut 1 pour l'une des règles et 0
pour l'autre (énoncé 1). Les deux vraies tables diffèrent donc, et une même table ne peut pas égaler les deux. ∎

Conséquence : sur des paires (règle d'origine, règle échangée) dont les points de bascule diffèrent, la part des
paires où le modèle bascule au bon endroit **des deux côtés** vaut exactement 0 pour tout modèle aveugle au champ
échangé. C'est le niveau démontré de la mesure « relier ».

## Les modèles

### M3, le modèle officiel (D6)

**Ce qu'il reçoit à chaque geste.** Quatre groupes de nombres, rien d'autre :

- l'événement du geste (6 cases, une allumée) ;
- les étiquettes de l'état atteint après le geste (6 cases) ;
- un bit « le geste n'est pas permis par la machine » (l'état atteint est le puits) ;
- la règle entière, recopiée à chaque geste : ses cases de propriétés telles que `features.py` les écrit (type,
  rôle, propositions, déclencheur, réponse, délai k / 10).

**Ce qu'il ne reçoit pas.** L'identité des états et la table des transitions. Raison : le nom d'un état est
arbitraire, comme celui d'un événement ; sans la table, la seule chose qu'on peut tirer d'un état sans dépendre de
son nom est ses étiquettes et le fait qu'il soit le puits. M1 et M2 recevaient ces identités, et le modèle sans
règle en tirait déjà 0,6 sur les paires « même délai ». La machine reste exécutée de façon exacte, comme dans tout
le projet.

**Ce qu'il calcule.** Une couche par geste (la même à chaque geste), puis un réseau récurrent GRU qui lit les gestes
dans l'ordre, puis une énergie par geste. L'énergie de la trace est la somme des énergies des gestes. Les délais k
des cases entrent aussi directement dans le réseau récurrent, comme dans le test du 19 novembre.

**Les noms mélangés.** À chaque exemple d'entraînement, on tire une permutation des 6 noms d'événements et une des
6 noms de propositions, et on les applique à la trace (événements, étiquettes) et à toutes les cases de la règle
(déclencheur, réponse, propositions). Les deux côtés d'une paire reçoivent les mêmes permutations. L'évaluation se
fait avec les noms du corpus.

**Les tailles.** Deux tailles, fixées ici : S (couche par geste de 64 unités vers 8 nombres, GRU de 32 unités) et
L (64 vers 16, GRU de 64). On retient la plus petite qui passe la porte sur dev.

**Le nombre de pas et le reste des réglages** se fixent sur fit seulement (courbe d'apprentissage et test
d'ajustement, section « Méthode »), et s'écrivent au journal avant toute lecture de dev. Optimiseur Adam, pas 1e-3,
lot de 64, marge 0,5, calcul en float64 sur le Mac.

### Les contrôles appris

Même architecture, mêmes données, même entraînement que M3, trois graines chacun.

| Nom | Ce qui change | Niveau attendu |
| --- | --- | --- |
| M3-sans-règle | toutes les cases de la règle sont masquées | 0 sur « comparer », démontré (énoncé 3) ; sert de repère à « compter » |
| M3-délai-caché | le délai k vaut 0 partout | 0 sur « comparer », démontré |
| M3-égalité (plafond) | les noms sont retirés ; à leur place, pour chaque case, le résultat du test que fait le juge sur les noms (« ce geste est le déclencheur », « cet état porte la réponse », « cet état porte les propositions de la case ») | mesuré ; dit ce que coûte d'apprendre le lien |

L'énergie écrite à la main reste le rappel que le banc est facile quand on sait quoi calculer.

## Les données d'entraînement

Celles du protocole (fautes de transition et « jamais » aux délais vus, paires option E « même trace, deux délais »
et « même délai, deux traces »), plus une strate.

**La strate « fin de trace ».** Dans la formule du point de bascule, chaque déclencheur compte pour le plus petit de
deux nombres : son retard, ou ce qui reste de trace. Le second cas n'apparaît dans aucune trace de fit
(`option_e.REGISTRIES["fit"]` : `from_end` faux). On ajoute à fit un registre « fin de trace » : k\* de 5 à 9
atteint par une obligation encore ouverte à la fin, 4 traces par case, horizon et k\* (un quart de l'ensemble), tirées
comme les autres. Les traces déjà tirées ne changent pas. Le registre « fin de trace » de dev reste rapporté, pas
exigé.

## Les mesures et la porte (D7)

Sur dev, registre principal. Trois clauses ; chacune se lit sur la moyenne des trois graines, borne basse du
bootstrap par machine.

### Comparer (inchangée, D2-bis)

Bascule au bon endroit : borne basse au-dessus de 1/5 sur toutes les traces, **et** au-dessus de 1/2 sur les traces
de k\* 7 ou 8. Tricheurs : sans le délai, 0 ; avec le délai seul, 1/5 (1/2 sur k\* 7 ou 8).

### Relier (nouvelle)

Pour chaque trace du registre, on fabrique des règles échangées : le déclencheur est remplacé par un autre événement,
ou la réponse par une autre proposition ; la trace et le reste de la règle ne changent pas. On garde les échanges dont
le nouveau point de bascule est entre 5 et 9, atteint par une réponse observée, et différent de l'ancien.

- **Mesure J** : part des échanges gardés où le modèle bascule au bon endroit sous la règle d'origine **et** sous la
  règle échangée. Calculée à part pour le déclencheur et pour la réponse.
- **Tricheurs** : aveugle au champ échangé, J = 0 (énoncé 6) ; délai seul, son niveau exact sur les règles
  échangées, calculé sur le registre.
- **Clause** : pour le déclencheur et pour la réponse, borne basse de J au-dessus de 0, **et** borne basse de la
  bascule au bon endroit sous les règles échangées au-dessus du niveau « délai seul » calculé.

### Compter (nouvelle)

Test sans seuil « même délai, deux traces de k\* voisins » (la mesure 4 du protocole).

- **Tricheurs** : le hasard vaut 0,5 ; un modèle sans règle fait mieux que le hasard par des traits de la trace
  (0,55 à 0,62 mesurés), d'où le contrôle M3-sans-règle.
- **Clause** : borne basse de la différence appariée M3 moins M3-sans-règle au-dessus de 0.

### Ce que chaque issue autorise à écrire

| Clauses passées | Phrase autorisée |
| --- | --- |
| Les trois | « Le modèle lit la règle : il relie, compte et compare » (H3 : A) |
| Comparer et compter, pas relier | « Le modèle lit le délai, pas qui déclenche ni qui répond » |
| Comparer et relier, pas compter | « Le modèle relie et compare, sans preuve qu'il compte mieux qu'un modèle sans règle » |
| Comparer seulement | « Le modèle compare un délai, sans preuve qu'il compte » |
| Pas comparer | H3 : B, comme le 18 novembre |

Ces barres sont celles des tricheurs, comme dans D2 : les franchir dit que le modèle n'est pas un tricheur, pas qu'il
est bon. Le chiffre à citer est la mesure elle-même, à côté de celle du plafond M3-égalité.

### Rapporté sans être exigé

- Le registre d'extrapolation (k\* 10 à 12) : limite déclarée (D9).
- Le registre « fin de trace » de dev.
- L'accord des verdicts quand on mélange les noms à l'évaluation : la symétrie est apprise par les données, elle
  n'est pas garantie par construction ; on mesure à quel point elle tient.
- Le repère de détection (AUROC par sorte de faute) et les autres mesures du protocole.
- M1, M2 et les contrôles du 18 novembre (D8), tels quels.

## Contrôles semés du code de mesure (règle 31)

Chaque mesure nouvelle se prouve dans les deux sens avant toute lecture d'un modèle.

| Mesure | Cas qui doit passer | Cas qui doit échouer |
| --- | --- | --- |
| J (relier) | le juge exact appliqué à la règle échangée : J = 1 | le juge exact qui ignore l'échange (il garde la règle d'origine) : J = 0 |
| Niveau « délai seul » sous règles échangées | le meilleur « délai seul » tombe exactement sur son niveau calculé | — |
| Noms mélangés | les tests du juge sur les noms sont conservés pour 100 % des exemples | une permutation appliquée à la trace mais pas à la règle ne les conserve pas |
| Strate « fin de trace » | les traces de fit déjà tirées sont identiques avant et après l'ajout | un tirage qui partagerait son hasard avec le registre fit les changerait |
| M3-délai-caché | — | « comparer » vaut 0 |

## Méthode : deux règles avant tout calcul long

- **Capable d'abord.** Avant d'entraîner un modèle, on écrit pourquoi il peut représenter la réponse. Pour M3 : le
  juge exact de la règle de délai lit la trace une fois, de gauche à droite, avec une mémoire de taille fixe (un
  compteur) ; un réseau récurrent a cette forme, et la couche par geste peut calculer l'égalité des noms.
- **Petit d'abord.** Avant tout entraînement complet, la taille S doit ajuster chaque sorte de paire, **suivie à
  part**, sur 2 puis 32 machines de fit, sans regarder dev. Un modèle qui n'ajuste pas son entraînement ne part pas.
- Pendant l'entraînement, la note de chaque sorte de paire (transition, « jamais », deux délais, même délai, fin de
  trace) est suivie à part.

## Calcul et budget

Tout sur le Mac, gratuit : M3 a quelques milliers de paramètres. Rien de payant. Les longs calculs se lancent
détachés (`nohup caffeinate`), en journée.

## L'ordre du travail

1. Code de mesure « relier » et « compter », contrôles semés dans les deux sens.
2. Strate « fin de trace » de fit, test que les traces existantes ne changent pas.
3. M3, ses trois contrôles, les noms mélangés ; tests dans les deux sens.
4. Test d'ajustement sur fit (2 puis 32 machines, chaque sorte de paire à part) ; nombre de pas fixé au journal.
5. Entraînements : M3 (tailles S et L) et les trois contrôles, trois graines.
6. Lecture de la porte sur dev ; choix de la plus petite taille qui passe.
7. `test_structural`, une seule fois, avec l'accord de Captain.
8. Rapport, page CTE, démonstration du curseur.

Les étapes 1 à 4 ne lisent pas dev. Cette révision doit être commitée avant l'étape 6 : son commit est son
horodatage.

## Précisions à confirmer par Captain

Trois points que les quatre décisions ne fixaient pas. La valeur par défaut est écrite plus haut et s'applique tant
que Captain ne dit pas autre chose.

1. **Les barres de « relier » et de « compter ».** Par défaut : au-dessus du niveau du tricheur (0 pour J, le niveau
   « délai seul » calculé, et le contrôle sans règle), comme D2. C'est une barre basse, assumée : le chiffre cité est
   la mesure, pas le franchissement.
2. **La part de la strate « fin de trace ».** Par défaut : 4 traces par case, horizon et k\*, soit un quart.
3. **M3 ne voit ni l'identité des états ni la table des transitions.** Par défaut : seulement le bit « geste non
   permis ». C'est une déduction à partir de l'énoncé 5 et du test du 19 novembre, pas une réponse de Captain.

Constats de la révision : 3 précisions trouvées, 3 ouvertes.
