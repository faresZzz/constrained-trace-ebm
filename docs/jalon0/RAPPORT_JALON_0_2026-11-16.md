# CTE, jalon 0 : rapport

16 novembre 2026 · Farès Zaghouane. Analyse de la passe de confirmation (463 traces de dev, 32 machines), selon le protocole du 15/11 (`PROTOCOLE_JALON_0_2026-11-15.md`). Chiffres tirés de `results/jalon0/confirmation/analysis.json` (`python -m constrained_trace_ebm.exact.analysis confirmation`). Chaque chiffre de tête est donné avec son intervalle à 95 % par bootstrap sur les 32 machines (10 000 tirages, graine 20261115) ; le même calcul par spec (87 grappes) donne les mêmes lectures partout, et il est cité seulement là où il diffère.

## En bref

- **La porte du jalon 0 est franchie.** L'arrondi règle μ répare 463 traces sur 463, toutes au nombre minimal de gestes ; les deux bras qui doivent atteindre l'optimum par théorème (R3 et R1\*) l'atteignent partout ; la descente gloutonne sur d\_opt arrive en exactement d\_opt pas sur les 463 traces. Aucun théorème du jalon −1 n'est démenti.
- **La cause de F4 est écrite** : la descente du Rock 5 échouait surtout à cause de deux choix de construction, son départ tiré au hasard (part 47 % de l'écart) et son rayon de projection de 3 (part 34 %, mais en rendant des réparations plus longues). Le mélange des réparations n'est pas retenu comme cause : non tranché sur les deux tests, et le col de la proposition 8.4 n'apparaît que sur 2 traces sur 463.
- **H2 confirmée** : à calcul égal, l'arrondi bat le meilleur échantillonneur de 99 points à 3 gestes ; avec 16 fois plus de calcul, l'écart reste de 93 points, donc le rapport de coût dépasse 16 (en secondes, l'échantillonnage coûte 70 à 1 200 fois plus).
- **H6 confirmée, mais l'effet est petit** : l'énergie naïve E\_conf bloque la descente gloutonne sur 2,6 % des traces (6 % à 3 gestes), la distance de réparation jamais. Le juge doux se bloque à haute température (β ≤ 1), jamais aux valeurs testées à partir de β = 2 (2, 6 et β\_i).
- **Ce que ça vaut scientifiquement.** La méthode n'est pas neuve : la réparation exacte la plus courte par programmation dynamique sur l'automate, et la comparaison des règles μ et P, sont déjà publiées (COFFEE, Xu et al. 2026). Ce qui est propre au projet, c'est le diagnostic de F4 et le banc de mesure vérifié. L'apport scientifique visé reste l'énergie apprise des jalons 1 et 2, et rien ici ne le démontre encore.

**Les deux chiffres.** 13 points trouvés : 4 écarts ou trous pendant l'analyse, 9 remarques de la relecture indépendante (Codex), toutes reprises dans ce texte. 1 encore ouvert : ta relecture de la carte (tâche 8). Détail en fin de rapport.

## A0 · Le socle (porte)

| d\_opt | Traces | R1 valide | R1 à d\_opt | R1\* à d\_opt | R3 à d\_opt | R4 à d\_opt | R2 à d\_opt | R2 avec gestes en trop | Descente sur d\_opt bloquée |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 158 | 100 % | 100 % | 100 % | 100 % | 75,3 % | 19,0 % | 81,0 % | 0 |
| 2 | 156 | 100 % | 100 % | 100 % | 100 % | 94,2 % | 21,8 % | 78,2 % | 0 |
| 3 | 149 | 100 % | 100 % | 100 % | 100 % | 100 % | 19,5 % | 80,5 % | 0 |

Toutes les prédictions sont tenues : R1 toujours valide (th. 4.4 i), R3 et R1\* toujours optimaux (th. 4.3 iii, 4.4 ii), descente sur d\_opt sans creux et en exactement d\_opt pas (th. 5.3), aucune impasse dans aucun bras R. R1 à β = 6, qui n'avait pas de garantie, est optimal partout lui aussi. La règle P (R2) fait des gestes en trop sur environ 80 % des traces, comme la proposition 4.5 le prédisait « sur une majorité ». R4 (rayon 3 du Rock 5) n'est optimal qu'à 3 gestes, ce qui est attendu : son automate accepte toute trace valide à 3 gestes au plus, et la règle P y prend la première venue. Coût : R1 dépense exactement 3T FEU par trace (42, 66 ou 90 selon la longueur, 14, 22 ou 30) et 3 ms en moyenne.

## A1 · La cause de F4 (H1)

**Le chiffre de tête, tel que le garde-fou l'impose.** Les traces avec une seule réparation optimale sont rares : 19 à d\_opt = 2 et 9 à d\_opt = 3, sous le seuil de 20 fixé avant la mesure. Aucun d\_opt ne reste, donc le chiffre de tête devient la pente d'une régression logistique de l'échec de G0 sur log N\_opt, avec d\_opt en effet fixe (traces à 2 et 3 gestes).

| Mesure | Valeur | Intervalle 95 % | Lecture |
| --- | --- | --- | --- |
| Pente sur log N\_opt (chiffre de tête) | +0,125 | [−0,080 ; +0,310] | non tranchée |
| Même pente, ajustée sur log\|Sat\| et la longueur (lu à côté) | −0,205 | [−0,387 ; −0,042] | de signe contraire |
| Écart d'échec « plusieurs » moins « une seule », d\_opt = 2 (rapporté à part, groupe de 19) | +0,236 | [+0,052 ; +0,385] | — |
| Même écart, d\_opt = 3 (groupe de 9) | +0,285 | [+0,059 ; +0,508] | — |

Le protocole avait prévenu que ce chiffre est observationnel : les traces à beaucoup de réparations optimales sont aussi sur des machines différentes. C'est ce qu'on voit : l'écart brut est positif, mais quand on tient compte de la taille de Sat et de la longueur, l'association devient négative. Cette pente ajustée est exploratoire et ne prouve pas que la taille ou la longueur expliquent l'écart brut ; elle interdit seulement d'attribuer l'échec au nombre de réparations à partir de ce côté.

**Les tests sur une même trace, qui écrivent la cause.** À d\_opt = 3, l'écart à combler entre R4 et G0 est de 82,3 points [76,8 ; 87,2]. Part de chaque choix corrigé seul :

| Bras | Choix corrigé | Réussite à d\_opt = 3 | Part de l'écart | Intervalle 95 % | Lecture |
| --- | --- | --- | --- | --- | --- |
| G0 | aucun (Rock 5 gelé) | 17,7 % | — | — | — |
| G1 | départ = a⁰ au lieu d'un tirage | 56,4 % | 47,0 % | [34,3 ; 59,1] | une cause |
| G2 | chaque itéré arrondi et vérifié | 18,8 % | 1,4 % | [−4,9 ; 7,8] | non tranché, non retenu |
| G3 | température décroissante | 17,4 % | −0,3 % | [−7,3 ; 6,2] | non tranché, non retenu |
| G4 | Adam remis à zéro après projection | 22,8 % | 6,2 % | [0,0 ; 12,5] | non tranché (la borne basse touche zéro) |
| G5 | rayon 4 au lieu de 3 | 45,9 % (optimale 15,2 %) | 34,2 % | [27,9 ; 40,1] | une cause |
| G6 | les cinq ensemble | 86,6 % (optimale 41,6 %) | 83,7 % | [74,8 ; 91,4] | — |

La somme des parts de G1, G4 et G5 (87 %) est proche de celle de G6 (84 %), mais ce n'est pas une décomposition : sans bras qui corrige seulement G1 et G5 ensemble, on ne sait pas si les causes agissent séparément. Sous G6, il reste un écart de 16 points avec R4 (86,6 % contre 100 %), qui n'est attribué à rien. Attention aussi à G5 : le rayon 4 rend plus de traces valides, mais au prix de réparations plus longues (optimale sur 15,2 % des traces, moins que G0) ; sa part porte sur la réussite, pas sur la réparation la plus courte.

**Le mélange des réparations, testé deux fois.**

- Sur G6 (tous les choix corrigés), l'échec dépend-il encore du nombre de réparations optimales ? Pente +0,039 [−0,296 ; +0,324] : non tranché. G6 échoue peu (1,3 % à 2 gestes), si bien que l'ajustement ne converge pas sur 1 277 tirages sur 10 000 (comptés et exclus) : l'intervalle est calculé sur les seuls ajustements réussis, sa couverture n'est pas garantie, et ce test ne permet ni de retenir ni d'écarter le mélange.
- La descente simultanée s'arrête-t-elle plus souvent sur un col depuis le départ centré (U0) que depuis un départ perturbé (U2) ? Écart +0,004 [0,000 ; 0,014] : non tranché. U0 s'arrête sur un col sur 2 traces seulement (deux traces de la même cellule, P = 0,5 exactement, au bout de 5 itérations : le départ symétrique de la proposition 8.4). U2 ne s'arrête jamais sur un col.

**La phrase de la cause, écrite par les règles fixées d'avance.** La descente du Rock 5 échoue d'abord parce qu'elle part d'un tirage au hasard au lieu de la trace fautive (part 47 % [34 ; 59]) et parce que sa projection la limite à 3 gestes (part 34 % [28 ; 40]). La remise à zéro d'Adam pèse peut-être un peu (6 % [0 ; 12,5], non tranché). L'arrondi de chaque itéré et la température fixe ne sont pas retenus (non tranchés, intervalles centrés sur zéro : leur effet est petit s'il existe). Le mélange des réparations n'est pas retenu.

**Ce que ça dit de H1.** A (le mélange) n'est pas soutenue. B (« la construction ») l'emporte sur le fond : ce sont des choix de construction qui font l'échec. Sa seconde moitié dépend de la lecture : « un seul choix corrigé suffit à remonter la réussite » est vrai si l'on entend « la fait monter nettement » (G1 la porte de 17,7 % à 56,4 %), faux si l'on entend « jusqu'au niveau de l'arrondi » (aucun choix seul ne dépasse 56 %, contre 100 % pour R4). Le protocole ne tranchait pas entre ces deux lectures.

**La descente simultanée (U).** Elle rend presque toujours une trace valide (98,7 % à 100 % selon d\_opt et le départ), mais elle n'atteint P > 1 − 10⁻⁹ dans les 200 itérations que sur 36 % des traces depuis le départ centré, 44 % depuis le départ perturbé. Les autres (« lentes ») sont arrêtées par l'horloge à 200 itérations avec P entre 0,9993 et 1. La cause a été cherchée trace par trace, dans l'ordre du protocole (passe `u_causes` : U0 relancé avec 1 000 itérations au lieu de 200, sur les 298 traces qui n'étaient pas réussies).

- **Temps trop court, pour presque toutes (289 traces).** 35 traces atteignent P > 1 − 10⁻⁹ entre 200 et 1 000 itérations ; 254 autres montent encore à 1 000 itérations, et leur écart 1 − P y est divisé par 13 en médiane par rapport à 200 itérations. Cette vitesse ressemble à une loi de puissance (environ t⁻¹·⁶), pas à une convergence géométrique : la descente approche le bord du simplexe de plus en plus lentement.
- **Départ symétrique, pour les 2 cols.** Les deux traces (1 et 2 gestes, même cellule) ont deux réparations optimales qui changent deux positions voisines (7 et 8) vers le même geste. Le départ centré les traite à égalité, et U s'arrête en 5 itérations à P = 0,5, une moitié de la masse sur chaque réparation : exactement la situation de la proposition 8.4. Depuis le départ perturbé (U2), les 3 répétitions réussissent.
- **7 traces à examiner, sans conclusion.** Sur 5 d'entre elles, 1 − P baisse de moins de moitié entre 200 et 1 000 itérations ; sur les 2 dernières (une même cellule, `010a5cdee35d…`, 2 et 3 gestes), la descente s'arrête d'elle-même après 38 itérations avec 1 − P ≈ 10⁻⁸, juste au-dessus du seuil de réussite. Ce sont des candidates au col dégénéré au bord (conjecture C8-bord), ou simplement des cas lents ou une limite de précision : je les transmets au fil de théorie avec leurs identifiants (`u_causes.csv`).

L'indicateur « positions à égalité au premier pas », calculé dans la même passe, n'a rien vu sur les deux cols (la symétrie est entre deux positions, pas entre deux gestes d'une position) : il ne sert à rien, il ne faut pas s'y fier.

## A2 · Le prix de l'échantillonnage (H2)

Réussite de l'arrondi R1 moins celle du meilleur échantillonneur (tirage au hasard S1 ou CEM S2, choisi sur chaque tirage du bootstrap, ce qui avantage la rivale), au même calcul et à 16 fois plus :

| d\_opt | Même calcul (m = 1) | m = 4 | m = 16 | Rapport de coût en FEU (S1 / S2) | Rapport en secondes à m = 1 (S1 / S2) |
| --- | --- | --- | --- | --- | --- |
| 1 | +35,7 [28,3 ; 43,7] | +11,0 [6,9 ; 16,0] | 0 (S1 atteint 100 %) | 16 / > 16 | 48 / 40 |
| 2 | +85,7 [79,6 ; 90,8] | +71,6 [63,7 ; 78,9] | +45,5 [36,3 ; 55,5] | > 16 / > 16 | 62 / 63 |
| **3 (chiffre de tête)** | **+99,1 [98,2 ; 99,8]** | +97,5 [95,8 ; 98,5] | +92,8 [89,9 ; 95,5] | > 16 / > 16 | 73 / 81 |

Prédiction confirmée : à 3 gestes, l'écart est positif et le meilleur échantillonneur reste loin derrière même avec 16 fois le calcul ; le rapport de coût dépasse 16, au-delà du « dix fois » de la thèse §5. « Plus de 16 » veut dire que les budgets testés n'atteignent pas l'arrondi, pas un coût estimé. Les rapports en secondes comparent les durées aux budgets testés, pas à réussite égale ; ils vont dans le même sens. « Même calcul » veut dire même plafond nominal : le CEM arrondit son budget au multiple de 30 inférieur. L'écart grandit avec le nombre de gestes, comme prévu. Réserve : les deux échantillonneurs sont aveugles à la règle (tirages selon le prior du Rock 5 et CEM du dépôt). H2 est confirmée contre l'échantillonnage aveugle, pas contre un échantillonneur qui connaîtrait l'automate.

## A3 · Juger juste ne suffit pas (H6)

Part des descentes gloutonnes qui s'arrêtent sur un creux (trace invalide sans voisin strictement plus bas) :

| Énergie | Toutes | d\_opt = 1 | 2 | 3 | Prédit |
| --- | --- | --- | --- | --- | --- |
| d\_opt | 0 | 0 | 0 | 0 | 0 (théorème) |
| **E\_conf (chiffre de tête, moins d\_opt)** | **2,6 % [0,8 ; 4,9]** | 0 | 1,9 % | 6,0 % | > 0 |
| E\_β, β = 0,5 | 6,5 % [3,1 ; 10,6] | 5,1 % | 6,4 % | 8,1 % | mesure sans prédiction |
| E\_β, β = 1 | 2,6 % [0,6 ; 5,2] | 1,9 % | 2,6 % | 3,4 % | mesure sans prédiction |
| E\_β, β = 2 et 6 | 0 | 0 | 0 | 0 | mesure sans prédiction |
| E\_β, β\_i = log\|Sat\_i\| + 1 | 0 | 0 | 0 | 0 | 0 (cor. 5.4) |

Prédiction confirmée : l'énergie naïve a des creux parasites que la distance de réparation n'a pas. L'effet est petit sur ce banc et grandit avec le nombre de gestes. On mesure ici les blocages rencontrés par la descente depuis a⁰, pas tous les creux du paysage. Aux valeurs testées à partir de β = 2 (2, 6 et β\_i), le juge doux ne se bloque jamais, bien en dessous du seuil garanti par le corollaire 5.4 (β > log|Sat|, soit 11 à 50 selon la machine) : sur ces machines, le seuil du théorème est suffisant, loin d'être nécessaire. À haute température (β ≤ 1), la descente du juge doux s'épuise aussi parfois avant d'arriver (« à court » après T pas : 2,6 % à β = 0,5, 1,9 % à β = 1).

**Le banc est facile pour une énergie écrite à la main.** La descente gloutonne sur E\_conf, sans rien d'appris, répare 451 traces sur 463 (97,4 %), dont 432 au plus court. Sur le juge doux à β = 6, elle répare les 463, toutes au plus court. Ce sont des énergies qui demandent l'automate, mais aucun paramètre.

## La carte d'énergie (tâche 8, à relire par toi)

Page locale `results/jalon0/carte/carte.html` (`python -m constrained_trace_ebm.exact.carte`) : la carte des 729 traces de la machine jouet (E\_conf, d\_opt, E\_β avec un curseur de β), le cube du creux de la proposition 5.5 (creux à β = 0,5, aucun à β = 2), et la coupe sur une vraie instance. Toutes les valeurs de l'énumération du protocole sont retrouvées par les tests (44 traces valides, 275/349/61, 468 sur 685, 8 plateaux et aucun creux strict pour E\_conf).

**Un fait sur la coupe.** La règle du protocole choisit la première instance d'exploration à 1 geste qui a deux réparations optimales à deux positions différentes. Sur cette instance (`00687ea6…:r1`, positions 3 et 2), changer les deux gestes ensemble donne aussi une trace valide : P vaut 0, 1, 1 et 1 aux quatre coins. La surface n'a donc pas de col, seulement deux bords de valeur minimale, alors que le protocole s'attendait à voir « les deux vallées et le col ». C'est cohérent avec A1 : sur ce banc, deux réparations optimales sont souvent compatibles, et le col du mélange est rare. Je n'ai pas ajouté de seconde coupe choisie après coup.

## Écarts au protocole et trous trouvés

1. **Les trois énergies d'A3 n'avaient pas tourné dans la passe de confirmation** (run.py n'appelait pas energies.py). Elles sont déterministes et ne dépendent d'aucun réglage : je les ai lancées sur les mêmes 463 traces (passe `energies`), sans rien changer d'autre. Réglé, daté au journal.
2. **Une borne d'intervalle de 3,5 × 10⁻¹⁷ (bruit de calcul) se lisait « confirmée »** pour G4 avec le bootstrap par spec. La lecture traite maintenant une borne à moins de 10⁻¹² de zéro comme n'excluant pas zéro. Trouvé et corrigé avant toute lecture des chiffres de tête. Réglé, test et version fausse ajoutés.
3. **Le garde-fou d'A1 s'est déclenché** (groupes de 19 et 9) : appliqué tel qu'écrit, avec la régression logistique. Ce n'est pas un écart, mais le chiffre de tête devient une pente, moins parlante que la différence prévue.
4. **Trois lectures que le protocole ne fixait pas**, réversibles d'un mot : une part dont l'intervalle est sous zéro se lirait « la correction nuit » (le cas ne s'est pas produit) ; le meilleur échantillonneur est choisi sur chaque tirage ; U0 contre U2 est lu sur les 463 traces, avec le détail par d\_opt à côté.

5. **Relecture indépendante (Codex, gpt-6-astra, sans voir mon verdict).** Elle a recalculé tous les chiffres depuis les CSV et retrouvé le JSON, avec des lectures identiques entre machines et specs. Elle a relevé 3 erreurs (β bas veut dire température haute, pas basse ; le coût par trace est 42, 66 ou 90 FEU ; log|Sat| va de 11 à 50, pas de 30 à 45) et 6 lectures trop fortes (G2 et G3 non tranchés plutôt que « sans effet » ; parts de F4 non additives ; G5 moins optimal que G0 ; rivale B ambiguë ; intervalle de G6 conditionnel ; portée de « plus de 16 »). Toutes sont corrigées dans ce texte. Elle a aussi trouvé que E\_conf répare déjà 451 traces sur 463 sans apprentissage.

Encore ouvert : ta relecture de la carte (tâche 8).

## Verdict

**Oui, on est sur la bonne voie pour le socle, et c'est seulement le socle.** La question qui fait l'intérêt du projet n'a pas encore commencé à être testée.

Pourquoi oui :

1. Les théorèmes du jalon −1 tiennent sur le vrai banc, sans aucune exception sur 463 traces. Le banc de mesure est juste, et chaque jalon suivant aura un plafond exact contre lequel se comparer, trace par trace.
2. F4 n'était pas une limite de l'idée « descendre une énergie » : c'était surtout la construction du Rock 5 (départ au hasard, rayon 3). Avec les cinq choix corrigés, la même descente passe de 18 % à 87 % de réussite à 3 gestes. L'idée centrale du projet n'est donc pas condamnée par F4.
3. Les deux autres hypothèses testables sans apprentissage vont dans le sens prévu : l'échantillonnage aveugle coûte plus de 16 fois plus que l'arrondi (H2), et une énergie qui juge juste peut piéger la descente (H6). Cela justifie de mesurer au jalon 2 la capacité à descendre, pas seulement la détection.

Les réserves :

1. **La méthode du jalon 0 n'est pas neuve.** COFFEE publie déjà la réparation exacte la plus courte et la comparaison des règles μ et P ; nous la remesurons et la confirmons. Ce qui est propre au projet, c'est le diagnostic de F4. L'apport visé (une énergie apprise qui lit une règle jamais vue, certifiée par le juge exact) n'a encore aucun début de preuve : c'est la porte du jalon 1 (le verdict doit basculer quand seul le délai change) qui le dira.
2. **Le « mélange des réparations » ne doit plus porter le récit.** C'était l'hypothèse A de H1 et un résultat de théorie (prop. 8.4). Il reste vrai en théorie, et on le voit vraiment sur 2 traces, mais il ne se voit presque pas ailleurs, et aucun des deux tests ne le retient.
3. **Le banc est facile quand l'automate est donné.** L'arrondi exact répare tout en 3 ms ; une énergie écrite à la main, sans aucun paramètre appris, fait presque aussi bien en descente gloutonne (E\_conf : 97,4 % ; juge doux à β = 6 : 100 %, toujours au plus court). C'est le risque 1 du plan (« banc trop facile »), et il est réel. Pour que le jalon 2 dise quelque chose, l'énergie apprise devra être comparée à ce contrôle écrit à la main, sur des règles, des délais et des machines jamais vus, en mesurant ensemble la réussite, la réparation la plus courte et le coût (G5 montre qu'une seule de ces mesures peut tromper).
4. **H2 n'est confirmée que contre des échantillonneurs aveugles à la règle**, et « plus de 16 » est une borne sur les budgets testés, pas un coût mesuré.

La relecture indépendante (Codex, sans voir ce verdict) arrive à la même conclusion : oui pour passer au jalon 1, aucune validation acquise pour le jalon 2, et le banc trop facile comme risque principal.

**Ce que je recommande pour la suite.** Relire la carte (la dernière tâche ouverte du jalon 0). Puis écrire le protocole du jalon 1, en commençant par sa première question (le corpus v3 non commité), et en y fixant dès maintenant le contrôle « énergie écrite à la main » comme rivale de chaque mesure de réparation du jalon 2.

## Fichiers

- Code : `src/constrained_trace_ebm/exact/analysis.py`, `carte.py`, passes `energies` et `u_causes` de `run.py`.
- Tests (chacun prouvé dans les deux sens) : T15 dans `tests/exact/test_run.py`, T16 dans `tests/exact/test_analysis.py`, la carte dans `tests/exact/test_carte.py`.
- Résultats : `results/jalon0/confirmation/` (`analysis.json`, `instances.csv`, `energies.csv`, `u_causes.csv`), même chose pour le pilote ; journal `docs/jalon0/JOURNAL.md`.
