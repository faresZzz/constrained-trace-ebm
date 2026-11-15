# CTE, jalon 0 : protocole et plan d'implémentation

15 novembre 2026 · Captain. Copie du Claude Doc https://claude.ai/artifact/U55K2gUcYBJNSDEQiJYzvk (le doc fait foi s'il a été modifié depuis ; il contient le schéma de l'ordre des étapes). Écrit par le fil C, clos le 15/11 au soir.

## En bref

Ce protocole fixe tout ce qu'il faut pour coder le jalon 0 : les instances, les bras, les mesures, les graines, l'ordre, les analyses, les tests écrits avant le code et la carte d'énergie. Le jalon 0 se fait sans apprentissage, sur le Mac, en une à quatre heures de calcul (estimation non mesurée ; le pilote la mesure).

- **Ce qu'il tranche.** Trois hypothèses du plan : H1 (d'où vient l'échec de la descente du Rock 5), H2 (combien coûte l'échantillonnage face au solveur qui lit le gradient), H6 (une énergie qui juge juste peut-elle avoir des creux où la descente se bloque).
- **Ce qui est déjà su.** Le fil B a mesuré l'essentiel sur 90 traces de la partie « dev » : l'arrondi par la règle μ répare 90/90 au nombre minimal de gestes, la descente du Rock 5 27/18/6 sur 30 à 1, 2 et 3 gestes. Ces 90 traces deviennent l'exploration ; la confirmation se fait sur les autres traces de dev, jamais sur `test_structural`.
- **Ce qui est prédit d'avance.** Chaque affirmation a une comparaison principale, sa rivale et un sens attendu. Les seuls seuils viennent des théorèmes du jalon −1 : là, un écart veut dire un défaut de code ou de preuve, et tout s'arrête.
- **Ce qui sort.** Un tableau par hypothèse, la cause de F4 écrite, et la carte exacte de l'énergie d'une machine jouet (729 traces, page interactive).

**Les deux chiffres.** 31 trouvés : 18 reçus des fils A et B et du plan, plus 13 relevés par une relecture indépendante de ce protocole. 29 réglés ou corrigés ici : par une règle du projet, un précédent ou la norme du domaine, dont tes 3 choix (adoptés par défaut, réversibles) et les six papiers vus par résumé (lus). 0 encore ouvert dans ce protocole ; 2 points sont transmis hors du jalon 0, chacun avec sa raison (C8-bord, corpus v3 ; section « Décisions techniques »).

Rien n'est codé avant ton feu vert sur ce protocole. Le dépôt `constrained-trace-ebm` n'a pas été modifié par ce fil.

## Les 3 choix, adoptés par défaut

Trois vrais choix restaient. Sur ta consigne du 15/11 (« ne laisse pas de points ouverts »), chaque recommandation est adoptée par défaut. Rien n'a encore tourné : tu peux en renverser une d'un mot, sans perte. Pour la 3, le défaut est le plus prudent (en journée), parce qu'un calcul de nuit demande ton accord explicite (règle 4 du projet).

1. **Sur quelles traces confirmer ?** Le fil B a déjà regardé 90 traces de dev. Les réutiliser pour confirmer, c'est juger sur ce qu'on a déjà vu. **Adopté :** ces 90 traces servent d'exploration et de pilote ; la confirmation se fait sur les autres traces de dev, en retirant aussi les cellules (spec, palier) dont une trace est parmi les 90 (463 traces : 158, 156 et 149 à d\_opt = 1, 2, 3, comptées dans ce fil). Une réserve : dev ne compte que 32 machines, et l'exploration en touche 31, donc aucune machine n'est neuve pour la confirmation. Ce n'est pas grave au jalon 0, où rien n'est appris ni réglé sur l'exploration. `test_structural` reste fermé jusqu'à la fin du projet, comme le veut P6. Autre choix possible : ouvrir `test_structural` dès maintenant, ce qui l'userait pour les jalons suivants.
2. **Où vit le nouveau code ?** **Adopté :** un sous-paquet `constrained_trace_ebm/exact/` dans le dépôt existant, sur une branche locale `jalon-0`, avec des commits locaux seulement (rien sur GitHub). Les 6 fichiers non commités du corpus v3 ne sont ni touchés ni commités : chaque commit n'ajoute que les nouveaux fichiers, après le validateur de publication. Autre choix : un dépôt neuf, comme pour SLD ; je ne le recommande pas, car le jalon 0 réutilise `soft.py`, `oracle.py`, `search.py`, `optim.py` et le registre.
3. **Le calcul long peut-il tourner la nuit ?** La mesure de confirmation prend une à quatre heures (estimation non mesurée ; le pilote la mesure) sur le Mac, en tâche de fond qui reprend où elle s'est arrêtée. **Adopté :** en journée, annoncée avant, après le pilote ; de nuit seulement si tu le dis.

## Ce que le jalon 0 tranche

Quatre affirmations, chacune avec un seul chiffre de tête, un sens prédit et la rivale lue à côté. La première est une porte : ses prédictions sont des théorèmes du jalon −1, donc un écart signale un défaut, pas un résultat.

| Affirmation | Chiffre de tête | Prédit d'avance | Rivale lue à côté |
| --- | --- | --- | --- |
| A0 · Le socle (porte) | Part des traces réparées par l'arrondi règle μ, et part à d\_opt exactement, par d\_opt | 100 % valides (th. 4.4 i) ; 100 % à d\_opt pour le compteur r = d\_opt (th. 4.3 iii) et pour R1\*, la règle μ avec β\_i = log\|Sat\_i\| + 1 (th. 4.4 ii). R1 à β = 6 est sous ce seuil partout : son optimalité est mesurée, pas une porte ; descente gloutonne sur d\_opt sans aucun creux (th. 5.3) | Aucune : un seul échec arrête tout (règles d'arrêt). Lu à côté : gestes en trop de la règle P (prop. 4.5, prédit > 0 sur une majorité) |
| A1 · La cause de F4 (H1) | Descente du Rock 5 telle que gelée, d\_opt = 2 et 3 : taux d'échec quand il existe au moins deux réparations optimales, moins le taux quand il n'y en a qu'une, différence stratifiée par d\_opt | Positive (les réparations se mélangent et la descente s'arrête sur un col, prop. 8.4) | « La construction » : différence nulle, et un seul des 5 choix de construction corrigé suffit à remonter la réussite à d\_opt = 3. Lu à côté : réussite de chaque bras corrigé ; arrêts de la descente simultanée, départ centré contre perturbé |
| A2 · Le prix de l'échantillonnage (H2) | d\_opt = 3 : réussite de l'arrondi μ moins celle du meilleur échantillonneur au même calcul (3T unités) | Positive ; et le meilleur échantillonneur reste sous l'arrondi même avec 16 fois plus de calcul (rapport de coût > 16, au-delà du « dix fois » de la thèse §5) | « Bien réglé, il fait jeu égal » : avec 16 fois le calcul, l'échantillonneur rejoint l'arrondi. Lu à côté : même tableau à d\_opt = 1 et 2, où l'écart doit être plus petit |
| A3 · Juger juste ne suffit pas (H6) | Part des descentes gloutonnes qui s'arrêtent sur une trace invalide, énergie naïve E\_conf contre distance de réparation d\_opt | E\_conf > 0 ; d\_opt = 0 (théorème) | « Toute énergie juste se descend » : E\_conf = 0 aussi. Lu à côté : le juge doux E\_β à cinq températures (0 prédit seulement quand β > log\|Sat\|, cor. 5.4 ; aux autres, mesure sans prédiction) |

**La cause de F4 s'écrit ainsi.** À d\_opt = 3, l'écart à combler est la réussite de R4 (100 % par le théorème 4.3, même rayon 3) moins celle de G0. Chaque choix k a sa part : réussite de Gk moins réussite de G0, divisée par cet écart, avec son intervalle. Un choix est « une cause » si l'intervalle de sa part exclut zéro. Le mélange des réparations est « une cause » si, sur G6 (tous les choix corrigés), l'échec reste plus fréquent avec plusieurs réparations optimales qu'avec une seule, intervalle au-dessus de zéro, et si la descente simultanée s'arrête plus souvent sur un col depuis le départ centré (U0) que depuis le départ perturbé (U2), sur les mêmes traces. La phrase de la cause liste les causes retenues avec leurs parts ; elle est écrite par ces règles, fixées avant la mesure, sans autre seuil.

**Un garde-fou sur A1.** Si, à un d\_opt donné, l'un des deux groupes (une seule réparation optimale, plusieurs) compte moins de 20 traces, ce d\_opt sort du chiffre de tête et il est rapporté à part. Si aucun d\_opt ne reste, le chiffre de tête devient la pente d'une régression logistique de l'échec sur log N\_opt, avec d\_opt en effet fixe. Cette règle est fixée avant de voir les données. Le chiffre de tête d'A1 compare des traces différentes : il est observationnel, et la structure de la machine (log|Sat|, longueur) peut le fausser. Les deux tests qui interviennent sur une même trace sont les bras G1 à G6 et la comparaison U0 contre U2 ; ce sont eux qui écrivent la cause.

## Instances, graines, effectifs

Toutes les mesures se font sur la partie « dev » du corpus v2 figé, découpée en exploration et confirmation ; `test_structural` n'est jamais chargé (un test le vérifie).

| Jeu | Contenu | Sert à |
| --- | --- | --- |
| Registre dev | `build_repair_registry` appelé sur dev (pas le défaut `test_structural`) : 242, 239 et 231 traces à d\_opt = 1, 2, 3 | Source unique |
| Exploration | Les 90 traces du fil B (30 par d\_opt, graine 20261115), identifiées par leur `champ inst` dans `fil_b/essai_solveurs.json` | Pilote chronométré, réglages autorisés, balayages |
| Confirmation | Le reste du registre dev, moins toute cellule (spec, palier) dont une trace est dans l'exploration | Les quatre chiffres de tête, une seule passe |

**Pourquoi retirer des cellules entières.** Le registre construit ses traces en chaîne dans chaque cellule : la trace à 3 gestes part d'un voisinage de celle à 2, qui part de celle à 1, sur la même machine. Garder la chaîne d'une trace déjà vue ferait juger sur une trace voisine d'une trace déjà vue. Les 90 traces touchent 84 cellules, ce qui laisse 463 traces de confirmation (script fil\_c/effectifs.py).

**Les traces ne sont pas indépendantes.** Dev ne compte que 32 machines (96 specs, 242 cellules) : une même machine porte en moyenne une quinzaine de traces de confirmation, et dans un d\_opt donné chaque cellule n'en donne qu'une. L'unité de rééchantillonnage est donc la machine (fsm\_hash), pas la cellule ni la trace (section Analyses).

**Graines.** Graine maître 20261115 (celle des fils A et B). Chaque tirage aléatoire prend sa graine d'un hachage SHA-256 de (graine maître, bras, `instance_id`, numéro de répétition), pour que rejouer un seul cas redonne le même résultat. Bras déterministes : R1 à R4, R1\*, G1, G6, U0. Bras aléatoires : G0 et G2 à G5 (départ tiré au hasard), U1, U2, S1, S2. Les bras déterministes tournent une fois, et un test vérifie qu'ils rendent la même trace deux fois de suite. Les bras aléatoires tournent 3 fois (répétitions 0, 1, 2), et l'on rapporte la moyenne par trace.

**Effectifs.** 463 traces de confirmation : 158, 156 et 149 à d\_opt = 1, 2, 3 (comptées dans ce fil ; l'empreinte des ids est figée au journal à la tâche 3). Avec 150 traces indépendantes, un taux d'échec de 50 % aurait un intervalle à 95 % d'environ ± 8 points ; avec 32 machines comme grappes, il sera plus large, peut-être du double. C'est un ordre de grandeur, pas un calcul de puissance : le régime P6 n'a pas de seuil à atteindre.

## Les bras : solveurs et énergies

Dix-sept bras de réparation et trois énergies, tous notés par le juge exact L1 à la sortie. Une sortie invalide est une abstention : la sûreté est de 100 % par construction, et l'on rapporte aussi ce que le solveur a rendu avant le juge.

**Unité de calcul (FEU).** Un passage avant de `soft.py` vaut 1, un passage arrière 2, une évaluation d'une trace dure 1 : la convention du Rock 5 et du fil B. Chaque bras compte ses FEU lui-même, et un test vérifie le compte sur un cas connu.

| # | Bras | Ce qu'il fait | Calcul | Sert à |
| --- | --- | --- | --- | --- |
| R1 | Arrondi, règle μ | Trace floue centrée sur a⁰ (logit β = 6 sur le geste de départ, 0 ailleurs) ; positions de gauche à droite ; à chaque ronde, x\* = argmax q\_t(x) · P(Sat \| a\_t = x). R1\* : la même chose avec β\_i = log\|Sat\_i\| + 1 propre à chaque trace (seuil du th. 4.4 ii) | 3 par ronde, 3T en tout | A0, A2 |
| R2 | Arrondi, règle P | Même chose avec x\* = argmax P(Sat \| a\_t = x) | 3T | A0 (gestes en trop) |
| R3 | Arrondi, compteur r = d\_opt | Règle P sur l'automate avec compteur (th. 4.3), départ uniforme | 3T × (r + 2) : l'automate à compteur est r + 2 fois plus grand, chaque passage compte d'autant | A0 |
| R4 | Arrondi, compteur r = 3 | Le rayon du Rock 5, à règles égales | 15T (r = 3) | A1 (référence) |
| G0 | Descente du Rock 5, gelée | `optim.gradient_repair` tel quel | 300 | A1 |
| G1 à G5 | Rock 5 avec un seul choix corrigé | G1 départ = a⁰ au lieu d'un tirage ; G2 chaque itéré arrondi et vérifié, on garde le premier valide ; G3 température décroissante de 1 à 0,1 au lieu de 0,5 fixe ; G4 état d'Adam remis à zéro après chaque projection ; G5 rayon 4 au lieu de 3 | 300 (G2 : + 1 par itéré vérifié, compté) | A1 |
| G6 | Rock 5, les 5 corrigés | G1 à G5 ensemble | idem | A1 |
| U0 | Descente simultanée, départ centré | q ← μ pour toutes les positions à la fois (th. 8.2), depuis la trace floue de R1, puis argmax | 3 par itération, au plus 200 | A1 (le col) |
| U1, U2 | Descente simultanée, départ perturbé | Comme U0, logits de départ + bruit gaussien d'écart type 0,1 (U1) ou 1 (U2), 3 répétitions | idem | A1, conjecture C8-bord |
| S1 | Tirage au hasard | `optim.random_repair` (tirages selon le prior du Rock 5, \_draw\_from\_prior : un nombre de gestes uniforme de 1 à 3, puis autant de positions et de gestes au hasard ; meilleur selon L2) | m × 3T, m = 1, 4, 16 | A2 |
| S2 | CEM du dépôt | Le CEM de `arms.py` (30 candidats par itération, 6 gardés), nombre d'itérations = budget / 30, au moins 1. La boucle de arms.py est privée et son budget fixé : elle est recopiée dans samplers.py avec les itérations en paramètre, et arms.py n'est pas touché | m × 3T | A2 |

**Les trois énergies exactes (A3).** E\_conf et d\_opt valent zéro exactement sur les traces valides. E\_β y est seulement plus basse (négative ou nulle), et peut encore descendre d'une trace valide à une autre : toute descente s'arrête donc à la première trace valide.

- **E\_conf, l'énergie naïve.** Le nombre de gestes refusés, dans l'esprit de la recherche locale « min-conflicts ». On parcourt la trace avec l'état de la machine et celui du moniteur produit (`monitors.py`). Un geste est refusé si la transition de la machine n'est pas définie, ou si le moniteur passe à REJECT. Un geste refusé compte 1 et il est sauté : les deux états restent ce qu'ils étaient. Une trace sans geste refusé est valide (convention « en attente = accepté »), donc E\_conf = 0 si et seulement si la trace est valide. Ce calcul ne passe pas par `oracle.py`, qui s'arrête à la première faute.
- **d\_opt, la distance de réparation.** Calculée par la récurrence minimum-et-addition (§ 5 du jalon −1), vérifiée contre `search.min_hamming_repair`.
- **E\_β, le juge doux.** −log Σ sur Sat de e^(−β d(a, a′)), pour β = 0,5 ; 1 ; 2 ; 6, et β\_i = log|Sat\_i| + 1 propre à chaque trace (la condition du corollaire 5.4). Sa table des voisins se calcule en un passage avant et un passage arrière somme-produit, avec un poids e^(−β) par geste changé.

**Ce qui est écarté, avec sa raison.** Les solveurs de stable-worldmodel (0/90 et 7/90 au fil B, par construction de leur code) ; un réglage du PGD ; k2 comme second calcul de P (`soft.py` colle déjà à l'énumération à 1e-16, contrôle E0) ; Nevergrad.

## Les mesures définies exactement

Neuf mesures, chacune calculée trace par trace puis agrégée par d\_opt. a⁰ est la trace fautive de départ, â la trace rendue par le bras avant le juge.

| Mesure | Définition | Affirmation |
| --- | --- | --- |
| Réussite | 1 si `oracle.check(â)` est valide, 0 sinon (abstention). Pour un bras aléatoire, moyenne des 3 répétitions | A0, A1, A2 |
| Optimalité | 1 si â est valide et d(a⁰, â) = d\_opt(a⁰) | A0 |
| Gestes en trop | d(a⁰, â) − d\_opt(a⁰), sur les réussites | A0 (règle P) |
| Calcul | FEU dépensés par le bras sur cette trace (chiffre de tête d'A2), et secondes d'horloge sur le même Mac, rapportées à côté : une évaluation dure coûte environ 16 fois moins d'horloge qu'un passage de `soft.py` (fil B), donc un écart en FEU peut fondre en secondes, et le rapport le dit | A2 |
| N\_opt | Nombre de traces valides à distance exactement d\_opt de a⁰, par la récurrence (minimum, compte) ; log\|Sat\| par la récurrence somme-produit | A1 |
| Issue de la descente simultanée | Pour U0 à U2, trois issues : « réussie » si P > 1 − 10⁻⁹ ; « col » si l'arrêt (log P monte de moins de 10⁻¹² en une itération, ou 200 itérations) laisse P < 0,99 ; « lente » sinon. On note P final, l'itération d'arrêt et la validité de l'argmax final. Pour toute issue « col » ou « lente », on cherche la cause dans l'ordre donné par le jalon −1 (liste non démontrée complète) : départ symétrique (comme en 8.4), temps trop court, puis col dégénéré au bord ; la cause est notée trace par trace | A1 |
| Creux | Pour une énergie E : une trace invalide dont aucun voisin à un geste n'a une énergie strictement plus basse (creux strict si tous sont strictement plus hauts, plateau sinon) | A3 |
| Issue de la descente gloutonne | Depuis a⁰, on passe à chaque pas au voisin d'énergie la plus basse (égalités : la position la plus à gauche, puis le geste de plus petit indice). Trois issues : « valide » dès qu'une trace valide est atteinte (on s'y arrête) ; « creux » si aucun voisin n'est strictement plus bas ; « à court » après T pas. Le chiffre de tête d'A3 est la part des « creux » | A3 |
| Ronde de la première impasse | Pour R1 à R4 et R1\* : la première ronde où le geste choisi rend P nul depuis un état encore vivant (th. 6.4). Doit être absente partout au jalon 0 ; c'est l'outil du jalon 2 | A0 (contrôle) |

La table des voisins de d\_opt et de E\_β se calcule en un passage avant et un passage arrière (§ 3 et § 5 du jalon −1) ; celle de E\_conf par T × (n − 1) évaluations directes. Un test compare chaque table au calcul brut sur des machines jouets.

## Analyses

Une seule méthode pour tous les chiffres de tête : la différence observée, avec un intervalle à 95 % par bootstrap sur les machines, et la lecture fixée d'avance.

- **Intervalles.** 10 000 rééchantillonnages des 32 machines (`fsm_hash`) avec remise, graine 20261115 ; intervalle des percentiles 2,5 et 97,5. Chaque machine tirée apporte toutes ses traces. Les comparaisons entre bras sont appariées : la même machine tirée sert à tous les bras. Le même calcul par spec (96 grappes) est rapporté à côté.
- **Différence stratifiée (A1).** Dans chaque d\_opt, échec moyen du groupe « plusieurs réparations optimales » moins celui du groupe « une seule » ; on combine les d\_opt avec des poids proportionnels au nombre de traces. Garde-fou et repli décrits plus haut.
- **Comparaisons sur une même trace (A1).** U0 contre U2 et G0 contre Gk : différences appariées trace par trace, même bootstrap.
- **Rapport de coût (A2).** Pour chaque échantillonneur, on lit la réussite aux trois budgets m = 1, 4, 16. S'il n'atteint jamais la réussite de l'arrondi, le rapport est rapporté comme « plus de 16 », sans extrapolation. Le meilleur échantillonneur est choisi par d\_opt et par budget, ce qui avantage la rivale : un écart qui survit est donc prudent. Le même rapport en secondes est donné à côté, et si les deux se contredisent, le rapport le dit sans trancher.
- **Lecture.** Une prédiction de signe est « confirmée » si l'intervalle exclut zéro dans le sens prédit, « contredite » s'il l'exclut dans l'autre sens, « non tranchée » sinon. Pas de valeur p, pas de correction multiple : quatre chiffres de tête, tout le reste est descriptif et rapporté en entier.
- **Exploratoire, étiqueté comme tel.** Le balayage de β (1, 2, 4, 6, 12) et de l'ordre des positions (gauche à droite contre 3 ordres tirés au hasard) pour R1 sur l'exploration ; la fréquence des creux de E\_β à température haute ; les issues de U0 à U2 au regard de la conjecture C8-bord (jalon −1, fin du § 8 : après les résultats 8.6 à 8.9, il ne reste que les cols dégénérés au bord, le cas générique de U et la descente à pas fini). Rien de cela ne change un réglage de la confirmation.
- **Ce qui est rapporté quoi qu'il arrive.** Toutes les cases bras × d\_opt, y compris les bras qui échouent, avec effectifs, et la liste des traces où une porte A0 a échoué s'il y en a.

## Ordre, portes et règles d'arrêt

Les étapes se suivent sans saut, et chaque porte est fixée avant de commencer. Seule la porte A0 est un seuil, parce qu'elle vient de théorèmes.

Schéma (dessiné dans le Claude Doc), de haut en bas : tests écrits d'abord, tous rouges (porte avant : ton feu vert ; les choix 1 à 3 sont adoptés par défaut) ; modules un à un, leurs tests verts ; pilote sur les 90 traces d'exploration (porte : R1 90/90, R2 8/90 à d_opt, G0 27/18/6 retrouvés) ; carte d'énergie, relue par toi ; réglages et devis gelés au journal ; confirmation, bras R puis énergies puis G et U puis S (porte : A0 à 100 %, sinon tout s'arrête) ; analyse et cause de F4 écrite (porte du jalon 0 : 100 % avec le juge exact, cause de F4 écrite).

Dans la confirmation, l'ordre est fixé : les arrondis R1 à R4 d'abord (la porte A0), puis les trois énergies (A3), puis la descente du Rock 5 et ses variantes avec la descente simultanée (A1), enfin les échantillonneurs (A2).

**Règles d'arrêt, écrites avant.**

- **Un théorème démenti.** Une trace où R1 rend une trace invalide, où R3 ou R1\* ne rend pas d\_opt, ou où la descente gloutonne sur d\_opt s'arrête sur un creux : on arrête tout, on garde la trace, on cherche le défaut dans le code puis dans la preuve. Rien d'autre ne tourne avant la correction, notée au journal.
- **Le pilote ne retrouve pas le fil B.** Un écart sur R1, R2 ou G0 : on cherche la différence de montage avant la confirmation. Pour G0, le pilote reprend le tirage du fil B (random.Random(k), k = rang de la trace dans la liste du fil B) ; les graines dérivées par SHA-256 ne servent qu'à la confirmation.
- **Le devis dépasse.** Si le pilote annonce plus de 8 h pour la confirmation, la question te revient avant de lancer. L'ordre de sacrifice : répétitions de S1 et S2 de 3 à 1, puis le budget m = 16, puis U1. On ne sacrifie jamais A0, G0 à G6, ni le budget m = 1.
- **Une porte ne s'ouvre pas.** On s'arrête et on écrit ce qu'on a trouvé (règle du plan).
- **Un réglage change après le gel.** Interdit dans la confirmation. S'il faut corriger un défaut, la correction et sa raison sont datées au journal, et la passe entière est rejouée.

La sortie du jalon 0 est le rapport : les quatre chiffres de tête, toutes les cases, la cause de F4 et la carte. Le protocole des jalons 1 et 2 s'écrit après sa lecture (décision P6).

## La carte d'énergie : machine jouet et animation

La démonstration du jalon 0 est une page interactive locale qui montre l'énergie exacte de toutes les traces d'une machine jouet, plus une coupe exacte sur une vraie instance. Aucun réseau, aucune valeur dessinée à la main.

**La machine jouet (spécifiée et vérifiée par énumération dans ce fil).** Trois gestes : req, ack, tick ; traces de 6 gestes, donc 729 traces. Deux états : repos et occupé. Au repos, req mène à occupé, tick reste, ack est illégal. Occupé, ack ramène au repos, tick reste, req est illégal. Règle : un req doit recevoir son ack dans les 2 gestes qui suivent ; une attente en cours à la fin est acceptée (convention du dépôt). Script : `fil_c/machine_jouet.py`.

| Ce que l'énumération donne | Valeur |
| --- | --- |
| Traces valides | 44 sur 729 (log\|Sat\| = 3,78) |
| Traces à d\_opt = 1, 2, 3 | 275, 349, 61 |
| Traces invalides avec au moins deux réparations optimales | 468 sur 685 |
| Creux de E\_β (β de 0,25 à 6), puis de E\_conf | Aucun pour E\_β ; pour E\_conf, aucun creux strict mais 8 plateaux |

Sur la machine jouet, le juge doux n'a aucun creux et l'énergie naïve a 8 plateaux : 8 traces invalides où aucun geste changé ne fait baisser E\_conf. La carte montre donc déjà la différence que teste A3. Le creux démontré (prop. 5.5, Sat = {100, 010, 001}, β < log 2) est montré à part, sur un cube de 8 traces.

**Les vues de la page.**

1. **La carte entière.** Une grille 27 × 27 : les lignes rangent les 3 premiers gestes, les colonnes les 3 derniers, chacun dans l'ordre d'un code de Gray en base 3, pour que deux cases voisines diffèrent d'un seul geste. La couleur est l'énergie ; les traces valides sont à zéro. Un menu choisit l'énergie (E\_conf, d\_opt, E\_β) et un curseur règle β de 0,1 à 10 sur une échelle logarithmique. Un clic sur une case trace le chemin de l'arrondi R1 et celui de la descente gloutonne. La légende dit qu'une case a 12 voisins à un geste, dont 4 seulement la touchent sur la grille.
2. **Le cube du creux.** Les 8 traces de la proposition 5.5, avec E\_β à β = 0,5 (creux) et β = 2 (pas de creux).
3. **La coupe.** Sur la première instance d'exploration (ordre des `instance_id`) à d\_opt = 1 qui a deux réparations optimales à deux positions différentes t₁ et t₂ : on mélange en t₁ le geste fautif et le geste réparé (poids u₁), de même en t₂ (poids u₂), les autres positions restant fixées sur a⁰, et l'on trace −log P sur le carré. P y est exactement bilinéaire en (u₁, u₂) (prop. 1.6) : on voit les deux vallées et le col entre elles. Si aucune instance à d\_opt = 1 ne convient, on prend la première à d\_opt = 2, et la page le dit.

**Fabrication.** Un script calcule tout en JSON, une page HTML seule le dessine (Plotly, version fixée). Sortie dans `results/jalon0/carte/`, ajouté au .gitignore à la tâche 0 (aujourd'hui, results/ n'ignore que des fichiers nommés). La vidéo courte reste pour le jalon 3 (décision P7).

## Plan d'implémentation

Le code applique les démonstrations du jalon −1 et ce protocole, rien de plus : chaque module a ses tests écrits avant lui, tirés d'un théorème ou d'une mesure déjà faite. Pas de nouvelle dépendance Python ; le venv du dépôt sert tel quel.

### Arborescence

```
constrained-trace-ebm/                 dépôt existant, branche locale jalon-0
  src/constrained_trace_ebm/exact/
    __init__.py
    registry.py        registre dev, exploration (90 ids du fil B), cellules retirées, confirmation
    dp.py              avant/arrière somme-produit, minimum-addition, (minimum, compte) ; automate à compteur
    rounding.py        R1 à R4, compte des FEU, ronde de la première impasse
    energies.py        E_conf, d_opt, E_β, tables des voisins, descente gloutonne, creux
    rock5_variants.py  G0 à G6 : copie de gradient_repair avec 5 interrupteurs (optim.py reste gelé)
    simultaneous.py    U0 à U2
    samplers.py        S1 et S2 au budget m × 3T
    run.py             une passe bras × traces, éclats par trace avec reprise, un CSV par bras
    analysis.py        bootstrap par machines, chiffres de tête, tableaux
    carte.py           machine jouet, cube, coupe, JSON + page HTML
  tests/exact/         un fichier de test par module, plus bruteforce.py (énumération, repris de verif_theorie.py)
  docs/jalon0/JOURNAL.md  réglages gelés, effectifs, empreintes, écarts au protocole datés
  results/jalon0/      CSV agrégés commités ; shards/ et carte/ ignorés
```

### Les tests, écrits avant chaque module

| Test | Ce qu'il vérifie | Source |
| --- | --- | --- |
| T1 | P par `dp.py` = `soft.log_satisfaction` = énumération, sur les machines jouets et 3 specs du dépôt | Prop. 1.5, contrôle E0 |
| T2 | Table P(Sat \| a\_t = x) = énumération ; gradient de −log P en z = q − μ | Th. 3.2 |
| T3 | L'automate à compteur accepte exactement les traces valides à distance au plus r | Th. 4.3 (i) |
| T4 | R1 toujours valide ; R2 valide et P ne baisse jamais ; R3 à d\_opt ; R1\* à d\_opt ; contre-exemple 001/110/111 : R2 finit à 2, R1 à 1 | Th. 4.2, 4.3, 4.4, prop. 4.5 |
| T5 | Table d\_opt et N\_opt = énumération ; d\_opt = distance de `min_hamming_repair` sur 20 traces du registre | § 5 |
| T6 | β·d\_opt − log\|Sat\| ≤ E\_β ≤ β·d\_opt ; table des voisins de E\_β = énumération | Cor. 2.3 |
| T7 | Descente gloutonne sur d\_opt : exactement d\_opt pas ; cube 100/010/001 : creux à β = 0,5, aucun à β = 2 | Th. 5.3, prop. 5.5 |
| T8 | E\_conf = 0 si et seulement si `oracle.check` est valide, sur toutes les traces des 3 specs de E0 (10 368 traces) ; sur la machine jouet, 8 plateaux et aucun creux strict | Définition |
| T9 | U fait monter log P d'au moins Σ KL ; exemple des deux portes : col atteint en un pas | Th. 8.2, prop. 8.4 |
| T10 | R1 coûte exactement 3T FEU ; S1 et S2 ne dépassent jamais leur budget | Convention FEU |
| T11 | G0 rend exactement la sortie de `optim.gradient_repair` (même objet random.Random passé aux deux) sur 10 traces d'exploration ; G1 et G6 rendent la même trace deux fois | Non-régression |
| T12 | Registre : 242/239/231 ; les 90 ids sont dans dev ; confirmation sans cellule commune ; `test_structural` jamais lu (l'appel lève une erreur) | P6, fil B |
| T13 | Bras déterministes : même trace deux fois ; graines dérivées reproductibles | Graines |
| T14 | Chaque sortie passe par `oracle.check` (compteur d'appels) | P5 |

### L'ordre des tâches

1. **Tâche 0.** Branche locale `jalon-0` ; lignes du `.gitignore` ; validateur de publication lancé et son état noté au journal. Les 6 fichiers du corpus v3 restent non commités et intacts.
2. **Tests d'abord.** `tests/exact/` en entier, avec `bruteforce.py` ; ils échouent tous (rien n'est écrit).
3. **Registre** (T12), puis effectifs et empreinte SHA-256 des ids de confirmation gelés au journal.
4. **`dp.py`** (T1 à T3, T5, T6).
5. **`rounding.py`** (T4, T10, T13) ; **`energies.py`** (T7, T8).
6. **`rock5_variants.py`** (T11) ; **`simultaneous.py`** (T9) ; **`samplers.py`** (T10).
7. **`run.py`** (T14) et **pilote sur l'exploration** : tous les bras, chronométrés. Contrôle : on retrouve les chiffres du fil B (R1 90/90 et 90/90 à d\_opt ; R2 8/90 à d\_opt ; G0 27/18/6). Devis de temps refait et gelé au journal.
8. **`carte.py`** et la page ; relecture par Captain.
9. **`analysis.py`**, testé sur les sorties du pilote.
10. **Suite de tests complète une fois** (25 min), validateur, commit local.
11. **Passe de confirmation** en tâche de fond (une à quatre heures selon le devis du pilote, annoncée ; de nuit seulement si tu dis oui à la question 3), puis analyse et rapport du jalon 0.

**Qui fait quoi.** Le fil garde les choix et la relecture de chaque diff. Les tâches 3 à 9 sont écrites par un seul sous-agent à la fois (Sonnet, ou Codex gpt-6.1-terra pour appliquer un plan décidé, selon `~/.claude/codex-delegation.md`), chacun avec le module, ses tests et ce protocole. On ne lance que les tests du module touché ; la suite complète une seule fois, à la tâche 10.

### Commandes

```bash
cd ~/Documents/Projects/constrained-trace-ebm && git switch -c jalon-0
```

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q tests/exact
```

```bash
python3 /Users/captain/Documents/Projects/_publication/validate_publication.py ~/Documents/Projects/constrained-trace-ebm
```

## Décisions techniques et points ouverts

31 points trouvés : 18 reçus, dont 12 réglés ici sans te demander, et 13 relevés par la relecture indépendante, tous corrigés. Les 6 restants sont traités le 15/11 au soir : 3 choix adoptés par défaut, six papiers lus, 2 points transmis hors du jalon 0 avec leur raison. 0 encore ouvert dans ce protocole. « Précédent » cite la décision d'origine ; une déduction de ce fil n'est pas une réponse de ta part, et tu peux renverser chacune.

| # | Point | Réglé ainsi | Par quoi |
| --- | --- | --- | --- |
| 1 | β et ordre de l'arrondi | β = 6, gauche à droite, gelés ; balayage seulement sur l'exploration | Précédent : fil B (90/90 à d\_opt) |
| 2 | Les 5 choix de construction du Rock 5 | Un bras par choix (G1 à G5), plus tous ensemble (G6) | Recommandation du fil B |
| 3 | Régler le PGD de stable-worldmodel | Non : solveurs écartés | Fil B (0/90, 7/90, causes lues dans leur code) |
| 4 | Second calcul de P par k2 | Non | Contrôle E0 du jalon −1 (écart 1e-16) |
| 5 | L'énergie naïve « fenêtres fautives » n'était pas définie | E\_conf = nombre de gestes refusés, chacun sauté | Norme du domaine (recherche locale min-conflicts) |
| 6 | N\_opt, creux, arrêt sur un col | Définis dans « Les mesures » | Jalon −1 (§ 5, § 8) |
| 7 | Unité de calcul des nouveaux bras | FEU du Rock 5 | Précédent : Rock 5, fil B |
| 8 | Le « dix fois » de H2 | Repère de la thèse lu sur le rapport de coût, pas une porte | Décision P6 |
| 9 | La machine jouet | Spécifiée et énumérée (section carte) | Plan, section visuels |
| 10 | Format de la carte au jalon 0 | Page HTML locale ; vidéo au jalon 3 | Décision P7 |
| 11 | Les mesures proposées par le fil A | Au jalon 0 : surcoût de la règle P, départ centré contre perturbé, creux à température haute. Reportées au jalon 2 (il faut une énergie apprise) : écart du gradient appris, taux d'impasse, erreur du débruiteur | Th. 6.4 et 7.3 |
| 12 | Traces en chaîne dans une cellule | Bootstrap par machines (32) ; cellules de l'exploration retirées de la confirmation | Construction du registre (`synthesis.py`) |

**Relecture indépendante (agent Claude, sur le fichier seul, confronté à la théorie, au rapport du fil B et au code).** 13 remarques, toutes corrigées dans ce document : aucun bras n'atteignait le seuil du théorème 4.4 ii (ajout de R1\*) ; E\_conf n'était pas codable (redéfinie sur le moniteur) ; la règle de la cause de F4 manquait de lecture (parts avec intervalles) ; effectifs faux (463 comptés) ; dépendance par machine (bootstrap sur 32 machines) ; A1 observationnel (test sur une même trace ajouté) ; FEU contre secondes (les deux rapportés) ; graine du pilote pour G0 ; devis sans source (fourchette, mesurée au pilote) ; zone grise de U (troisième issue) ; CEM privé dans `arms.py` (recopié) ; E\_β non nulle sur les traces valides (arrêt à la première valide) ; coupe sous-spécifiée (autres positions sur a⁰). La machine jouet et les numéros des théorèmes ont été recontrôlés et sont justes.

**Ce qui existe déjà : les six papiers lus le 15/11** (texte complet par un agent Claude, deux vérifiés par moi à la source). Deux recoupent de près le jalon 0. [COFFEE, Xu et al. 2026](https://arxiv.org/abs/2609.35924) publie déjà la réparation à distance minimale sous automate par passes minimum-addition puis somme-produit (annexe A.5, diagnostic H.2), et compare la règle pondérée « Full » à la règle « Feasible » qui ne garde que les gestes encore vivants (annexe H.4, tableau 14) : c'est notre règle μ contre la règle P. [FactorDLM, Su et Zhang 2026](https://arxiv.org/abs/2609.32900) mesure l'écart en variation totale entre un échantillonneur à plusieurs pas et la loi exacte (0,54 à 0,63 contre un plancher de 0,13 à 0,22, § 5.4 et annexe B). [Ctrl-G](https://arxiv.org/abs/2406.13892) et [Sun et Meel 2026](https://arxiv.org/abs/2609.40185) font la génération gauche-droite sous DFA ou NFA (exacte, puis approchée) ; les [Semantic Probabilistic Layers](https://arxiv.org/abs/2206.00426) sont un cousin de la semantic loss ; le [guidage primal-dual](https://arxiv.org/abs/2605.09749) est sans rapport. Conséquence : rien dans les bras R1 à R4 n'est nouveau, le jalon 0 est un socle et une remesure, et il est écrit ainsi. Aucun des six ne mesure une énergie apprise qui lit la règle (impasses ronde par ronde, bascule selon le délai) : l'apport visé reste celui des jalons 1 et 2, et COFFEE devient la référence à citer pour la réparation exacte.

**Ce que deviennent les 6 points encore ouverts à 18 h.**

- **Tes 3 choix** : adoptés par défaut (section « Les 3 choix »), réversibles d'un mot tant que rien n'a tourné.
- **Les six papiers vus par résumé** : lus en entier le 15/11 (paragraphe ci-dessus). Fermé.
- **Transmis au jalon 1 : le corpus v3 non commité.** Il ne sert pas au jalon 0, qui garde le corpus v2 figé. Le commiter modifie le dépôt, ce que ce fil n'a pas le droit de faire ; la question est la première du protocole du jalon 1.
- **Transmis au fil de théorie : la conjecture C8-bord.** C'est un énoncé de mathématiques ouvert (fin du § 8 du jalon −1), qu'aucune mesure ne peut démontrer. Le jalon 0 le met à l'épreuve sur le vrai banc (U0 à U2, avec la recherche de cause trace par trace) ; un blocage observé serait un contre-exemple candidat, rendu au fil de théorie.

**Corrections du jalon −1** : les deux corrections du plan trouvées au jalon −1 (règle P contre règle μ ; niveau de bruit de la diffusion = nombre de rondes) sont reportées dans le plan le 15/11 au soir (PLAN\_SCIENTIFIQUE.md et son Claude Doc, résultat 3 et tableau de la diffusion), avec les faits du fil B (stable-worldmodel écarté, constats mis à jour). Ce protocole les appliquait déjà.

**Sources.** Passation `cte-refonte.md` ; `PLAN_SCIENTIFIQUE.md` ; `jalon_m1/THEORIE_JALON_M1.md` ; `RAPPORT_FIL_B_2026-11-15.md` et `fil_b/essai_solveurs.json` ; dans le dépôt (lu, non modifié) : `synthesis.py` (registre), `oracle.py` (`check`, `find_all_violations`), `optim.py`, `arms.py`, `.gitignore`. Modèle de forme : le protocole SLD du 15/11.
