# CTE — Jalon 1 : théorie et protocole (lire la règle)

Nov 16, 2026 · @Captain

## En bref

Le jalon 1 doit montrer qu'un juge appris lit vraiment le délai d'une règle : sur une trace fixe, son verdict bascule exactement au délai où le juge exact bascule, y compris pour des délais jamais vus à l'entraînement.

- **Ce qu'on montre.** Une trace, un curseur sur le délai k : le verdict du modèle passe de « faux » à « juste » au même endroit que le juge exact.
- **La mesure principale.** Le taux de bascule au bon endroit, sur des machines et des délais jamais vus. La théorie (section suivante) fixe exactement le niveau des deux tricheurs possibles : 0 pour un modèle qui ignore la règle, 1 sur m pour un modèle qui ne regarde que le délai (m = nombre de points de bascule possibles).
- **La porte, reformulée (décision D2).** La porte écrite « T3-int nettement au-dessus de 0,5 » ne peut pas se construire telle quelle quand seul le délai change (démontré plus bas). La nouvelle porte dit la même chose et compare à un niveau démontré.
- **Le corpus.** Les 7 tests qui tombent viennent d'une règle du corpus v3 (paires « réponse tardive » au compte de réponses égal par paire) qui ne fabrique presque aucune paire. L'option E, déjà adoptée pour l'évaluation le 15/11, la remplace aussi à l'entraînement (décision D1).
- **Rien de payant, aucun calcul long** avant ta validation. Le budget GPU se demande après un pilote chronométré sur le Mac.

Constats de ce document : 4 trouvés, 0 ouverts : Captain a tranché les 4 questions le 16/11 (section « Décisions », D1 à D4). Relectures indépendantes faites (Codex et Fable) : 18 défauts trouvés, 0 ouverts ; D2-bis et D3-bis validées le 16/11.

## Le problème

Un bon score de détection ne prouve pas que le modèle lit la règle : en septembre, un classifieur qui ne voyait pas les règles atteignait déjà 0,9046 d'AUROC (0,6638 sur les fautes de délai, `cycle3-reframing.md`).

**Exemple.** Une machine, une règle « après une demande, répondre en au plus k pas », et une trace où la réponse arrive 6 pas après la demande. Avec k = 5 la trace est fausse, avec k = 6 elle est juste. La trace ne change pas : seul le mot « 5 » ou « 6 » dans la règle décide. Un modèle qui devine à partir de la trace seule rend le même verdict dans les deux cas, et se trompe une fois sur deux.

**Ce que le jalon 0 ajoute.** Quand on donne la machine compilée, une énergie écrite à la main répare 97 à 100 % des traces. L'intérêt d'apprendre n'est donc pas de faire mieux que le calcul exact sur ce terrain. C'est de montrer qu'une énergie apprise lit une règle donnée comme du texte, y compris une règle jamais vue, sans qu'on la compile. Ce document le dit franchement : sur ce banc, une règle écrite à la main fait tout ; ce qu'on mesure, c'est si un modèle générique la découvre seul.

**Ce que dit le code aujourd'hui (vérifié).** Le modèle actuel (658 433 paramètres) ne lit pas la règle comme des mots : chaque propriété devient un vecteur de nombres, le délai y entre comme k / 10 `(features.py:227 et 235)`. Le corpus v2 contient des délais de 4 à 10 (72, 79, 94, 89, 56, 81, 69 règles), sans aucun délai réservé à l'évaluation (`data/corpus_v2/manifest.json:890`).

## Théorie : le verdict est une marche en k

Quatre énoncés, chacun démontré ici. Ils fixent ce qu'on mesure et le niveau exact des tricheurs, avant tout code. La sémantique est celle du juge exact (`oracle.py:86-99`) : un déclencheur au pas i ouvre une obligation, la réponse doit tenir dans l'un des états i+1 à i+k, et une obligation encore ouverte à la fin de la trace est acceptée.

**Notations.** Une trace τ a ses états d'indice 0 à L. Pour chaque déclencheur au pas i, son retard ℓ(i) est le plus petit j ≥ 1 tel que la réponse tient dans l'état i+j (ℓ(i) = ∞ s'il n'y en a pas). On écrit S\_k les règles où seul le délai de RespondWithin vaut k, et W(τ) le verdict de tout le reste (transitions, Never et les autres propriétés de la règle), qui ne dépend pas de k. Le but Reach n'entre pas dans le verdict du juge (`oracle.py:152`) ; on suit ce choix. Les délais sont des entiers k ≥ 1.

**Énoncé 1 (le verdict bascule une seule fois).** Pour toute trace τ :

```latex
V(\tau, S_k) = W(\tau)\,\mathbf{1}\left[k \ge k^*(\tau)\right], \qquad k^*(\tau) = \max_i \, \min\big(\ell(i),\; L - i + 1\big)
```

(k\* = 0 s'il n'y a aucun déclencheur). *Démonstration.* L'obligation ouverte en i est violée au délai k si et seulement si aucune réponse ne tient dans les états i+1 à i+k et que l'état i+k existe, c'est-à-dire k < ℓ(i) et k ≤ L − i, soit k < min(ℓ(i), L − i + 1). Une réponse qui tient résout toutes les obligations ouvertes, donc les obligations se jugent indépendamment. La trace respecte RespondWithin si aucune n'est violée, c'est-à-dire si k ≥ min(ℓ(i), L − i + 1) pour tout i. ∎ Conséquence : allonger le délai ne rend jamais une trace fausse. Pour une trace où tout le reste est juste, le verdict en fonction de k est une marche, et k\* est l'endroit exact de la marche. C'est ce que la démonstration visible montre.

**Énoncé 2 (le double échange est impossible quand seul k change).** Pour k ≤ k', toute trace juste sous S\_k est juste sous S\_k' (énoncé 1). Il n'existe donc aucune trace juste sous S\_k et fausse sous S\_k'. Le test C1-int / T3-int demande deux traces x et y avec x juste sous A seulement et y juste sous B seulement : il ne peut pas se construire quand A et B ne diffèrent que par le délai. ∎ C'est pourquoi la porte a été reformulée (décision D2).

**Énoncé 3 (le niveau exact des tricheurs).** On évalue sur un registre de traces où tout le reste est juste et dont le point de bascule k\* prend m valeurs a, …, b avec la même fréquence, à chaque délai k de a − 1 à b. Un modèle « bascule au bon endroit » sur τ si son verdict vaut 1\[k ≥ k\*(τ)\] pour tous ces k.

- Un modèle qui ignore la règle donne le même verdict à tous les k, alors que le vrai verdict vaut 0 en a − 1 et 1 en b : il ne bascule jamais au bon endroit. **Niveau : 0.**
- Un modèle qui ne regarde que le délai donne un verdict v(k) commun à toutes les traces : il ne peut être juste que sur les traces d'un seul k\*. **Niveau : au plus 1/m.**
- Le juge exact : **1**.

Les deux tests par paires plus simples ne suffisent pas, et c'est voulu : sur « même trace, délais k\* − 1 et k\* », le modèle qui ignore la règle est à 1/2, mais celui qui préfère toujours le plus grand délai est à 1. Sur « même délai, deux traces », c'est l'inverse. Seule la bascule au bon endroit exige de comparer le délai à la trace. ∎

**Énoncé 4 (un délai appris comme un mot isolé ne se généralise pas).** Si chaque valeur de k a son propre vecteur appris et qu'une valeur k₀ n'apparaît jamais à l'entraînement, le gradient de la perte par rapport au vecteur de k₀ est nul à chaque pas. Ce vecteur reste celui du tirage initial (ou décroît vers 0 avec une pénalité de poids). Les poids partagés, eux, s'entraînent, donc la réponse à k₀ peut changer ; mais rien dans l'entraînement ne place k₀ entre ses voisins : une bonne réponse à k₀ serait un hasard, pas une lecture. ∎ (Corrigé après la relecture Codex : la première version disait à tort que la réponse ne dépend pas des données.) Pour lire un délai jamais vu, le délai doit donc s'écrire de façon composée : comme un nombre (k / 10, le modèle actuel) ou comme k marques identiques (écriture unaire, « des mots »). Avec l'écriture unaire, un délai jamais vu devient une question de longueur jamais vue. Le choix de l'écriture fait partie de l'hypothèse : les deux sont comparées (décision D3).

**Contrôle par calcul de l'énoncé 1.** La formule de k\* a été comparée à la fonction RespondWithin du juge exact (appelée directement, ce qui contourne la borne k ≤ 10 de validate.py:114) sur 20 000 traces tirées au hasard (longueur 1 à 30) et 34 délais chacune : 680 000 cas, 0 désaccord. Dans l'autre sens, une version fausse exprès (oublier le « + 1 » de la fin de trace) donne 6 420 désaccords : le contrôle sait voir une erreur réaliste.

**Ce que la théorie ne dit pas.** Elle ne prédit pas si un modèle appris trouvera la comparaison « délai contre retard ». Elle ne garantit rien pour les délais hors de la plage d'entraînement (extrapolation) : c'est la question ouverte que le jalon mesure.

## Le corpus : pourquoi 7 tests tombent, et l'option E

Les 7 tests de construction tombent parce que la règle « réponse tardive » du corpus v3 (étape 1.d de septembre) ne fabrique presque aucune paire. Ce n'est pas un bug : la décision sur cette règle est en attente depuis le 9 septembre.

**Le mécanisme.** Une machine n'entre dans le corpus que si au moins 7 de ses 9 cohortes (3 règles × 3 sortes de fautes) se remplissent (`build.py:148`). La v3 impose à chaque paire de la 3e sorte (faute de délai) d'avoir exactement autant de réponses dans la trace juste que dans la fausse, pour que le nombre de réponses ne trahisse pas l'étiquette. Cette égalité paire par paire élimine presque toutes les positions possibles : 0 paire sur 18 cohortes en septembre (journal 1.d). Sans aucune cohorte de cette sorte, une machine plafonne à 6 sur 9 et n'entre jamais.

**Mesuré aujourd'hui (même graine, 200 machines candidates, 40 testées).** Corpus actuel : 172 secondes en tout ; 4 cohortes « délai » sur 40 se remplissent par règle, 6 machines sur 40 ont au moins 7 cohortes. Corpus v3 : le même lot n'est pas fini après 55 minutes. Les étiquettes non privées (étape 1.a, fichiers `generator.py` et `audit.py`) passent leurs propres tests ; elles ne sont pas en cause.

**L'option E rend cette règle inutile.** Tu as adopté l'option E pour l'évaluation le 15/11 (P9) : fabriquer les paires de délai en ne changeant que le délai de la règle. L'énoncé 1 dit que c'est simple et exact : on tire des traces où tout le reste est juste, on calcule k\*, et la même trace est jugée à plusieurs délais, fausse en dessous de k\* et juste à partir de k\*. Si chaque trace reçoit les deux étiquettes, aucun détail de la trace seule ne décide l'étiquette (réglage exact après relecture : section Protocole, k\* de 5 à 9 dans fit). C'est exactement ce que la règle « réponse tardive » cherchait, sans son coût.

- Seule fuite restante, aux deux bords de la plage : au délai a − 1 tout est faux, au délai b tout est juste. Un modèle « délai seul » y gagne à l'entraînement ; la mesure (bascule au bon endroit) ne le récompense pas.
- Les fautes de transition et de Never (1re et 2e sortes) restent celles du corpus actuel.
- Le code de la réponse tardive est gardé, éteint, sur une branche à part (règle 27 : construire l'option et la laisser éteinte).

Décidé : D1.

## Protocole

Une seule question, H3 du plan : le juge appris lit-il le délai (A), ou apprend-il encore un raccourci (B) ? A prédit une bascule au bon endroit bien au-dessus des niveaux des contrôles, y compris sur le délai 7 jamais vu ; B prédit une bascule à un délai fixe, ou un 7 confondu avec un voisin. Version du 16/11 soir : intègre D1 à D4, D2-bis, D3-bis et les 16 corrections des relectures.

### Les données

- **Verdict.** W(τ) = verdict de `oracle.check` sur les propriétés de la règle, le but Reach exclu (comme le corpus actuel). Le juge accepte les délais jusqu'à 12 (borne de `validate.py` relevée) ; l'entrée de M1 reste k / 10.
- **Machines.** Partage par machine comme aujourd'hui : fit, dev (exploration et choix), test\_structural (quarantaine, lu une seule fois à la fin).
- **Délais (D4).** Vus à l'entraînement : 4, 5, 6, 8, 9. Jamais vus : 7, puis 10, 11, 12. Toute règle de délai 7 ou 10 à 12 sort de fit, y compris pour les fautes de transition et de Never (158 règles sur 540 dans le corpus actuel) ; effectifs recalculés.
- **Traces de délai (option E, D1).** Traces où W = 1, avec k\* atteint par une réponse observée (pas par une obligation encore ouverte à la fin). Dans fit : k\* de 5 à 9, chaque trace jugée aux 5 délais vus, étiquette 1\[k ≥ k\*\] ; chaque trace a donc les deux étiquettes, et k\* = 7 et 8 y reçoivent les mêmes. k\* est égalisé dans chaque case (machine, règle) ; une case qui ne peut pas tous les fournir est écartée et comptée. Équilibre par horizon 22 et 30.
- **Registres d'évaluation (dev, puis test).** Principal : k\* de 5 à 9, grille de délais 4 à 9. Extrapolation : k\* de 10 à 12, grille 4 à 12. Strate « fin de trace » (k\* venu d'une obligation ouverte à la fin) rapportée à part.
- **Paires.** Une paire de l'option E porte deux règles (même trace, deux délais) ; les fautes de transition et de Never restent celles du corpus actuel, avec les étiquettes non privées de la v3 (1.a).

### Les modèles et les contrôles

Trois graines par modèle appris. On retient le plus petit modèle qui passe la porte sur dev.

| Nom | Ce que c'est | Niveau attendu (bascule au bon endroit, registre principal) |
| --- | --- | --- |
| C0 aveugle | M1, règle entièrement masquée (valeur et longueur) | 0, démontré |
| C1 délai seul | ne voit que le nombre k | au plus 1/5, démontré (1/2 sur k\* 7 ou 8) |
| C1' règle sans trace | voit toute la règle (machine comprise), pas la trace | mesuré ; dit si la machine trahit k\* |
| C2 déclencheur et réponse masqués | M1, seul le délai reste visible dans RespondWithin | mesuré ; dit si le modèle lit aussi qui déclenche et qui répond |
| Énergie à la main | max(0, k\* − k) sur le registre W = 1, k\* calculé par le juge | 1 : plafond, et rappel que le banc est facile si l'on sait quoi calculer |
| M1 | modèle actuel, 658 433 paramètres, délai = k / 10 | mesuré ; repère |
| M2-nombre | modèle v2 récursif (à écrire), délai = k / 10 | mesuré |
| M2-marques | le même, délai = k marques identiques ; seule différence avec M2-nombre (D3-bis) | mesuré |

La spécification de M2 (taille, nombre de boucles, lecture des marques, positions, masque) est écrite et figée au journal avant de regarder dev. Perte : la marge actuelle (`losses.py`) ; le choix entre marge, distillation et deux phases appartient au jalon 2.

**Contrôles semés du code de mesure** (règle 31) : le juge exact doit donner 1 ; le juge décalé d'un cran, 0 ; le meilleur « délai seul », exactement son niveau calculé sur le registre.

### Verdict, seuil et égalités

Un seul seuil scalaire sur l'énergie par modèle et par graine, choisi par exactitude équilibrée sur fit aux délais vus, gelé avant dev. Une égalité d'énergies compte comme un échec ; zéro ou plusieurs bascules sur la grille, aussi.

### Les mesures

1. **Bascule au bon endroit** (principale) : part des traces où le verdict vaut 1\[k ≥ k\*\] à tous les délais de la grille commune. Ventilée par k\*, par horizon, par strate.
2. **Une seule marche** : part des traces où le verdict bascule une seule fois, même au mauvais endroit.
3. **Écart de bascule** : distribution de k̂ − k\*.
4. **Deux tests par paires, sans seuil, rapportés** : « même trace, délais voisins » et « même délai, traces de k\* voisins » ; ils disent quelle moitié de la comparaison manque.
5. **Lecture du déclencheur et de la réponse** : C2, et le test « même trace, les deux règles de la machine » là où leurs k\* diffèrent.
6. **Repère de détection** : AUROC par sorte de faute, contre C0.

### Prédictions de signe et d'ordre

- Registre principal : M > C1 > C0 = 0. Sous B : M ≈ C1, ou M réussit k\* 5, 6, 9 et rate k\* 7 ou 8.
- Par groupe : k\* 5, 6, 9 ≥ k\* 7 et 8 ≥ k\* 10 à 12.
- M2-nombre contre M2-marques : pas de prédiction de signe ; c'est ce que D3-bis mesure.

### L'analyse

Pour chaque machine, on moyenne d'abord les 3 graines ; intervalles à 95 % bilatéraux par bootstrap sur les machines (2 000 tirages), graines et bras rééchantillonnés ensemble pour les comparaisons appariées (M contre C1). Les graines sont aussi rapportées une par une. Dev compte 32 machines : intervalles larges, c'est attendu. Aucun taux brut sans sa ventilation et son intervalle. Tout réglage est daté au journal `docs/jalon1/JOURNAL.md`.

### La porte (D2 et D2-bis)

Sur dev, registre principal (k\* 5 à 9, grille 4 à 9) : borne basse de la bascule au bon endroit au-dessus de 1/5 sur toutes les traces, **et** au-dessus de 1/2 sur les traces de k\* 7 ou 8. Le second niveau est celui du « délai seul » et de tout modèle qui confond 7 avec un voisin : le dépasser demande de placer vraiment le 7. L'extrapolation (k\* 10 à 12) est rapportée, pas exigée. Le modèle retenu est ensuite lu une seule fois sur test\_structural, avec les mêmes bornes : c'est ce résultat-là qui sera cité.

### L'ordre du travail

1. Ranger le corpus v3 (branche à part `corpus-v3`) et remettre le dépôt du jalon 0 au vert.
2. Relever la borne du juge à 12 (normalisation de M1 figée à 10), tests dans les deux sens.
3. Corpus du jalon 1 : générateur option E, paires à deux règles, tests dans les deux sens.
4. Code de mesure et contrôles semés ; puis C0, C1, C1', C2 et l'énergie à la main, qui doivent tomber sur leurs niveaux.
5. Spécification et écriture de M2 (nombre et marques), figées au journal.
6. Pilote chronométré de M1, M2-nombre et M2-marques sur le Mac, puis ta décision sur le budget GPU.
7. Entraînements, analyse sur dev, puis test\_structural une fois.
8. Rapport, page CTE et démonstration du curseur.

## Calcul, pilote et budget

Rien de payant ni de long avant ta validation de ce protocole ; le budget GPU se décide sur un pilote mesuré, pas sur une estimation.

- **Corpus du jalon 1** : sur le Mac. L'option E ne demande pas de programmation dynamique coûteuse (énoncé 1 : un passage du juge par trace). Le corpus actuel se construit en environ 21 minutes (journal du 08/09).
- **Pilote chronométré** : M1, M2-nombre et M2-marques, une graine, 1 000 pas chacun sur le Mac (MPS), en journée. Il donne le temps par pas et la mémoire, d'où le coût des 3 graines × 3 modèles, plus les contrôles appris (C0, C1', C2).
- **Puis ta décision** : tout sur le Mac si le total tient en quelques nuits, sinon une location (Modal, RunPod ou Vast.ai) avec un montant que tu fixes. Je te donnerai le chiffre du pilote et le coût estimé avant.
- **Longs calculs** : `nohup caffeinate`, en journée, jamais en tâche de fond de session.
- **Piège connu** : sur MPS, `autograd.grad(V.sum(), x)` est faux à partir de 15 exemples par lot. Il ne touche pas l'entraînement du jalon 1 (gradient par rapport aux poids), mais il touchera le jalon 2 (gradient par rapport à la trace).

## Décisions de Captain (16 novembre)

Captain a retenu les quatre recommandations le 16/11 à 17:35 UTC. Elles valent pour tout le jalon 1 ; seul Captain les change.

| # | Décision | Ce que cela change |
| --- | --- | --- |
| D1 | Les fautes de délai du corpus se fabriquent par l'option E, aussi pour l'entraînement | La règle 1.d « réponse tardive » est gardée éteinte sur une branche `corpus-v3` ; les étiquettes non privées (1.a) restent |
| D2 | La porte devient la bascule au bon endroit sur la grille 3 à 9 (borne basse > 1/6) et le test « même trace » autour du délai 7 (borne basse > 0,5) | Remplace « T3-int nettement au-dessus de 0,5 », impossible à construire quand seul le délai change (énoncé 2) |
| D3 | Le délai s'écrit comme un nombre (M1) et comme k marques (M2), comparés | Un modèle de plus dans le pilote |
| D4 | Délais tenus hors de l'entraînement : 7 (entre) et 10, 11, 12 (au-delà) | Entraînement sur 4, 5, 6, 8, 9 seulement |

Après les relectures, Captain a validé deux précisions le 16/11 à 18:42 UTC :

- **D2-bis.** Grille 4 à 9, traces de k\* 5 à 9 : borne basse au-dessus de 1/5 sur toutes les traces, et au-dessus de 1/2 sur les traces de k\* 7 ou 8. Le test « même trace » devient une mesure rapportée.
- **D3-bis.** L'écriture du délai se compare à architecture égale : M2-nombre contre M2-marques, M1 comme repère.

Prochaines étapes : relectures indépendantes de ce protocole (Codex et Fable), puis le rangement du corpus v3, le corpus du jalon 1 et les trois contrôles, puis le pilote chronométré rapporté à Captain avant tout calcul long.

## Relectures indépendantes (16 novembre)

Les deux relecteurs ont trouvé 18 défauts distincts, dont 3 bloquants vus par les deux : la porte se passe sans placer le délai 7, les paires d'entraînement n'existent pas pour la plupart des k\*, et le juge refuse les délais 11 et 12. Tous les trois sont corrigeables sans changer le but du jalon. Les deux relecteurs ont aussi recontrôlé l'énoncé 1 de leur côté : 109 200 cas (Codex) et 722 240 cas sur le corpus réel (Fable), 0 désaccord.

Même consigne pour les deux (`results/relecture_jalon1/consigne.md`), sans que l'un voie l'autre. Codex : gpt-6-astra, effort haut. Fable : Fable 5.2, avec un script de vérification sur le corpus (`results/relecture_jalon1/fable_verif.py`). Bilan : 9 défauts vus par les deux, 5 par Codex seul, 4 par Fable seul.

| Défaut | Gravité | Vu par | Correction |
| --- | --- | --- | --- |
| La porte passe si le modèle confond 7 avec 6 ou 8 (5/6 au lieu de 1/6), et la clause « même trace » est gagnée par toute énergie qui décroît avec k | bloquant | les deux | Question D2-bis ci-dessous |
| Avec les délais vus 4, 5, 6, 8, 9, la paire (k\* − 1, k\*) n'existe que pour k\* = 5, 6, 9 ; une trace de k\* = 4 est toujours juste, une de k\* ≥ 10 toujours fausse | bloquant | les deux | Chaque trace de fit est jugée aux 5 délais vus ; fit ne garde que k\* de 5 à 9, où chaque trace a les deux étiquettes ; k\* = 7 et 8 y reçoivent les mêmes étiquettes, ce qui fait du 7 un vrai test |
| Le juge refuse k > 10 (`validate.py:114`) ; relever la borne change aussi l'entrée k / 10 de M1 | bloquant | les deux | Borne du juge portée à 12 ; normalisation de M1 figée à 10 ; test dans les deux sens. Fable a vérifié qu'aucune compilation ne déborde |
| Le verdict du juge ignore le but Reach (`oracle.py:152`) : W n'était pas défini | important | les deux | W = verdict de `oracle.check`, but exclu, comme le corpus actuel ; dit dans l'énoncé 1 |
| Énoncé 4 trop fort | important | Codex | Corrigé dans la théorie |
| M2 n'existe pas dans le code, et M1 contre M2 mélange écriture du délai et architecture | important | les deux (mélange : Codex) | Question D3-bis ci-dessous |
| Le niveau 1/m de C1 suppose k\* uniforme sachant tout ce que C1 voit, or la règle contient la machine (k\* maximal de 7 à 31 selon la machine) | important | les deux | k\* égalisé dans chaque case (machine, règle), cases incomplètes écartées ; C1 strictement « k seul » pour le niveau démontré, et un second contrôle « règle sans trace » mesuré |
| Un seuil par délai ferait basculer C0 ; en écriture par marques, la longueur fuit le délai | important | les deux | Un seul seuil scalaire par modèle et graine, choisi par exactitude équilibrée sur fit aux délais vus, gelé avant dev ; C0 reçoit une règle entièrement masquée, longueur comprise |
| Raccourci par la fin de trace : k\* peut venir d'une obligation encore ouverte à la fin (20 % des traces à k\* = 4, 45 % à k
\* = 12) | important | les deux | Le registre principal ne garde que les k\* atteints par une réponse observée ; la fin de trace forme une strate rapportée à part ; équilibre et rapport par horizon 22 et 30 |
| Graines, sélection sur dev et critère sur test\_structural non figés | important | les deux | La porte se lit sur la moyenne des 3 graines par machine, bootstrap par machine (graines et bras rééchantillonnés ensemble), IC à 95 % bilatéral ; le modèle retenu est le plus petit qui passe sur dev ; la confirmation sur test\_structural exige les mêmes bornes |
| Les paires du code ne portent qu'une règle (`pairs.py:62`, `train.py:216`) | bloquant pour le code | Codex | Les paires de l'option E portent deux règles ; validation, cache et chargement adaptés |
| Égalités, absence de bascule et bascules multiples non définies | important | Codex | Égalité = échec ; zéro ou plusieurs bascules = échec ; grille commune pour tous |
| Faisabilité de k\* = 12 avec le but | important | Codex | Sans objet une fois le but exclu de W ; Codex trouve k\* = 12 possible pour 264 règles sur 264 sans le but |
| L'énergie à la main vaut 0 quand W = 0 | mineur | Codex | Restreinte au registre W = 1, où elle sert |
| Rien ne teste la lecture du déclencheur et de la réponse | important | Fable | Mesure rapportée : contrôle « délai visible, déclencheur et réponse masqués » et test « même trace, les deux règles de la machine » |
| Les règles de délai 7 et 10 des fautes de transition et de Never (158 sur 540) | important | Fable | Retirées de fit ; effectifs recalculés |
| C0 vaut 0 même avec un code de mesure faux | mineur | Fable | Contrôles semés : le juge exact décalé d'un cran doit donner 0, le meilleur « délai seul » exactement 1/m |
| Renvois de lignes faux dans « Le problème » | mineur | Fable | Corrigés |

**Deux questions pour Captain, parce qu'elles touchaient des décisions déjà prises (réponse : oui aux deux, 16/11 18:42 UTC).**

1. **D2-bis, la porte resserrée.** Grille des délais 4 à 9, traces de k\* 5 à 9 (m = 5) : borne basse de la bascule au bon endroit au-dessus de 1/5 sur toutes les traces, **et** au-dessus de 1/2 sur les traces de k\* 7 ou 8. Ce 1/2 est le niveau exact du « délai seul » et de tout modèle qui confond 7 avec un voisin : on ne peut le dépasser qu'en plaçant vraiment le 7. La clause « même trace » devient une mesure rapportée. Le délai 3 sort de la grille (il n'existe pas dans le corpus, `specs.py:228`). Recommandation : oui.
2. **D3-bis, comparer l'écriture du délai à architecture égale.** M2 est à écrire. Je propose M2-nombre et M2-marques, identiques sauf l'écriture du délai, et M1 (le modèle actuel) comme repère. Sinon une différence M1 contre M2 ne dirait pas si elle vient de l'écriture ou de l'architecture. Coût : un entraînement de plus au pilote, plus l'écriture de M2 (spécification figée avant de regarder dev). Recommandation : oui.

Tout est reporté dans la section Protocole (version du 16/11 soir), qui fait foi.

Constats de la relecture : 18 trouvés, 0 ouverts.
