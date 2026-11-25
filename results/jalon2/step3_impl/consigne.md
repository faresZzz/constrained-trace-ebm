# Consigne : jalon 2, étape 3 (bras A1, A2, A3 et contrôle sans règle) — code et tests seulement

Dépôt : ce dossier (`constrained-trace-ebm`), venv `.venv` (`.venv/bin/python`, `.venv/bin/pytest`). Public en anglais
(code, docstrings, noms). Lis d'abord, par plages ciblées :
- `docs/jalon2/PROTOCOLE_JALON_2_2026-11-24.md` : « En bref », A.1, A.2 (solveurs D et B), A.8 (coût), et toute la
  partie B, surtout « Les façons d'entraîner », « Contrôles semés », « Méthode ». Journal : `docs/jalon2/JOURNAL.md`,
  dernière entrée (D19).
- `src/constrained_trace_ebm/exact/descend.py` (`descend`, `_preferred`, `Round`, `round_grad`, `neg_log_p_torch`),
  `exact/dp.py` (`from_spec`, `dopt`, `dopt_table`, `Automaton`), `exact/rounding.py` (`_centred`).
- `src/constrained_trace_ebm/jalon1_r1.py` (`permutations`, `rename`, `_stream`, `fit_model`, `examples`,
  `tier_accuracy`), `train.py` (`FeatureCache`, `batches`, `_stack`, `_build_model`, `M3_ARMS`, masque `_blind`),
  `pairs.py` (`PrefixPair`), `losses.py` (`margin_loss`), `features.py` (`state_marginal`, `hard_state_marginal`,
  `encode_events`, `EVENTS`), `option_e.py` (`extra_specs`, `rule_at`), `scripts/jalon2_step1.py` (comment une ligne
  de registre `machine, rule_id, events, k, length` devient une règle et un automate `dp.from_spec(spec, length)`).
- Style des tests deux sens : `tests/exact/test_descend.py`, `tests/exact/test_sealed.py`.

## INTERDIT (absolu)
- N'ouvre, n'affiche, ne compte, ne résume AUCUNE donnée de dev, de test_structural ni du jeu scellé : rien sous
  `data/corpus_j2_*`, aucune ligne `split` = dev ou test_structural de `data/corpus_j1` ni des fichiers option E,
  ni `results/jalon2/step1/*_dev.json`. Le code ne doit accepter que des machines FIT (garde qui lève une erreur).
- Pas de long calcul : seulement des tests et des fumées de quelques dizaines de pas sur 1 ou 2 machines de fit.
  Le test d'ajustement (2 puis 32 machines) et les entraînements, c'est le fil qui les lance.
- Aucun commit, aucune branche, aucun push. Ne modifie un fichier existant que si c'est indispensable (par exemple
  un paramètre optionnel `init` dans `fit_model`), sans changer son comportement par défaut, et dis exactement quoi.
  Les tests existants de `tests/exact/` et ceux de `jalon1_r1` doivent toujours passer.
- Ne lis pas `_private/`.

## Ce qu'il faut écrire

### 1. `src/constrained_trace_ebm/jalon2_arms.py`

**Branchements de M3 sur les solveurs (A.1, A.2).** Évaluation : modèle en `eval()`, CPU float64, aucune
permutation des noms (comme l'évaluation du jalon 1 ; vérifie dans `jalon1.py` / `jalon1_r1.py` et dis ce que tu as
trouvé).
- `m3_table(model, spec, A, arm) -> callable a -> np.ndarray [T, N]` : la `table_fn` du solveur D.
  `table[t, x]` = énergie M3 de la trace `a` où la position t est remplacée par `A.alphabet[x]` ; chaque voisin est
  RÉEXÉCUTÉ sur la machine (`hard_state_marginal` recalculé sur le voisin, jamais tranché dans la trace d'origine) ;
  `table[t, a_t]` = E(a) pour tout t. Calcul par lots. Attention au `FeatureCache` : sa clé `(parent_pair_hash, side)`
  renverrait les états d'une autre trace ; n'utilise pas le cache de marges pour les voisins.
- `m3_energy_q(model, spec, A, arm) -> callable q -> tensor scalaire` : l'`energy_q` du solveur B. `event_dist` = q
  (même ordre de gestes que `A.alphabet`, à vérifier), `state_marginal` = `features.state_marginal(spec.fsm, q)`
  (dérivable), mêmes entrées de règle que `_stack`, même masque que l'arme (`_blind` met `spec_properties` à zéro).

**Données des bras.** Tout exemple de paire est un `PrefixPair` pleine longueur (positive = la trace qui doit avoir
l'énergie la plus basse), avec un `parent_pair_hash` unique dérivé du contenu (règle + deux traces) et absent du
corpus, pour que `FeatureCache` recalcule les marges depuis les événements ; `tier` = `"a1"` ou `"a2"`.
- `a1_pairs(corpus, rows, rng, per_trace=1)` : pour chaque trace valide de fit (lignes option E du jalon 1, split
  fit, les mêmes sources que le registre de réparation, D14), un voisin à un geste tiré uniformément parmi les
  voisins FAUTIFS sous la même règle (jugés exactement par l'automate), même machine, même règle. Paire
  (positive = la valide, negative = le voisin).
- `a2_labels(table_fn, A, a0, rng)` : exécute `descend(table_fn, A, a0)` (budget T) ; pour chaque ronde VIVANTE qui
  finit mal (`end` = `"dead end"` ou `"valley"`), une paire (positive = un voisin utile u tiré uniformément parmi les
  voisins utiles de la trace courante a_j, c.-à-d. ceux où `dopt` baisse de 1 ; negative = le voisin choisi b*, ou
  a_j lui-même sur un creux). Les rondes mortes ne donnent rien. Renvoie aussi le `Descent` pour les comptes.
- `a2_round(model, corpus, registry_rows, arm, rng)` : une phase de collecte sur des lignes du registre de
  réparation de fit (`results/jalon2/step1/registry_fit.json`) ; renvoie les paires et des comptes (rondes vivantes,
  impasses, creux, paires).
- `a3_soft(corpus, registry_rows, rng, betas=(1, 2, 4, 6))` : traces floues de A3, loi par défaut calquée sur ce que
  B interroge (A.2) : une ligne a⁰ du registre de fit, β tiré dans `betas`, une longueur de début t tirée
  uniformément dans 0..T−1 ; les t premières positions fixées à un-chaud sur les gestes d'une réparation optimale de
  a⁰ (calculée exactement), le reste `exp(_centred(A, a0, β))`. Cible = `neg_log_p_torch(A)(q)`, qui doit être
  finie (sinon l'exemple est rejeté et compté) ; jamais de trace entièrement un-chaud fautive. La loi est un
  paramètre (on la règle sur fit) ; documente la loi par défaut.

**Entraînement.** `train_arm(corpus, rows, arm, base_arm, init, j1_pairs, new_pairs=None, soft=None, steps, share,
soft_weight, seed, log, checkpoint)` :
- départ = poids de `init` (graine i → graine i, la graine écrite dans le checkpoint est vérifiée), Adam lr 1e-3,
  CPU float64, comme `fit_model` ;
- à chaque pas, avec probabilité `share` un lot de paires nouvelles (a1/a2), sinon un lot de paires du jalon 1
  (flux de `_stream`) ; même `permutations`/`rename` que `fit_model` ; perte `margin_loss(margin=0.5, alpha=1e-2)` ;
- si `soft` est donné (A3) : à chaque pas, en plus, un lot de traces floues avec la perte de régression
  `mean((E(q) − target)²)`, pondérée par `soft_weight` ; même renommage appliqué aux entrées floues si c'est cohérent
  avec `rename` (sinon aucun, et dis pourquoi) ; même masque d'arme ;
- garde : toute machine hors FIT dans les données lève une erreur ;
- journal tous les 50 pas : perte, et une précision par sorte d'exemple sur une tranche fixe de fit (tiers du
  jalon 1 via `tier_accuracy`, part des paires a1/a2 dans le bon sens, erreur quadratique moyenne des traces floues).
- Le bras A2 = `train_arm` en plusieurs phases, chaque phase recollecte avec le modèle courant et ajoute aux paires
  (`phases` en paramètre).
- Le contrôle sans règle = la même fonction avec `arm="m3s_blind"` et `init` = `m3s_blind_s{i}.pt`.

### 2. `scripts/jalon2_step3.py` (sous-commandes, `.venv/bin/python`)
`fit-test --arm {a1,a2,a3,blind_a1,blind_a2,blind_a3} --machines N --steps S --seed i --out <dossier>
[--share p] [--phases n] [--soft-weight w]` : prend les N premières machines de fit dans un ordre trié par hash
(seulement fit), entraîne, écrit le journal jsonl, un résumé json (réglages, comptes, courbes, durée) et le
checkpoint. Ne lance rien d'autre.

### 3. `tests/test_jalon2_arms.py` — chaque test prouvé dans les deux sens (règle 31)
Le vrai code passe, et une version fausse réaliste (mutant) échoue ; garde les mutants dans la suite
(`pytest.raises` ou assertion qui montre le mutant attrapé). Utilise de petits modèles M3 à poids aléatoires semés
et de petites règles où tout s'énumère ; aucun test ne lit dev, test_structural ni le jeu scellé. Au minimum :
1. `m3_table` : chaque case égale l'énergie M3 du voisin construit et noté seul ; mutant « marges de la trace
   d'origine réutilisées pour le voisin » attrapé ; diagonale = E(a).
2. `m3_energy_q` : sur q un-chaud, égalité au bit près avec l'énergie de la trace exacte ; mutant « marge d'états
   non recalculée (celle de a⁰) » attrapé ; gradient fini ; `round_grad` tourne avec.
3. `a1_pairs` : chaque paire = valide contre voisin à distance de Hamming 1, fautif, même règle et machine ;
   mutants « garde un voisin valide » et « accepte une machine de dev » attrapés.
4. `a2_labels` : sur une petite règle, avec une table connue (par exemple `exact.descend.judge_table`, ou une
   table écrite à la main qui fait une impasse puis un creux), les paires sont exactement les rondes vivantes qui
   finissent mal, u est utile ; mutants « compte aussi les rondes mortes » et « u tiré parmi tous les voisins »
   attrapés. Avec `exact_table` (énergie exacte d_S) : aucune paire.
5. `a3_soft` : cible égale à −log P énuméré à la main sur une petite règle ; aucune cible infinie ; mutants
   « β faux dans le centrage » et « trace entièrement un-chaud fautive acceptée » attrapés.
6. Contrôle sans règle : `spec_properties` nul dans TOUS les lots (jalon 1, a1/a2, flous) ; mutant « masque
   seulement sur les paires du jalon 1 » attrapé.
7. Départ : la graine i repart de `init` graine i, énergies identiques avant le premier pas ; mutant « toujours la
   graine 0 » attrapé (utilise des checkpoints écrits dans le dossier temporaire du test).
8. Garde FIT : une machine hors fit lève ; mutant sans garde attrapé.
9. Fumée : 30 pas de `train_arm` sur une machine de fit pour a1, a2 (1 phase) et a3 : perte finie, fichiers écrits.

## Ce que tu rends
La liste des fichiers créés ou modifiés (et pour chaque fichier existant modifié, le diff exact), la sortie de
`.venv/bin/pytest tests/test_jalon2_arms.py tests/exact/test_descend.py -q`, la liste des mutants et le test qui
attrape chacun, le temps mesuré d'une `m3_table` sur une trace de longueur 30 et d'un pas de `train_arm`, et tout
écart à cette consigne ou point que tu n'as pas pu trancher. Pas de résumé du code.
