# Consigne : jalon 2, étape 2 (jeu scellé) — code seulement, rien n'est lancé en long

Dépôt : ce dossier (`constrained-trace-ebm`). Lis d'abord : `docs/jalon2/JOURNAL.md` (les quatre entrées du 24/11,
surtout la dernière, « sealed-set seed »), `docs/jalon2/PROTOCOLE_JALON_2_2026-11-24.md` (sections « Les données »,
« Contrôles semés », « L'ordre du travail », décisions D10, D13 à D18), `scripts/jalon2_step1.py`,
`src/constrained_trace_ebm/build.py` (`build`, `_derive_seed`), `option_e.py` (`build`, `REGISTRIES`),
`descriptors.py` (`fit_scalers`, `descriptor`, `descriptor_distance`), `generator.py` (`build_pilot_pool`,
`pilot_pool_hash`), `dataset.py` (`load_corpus`, `FrozenCorpus`, `tuning_split`), `jalon1.py` (`read_once`, précédent
du verrou), `tests/exact/test_descend.py` (style des tests deux sens).

## INTERDIT (absolu)
- N'ouvre, n'affiche, ne compte et ne résume AUCUN enregistrement `test_structural` de `data/corpus_j1`
  (roots.json, specs.json, pairs.json, registry.json, option_e*.json lignes test_structural). Seule exception : le
  code de D18 lit les FSM des 180 racines de corpus_j1 pour calculer leurs descripteurs, sans rien afficher.
- Ne lance PAS `build()` avec 4000 candidates, ni le tirage, ni la reconstruction (≈ 1 h chacun) : c'est le fil qui
  les lance. Tu peux lancer des petits `build()` de test (graine quelconque, `n_candidate_roots` petit, dossier
  temporaire de pytest) si un test en a besoin.
- Aucun commit, aucune branche, aucun push. Ne modifie pas les fichiers existants sauf si c'est indispensable pour
  réutiliser une fonction de `scripts/jalon2_step1.py` (par exemple accepter un nom de split « sealed » avec les
  conventions de dev) ; dis alors exactement ce que tu as changé. Les 31 tests de `tests/exact/test_descend.py`
  doivent toujours passer.

## Ce qu'il faut écrire

### 1. `src/constrained_trace_ebm/exact/sealed.py`
- `SEALED_SEED = 20261126`, `J1_SEED = 20260808`, `N_CANDIDATE_ROOTS = 4000`, `D_NEAR_J1 = 0.26920438957475995`.
- `near_filter(new_roots, j1_roots, scalers, d_near) -> (kept, dropped)` : D18. Une racine nouvelle est écartée si
  son `fsm_hash` est celui d'une racine de corpus_j1, ou si `descriptor_distance(desc_new, desc_j1) <= d_near` pour
  au moins une racine de corpus_j1 (les 180, toutes parts confondues). Ordre de sortie trié par fsm_hash, ne dépend
  pas de l'ordre d'entrée. `dropped` donne pour chaque racine écartée la raison (`identical` / `near`) sans rien
  d'autre.
- `j1_scalers()` : reconstruit le pilot pool de corpus_j1 exactement comme `build()` le fait
  (`build_pilot_pool(_derive_seed(J1_SEED, "pilot"), max(300, N_CANDIDATE_ROOTS))`), vérifie que
  `pilot_pool_hash` égale celui du manifest de corpus_j1, puis renvoie `fit_scalers(pool)`.
- Le verrou (D13, précédent `jalon1.read_once`) :
  - `declare(lock, retained_arm)` : écrit le bras retenu sur dev. Refuse si le verrou existe déjà avec un autre bras
    (réécrire le même bras est sans effet).
  - `read_once(lock, arm, seed)` : refuse si aucun bras n'est déclaré ; refuse si (arm, seed) a déjà été lu ;
    sinon enregistre (arm, seed) et l'horodatage UTC. Tous les bras et contrôles peuvent être lus, chacun une fois
    par graine.
  - `load_sealed(sealed_dir, lock, arm, seed)` : seule porte d'accès au registre scellé. Vérifie d'abord l'empreinte
    sha256 du fichier registre contre celle écrite dans `results/jalon2/step2/freeze.json` (refus si différente),
    puis appelle `read_once`, puis renvoie le registre. Écrire le verrou de façon atomique (fichier temporaire puis
    `os.replace`).

### 2. `scripts/jalon2_step2.py` (sous-commandes, `.venv/bin/python`)
- `repro --out <dossier>` : `build.build(J1_SEED, out, n_candidate_roots=4000)` puis compare les sha256 des fichiers
  de données à `materialized_file_hashes` de `data/corpus_j1/manifest.json` ; écrit `repro.json` (égal ou non,
  fichier par fichier, durée). Code de sortie non nul si une différence.
- `draw --out data/corpus_j2_draw` : `build.build(SEALED_SEED, out, n_candidate_roots=4000)` (tous les autres
  arguments par défaut, comme au jalon 1). N'affiche que la durée et le nombre de racines par part.
- `seal` : à partir de `data/corpus_j2_draw` :
  1. garde les racines `test_structural` de ce tirage (jette les `train` sans les lire au-delà de leur part) ;
  2. D18 avec `j1_scalers()` et `D_NEAR_J1` contre les 180 racines de corpus_j1 ;
  3. option E : `option_e.build` sur le corpus tiré avec `jalon1.SEED`, n_fit 12, n_eval 4, inchangé, puis ne
     garde que les lignes `test_structural` des machines gardées. Écris dans un commentaire pourquoi filtrer après
     revient à filtrer avant (les tirages sont semés par case : `_rng(seed, cell, name, hash, k)`) et prouve-le par
     un test ;
  4. registre de réparation, paires et moitiés exactement comme pour dev à l'étape 1 (règles à SEEN_DELAYS + (7,),
     STEP1_SEED, HALVES_SEED, 2 000 tirages par case), puis le gel à c = 20 avec `freeze_order` de l'étape 1 ;
  5. écrit dans `data/corpus_j2_sealed/` (gitignoré) le registre gelé et les paires, et dans
     `results/jalon2/step2/freeze.json` + `summary.json` SEULEMENT : graine, machines tirées / gardées / écartées
     (par raison), traces, cases pleines / vides (nombres, pas la liste par machine), machines par k, moitiés X/Y,
     paires déclencheur / réponse et machines couvertes, empreintes sha256 des fichiers scellés, durées. Rien qui
     décrive une machine ou une trace.
  6. Sur la sortie standard : seulement ces mêmes comptes.

### 3. `tests/exact/test_sealed.py` — chaque test prouvé dans les deux sens (règle 31)
Pour chaque test : le vrai code passe, et une version fausse réaliste (mutant) échoue. Garde les mutants dans la
suite (précédent : test_descend.py, `pytest.raises` ou assertion qui montre que le mutant est attrapé). Au minimum :
- verrou : une seconde lecture du même (arm, seed) est refusée ; mutant « verrou qui admet une seconde lecture »
  attrapé ; lecture sans déclaration refusée ; changer le bras déclaré refusé ; un autre bras ou une autre graine
  passent ;
- `load_sealed` : fichier modifié d'un octet → refus avant toute écriture dans le verrou ;
- D18 : racine identique écartée, racine à distance ≤ d_near écartée (bord compris : égalité écartée), racine plus
  loin gardée ; mutants `<` au lieu de `<=` et « ne compare qu'au fit » attrapés ; sortie indépendante de l'ordre ;
- option E : filtrer après = filtrer avant, sur un petit corpus construit dans le test ;
- comparaison repro : des fichiers identiques passent, un octet changé est signalé.
Les tests ne lisent ni `data/corpus_j1` test_structural ni `data/corpus_j2_*`.

## Ce que tu rends
La liste des fichiers créés ou modifiés, la sortie de `pytest tests/exact -q`, la liste des mutants et qui les
attrape, et tout écart à cette consigne. Pas de résumé du code.
