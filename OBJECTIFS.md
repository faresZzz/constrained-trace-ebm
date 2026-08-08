# OBJECTIFS — constrained-trace-ebm

*Charte du projet. Document interne de gouvernance (FR). Tout ce qui est public — code, docstrings,
README, `docs/` — est en **anglais**.*

*Les documents **contraignants** sont [PLAN.md](PLAN.md) (le plan, révision 6) et
[PROTOCOL.md](PROTOCOL.md) (le contrat de mesure gelé). Cette charte donne le pourquoi et les
décisions ; en cas de divergence sur un détail technique, **PLAN et PROTOCOL priment**. Elle ne
duplique pas leur contenu, exprès : deux copies d'un protocole divergent toujours.*

---

## 1. Pourquoi ce projet existe

Prototype de recherche exploratoire, destiné au CV et aux candidatures doctorat — Logical
Intelligence et labos world-models / planification. Le sujet : appliquer un **modèle à base
d'énergie** à la **vérification formelle**, sur un terrain jouet où un oracle exact existe encore.

Ce n'est **pas** une soumission NeurIPS, pas une reproduction de Kona, pas une prétention à battre un
model checker. Un résultat négatif publié avec un protocole propre est un succès ; un joli chiffre
sans vérité terrain est un échec. Cette posture est une contrainte de design : elle décide qu'on
mesure des **mécanismes contre une vérité terrain exacte** plutôt que des scores impressionnants.

Ligne de positionnement, partout : *inspired by the public framing of Logical Intelligence's Kona
energy-based reasoning model; symbolic verification as ground truth*. Jamais « I rebuilt Kona ».

**Alignement thèse.** Le pari 3 [ZONE D'OMBRE] de `these_principale.md` liste les formulations
énergie parmi les formalismes candidats ; ce repo en est un banc d'essai jouable. Et la §5 de la
thèse — planifier par gradient plutôt qu'en échantillonnant — est exactement ce que teste C5, ici avec
une **dynamique exacte**, donc sans que l'échec puisse être imputé à un modèle appris. Le repo frère
`structured-latent-dynamics` isole l'autre moitié (dynamique apprise et contrainte). Ensemble ils
demandent : *la planification par gradient est-elle dure à cause du modèle, ou à cause du coût ?*

## 2. Les décisions prises, et par qui

| Décision | Arbitrage |
|---|---|
| Terrain : FSM plutôt que Sudoku | le Sudoku n'a **pas de spec variable** (une seule règle apprise), c'est leur benchmark publié, et il n'a pas de trace — c'est leur *illustration*, pas leur thèse |
| Décor « bloc IP » (arbitre de bus, handshake valid/ready, FIFO) + chronogrammes | utilisateur, 2026-07-26 |
| Réparation par gradient dans la v1 | utilisateur — c'est le pilier « continu », celui qu'aucun classifieur n'imite |
| LLM-judge : ouverture, non implémenté | utilisateur — dépendance API et non-déterminisme dans un repo censé être reproductible hors ligne |
| Docs allégées (README + cette charte) | utilisateur ; PLAN et PROTOCOL sont venus après, imposés par la revue |
| Synthèse conditionnée par un but : hors v1, puis **réintégrée en C6** | Codex round 2 (le plan ne disait pas comment un but entre dans L3) ; **utilisateur 2026-07-27** une fois le trou comblé — un but est une propriété `Reach` dans un slot, donc zéro mécanisme nouveau |
| C5 : bras marge seul en périmètre | Codex rounds 1-2, **confirmé utilisateur 2026-07-27** (§6) |
| Machinerie allégée : 3 checkpoints, provenance simple, figures sans couche de validation | utilisateur 2026-07-27 — « ça doit rester un petit projet » (§7) |

## 3. Ce qu'on mesure, en une page

Trois niveaux — le squelette de tout le reste :

- **L1** — le checker symbolique exact, non différentiable. Vérité terrain des labels et de la faute.
- **L2** — la même chose, **différentiable** : `−log P(spec satisfaite)` calculée exactement sur la
  loi **jointe** (état FSM × état du moniteur produit). C'est un **contrôle à objectif exact**, pas un
  plafond : un objectif exact n'est pas le plus facile à descendre.
- **L3** — l'énergie **apprise et conditionnée sur la spec**, l'objet d'étude.

**Ce que L3 apporte, sans sur-vendre.** Un compilateur de moniteurs générique couvre déjà toute la
grammaire bornée, donc L1 et L2 généralisent parfaitement. L3 fait quelque chose de plus étroit :
étant donné un rollout de dynamique exact, il **amortit** la surveillance de propriétés et le calcul
de satisfaction en une passe, et **induit cette partie depuis des exemples** au lieu de recevoir le
compilateur. C'est une question de raisonnement algorithmique neuronal, et c'est le vrai contenu.

Sept claims — C1 (généralisation à des specs structurellement inédites), C1-int (le score suit
l'encodage des **propriétés**, testé par inversion de classement intra-spec), C2 (localisation du pas
fautif), C3 (le scoring global bat la fenêtre locale sur les violations non locales), C4 (réparation
par gradient), C5 (gradient contre échantillonnage à budget égal), **C6 (planification : atteindre un
but sans violer de contrainte, et près de l'optimum)**. Énoncés exacts, contrôles et règles de
décision chiffrées : `PLAN.md` et `PROTOCOL.md`.

**Pourquoi C6 change la lecture du projet.** Sans elle, le repo est un vérificateur appris — utile,
mais qui se lit comme de l'outillage. Avec elle, c'est une instance minimale et **exactement
vérifiable** de la boucle world-model : dynamique connue et exacte, coût appris, planification par
descente de gradient sur la séquence d'actions, plan certifié par l'oracle et comparé au plan le plus
court. Et comme seul le coût est appris, un échec de la planification par gradient est **imputable au
coût** et non au modèle — c'est la moitié de la question que la littérature MBRL ne sait généralement
pas séparer. Le repo frère `structured-latent-dynamics` isole l'autre moitié.

## 4. État

- **Phase ① faite** : trois familles de FSM, trois classes de propriétés, oracle exact, négatifs
  gradués T1/T2/T3, positifs appariés, CLI `ctebm data`. 52 tests, validateur de publication 0 FAIL.
- **Plan et protocole gelés** après 7 rounds de revue adverse avec Codex : **150 findings, 0 rejeté**,
  verdict `SAME PAGE`. Trace complète dans [SAME-PAGE-LOG.md](SAME-PAGE-LOG.md).
- **Rien d'appris n'existe encore.** Aucun chiffre de résultat nulle part.

Six rocks restent, dans cet ordre — le go/no-go mathématique d'abord :

| Rock | Contenu | Claims |
|---|---|---|
| **1** | L2 exact différentiable, migration event-only, moniteur `Reach`, validation centrale | — |
| **2** | corpus de specs gelé et audité, buts avec témoins, splits, faisabilités | — |
| **3** | énergie apprise, entraînement, détection + contrôles | C1, C1-int |
| **4** | baselines et localisation | C2, C3 |
| **5** | réparation, planification, gradient contre échantillonnage | C4, C5, C6 |
| **6** | script de résultats, chronogrammes, README | — |

Le Rock 1 est en tête parce qu'il est le **go/no-go** : si L2 n'est pas exact, la structure à trois
niveaux s'effondre et tout ce qui suit est perdu. Le Rock 2 fait échouer un corpus qui ne peut pas
porter une claim **avant** le premier entraînement.

## 5. Règles non négociables

- Correction > honnêteté > lisibilité > vitesse. Une métrique, un seuil ou un périmètre ne se déplace
  **jamais** après coup ; toute révision du protocole est un commit visible qui explique pourquoi.
- Prédictions et règles de décision **git-taguées `pre-registration`** avant les runs ; toute
  calibration est train/dev seulement.
- Figures régénérées depuis `results/`, jamais par ré-entraînement.
- **Le validateur de publication doit sortir 0 avant tout commit.**
- Commits à l'identité de l'utilisateur seule — **aucune attribution IA**, jamais.
- Chaque citation porte un lien vérifié avant insertion ; aucun PDF committé.
- Aucune référence à une spec ou un code propriétaire. FSM 100 % synthétiques.

## 6. Périmètre de C5 — décidé

**Décision utilisateur, 2026-07-27 : on réduit.** Ce qui ship est le bras **marge** croisé avec
{gradient, aléatoire, CEM}, plus les contrôles L2 et logit. Les deux bras de sauvetage (entraînement
bout-en-bout à travers l'optimiseur déroulé, énergie convexe en l'entrée) sont **pré-déclarés dans
[ISSUES.md](ISSUES.md)** — nommés d'avance pour que les essayer plus tard ne soit pas du fishing
post-hoc. Un résultat négatif sur le bras qui ship est **publiable seul**, et le README dit
explicitement que les bras de sauvetage n'ont pas tourné, pour que la portée d'un négatif soit lisible
sans ouvrir ISSUES.md.

C'est une révision assumée de la condition initiale (« un négatif n'est publiable qu'après avoir tout
essayé »). Deux raisons : exiger les trois bras gonfle le périmètre à ~45 cellules stochastiques avant
le moindre réglage, et surtout **le contrôle L2 fournit déjà le diagnostic** qui motivait les bras de
sauvetage — si le gradient descend l'énergie exacte mais pas l'énergie apprise, on sait que l'échec
vient du paysage appris et non de la géométrie.

## 7. Garde-fou de taille

**Ce projet doit rester petit.** L'idée de départ était d'expérimenter EBM + vérification formelle à
petite échelle, pas de produire un papier. Le plan a gagné en ambition pendant la revue ; il ne doit
pas gagner en surface. Règle de tri, appliquée à toute proposition d'ajout :

- **on ne coupe pas une claim** — les six racontent l'histoire, et chacune existe parce que la
  retirer rouvre une critique précise ;
- **on ne coupe pas un contrôle** — ce sont eux qui rendent les claims défendables ;
- **on coupe la machinerie** — nombre de seeds, provenance, découpage en rocks, tout ce qui est
  infrastructure plutôt que preuve.

Ce qui a été coupé sous cette règle est daté en §8 du journal de décisions ci-dessous.

## 8. Ce qui reste à l'utilisateur

Une opération à faire entre deux sessions, impossible depuis l'intérieur du dossier :

```bash
mv /Users/captain/Documents/Projects/mini-kona /Users/captain/Documents/Projects/constrained-trace-ebm
```
