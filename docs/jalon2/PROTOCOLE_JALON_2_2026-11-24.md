# CTE — Jalon 2 : théorie et protocole (descendre)

24 novembre 2026 · Captain

Ce document a deux parties. La partie A est la théorie, démontrée sur papier avant tout code ; elle a été écrite
et relue avant la partie B, le protocole. Aucun calcul n'a été lancé pour l'écrire, et ni dev ni test_structural
n'ont été lus.

## En bref

- **Deux solveurs, chacun défini exactement.** D change un geste par ronde sur de vraies traces (la descente
  gloutonne du jalon 0, avec M3 à la place de l'énergie exacte). B fixe les positions de gauche à droite en lisant un
  seul gradient sur une trace floue (l'arrondi μ du jalon 0) ; avec l'énergie exacte, B est la règle μ.
- **« Vivant » a un sens exact pour chacun.** Pour D : une trace est vivante s'il reste assez de rondes pour
  atteindre une trace valide. D réussit si et seulement si aucune ronde ne tue la trace (impasse) ni ne bloque
  (creux) ; au budget juste, réussir veut dire rendre une réparation optimale. Pour B, c'est le théorème 6.4 du
  jalon −1, tel quel. Tout se calcule exactement, ronde par ronde.
- **Les tricheurs ont des niveaux démontrés.** Le hasard : d! N_opt / N^d. Un juge parfait sur les traces
  complètes : 1 à un geste, 0 au-delà (il ne range pas les traces fautives entre elles). Un solveur aveugle à la
  règle : 0 sur des paires de règles dont les premiers pas utiles diffèrent. Le plafond exact vaut 1.
- **Ce que la supervision garantit.** Des étiquettes « valide / fautive », celles de M3-S au jalon 1, admettent un
  ajustement parfait qui ne répare rien au-delà d'un geste : H4-A est un pari sur la généralisation, pas une
  conséquence des étiquettes. Dans le flou, la cible suffisante est le juge doux, et les traces exactes ne disent
  rien de ce que B fera.
- **H5 telle qu'écrite est vraie par théorème, donc vide.** Elle est remplacée (D11) par une version qui prédit vraiment : taux
  d'impasse mesuré sur une moitié des traces, réussite sur l'autre.
- **Le protocole** : quatre façons d'entraîner (rien, voisins à un geste, chemin du solveur, supervision floue),
  croisées avec D et B ; une porte à deux clauses aux niveaux démontrés (descendre plus loin qu'un juge, réparer
  selon la règle) ; tout sur le Mac.

Constats de ce document : 12 trouvés, 3 encore ouverts (des points qui se comptent à l'étape 1, sans modèle).
Les quatre choix ont été tranchés par Captain le 24/11 (D10 à D13).

Les deux relecteurs indépendants ont trouvé 4 erreurs et une dizaine de formulations trop fortes, toutes
corrigées (section « Relectures »).

## Le problème

**Ce que le jalon 2 doit dire.** Au jalon 1, M3-S a appris à *juger* une trace complète selon une règle jamais vue
(comparer 0,986 sur test_structural). Le jalon 2 demande autre chose : *réparer*. On part d'une trace fautive, on
change des gestes un par un en suivant l'énergie apprise, et le juge exact certifie la trace rendue.

**Pourquoi juger ne suffit pas, sur un exemple.** Le distributeur de café du jalon −1 (section 1) : états attente,
payé, prépare et le puits ; gestes pièce, bouton, café, attendre ; T = 5. La trace

  a⁰ = (bouton, café, attendre, attendre, attendre)

tombe dans le puits dès le premier geste (on ne peut pas appuyer sur le bouton sans avoir payé). Il faut changer
deux gestes : par exemple (attendre, attendre, attendre, attendre, attendre) est valide, et aucune trace valide
n'est à un seul geste de a⁰. Ses 15 voisins (5 positions, 3 autres gestes chacune) sont donc tous fautifs. Un juge
parfait, qui dit seulement « valide » ou « fautive », leur donne la même note qu'à a⁰ : il ne montre aucune
direction. Pourtant quatre d'entre eux sont à un seul geste d'une trace valide (le premier geste remplacé par pièce
ou attendre, ou le deuxième par pièce ou attendre : par exemple (attendre, café, …) se répare en remplaçant café
par attendre), et les onze autres non.
Pour réparer, il faut une énergie qui *range* les traces fautives entre elles, pas seulement une énergie qui les
sépare des bonnes.

C'est la remarque 6.5 du jalon −1 (« classer n'est pas détecter »), et c'est le cœur de H4 et H5. La partie A
l'établit exactement pour les solveurs que le jalon 2 utilisera.

## Partie A — Théorie

### A.0 Ce qu'on reprend

Les définitions et résultats du jalon −1 (`PhD_World_Models_JEPA/constrained-trace-ebm/jalon_m1/THEORIE_JALON_M1.md`),
cités par leur numéro :

- un alphabet Σ de n gestes (n = 6), des traces de longueur T ≤ 30, la distance de Hamming d ;
- pour une spécification S (une machine et une règle), l'automate A_S (machine × moniteur, déf. 1.2) et
  Sat_S = Sat_T(S), les traces valides de longueur T (déf. 1.3), supposé non vide ;
- la distance de réparation d_S(a) = min{d(a, a′) : a′ ∈ Sat_S} ; N_opt,S(a) le nombre de traces valides à cette
  distance (les réparations optimales) ;
- d_S est 1-lipschitzienne (lemme 5.1) ; toute trace fautive a un voisin à d_S − 1 (lemme 5.2) ; la table
  d_S(a modifiée en t par x), pour tous t et x, s'obtient par un passage avant et un passage arrière « minimum et
  addition » (section 5, `exact/dp.py::dopt_table`) ;
- la loi produit, P(q) = Q_q(Sat_S), sa multilinéarité (1.6), le gradient exact (3.2), les règles P et μ de
  l'arrondi (4.1 à 4.4), la notion de trace vivante et le théorème 6.4.

Les outils sont classiques : programmation dynamique sur automate (plus courtes distances dans les semi-anneaux,
Mohri 2002), dérivées d'un polynôme de réseau pour l'inférence (Darwiche 2003), méthode des espérances
conditionnelles, et la réparation exacte la plus courte sous automate est déjà publiée
([COFFEE](https://arxiv.org/abs/2609.35924)). Ce qui suit les applique aux solveurs du jalon 2 ; rien n'y est
présenté comme nouveau en mathématiques.

Notations nouvelles. N(a) est l'ensemble des **voisins** de a : les T(n − 1) traces qui diffèrent de a en une
seule position. On note N = T(n − 1) ; N = 150 pour T = 30. Un voisin b de a est **utile** si
d_S(b) = d_S(a) − 1, **neutre** si d_S(b) = d_S(a), **nuisible** si d_S(b) = d_S(a) + 1 (par 5.1, il n'y a pas
d'autre cas). On note U_S(a) l'ensemble des voisins utiles.

### A.1 Ce que lit M3 (vérifié dans le code)

Trois faits, lus dans `src/constrained_trace_ebm/model_v3.py` (lignes 24 à 57) et `features.py`
(`state_marginal`, ligne 279) :

1. **M3 note une trace complète.** Il reçoit à chaque pas l'événement, les étiquettes de l'état atteint et le bit
   « puits », plus la règle ; les états viennent de la machine exécutée exactement. Changer un geste peut donc
   changer aussi les états et les étiquettes qui suivent : noter un voisin, c'est réexécuter la machine sur ce
   voisin. M3 ne voit pas l'état du moniteur : il doit le suivre lui-même.
2. **M3 est causal.** Le GRU est à sens unique (`nn.GRU`, sans `bidirectional`). L'énergie est une somme
   E(a) = Σ_t e_t(a_1, …, a_t), où chaque terme ne dépend que du début de la trace.
3. **L'interface de M3 accepte des traces floues, mais M3 n'a été entraîné que sur des traces exactes.**
   `event_dist` peut être une loi q_t sur les gestes, et `state_marginal` calcule alors, de façon dérivable, la
   loi de l'état de la machine sous la loi produit (le moniteur n'y entre pas). Sur une trace exacte, les deux
   versions coïncident au bit près (`features.py`, docstring). Mais, selon le protocole R1 (« Les données
   d'entraînement ») et le journal du 23/11, M3-S n'a vu que des traces exactes, en paires « valide contre
   fautive » : rien de ce qu'il a appris ne fixe ce qu'il vaut hors des sommets (énoncé 8).
4. **Après le premier geste refusé, M3 ne voit plus la machine.** Le puits est absorbant : à partir du premier geste
   refusé, chaque pas lui montre le puits et l'événement, plus rien de la table des transitions, qu'il ne reçoit
   pas (R1, précision 3). Le lemme 3 montre que cela n'empêche pas de réparer.

La passation disait « M3 ne lit pas de traces floues ». C'est vrai pour l'entraînement, pas pour l'interface :
le solveur flou de A.2 peut tourner sur M3 tel quel, et c'est justement ce que H4 veut tester.

### A.2 Les deux solveurs : ce qui est libre, ce qu'est un choix

Le plan prévoit deux familles de solveurs (H4) : ceux qui ne regardent que de vraies traces, ceux qui descendent
dans le flou. On fixe un solveur par famille. Les deux ne voient que l'énergie E ; le juge exact n'intervient que
pour certifier, et pour arrêter la descente dès qu'une trace est valide (précédent : `exact/energies.py`).

**Solveur D, la descente à un geste (famille « vraies traces »).** C'est la descente gloutonne du jalon 0
(`energies.greedy_descent`), où l'énergie exacte est remplacée par l'énergie apprise.

- Départ : a_0 = a⁰, la trace fautive. Toutes les positions sont libres ; chaque ronde change un geste.
- Ronde j : si a_j est valide (juge exact), on rend a_j. Si j = R (le budget), on s'arrête « à court ». Sinon on
  note les N voisins de a_j et l'on prend b\* = argmin_{b ∈ N(a_j)} E(b), égalités tranchées par la position la plus
  à gauche puis par le plus petit indice de geste. Si E(b\*) ≥ E(a_j), on s'arrête sur un **creux**. Sinon
  a_{j+1} = b\*.
- **Un choix** est une paire (position, geste) : le voisin retenu.
- Budget par défaut : R = T (précédent `greedy_descent`, `max_steps=None`). Le chemin ne dépend pas de R avant
  l'arrêt ; une seule exécution donne donc la réussite à tous les budgets R ≤ T (corollaire 2).

**Solveur B, l'arrondi guidé par le gradient (famille « flou »).** C'est l'arrondi par la règle μ du jalon 0
(`exact/rounding.py::round_mu`), où −log P est remplacé par l'énergie apprise.

- Départ : la trace floue q centrée sur a⁰ avec β (déf. 2.1 du jalon −1) : q_s met le poids e^β / (e^β + n − 1)
  sur a⁰_s et 1 / (e^β + n − 1) sur chaque autre geste.
- Rondes t = 1, …, T, de gauche à droite (précédent `round_mu`). À la ronde t, les positions 1 à t − 1 sont fixées
  (lois exactes e_y), les positions t à T sont encore floues, centrées sur a⁰. On calcule le gradient g de E par
  rapport aux nombres q_t(x) (dérivée partielle ordinaire, une passe avant et une passe arrière) et l'on fixe
  x\* = argmax_x μ̂_t(x), avec

  μ̂_t(x) = − q_t(x) · ∂E/∂q_t(x),

  égalités tranchées comme dans le code : ex æquo à une tolérance relative de 1e-12 près, on garde a⁰_t s'il en
  fait partie, sinon le plus petit indice (précédent).
- **Quelle fonction on dérive.** Sur le simplexe, une dérivée partielle n'est pas intrinsèque : deux énergies égales
  sur toutes les lois peuvent avoir des dérivées partielles différentes (ajouter c (Σ_x q_t(x) − 1) décale toutes
  les dérivées en t de c, et change l'argmax de μ̂ puisque les q_t(x) diffèrent). B est donc défini pour une
  fonction précise sur les tableaux positifs (R₊)^{T×n} : pour L2, le polynôme P du jalon −1 (1.6) ; pour M3, le
  graphe de calcul entier q ↦ M3(q, state_marginal(q), S), tel que le code le dérive (ReLU : la convention de
  PyTorch aux points anguleux).
- **Un choix** est le geste fixé à la position t. Les positions libres sont celles qui ne sont pas encore fixées.
- À la fin, la trace est complète ; le juge exact la certifie ou le solveur rend « rien ».

Pourquoi cette forme de μ̂ : pour l'énergie exacte E = −log P, ∂E/∂q_t(x) = −P_{t,x}(q) / P(q) (par 1.6 et
3.2 a, P est linéaire en q_t), donc μ̂_t(x) = q_t(x) P_{t,x}(q) / P(q) = μ_t(x), pourvu que P(q) > 0 : **le
solveur B avec l'énergie exacte est la règle μ du jalon −1** (théorème 4.4), au départage près (`round_mu` tranche
à 1e-12 près, l'énoncé à l'égalité exacte ; les deux ne diffèrent que sur des scores presque égaux). Si l'on
multiplie E par une constante positive, les μ̂ sont multipliés par elle et leur argmax ne change pas : le choix ne
dépend pas de l'échelle de l'énergie, qui est arbitraire pour M3. La forme en logits, q_t(x) − ∂E/∂z_t(x), vaut
aussi μ pour −log P (3.2 c) mais dépend de l'échelle : on ne la retient pas.

Ce que B ne fait pas : il ne réexécute pas la machine sur des traces exactes voisines ; il lit tout dans un seul
gradient, sur des traces floues que M3 n'a jamais vues.

### A.3 Vivant, impasse, creux : le solveur D

Pour l'arrondi du jalon −1, « vivant » voulait dire : une affectation partielle admet une suite valide. Le
solveur D ne fixe rien ; il déplace une trace complète. La bonne notion tient compte du nombre de gestes qu'il
reste le droit de changer.

**Définition 1 (configuration vivante).** Une configuration (a, ρ), où a est une trace et ρ ≥ 0 le nombre de
rondes restantes, est **vivante** si d_S(a) ≤ ρ (une trace valide est encore atteignable en ρ changements), et
**morte** sinon. Dans une exécution de budget R, la ronde j part de la configuration (a_j, R − j). Une ronde qui
part d'une configuration vivante avec a_j fautive est une **ronde vivante**. Elle finit de l'une de trois façons :

- un **pas qui garde en vie** : (a_{j+1}, R − j − 1) est vivante ;
- une **impasse** : (a_{j+1}, R − j − 1) est morte ;
- un **creux** : le solveur s'arrête, aucun voisin n'ayant une énergie strictement plus basse.

**Lemme 1 (on ne ressuscite pas).** Si (a, ρ) est morte et ρ ≥ 1, alors (b, ρ − 1) est morte pour tout voisin b.

*Démonstration.* d_S(b) ≥ d_S(a) − 1 (lemme 5.1) > ρ − 1. ∎

**Lemme 2 (on n'est jamais acculé).** Si (a, ρ) est vivante et a fautive, alors ρ ≥ 1 et a a un voisin b avec
(b, ρ − 1) vivante.

*Démonstration.* a fautive donne d_S(a) ≥ 1, donc ρ ≥ d_S(a) ≥ 1. Le voisin b du lemme 5.2 vérifie
d_S(b) = d_S(a) − 1 ≤ ρ − 1. ∎

**Lemme 3 (un pas utile avant le premier début mort).** Soit a⁰ fautive et s la première position telle que le début
(a⁰_1, …, a⁰_s) n'a aucune suite valide (elle existe, puisque le début complet est mort). Alors a⁰ a un voisin
utile qui change une position t ≤ s.

*Démonstration.* Soit a\* une réparation optimale. Si a\* coïncidait avec a⁰ sur 1..s, son début serait mort et a\*
ne serait pas valide. Elle diffère donc de a⁰ en une position t ≤ s, et le voisin qui met a\*_t en t est utile
(démonstration de l'énoncé 3 : tout ordre des changements vers a\* ne fait que des pas utiles). ∎

Pour M3 : le premier geste refusé par la machine rend le début mort, donc s est au plus sa position. Un pas utile
existe toujours là où M3 voit encore la machine (A.1, point 4) : on ne lui demande rien d'invisible. Cela ne dit
pas qu'il le trouvera.

**Énoncé 1 (réussite si et seulement si ni impasse ni creux).** On suppose Sat_S non vide et a⁰ fautive. Soit E une
énergie quelconque (apprise ou non) et R un entier avec R ≥ d_S(a⁰). Le solveur D de budget R rend une trace valide si et seulement si aucune de ses rondes vivantes ne
finit par une impasse ou par un creux.

*Démonstration.* La configuration de départ (a⁰, R) est vivante. (⇐) Si aucune ronde vivante ne finit mal, toutes
les rondes partent de configurations vivantes, par récurrence. L'exécution s'arrête de l'une de trois façons. Un
creux est exclu par hypothèse. Si elle atteint j = R, la configuration (a_R, 0) est vivante, donc d_S(a_R) = 0 et
a_R est valide : elle aurait été rendue. Il reste l'arrêt sur une trace valide. (⇒) Un creux rend « rien ». Si la
ronde j finit par une impasse, (a_{j+1}, R − j − 1) est morte, et par le lemme 1 toutes les configurations
suivantes le sont ; une configuration morte (a_i, R − i) a d_S(a_i) > R − i ≥ 0, donc a_i est fautive : le
solveur ne rend jamais de trace valide, et finit à court ou sur un creux. ∎

Le lemme 2 dit que l'échec n'est jamais forcé : à chaque ronde vivante, au moins un voisin garde en vie. L'échec
se date donc à une ronde précise, comme au jalon −1 (6.4) : la première impasse ou le premier creux.

**Corollaire 1 (budget exact = réparation optimale).** Avec R = d_S(a⁰), une ronde vivante j part d'une trace à
distance exactement R − j de Sat_S (car d_S(a_j) ≥ d_S(a⁰) − j par 5.1). Un pas garde en vie si et seulement s'il
est utile ; neutre ou nuisible, c'est une impasse. Si le solveur réussit, il rend une trace valide à distance
exactement d_S(a⁰) de a⁰ : une réparation optimale.

*Démonstration.* La première phrase est la définition 1 avec d_S(a_j) ≥ R − j. Si le solveur réussit, tous ses pas
sont utiles, il en fait R, et la trace rendue est à distance au plus R = d_S(a⁰) de a⁰, donc exactement. ∎

À un budget R > d_S(a⁰), un pas neutre n'est pas forcément une impasse : il consomme seulement une ronde de marge.

**Corollaire 2 (une exécution donne tous les budgets).** Le chemin a_0, a_1, … ne dépend pas de R tant que le
solveur ne s'est pas arrêté. Exécuté une fois avec R = T, il réussit au budget R′ ≤ T si et seulement s'il atteint
une trace valide en au plus R′ rondes sans creux avant. En particulier, la **réussite optimale** (succès au budget
d_S(a⁰)) et la **réussite** (succès au budget T) se lisent sur la même exécution.

**Calcul exact.** À chaque ronde, la table d_S(a_j modifiée en t par x), pour tous t et x, coûte un passage avant
et un passage arrière sur A_S (O(T · |Q| · n)) : elle classe *tous* les voisins (utile, neutre, nuisible), et donc
le voisin choisi. Les creux se lisent sur l'énergie seule. Rien n'est estimé.

### A.4 Vivant, impasse : le solveur B

Le solveur B fixe une position par ronde, la position étant choisie dans l'ordre et le geste par une règle
quelconque. **Le théorème 6.4 du jalon −1 s'applique donc tel quel** : B rend une trace valide si et seulement si
aucun geste fixé n'est une impasse, une impasse en t étant un geste x tel que le début (y_1, …, y_{t−1}, x) n'a
aucune suite valide. Par la proposition 6.2, c'est exact : depuis l'état δ\*(ι, y_1 … y_{t−1} x), existe-t-il un
chemin d'exactement T − t gestes vers F ? Le passage arrière de A_S le dit pour tous les x en une fois.

**Énoncé 2 (B au budget optimal).** Notons, pour un début fixé y = (y_1, …, y_t),
D(y) = d(y, a⁰_{1..t}) + B_t(δ\*(ι, y)), où B_t(j) est le plus petit nombre de désaccords avec a⁰_{t+1..T} d'une suite
qui mène de l'état j (au temps t) dans F (+∞ s'il n'y en a pas). Alors D(y) est la plus petite distance à a⁰ d'une
trace valide qui commence par y ; D(∅) = d_S(a⁰) ; et B rend une réparation optimale si et seulement si chaque geste
fixé garde D égal à d_S(a⁰).

*Démonstration.* Une trace valide qui commence par y se coupe en y et une suite qui mène de δ\*(ι, y) dans F ; sa
distance à a⁰ est d(y, a⁰_{1..t}) plus celle de la suite, minimale en B_t (c'est le passage arrière « minimum et
addition » de la section 5). Toute trace valide qui prolonge y prolonge l'un des (y, x), donc
D(y) = min_x D(y, x) : D ne peut que rester égal ou monter. À la fin, D est la distance de la trace rendue si elle
est valide, +∞ sinon. Elle est optimale si et seulement si D n'a jamais monté. ∎

Une ronde de B est donc une **impasse d'optimalité** si elle fait monter D, et une **impasse de validité** si elle
rend D infini. Les deux se lisent par le même passage arrière. Ce n'est pas un résultat nouveau : c'est la preuve
du théorème 4.4 (ii) du jalon −1, restreinte aux débuts, et l'équivalent exact du compteur du théorème 4.3.
Attention au mot « budget » : pour B, c'est un rayon de Hamming autour de a⁰ (B fait toujours T rondes) ; pour un
rayon R ≥ d_S(a⁰), le critère est de garder D ≤ R.

### A.5 Les niveaux démontrés des tricheurs, et le plafond exact

Trois repères, chacun démontré, puis le plafond.

**Énoncé 3 (le hasard, solveur D).** Le solveur qui prend à chaque ronde un voisin au hasard (loi uniforme sur
N(a_j), sans test de creux, arrêt au juge) réussit au budget d_S(a⁰) = d avec la probabilité exacte

  p_hasard(a⁰) = d! · N_opt,S(a⁰) / N^d.

*Démonstration.* Par le corollaire 1, il réussit au budget d si et seulement si ses d pas sont tous utiles, et il
arrive alors sur une réparation optimale a\*. Un chemin de d pas utiles de a⁰ à a\* change chacune des d positions où
a⁰ et a\* diffèrent exactement une fois, vers la valeur de a\* : d pas qui changent chacun une position ne peuvent
corriger d désaccords qu'ainsi. Réciproquement, tout ordre de ces d positions donne un chemin de pas utiles : après
j changements vers a\*, la trace c est à distance d − j de a\*, donc d_S(c) ≤ d − j, et d_S(c) ≥ d − j par 5.1.
Les chemins utiles sont donc exactement les paires (a\*, ordre des positions), soit d! · N_opt chemins, chacun de
probabilité N^{−d}. ∎

Exemple : T = 30, d = 1 : N_opt / 150. À d = 2 : exactement 2 N_opt / 22 500. C'est une référence, pas un
plancher : une énergie mal faite peut faire moins bien (un creux immédiat donne 0). La formule ne vaut qu'au budget
d ; à un budget plus large, le hasard réussit davantage. Elle se calcule trace par trace (`dp.dopt` rend déjà
N_opt).

**Énoncé 4 (le juge parfait est un plateau, solveur D).** Soit E\* l'énergie du juge parfait sur les traces
complètes : E\*(a) = 0 si a est valide, 1 sinon. Pour a⁰ fautive, le solveur D avec E\* réussit, quel que soit le
budget R ≥ 1, si et seulement si d_S(a⁰) = 1. Plus généralement, toute énergie constante sur les traces fautives
échoue sur toute trace à d_S ≥ 2.

*Démonstration.* Si d_S(a⁰) = 1, a⁰ a un voisin valide, d'énergie 0 < 1 = E\*(a⁰) : la première ronde le prend, et
le juge le rend. Si d_S(a⁰) ≥ 2, tout voisin b a d_S(b) ≥ 1 (5.1), donc est fautif, donc E(b) = E(a⁰) : aucun voisin
n'est strictement plus bas, et la première ronde finit sur un creux. ∎

C'est l'exemple du café, rendu exact : un juge parfait se descend sur un geste, pas sur deux. **Le niveau du juge
parfait, à d ≥ 2, est 0.** Cela vaut pour ce juge à deux valeurs ; un score qui sépare parfaitement les bonnes
traces des mauvaises peut aussi varier entre traces fautives, et c'est cela qu'on espère de M3.

**Énoncé 5 (aveugle à la règle, les deux solveurs).** Soient S et S′ deux spécifications sur la même machine, qui
ne diffèrent que par la règle, et a⁰ fautive pour les deux. On suppose que les premiers pas utiles sont disjoints :
U_S(a⁰) ∩ U_S′(a⁰) = ∅. Soit un solveur D ou B **aveugle à la règle par construction** : son énergie, son départ
(pour B, un β fixé, pas β_S), son départage et son éventuel tirage ne dépendent pas de la règle ; seul le juge la
lit. « Réussite optimale » veut dire, pour D, réussite au budget d_S(a⁰) (corollaire 1), et pour B, une trace rendue
à distance d_S(a⁰). M3 reçoit la règle : l'énoncé ne s'applique pas à lui, mais à son contrôle sans règle.

1. S'il est déterministe, il ne peut pas réussir de façon optimale sous S et sous S′ à la fois.
2. S'il tire au hasard (égalités, bruit) selon une loi qui ne dépend pas de la règle, la somme de ses deux
   probabilités de réussite optimale est au plus 1 : leur moyenne est au plus 1/2.

*Démonstration.* Solveur D : a⁰ est fautive pour les deux règles, donc le juge ne l'arrête pas à la ronde 0, et son
premier choix (et le test de creux) ne dépend que de E : il est le même sous S et sous S′ (en loi, s'il tire au
hasard). Par le corollaire 1, la réussite optimale sous S exige que ce premier pas soit dans U_S(a⁰), et sous S′
dans U_S′(a⁰). Ces ensembles sont disjoints : le point 1 suit, et pour le point 2,
P(succès_S) + P(succès_S′) ≤ P(pas ∈ U_S) + P(pas ∈ U_S′) = P(pas ∈ U_S ∪ U_S′) ≤ 1.
Solveur B : il n'appelle le juge qu'à la fin, donc sa trace rendue ne dépend pas de la règle. Une réparation
optimale a\* pour S et pour S′ à la fois aurait d(a⁰, a\*) = d_S(a⁰) = d_S′(a⁰), et le premier pas de n'importe quel
ordre de ses changements serait dans U_S(a⁰) et dans U_S′(a⁰) (démonstration de l'énoncé 3), ce qui contredit
l'hypothèse. Les réparations optimales sont donc disjointes, et l'on conclut de même. ∎

C'est le pendant, pour la réparation, de l'énoncé 6 du jalon 1 (le niveau de « relier »). Conséquence : sur un
registre de paires (a⁰, S, S′) à premiers pas disjoints, **la part des paires réparées de façon optimale des deux
côtés vaut exactement 0 pour tout solveur déterministe aveugle à la règle.** Pour les budgets plus larges, rien de
tel : un solveur aveugle peut errer et finir par tomber sur une trace valide pour l'une ou l'autre règle.

**Le plafond exact.** Avec les énergies exactes, les deux solveurs atteignent 1, par théorème :

| Solveur | Énergie exacte | Ce qui est garanti | Mesuré au jalon 0 (463 traces, d_S 1 à 3) |
| --- | --- | --- | --- |
| D | d_S | réussite optimale en exactement d_S rondes, aucun creux (théorème 5.3) | 463 / 463 |
| D | E_β, β > log\|Sat_S\| | idem : réussite optimale en exactement d_S rondes (corollaire 5.4) | β = 6 : 463 / 463, sans garantie à cette valeur |
| B | −log P, β > log\|Sat_S\| | réussite optimale (théorème 4.4 ii) ; B est alors la règle μ (A.2) | β = 6 : 463 / 463 |

Deux réserves. Ces théorèmes valent pour l'automate A_S ; que le juge `oracle.check` soit bien cet automate sur le
corpus du jalon 1 (délais jusqu'à 12, propriétés « jamais ») est l'hypothèse H0 du jalon −1, contrôlée sur trois
spécifications du corpus v2 seulement : elle se recontrôle sur le nouveau registre (protocole, contrôles semés).
Et β = 6 n'est pas garanti (log|Sat| va de 11 à 50 sur le corpus v2) : le plafond de B se lit à
β_S = log|Sat_S| + 1 (`rounding.beta_star`), β = 6 étant rapporté.

Les énergies écrites à la main (E_conf, le nombre de gestes refusés ; E_β) ne sont pas des tricheurs : elles
demandent l'automate compilé. Elles disent ce que coûte de ne pas le compiler (jalon 0 : E_conf répare 97,4 %).

### A.6 Ce que la supervision garantit, et ce qu'elle ne garantit pas (H4)

H4 oppose deux façons de rendre une énergie descendable : l'entraîner sur les voisins à un geste des traces du
jeu de données (A, leçon de CRAM), ou lui donner des étiquettes exactes là où le solveur passe vraiment, et, pour
les solveurs flous, superviser aussi les traces floues (B, leçons d'EBR et distillation de L2). Trois énoncés
disent ce que chaque supervision peut garantir à elle seule.

**Énoncé 6 (une supervision qui ne voit les distances que jusqu'à D).** Notons ℓ_D(a) = min(d_S(a), D) : l'étiquette
qui distingue les distances 0, 1, …, D − 1 et met tout le reste dans « D ou plus ». On suppose que chaque contrainte
d'entraînement est une marge E(a) + m < E(b) entre deux traces avec ℓ_D(a) < ℓ_D(b). Alors l'énergie
E_D = m′ · ℓ_D, avec m′ > m, satisfait toutes les contraintes, et le solveur D avec E_D (budget R ≥ d_S(a⁰)) réussit
si et seulement si d_S(a⁰) ≤ D.

*Démonstration.* Si ℓ_D(a) < ℓ_D(b), alors ℓ_D(a) ≤ ℓ_D(b) − 1, donc E_D(a) + m < E_D(a) + m′ ≤ E_D(b). Si
d_S(a⁰) = k ≤ D : sur les traces à d_S ≤ D, E_D = m′ d_S ; les voisins de a⁰ sont à d_S ≥ k − 1 (5.1), et ceux à
k − 1 existent (5.2) et ont l'énergie la plus basse, strictement sous E_D(a⁰) : le pas choisi est utile. Par
récurrence, le solveur atteint Sat_S en k rondes, sans creux. Si k ≥ D + 1 : ℓ_D(a⁰) = D, et tout voisin a
d_S ≥ k − 1 ≥ D, donc ℓ_D = D et la même énergie : la première ronde finit sur un creux. ∎

Trois cas qui en découlent :

- **Des étiquettes « valide / fautive »**, sur des traces à n'importe quelle distance, c'est D = 1 : il existe un
  ajustement parfait qui échoue partout à partir de deux gestes (c'est l'énoncé 4). C'est le cas de **M3-S tel
  qu'il sort du jalon 1** : ses paires sont toutes « valide contre fautive ». Tout ajustement parfait n'échoue pas :
  m′ · d_S satisfait aussi ces marges et répare à toute distance.
- **Les voisins à un geste des traces valides**, même avec leurs distances exactes, sont à d_S ≤ 1 : encore D = 1.
- **Les voisins à un geste de traces à distance au plus D₀**, avec distances exactes, sont à d_S ≤ D₀ + 1 : avec
  D = D₀ + 1, il existe un ajustement parfait qui échoue dès d_S = D₀ + 2.

Ce que cela veut dire pour H4. Aucune supervision confinée près des données ne garantit, à elle seule, la
descente loin des données : il existe toujours un ajustement parfait qui s'arrête au bord. Si l'hypothèse A est
vraie (réussite qui ne dépend pas de la distance), cela vient d'autre chose que les étiquettes : l'architecture,
l'optimisation, la régularisation ou la structure des données. Ce n'est pas impossible : la somme d'énergies par
geste de M3 peut, par exemple, compter les fautes. Mais c'est un pari, que la mesure tranche, pas un théorème. Le
raisonnement (un ajustement parfait qui plafonne) est classique ; seule son application à ce banc est propre au
projet.

**Remarque (étiquettes sur le chemin du solveur).** La supervision B (« deux phases ») exécute le solveur, étiquette
exactement les traces qu'il visite et réentraîne. Par l'énoncé 1, la seule chose qui compte est que, dans chaque
configuration visitée, le voisin du haut garde en vie et soit strictement plus bas. Une énergie qui y parvient sur
tous les états que son propre solveur visite réussit sur ces traces ; c'est tout ce qui est démontré. Rien ne
garantit la convergence des phases, ni la réussite sur des traces ou des règles nouvelles. Cette idée d'entraîner
sur les états que la politique apprise visite, étiquetés par un expert exact, est celle de DAgger
([Ross, Gordon et Bagnell, AISTATS 2011](https://arxiv.org/abs/1011.0686)), dont les garanties demandent des
hypothèses qu'on ne vérifie pas ici ; [Energy-Based Reasoners](https://arxiv.org/abs/2611.08977) fournit un
précédent d'entraînement d'une énergie sur les trajectoires qu'elle induit, avec une autre procédure (descente
latente, rétropropagation tronquée). Rien de cela n'est nouveau ici.

**Énoncé 7 (le score de validité, prolongé dans le flou, donne le juge doux).** Le prolongement probabiliste du
score de validité 1[a valide] à une trace floue q est sa moyenne sous la loi produit :
Σ_a Q_q(a) · 1[a valide] = P(q) (celui du juge parfait E\* = 1[a fautive] est 1 − P). Le −log de ce prolongement
est l'énergie exacte L2 (le juge doux, la « semantic loss » de
[Xu et al., ICML 2018](https://arxiv.org/abs/1711.11157), ici pour des variables à n valeurs). Avec elle, et le
polynôme P comme fonction dérivée (A.2), le solveur B est la règle μ, qui réussit toujours et, si
β > log|Sat_S|, de façon optimale (théorème 4.4).

*Démonstration.* La première égalité est la définition de P (1.4). Le reste est A.2 et le théorème 4.4. ∎

« Prolongement naturel » est un choix, pas un théorème. Les énoncés 4 et 7 mettent côte à côte les deux familles :
sur de vraies traces, le juge parfait est un plateau ; dans le flou, le même score de validité, moyenné puis passé
au −log, est le plafond. C'est la forme exacte de la prédiction B de H4 : pour un solveur flou, **une cible
suffisante** est −log P sur les traces floues, et c'est ce que vise la « distillation de L2 ». Rien ne montre que
ce soit la seule. Et une distillation qui n'apprend que les *valeurs* de −log P sur les lois ne fixe pas, à elle
seule, les dérivées partielles que lit B (A.2) : c'est une raison de plus de mesurer.

**Énoncé 8 (les traces exactes ne disent rien du flou).** Soit E une énergie dérivable sur (R₊)^{T×n}, et q⋆ une
trace floue où la position t est encore libre, avec u⋆ = q⋆_t(x₀) dans ]0, 1[. Pour tout geste x₀, il existe une
énergie E′ égale à E sur toutes les traces exactes et telle que la règle μ̂ de B, appliquée à E′ en q⋆, choisit x₀
en t. En recommençant à chaque ronde, on peut imposer à B une trace rendue quelconque, même fautive.

*Démonstration.* Posons u = q_t(x₀), h(q) = u (1 − u)(u − u⋆) et E′ = E − c · h, avec c > 0. Sur une trace exacte,
u vaut 0 ou 1, donc h = 0 et E′ = E. h ne dépend que de q_t(x₀), et sa dérivée en u⋆ vaut u⋆(1 − u⋆). Donc en q⋆,
μ̂′_t(x) = μ̂_t(x) pour x ≠ x₀, et μ̂′_t(x₀) = μ̂_t(x₀) + c · u⋆² (1 − u⋆), qui l'emporte pour c assez grand. Pour
la seconde phrase, on ajoute une telle perturbation par ronde ; chacune ne dépend que de sa position, et s'annule
quand cette position est fixée. ∎

Conséquence : les valeurs d'une énergie sur les traces exactes ne déterminent pas les choix de B. Ce n'est pas dire
que M3 ne contraint rien : son architecture (réseau lisse, causal) restreint ses prolongements, et l'énoncé ne dit
rien d'une classe aussi restreinte. La prédiction B de H4 (« au niveau du hasard sans supervision floue ») n'est
donc pas démontrée ; elle est plausible et mesurable. L'argument lui-même est classique.

### A.7 Le taux d'impasse, et pourquoi H5 doit être reformulée

**Définition 2 (taux d'impasse sur le chemin du solveur).** Pour un solveur, une énergie, et un budget R ≥ d_S(a⁰) :
parmi les rondes vivantes, la part qui finit par une impasse, et (solveur D seulement) la part qui finit par un
creux. Pour D au budget optimal, une impasse est un pas neutre ou nuisible (corollaire 1). Pour B, on distingue
l'impasse de validité et l'impasse d'optimalité (énoncé 2). Les rondes qui suivent la première impasse partent de
configurations mortes et ne sont pas comptées : l'échec dans le budget y est déjà forcé (un pas peut encore y être
géométriquement utile). Si R < d_S(a⁰), aucune ronde n'est vivante et le taux n'est pas défini.

**Le problème de H5 telle qu'écrite.** H5 dit : « le taux d'impasse prédit, cas par cas, la réussite de la
réparation ». Avec la définition 2, c'est vrai par théorème et donc vide : par l'énoncé 1, une trace est réparée si
et seulement si son chemin n'a ni impasse ni creux. Ce taux ne *prédit* pas la réussite, il la *contient* (avec le
taux de creux : une énergie constante échoue sur un creux sans aucune impasse).

**Définition 3 (taux d'impasse sur le chemin exact).** Pour une trace a⁰, on fixe un chemin de réparation optimal
par une règle qui ne dépend pas de l'énergie apprise : celui du solveur D avec l'énergie exacte d_S (c_0 = a⁰, c_1,
…, c_d valide ; égalités comme dans D). Pour chaque état c_j, j = 0 à d − 1, on regarde le voisin que l'énergie
apprise préfère en c_j : utile, neutre, nuisible, ou creux. Le **taux d'impasse sur le chemin exact** est la part
des états où ce n'est pas un pas utile.

Ce taux, calculé sur la *même* trace que la réussite, ne s'en détache pas : tant que le solveur suit le chemin exact,
les deux mesures regardent les mêmes états. Exemple : Sat = {11}, a⁰ = 00, chemin exact 00 → 10 → 11, avec
E(00) = 3, E(10) = 1, E(01) = 4. Si E(11) = 0, D réussit et le taux en c_1 = 10 vaut 0 ; si E(11) = 2, D s'arrête
sur un creux en 10 et le taux vaut 1. Exclure c_0 ne suffit donc pas.

**La forme qui prédit vraiment.** On sépare les traces : pour chaque machine, le registre se coupe en deux moitiés
tirées au hasard (graine écrite d'avance). Le taux d'impasse sur le chemin exact se mesure sur la moitié X, la
réussite du solveur sur la moitié Y : aucune trace ne sert aux deux. La question devient : **sur une machine et une
règle jamais vues, le taux d'impasse mesuré sur quelques traces prédit-il la réussite sur les autres, mieux que le
score de détection mesuré sur les mêmes traces X et mieux que le seul nombre de gestes ?** C'est la reformulation
proposée en partie B (D11). La version d'origine reste rapportée comme contrôle : elle doit coller à 100 % à
la réussite (énoncé 1), et c'est un contrôle semé du code.

**« Le gain du gradient »**, dans H5, n'est défini nulle part dans le plan. C'est un trou. La partie B le remplace
par une mesure rapportée : réussite et coût de B (un gradient par ronde) contre D (N évaluations par ronde), avec la
même énergie.

### A.8 Le coût

L'unité est celle du jalon 0 : une passe avant de l'énergie sur une trace (une évaluation), une passe avant et
arrière comptant pour 3 par convention (`rounding.py` inscrit 3T pour l'arrondi). C'est une unité de compte, pas
un coût mesuré : propagations d'états, lots, réutilisation des débuts et appels au juge se rapportent à part, en
secondes.

- **D** : N évaluations par ronde évaluée, y compris celle qui constate un creux, plus la note de a⁰ : 1 + N · r
  pour r rondes évaluées. À T = 30 : 151 pour une ronde, 751 pour cinq. Un échec qui va jusqu'au budget T coûte
  1 + N · T = 4 501. Le nombre de rondes n'est pas le nombre de gestes à changer : une descente peut faire un détour.
- **B** : 3 par ronde, T rondes, soit 3T = 90 à T = 30, quel que soit le nombre de gestes.

Le rapport D / B vaut (1 + N r) / 3T : environ 1,7 pour une ronde et 8,3 pour cinq, à T = 30 ; jusqu'à 50 pour un
échec au budget T. Ce ne sont pas des secondes. La thèse (§5) parle d'un à deux ordres de grandeur contre
l'*échantillonnage* ; D n'échantillonne pas, il énumère les voisins. Ces chiffres découlent des définitions, ce ne
sont pas des mesures.

### A.9 Ce que la théorie ne dit pas

- Si M3, ou une de ses versions réentraînées, range les traces fautives par distance. Elle dit seulement que les
  étiquettes « valide / fautive » ne l'y obligent pas (énoncé 6).
- Ce que M3 fait sur des traces floues (énoncé 8).
- Si les registres de paires de l'énoncé 5 sont assez grands sur ce corpus : leur taille se compte, sans modèle,
  à la première étape du protocole.
- Si l'hypothèse H0 tient sur le corpus du jalon 1 : elle se contrôle.
- Rien sur les délais 10 à 12 (limite déclarée D9) ni sur des règles d'une autre forme.
- Tout ce qui est écrit ici est démontré sur papier et relu par deux relecteurs indépendants (section
  « Relectures ») ; aucun calcul ne l'a encore contrôlé. Les contrôles semés de la partie B le feront avant tout
  modèle.

## Partie B — Protocole

Une question, deux hypothèses du plan : une énergie apprise qui lit la règle peut-elle se descendre loin des
données (H4), et qu'est-ce qui prédit qu'elle y arrive (H5) ? Tout ce qui n'est pas écrit ici suit le protocole
R1 du jalon 1.

### Ce qui s'applique déjà (précédents)

- **P6 (Captain, 15/11)** : questions, mesures, contrôles, analyses et prédictions de signe et d'ordre écrits
  d'avance ; des seuils seulement là où un théorème les donne ; un jeu de test en quarantaine.
- **R1 (23/11)** : trois graines moyennées par trace ; intervalles à 95 % par bootstrap sur les machines
  (2 000 tirages), graines et bras rééchantillonnés ensemble pour les comparaisons appariées ; float64 sur le Mac ;
  chaque test prouvé dans les deux sens ; tout réglage daté au journal ; ce protocole commité avant toute lecture
  de dev (son commit est son horodatage).
- **D9** : les délais 10 à 12 restent une limite déclarée, hors du jalon 2.
- **Jalon 0** : la descente gloutonne (`energies.greedy_descent`) et l'arrondi μ à β = 6 (`rounding.round_mu`)
  sont les solveurs de référence ; l'énergie écrite à la main est la rivale de chaque mesure de réparation
  (recommandation du rapport du jalon 0).
- **Point de départ** : M3-S du jalon 1, ses trois graines (10 377 paramètres, noms mélangés).

### Les données

- **Machines.** fit pour l'entraînement ; dev pour explorer et choisir le bras ; un jeu de test scellé, lu une
  seule fois. test_structural a déjà été lu au jalon 1 : il n'est plus vierge. Par défaut, un nouveau jeu scellé
  de machines est tiré par le même générateur, avec une graine écrite ici avant le tirage (D10).
- **Le registre de réparation.** Pour chaque machine et chaque règle d'un partage : des traces valides de
  longueur 22 et 30, puis k positions tirées au hasard, chacune remplacée par un autre geste tiré au hasard ; on
  garde la trace si d_S vaut exactement k, pour k = 1 à 5. Le même nombre c de traces par case (machine, k,
  longueur). Les traces valides sont celles du corpus du jalon 1 (D14). Le nombre c se fixe à l'étape 1, en
  comptant sur fit les cases qu'on peut remplir, sans aucun modèle, et s'écrit au journal avant dev.
- **Ventilations.** Par k, par longueur, par délai (vus 4, 5, 6, 8, 9 ; jamais vu 7), et par sorte de faute de a⁰
  (geste refusé par la machine, « jamais », délai), lue par le juge exact.
- **Les moitiés X et Y.** Le registre de chaque machine est coupé en deux moitiés, par une graine écrite au journal
  à l'étape 1 ; elles ne servent qu'à H5 (A.7).
- **Le registre de paires (énoncé 5).** Pour chaque trace a⁰ du registre de réparation et sa règle S, les règles
  échangées S′ du jalon 1 (déclencheur remplacé, ou réponse remplacée). On garde (a⁰, S, S′) si a⁰ est fautive
  sous S′, si d_S′(a⁰) ≤ 5, et si U_S(a⁰) ∩ U_S′(a⁰) = ∅. Sa taille se compte à l'étape 1 sur fit et dev, sans
  modèle. Si les paires couvrent moins de la moitié des machines de dev (10 sur 19), pour le déclencheur ou pour la
  réponse, la clause G2 est rapportée sans être exigée, et Captain en est averti avant toute lecture (D15).

### Les façons d'entraîner (les bras de H4)

Même architecture que M3-S, trois graines, repris des poids M3-S du jalon 1 (graine i vers graine i), entraînés
sur fit seulement. Chaque bras garde les paires du jalon 1 dans son mélange, pour ne pas perdre la lecture de la
règle ; la part du mélange, le nombre de pas et le reste se fixent sur fit (test d'ajustement), au journal, avant
dev.

| Bras | Ce qu'on ajoute | Ce qu'il teste |
| --- | --- | --- |
| A0 | rien : M3-S tel qu'il sort du jalon 1 | le départ ; énoncé 6 : aucune garantie à d ≥ 2 |
| A1 | voisins à un geste : pour une trace valide a de fit et un voisin fautif b, la marge E(a) + m < E(b) | H4, hypothèse A (leçon de CRAM) |
| A2 | étiquettes sur le chemin du solveur : à partir de A1, on exécute D sur un registre de réparation de fit ; à chaque ronde vivante qui finit mal, la marge E(u) + m < E(b\*) entre un voisin utile u et le voisin choisi b\* (ou a_j, sur un creux) ; on réentraîne, en plusieurs phases | H4, hypothèse B, vraies traces (leçon d'EBR, idée « deux phases » du 06/09) |
| A3 | supervision floue : à partir de A0, on ajoute sur des traces floues q centrées sur des traces de fit (β tiré, positions fixées tirées) une perte de régression de E(q) vers −log P(q) | H4, hypothèse B, flou (distillation de L2, validée le 06/09) |
| M3-S-sans-règle | la recette du bras retenu, règle masquée | le repère de l'énoncé 5 ; dit combien de la réparation se fait sans lire la règle |

Le nombre de phases de A2 et la loi des traces floues de A3 se fixent sur fit. −log P vaut +∞ sur une trace
exacte fautive : A3 ne régresse que sur des traces floues intérieures.

### Les solveurs et les contrôles

Chaque bras est lu avec les deux solveurs de A.2 : D (budget T, une exécution) et B (β = 6, précédent du
jalon 0 ; un β choisi sur fit dans {1, 2, 4, 6} est rapporté à part pour les bras sans supervision floue, dont
l'échelle n'est pas celle de −log P).

| Contrôle | Solveur | Niveau |
| --- | --- | --- |
| d_S (exact) | D | 1, réussite optimale (théorème 5.3) : plafond |
| −log P à β_S = log\|Sat_S\| + 1 (exact) | B | 1, réussite optimale (théorème 4.4) : plafond ; β = 6 rapporté |
| E_β, β = 6 | D | mesuré ; écrit à la main |
| E_conf | D | mesuré ; écrit à la main (jalon 0 : 97,4 %) |
| Juge parfait E\* | D | 1 à un geste, 0 au-delà (énoncé 4) |
| Hasard | D | d! N_opt / N^d, trace par trace (énoncé 3) |
| M3-S-sans-règle | D et B | 0 sur la réparation optimale des deux côtés d'une paire (énoncé 5) |

### Les mesures

1. **Sûreté** : toute trace rendue est valide. Vraie par construction (le juge certifie) ; vérifiée.
2. **Réussite optimale** (budget d_S) et **réussite** (budget T), par k de 1 à 5 et par ventilation.
3. **Qualité** : d(a⁰, trace rendue) / d_S(a⁰), sur les réussites.
4. **Coût** : nombre d'évaluations (A.8) et secondes, par trace réussie.
5. **Taux d'impasse** sur le chemin du solveur (définition 2) ; pour D, taux de creux ; ronde de la première
   impasse. **Taux d'impasse sur le chemin exact** (définition 3).
6. **Réparer selon la règle** : J_rep, la part des paires du registre réparées de façon optimale sous S et sous S′,
   à part pour le déclencheur et pour la réponse.
7. **Repère de détection** : l'AUROC du jalon 1 par sorte de faute, pour chaque bras.

### La porte

Sur dev, puis sur le jeu scellé ; solveur D ; trois graines moyennées par trace ; borne basse du bootstrap par
machine. Conformément à P6, chaque barre est le niveau démontré d'un tricheur.

- **G1, descendre plus loin qu'un juge** : réussite optimale, moyenne à poids égaux sur k = 2 à 5, borne basse
  au-dessus de 0, le niveau du juge parfait (énoncé 4) ; le hasard est encore plus bas (énoncé 3). Une machine qui n'a pas toutes les valeurs de k est notée sur celles qu'elle a (D16).
- **G2, réparer selon la règle** : J_rep, pour le déclencheur et pour la réponse, borne basse au-dessus de 0
  (énoncé 5).

Ces barres sont basses, et c'est assumé, comme en R1 : les franchir dit que l'énergie n'est ni un juge plat ni un
modèle aveugle à la règle, pas qu'elle est bonne. Le chiffre cité est la mesure, à côté du plafond (1) et de
l'énergie écrite à la main. « Proche du plafond », dans le plan, devient donc un écart rapporté avec son
intervalle, pas un seuil (D12).

**Le bras retenu** : sur dev, parmi les bras qui passent G1 et G2, celui qui a la plus grande réussite optimale
sur k = 2 à 5 ; à égalité d'intervalles, le moins coûteux à entraîner (A0, puis A1, A3, A2).

**Ce que chaque issue autorise à écrire** (sur le jeu scellé) :

| Clauses passées | Phrase autorisée |
| --- | --- |
| G1 et G2 | « L'énergie apprise se descend au-delà d'un geste sur des règles et des machines jamais vues, et sa réparation dépend de la règle » |
| G1 seulement | « L'énergie se descend au-delà d'un geste, sans preuve que la réparation lit la règle » |
| G2 seulement | « La réparation lit la règle, mais l'énergie ne se descend pas mieux qu'un juge au-delà d'un geste » |
| Aucune | « L'énergie apprise juge, mais ne se descend pas » |

### H4 et H5 : prédictions de signe et d'ordre

Ce ne sont pas des portes. Chaque comparaison est une différence appariée, avec son intervalle.

**H4, vraies traces (solveur D).**
- Sous A : la réussite optimale de A1 ne dépend pas de k (l'intervalle de « k = 1 moins la moyenne de k = 2 à 5 »
  contient 0).
- Sous B : elle chute dès k = 2 (différence au-dessus de 0), A2 dépasse A1 sur k = 2 à 5, et A2 et A1 sont proches
  à k = 1.
- Rappel de l'énoncé 6 : une chute de A0 n'est pas un résultat, c'est la situation par défaut.

**H4, flou (solveur B).**
- Sous B : A0, A1 et A2 restent près du hasard avec B, A3 nettement au-dessus.
- Sous A : A1 suffit aussi avec B.

**H5** (version reformulée, D11). Le registre de chaque machine est coupé en deux moitiés X et Y par une
graine écrite d'avance (A.7). Pour chaque unité (machine, bras, graine) et chaque k de 2 à 5, on calcule sur X le
taux d'impasse sur le chemin exact (définition 3) et un score de détection (l'AUROC de l'énergie entre les traces
fautives de X et leurs réparations exactes), et sur Y la réussite optimale de D. A prédit que la corrélation de rang
(Spearman) entre le taux d'impasse sur X et la réussite sur Y est plus forte, en valeur absolue, que celle de la
détection sur X ; B prédit qu'elles se valent, ou que k seul explique la réussite. Comparaison appariée, bootstrap
par machine. Ce qu'on attend en clair : des bras qui détectent tous presque parfaitement, mais qui réparent très
différemment, et un taux d'impasse qui le dit d'avance. La version d'origine (taux sur le chemin du solveur) est
gardée comme contrôle : avec le taux de creux, elle doit coller à 100 % à la réussite (énoncé 1).

**Rapporté sans être exigé** : B contre D à énergie égale (réussite et coût), qui remplace « le gain du gradient » ;
les ventilations ; les plafonds et les contrôles écrits à la main ; les graines une par une.

### Contrôles semés (règle 31)

Chaque outil se prouve dans les deux sens avant toute lecture d'un modèle, sur de petites machines où tout
s'énumère (précédent : `tests/exact/harness.py`).

| Outil | Doit passer | Doit échouer |
| --- | --- | --- |
| H0 sur le corpus du jalon 1 | `dp.from_spec` et `oracle.check` d'accord sur toutes les traces de petites spécifications, délais jusqu'à 12 | un moniteur décalé d'un pas de délai |
| Classement utile / neutre / nuisible | la table exacte égale l'énumération | une table sans le terme de désaccord |
| Énoncé 1 | D sur d_S : 100 % optimal, aucune impasse ni creux | D sur E\* : réussite si et seulement si d = 1 (énoncé 4), ni plus ni moins |
| Énoncé 3 | la fréquence simulée du hasard tombe dans l'intervalle de d! N_opt / N^d | la formule sans d! est rejetée |
| Énoncé 5 et J_rep | les énergies exactes de chaque règle : J_rep = 1 | une énergie qui garde la règle d'origine pour les deux : J_rep = 0 |
| Solveur B (A.2) | B avec −log P rend la même trace que `round_mu` (même tolérance d'égalité) | la règle sans le facteur q (règle P) rend une réparation trop longue sur l'instance de la proposition 4.5 |
| H5 d'origine | impasse ou creux sur le chemin du solveur ⇔ échec, 100 % | un compteur qui compte aussi les rondes mortes |
| Registres | chaque trace gardée a d_S = k ; chaque paire vérifie la condition de l'énoncé 5 | un tirage qui garde d_S < k |
| Jeu scellé | le verrou n'admet qu'une lecture par bras et par graine | un verrou qui admet une seconde lecture |

### Méthode

- **Capable d'abord.** Une énergie qui gradue, comme E_conf, compte des gestes refusés en lisant la trace de gauche
  à droite : c'est la forme d'un réseau récurrent qui somme une énergie par geste. M3 voit les états de la machine
  mais pas le moniteur, qu'il doit suivre lui-même, comme au jalon 1. Après le premier geste refusé, il ne voit plus
  que le puits ; mais par le lemme 3, un pas utile existe toujours avant le premier début mort, là où M3 voit encore
  la machine. Ce n'est pas une preuve que M3 apprendra à graduer, seulement qu'on ne lui demande rien d'invisible.
- **Petit d'abord.** Chaque bras ajuste ses propres données sur 2 puis 32 machines de fit avant l'entraînement
  complet, chaque sorte de paire suivie à part, sans regarder dev.

### Calcul et budget

Tout sur le Mac, gratuit : M3-S a 10 377 paramètres. Au jalon 1, 24 entraînements de 20 000 pas ont pris 78 minutes,
7 à la fois. Ici, 4 bras appris (A1, A2, A3, le contrôle sans règle) × 3 graines, plus les exécutions du solveur
pour A2. La durée se mesure par un pilote chronométré avant le lancement, et s'annonce à Captain. Les longs calculs
se lancent détachés (`nohup caffeinate`), en journée.

### L'ordre du travail

1. Outils exacts (classement des voisins, solveurs D et B instrumentés, hasard, registres de paires) et contrôles
   semés ; H0 sur le corpus du jalon 1 ; comptage des registres sur fit et dev, sans modèle ; c fixé au journal.
2. Tirage du jeu scellé (D10), empreinte écrite au journal, verrou.
3. Code des bras A1 à A3 et du contrôle sans règle, tests dans les deux sens ; test d'ajustement sur fit.
4. Pilote chronométré, puis entraînements sur fit.
5. Commit de ce protocole et du code, puis lecture de dev : porte, choix du bras, H4 et H5.
6. Jeu scellé, une seule fois, avec l'accord de Captain : tous les bras et les contrôles (D13).
7. Rapport, page CTE, démonstration : la même trace réparée par l'énergie apprise et par l'énergie exacte, côte
   à côte, ronde par ronde.

Les étapes 1 à 4 ne lisent pas dev.

## Décisions de Captain (24 novembre, 12:29 UTC ; D14 et D15 à 15:23 UTC, D16 à 17:06 UTC, D17 et D18 à 17:20 UTC)

Captain a retenu les quatre recommandations, puis celles de l'étape 1 (D14 à D16). Seul Captain les change.

| # | Décision | Ce que cela fixe |
| --- | --- | --- |
| D10 | Un nouveau jeu scellé de machines, tiré par le même générateur avec une graine écrite d'avance, empreinte au journal avant tout entraînement | test_structural n'est pas relu |
| D11 | H5 dans sa version à deux moitiés (A.7) ; « le gain du gradient » devient une mesure rapportée (B contre D, réussite et coût) | la version d'origine reste un contrôle semé |
| D12 | La porte se lit aux niveaux démontrés (G1, G2), conformément à P6 ; l'écart au plafond est rapporté avec son intervalle | pas de seuil chiffré pour « proche du plafond » |
| D13 | Sur le jeu scellé, tous les bras et les contrôles sont lus une fois chacun ; la porte se lit sur le bras retenu sur dev | H4 peut s'établir sur le jeu scellé |
| D14 (24/11, 15:23 UTC) | Les traces valides du registre de réparation sont les traces du corpus du jalon 1 (registres option E du partage : même loi que celles que M3 a appris à juger), pas un tirage uniforme dans Sat_S | le registre suit la loi du jalon 1 ; le jeu scellé la suivra aussi (même générateur) |
| D15 (24/11, 15:23 UTC) | G2 n'est exigée que si les paires couvrent au moins la moitié des machines de dev (10 sur 19), pour le déclencheur et pour la réponse séparément ; sinon G2 est rapportée sans être exigée. Le critère « un solveur parfait obtient une borne basse au-dessus de 0 » est vide (borne 1 dès qu'une paire existe) | le seuil de G2 est fixé avant tout comptage |
| D16 (24/11, 17:06 UTC) | Les cases (machine, k, longueur) qu'on ne peut pas remplir restent comme elles sont : chaque case prend au plus c = 20 traces, moins si elle ne peut pas ; la liste des cases vides va au rapport ; pour G1, le score d'une machine est la moyenne à poids égaux des k de 2 à 5 qu'elle a | les 19 machines de dev restent ; le registre est figé (empreinte au journal) |
| D17 (24/11, 17:20 UTC) | Le jeu scellé est fait des machines mises de côté (forme test_structural : registre puis mises de côté libres) d'un nouvel appel à `build()`, graine 20261126 écrite au journal avant le tirage, tous les autres réglages du jalon 1 ; les machines « entraînement » de cet appel sont jetées sans être lues | même loi que test_structural |
| D18 (24/11, 17:20 UTC) | Une nouvelle machine est écartée, sans remplacement, si elle est identique à l'une des 180 machines de corpus_j1 ou à distance ≤ d_near = 0,269 de l'une d'elles (descripteurs de corpus_j1) ; le nombre écarté va au journal | aucune machine du jeu scellé n'est proche d'une machine vue |

Consigne du même message : rester sur la théorie tant que le fil « Clore le jalon 1 » tourne, et ne rien toucher au
dépôt. Ce document vit donc hors du dépôt (`PhD_World_Models_JEPA/constrained-trace-ebm/jalon_2/`) ; il y entrera au
commit, avec l'accord de Captain.

## Constats

| # | Constat | État |
| --- | --- | --- |
| 1 | test_structural n'est plus vierge : il faut un autre jeu scellé | réglé : D10 |
| 2 | H5 telle qu'écrite est vraie par théorème | réglé : D11 |
| 3 | « Le gain du gradient » n'est défini nulle part | réglé : D11 |
| 4 | « Proche du plafond » n'a pas de seuil démontré | réglé : D12 |
| 5 | Lire seulement le bras retenu sur le jeu scellé ne permet pas d'y établir H4 | réglé : D13 |
| 6 | La passation dit que M3 ne lit pas de traces floues ; son interface les accepte, seul l'entraînement n'en a pas vu | réglé (A.1) |
| 7 | Le niveau « aveugle à la règle » ne s'applique pas à M3, qui lit la règle | réglé : il s'applique à M3-S-sans-règle (énoncé 5) |
| 8 | β = 6 n'est pas garanti pour le plafond de B | réglé : plafond à β_S, β = 6 rapporté |
| 9 | H0 n'est contrôlée que sur trois spécifications du corpus v2 | ouvert, contrôle semé à l'étape 1 |
| 10 | La taille du registre de paires est inconnue ; le critère « trop petite » était vide | seuil réglé : D15 ; taille comptée à l'étape 1, sans modèle |
| 11 | La source des traces valides du registre et le nombre c par case ne sont pas fixés | réglé : D14 (source), D16 (c = 20, cases vides gardées vides) |
| 13 | Des machines très permissives n'ont aucune trace à d_S = 4 ou 5 : des cases du registre restent vides (fit 86 / 1 010, dev 25 / 190) | réglé : D16 |
| 12 | La marque « produit » du plafond M3-égalité n'a pas de sens défini sur des traces floues (registre du jalon 1) | réglé : M3-égalité ne sert pas au jalon 2, le plafond est exact |

## Relectures

La partie A a été relue par deux relecteurs indépendants, qui n'avaient que les fichiers (pas mes conclusions) :
Codex (gpt-6-astra, effort élevé ; réponse finale dans `relectures/relecture_A_codex_astra.md`) et un agent Claude
(Sonnet ; résumé dans `relectures/relecture_A_agent_claude.md`). Ils se recoupent sur l'essentiel : le noyau discret
(lemmes 1 à 3, énoncés 1 à 5, corollaires) est juste.

Erreurs trouvées et corrigées :

1. L'exemple du café disait qu'un seul voisin était à un geste d'une trace valide ; il y en a quatre (les deux).
2. L'énoncé 6 mettait le bord à D₀ + 2 ; c'est D₀ + 1 (les deux).
3. La règle de B, lue dans des dérivées partielles, dépend de la fonction prolongée hors du simplexe ; contre-exemple
   de Codex à T = 1. Corrigé : B est défini pour une fonction précise (le polynôme P, le graphe de calcul de M3) (les
   deux).
4. La première démonstration de l'énoncé 8 ne marchait pas pour q_t(x₀) = 1/2 et mettait une mauvaise condition sur
   β ; remplacée par la perturbation proposée par Codex, valable pour toute trace floue intérieure (les deux).

Formulations trop fortes, corrigées : l'énoncé 5 doit exiger un solveur entièrement aveugle à la règle, β compris ;
« un ajustement parfait échoue » devient « il existe un ajustement parfait qui échoue » ; le taux d'impasse sur le
chemin exact n'est pas indépendant de la réussite sur la même trace (contre-exemple de Codex), d'où les deux moitiés ;
le rapport de coût dépend du nombre de rondes, pas du nombre de gestes, et un échec peut coûter 50 fois B ; EBR
n'applique pas exactement cette procédure ; le hasard est une référence, pas un plancher ; égalité, non « au plus »,
à d = 2 ; tolérance d'égalité du code ; hypothèses (Sat non vide, a⁰ fautive, R ≥ d_S) écrites partout où elles
servent ; outils classiques cités (Mohri, Darwiche, COFFEE).
