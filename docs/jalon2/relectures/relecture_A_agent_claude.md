# Relecture de la partie A — agent Claude (Sonnet), 24/11

Relecteur indépendant, fichiers seuls. Résumé fidèle de son rapport (14 points), le plus grave d'abord.

1. Règle μ̂ de B : dépend du prolongement hors du simplexe ; écrire la fonction dérivée (graphe de M3), ou passer à
   la forme en logits (qui perd l'invariance d'échelle). Juste pour −log P (μ̂ = μ si P > 0).
2. Énoncé 6, troisième puce : D = D₀ + 1, pas D₀ + 2. Preuve correcte, égalités entre voisins sans effet.
3. Exemple du café : quatre voisins sont à un geste d'une trace valide, pas un seul.
4. Énoncé 5 : exiger β indépendant de la règle pour B ; l'énoncé vaut pour un solveur aveugle par construction, pas
   pour M3. Preuves D et B correctes.
5. Énoncé 8 : calcul juste ; condition « β > log 2 » inutile pour x₀ ≠ a⁰_t, β > log 5 pour x₀ = a⁰_t, cas 1/2
   exclu ; la conséquence doit être « les valeurs aux sommets ne déterminent pas B », pas « M3 ne contraint rien ».
6. Énoncé 4 : préciser a⁰ fautive.
7. Énoncé 3 : formule exacte (d! N_opt chemins) ; égalité à d = 2 ; N_opt/150 ; « référence » plutôt que plancher.
8. Faits de code exacts (GRU à sens unique, state_marginal exacte sous la loi produit, greedy_descent, _round) ;
   tolérance relative 1e-12 des égalités dans _round.
9. Renvoi « énoncé 9 » à corriger (énoncé 8).
10. Lemmes, énoncé 1, corollaires justes ; écrire Sat non vide, R ≥ d_S, a⁰ fautive ; à R > d un pas neutre n'est
    pas une impasse.
11. Définition 3 bien posée mais peu de puissance (d − 1 états par trace) ; énoncé 7 : « prolongement naturel » est
    un choix ; énoncé 2 = preuve du théorème 4.4 (ii) restreinte aux débuts.
12. Coûts justes ; le facteur 10 ne vaut que pour r ≤ 5 rondes ; un échec au budget T coûte 4 501.
13. Énoncés 3, 4, 6, 8 classiques ; seuls 2, 5, 6 appliqués à ce banc sont propres au projet.

Verdict du relecteur : théorie globalement saine ; quatre corrections nécessaires (points 1 à 4). Toutes faites.
