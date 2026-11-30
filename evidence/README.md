# Evidence outside git

Most of `results/` is not in git. The files behind the verdicts of milestones 0 to 2 and of cycle 3's reframing
(about 324 MB, 490 files) were copied off this machine on 30 November 2026. `results_manifest.sha256` lists each file
with its SHA-256, relative to the repository root.

Check a copy: `cd <copy> && shasum -a 256 -c path/to/evidence/results_manifest.sha256`.

Checked on 30 November 2026: `jalon2_read.analyse` run on the copy of `results/jalon2/step6/sealed/` (arm declared on
dev: A0) gives back `analysis.json` exactly (A0 G1 0.3507, gap to the ceiling 0.649).
