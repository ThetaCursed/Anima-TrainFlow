# Anima Trainflow Compare
A separate app from TrainFlow. It never modifies TrainFlow code (read-only).

Setup: place the ZIP contents in the TrainFlow root (e.g. L:\Anima-TrainFlow\)
Launch: double-click start_compare.bat (opens in browser)

1. Write generation settings in compare_settings.txt, tab-separated, one per line:
   prompt / negative / width / height / steps / cfg / seed
   Empty fields fall back to TrainFlow settings.json values
2. Generate tab: select Projects and generate.
   15 candidates (norm30/35/.../95 + final; norm = % of final max_norm),
   saved to compare/<Project>/<number>/. Existing images are skipped.
   d-plateau and EMA are not candidates and are not generated.
   Images from an older candidate definition (d_plateau, norm25/50/75,
   ema_s020, ...) are ignored in judging and reported in the generation
   log, not deleted
3. Blind Test tab: select a Project and judge. Two phases, automatic:
   - Phase 1: coarse candidates (norm40/55/70/85/final), all pairs
   - Phase 2: the phase-1 winner vs its +-5% / +-10% neighbours
   Project name shown, candidate identity hidden. Resumable.
   Default 3 settings: 45 images, max 42 judgments per Project
4. Records: compare/results.jsonl and results.csv.
   On completion, compare/summary.jsonl logs the top 4 candidates
   (ranked by win rate, since phase-2 neighbours are judged fewer times
   than coarse candidates) against the d-plateau position (step / d /
   norm%), so whether d-plateau predicts the sweet spot can be checked
   across Projects. If the top-4 steps are within 20% of total steps,
   a win-rate-weighted average is saved as
   training/output/<Project>/<Project>_top4ema.safetensors;
   if they are too spread out, it is skipped and the reason is logged.

## Result screen (2026-12-20)
When judging completes (or via "Show Results" in the Blind Test tab), the
result panel shows: winner + recommended checkpoint (full path below the
panel), win-rate bars in norm order (phase-2 neighbours lighter, final
grey), d-plateau position on the norm axis, head-to-head vs the winner,
warnings for settings that were mostly "same", and the top4-EMA outcome.

## Top4 EMA Compare (phase 3, 2026-12-20)
"Make Top4 EMA (from results)" creates the top4ema checkpoint and then
automatically generates its images (stale top4ema.png files are deleted
first, so they are regenerated from the new checkpoint). Judging it is
separate: "Top4 EMA Compare" next to it runs phase 3 only (top4ema vs
the phase-1/2 winner and vs final, per setting). "Start / Resume Test"
covers phase 1+2 only and never rolls into phase 3.
