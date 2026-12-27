# Anima TrainFlow Compare
A separate app from TrainFlow. It never modifies TrainFlow code
(read-only; it only reads training/settings.json, training/output/,
and train.log, and writes under compare/ plus the top4-EMA checkpoint).

Setup: copy app_compare.py and start_compare.bat from this compare/
folder into the TrainFlow root (e.g. L:\Anima-TrainFlow\). Keep this
README separate from TrainFlow's own README.md; installing Compare
must not overwrite it.
Launch: double-click start_compare.bat (opens in browser, port 7861)

1. Write generation settings in compare_settings.txt, tab-separated,
   one per line:
   prompt / negative / width / height / steps / cfg / seed
   Empty fields fall back to TrainFlow settings.json values.
   The same settings are editable in the Generate tab table
   (Save Settings writes the file).
2. Generate tab: select Projects and generate.
   15 candidates (norm30/35/.../95 + final; norm = % of final
   max_norm), saved to compare/<Project>/<number>/. Existing images
   are skipped, project by project. d-plateau and EMA are not
   candidates. Images from an older candidate definition are ignored
   in judging, not deleted.
   Progress is persisted to compare/generation_progress.txt and
   survives a browser reload; only one generation runs at a time.
   Generation uses a resident worker per Project by default: the base
   model is loaded once and LoRAs are swapped by restoring
   snapshotted base weights and re-merging (bit-identical to loading
   each LoRA in a fresh process). Set ANIMA_COMPARE_RESIDENT=0 to
   fall back to one process per LoRA.
3. Blind Test tab: select a Project and judge. Two phases, automatic:
   - Phase 1: coarse candidates (norm40/55/70/85/final), all pairs
   - Phase 2: the phase-1 winner vs its +-5% / +-10% neighbours
   The winner is decided by win rate (phase-2 neighbours are judged
   fewer times than coarse candidates). Project name shown, candidate
   identity hidden. Resumable.
   Default 3 settings: 45 images, max 42 judgments per Project.
4. Records: compare/results.jsonl and results.csv.
   On completion, compare/summary.jsonl logs the top 4 candidates
   (by win rate) against the d-plateau position (step / d / norm%).
5. "Make Top4 EMA (from results)": averages the checkpoints within
   +-10% of the winner step (plus neighbouring checkpoints), weighted
   by win rate with peak-sharpness decay, saved as
   training/output/<Project>/<Project>_top4ema.safetensors, then
   generates its images automatically. Progress is shown stage by
   stage. Errors are shown and saved to compare/ema_error.log.
6. "Top4 EMA Compare": phase 3, top4ema vs the winner and vs final
   (max 6 judgments). Phase-3 results are reported separately from
   the main win rates.
7. "Reset Results": clears the selected Project's judgments, summary
   entry, and top4ema checkpoint/images (candidate images are kept;
   results are backed up first).

## About Top4 EMA (and Post-Hoc EMA)

An EMA (exponential moving average) of the weights usually gives a
smoother, more stable model than any single checkpoint, but keeping
an EMA during training costs extra memory and must be decided
before the run starts. Post-Hoc EMA approximates it afterwards: if
checkpoints were saved regularly during training, averaging those
saved checkpoints with decaying weights reconstructs an EMA-like
model from a finished run, with no extra training cost. TrainFlow's
main app can do this automatically on completion (Post-Hoc EMA);
Compare's Top4 EMA is the judging-driven variant of the same idea.

Instead of averaging the whole tail of the run, Top4 EMA uses the
blind-judging results: it takes the checkpoints around the winner
(within +-10% of the winner step, plus neighbours) and averages
them weighted by their win rates, with a decay that concentrates
weight when the peak is sharp and spreads it when several
checkpoints judged equally well. The idea is that the best region
of training is usually a broad plateau rather than one magic step,
so averaging inside that plateau cancels step-to-step noise while
keeping the likeness the judging selected for.

Top4 EMA is not automatically better than the winner checkpoint.
That is what phase 3 ("Top4 EMA Compare") is for: judge top4ema
against the winner and against final, and adopt it only if it
actually wins. If it loses, keep the winner checkpoint.

## Result screen
When judging completes (or via "Show Results"), the result panel
shows: winner + recommended checkpoint (full path below the panel),
win-rate bars in norm order, d-plateau position, head-to-head vs the
winner, warnings for settings that were mostly "same", and the
top4-EMA phase-3 verdict (adopt / keep winner / even).

## Remote access
Localhost only by default. Set ANIMA_REMOTE_ACCESS=1 to listen on
0.0.0.0:7861 (e.g. phone via Tailscale). There is no authentication,
so only enable it on a trusted network.
