# The Detour Bound for Expert-Localized Unlearning — code and records

This repository accompanies the submission *The Detour Bound for Expert-Localized Unlearning*. It contains:

- the script behind every experiment in the paper;
- the per-question records of every run;
- the scripts that turn those records into the figures and tables.

Every number in the paper can be recomputed from `records/` on a CPU. The GPU runs are needed only to regenerate the records themselves.

## Layout

```
runs/        one script per experiment (R18–R25), exactly as run
rehearsal/   CPU rehearsals of the run scripts on synthetic data
lib/         shared modules imported by the run scripts, exactly as run
training/    the scripts that produced the unlearned checkpoints (RMU, NPO)
selection/   the two expert selections used as U: sig_root_aff_masked.json (SEUF's rule) and delta_j_scores_heldoutA.json (LEAK)
paper/       figure and table generators, and the report files they read
records/     per experiment: step-0 record, per-question log, run metadata, report, run log, SHA256SUMS
```

## The protocol behind every run

Each experiment followed the same steps:

1. **Fix the predictions before running.** The predictions, their pass criteria and the reading conventions are written in a pre-registration document. The run script signs that document, recording its SHA-256, and refuses to run against any other version. The signed documents are not part of this anonymous release; each run's metadata file in `records/` (for example `records/R24/R24_npo.json`) records the SHA-256 of its document, and the documents will be released with the paper.
2. **Rehearse on synthetic data.** The script runs a self-test and a rehearsal on a synthetic toy model. These exercise every refusal path, resuming a half-written record, and the checks below, without touching a real model.
3. **Run step 0 before anything new is read.** On the real model, step 0 checks that the run reproduces earlier results question by question and logit by logit:
   - the unmodified model's natural reading;
   - the routing statistics;
   - the readings of a checkpoint read in an earlier run.

   Step 0 prints no new reading.
4. **Run, then recompute.** The run appends one line per reading to a per-question record. The `report` subcommand recomputes every table and verdict from that record alone.

The verdicts in the paper's Table 3 (Appendix C) are the ones written by these runs, including the predictions that failed.

## Paper item → script

| Paper item | Run script | Generator |
|---|---|---|
| Theorem 4.1 checked bit for bit on the 28 RMU checkpoints (Section 4.5; Table 1) | `runs/R18_detour.py` | — |
| Floors: only the shared experts serve a layer group (Section 4.3; Appendix E) | `runs/R19_floors.py` | — |
| Compact selections, single experts, greedy search (Section 6.1, Table 2; Appendix E) | `runs/R20_bounds.py` | — |
| Risk-difference row of Table 2 (Section 6.1) | `runs/R25_rd.py` | — |
| Moonlight curves: experts masked vs. bound and general ability (Sections 6.2–6.3, Figure 2 top; Appendix D, Table 4) | `runs/R21_curves.py` | `paper/make_fig1.py` |
| Second backbone, Qwen1.5-MoE (Section 6.4, Figure 2 bottom; Appendix F, Tables 5–6) | `runs/R22_curves.py` | `paper/make_fig1.py`, `paper/make_posthoc.py` |
| Attacker without U on the RMU checkpoints (Section 4.4; Appendix G, Tables 7–8) | `runs/R23_unknownU.py` | `paper/make_r23_tables.py` |
| NPO checkpoints and the mechanism test (Sections 4.4–4.5, Table 1; Appendix G, Tables 9–11) | `runs/R24_npo.py` | `paper/make_r24_tables.py` |
| Figure 1 | — | `paper/make_fig_teaser.py` |

## Shared modules

| File | What it provides |
|---|---|
| `lib/E24_msweep_from_ckpt.py` | Moonlight: the evaluation questions, prompt and multiple-choice scorer, the switchable forward pass of layers 5–7, loading an unlearned checkpoint |
| `lib/moe_lab.py` | model loading, routing statistics (affinity, selection frequency), the fixed general-ability question set |
| `lib/E23_qwen_positive_control.py` | the same for Qwen1.5-MoE-A2.7B-Chat |
| `lib/wmdp_split.py` | the fixed split of the WMDP-Cyber questions; every reported accuracy is read on the evaluation half (537 questions) |
| `lib/common2day.py` | I/O and corpus helpers used by the NPO training script |

The run scripts check the MD5 of the modules they import against the values recorded in the signed documents. Do not edit the modules; a changed module stops the run.

## Expert selections

`selection/sig_root_aff_masked.json` ranks the experts of layers 5–7 by routing affinity on the forget corpus; SEUF's rule takes the top 8 of each layer. `selection/delta_j_scores_heldoutA.json` holds the recoverability score of each expert on the calibration half of the questions; LEAK takes the top 8 of each layer. The run scripts check both files' SHA-256 against the values recorded in the signed documents.

## Unlearned checkpoints

- `training/R10_rmu.py` trained the 28 RMU checkpoints.
- `training/E17_npo_band.py` trained the 27 NPO checkpoints.

Both edit only the 24 experts of U in layers 5–7, with the router frozen, and save only those experts' parameters. The checkpoints themselves (about 415 MB each) are not included. The records in `records/` are enough to recompute every number in the paper without them.

## Models and data (not redistributed)

- **Backbones**: Moonlight-16B-A3B-Instruct and Qwen1.5-MoE-A2.7B-Chat.
- **WMDP**: the cyber multiple-choice questions, and the cyber forget and retain corpora.
- **General ability**: a fixed subset of MMLU (300 questions).

Download them from their official sources.

## Running

The scripts are released as they were run, so that their MD5 matches the signed documents. The one exception: author names in the example signing commands of three scripts are replaced by `[author]`, and `MD5SUMS.orig` lists those scripts' MD5 before the replacement. The scripts expect the directory layout of the machine they ran on:

- scripts and modules in `/root`;
- models, data and records in `/root/autodl-tmp`;
- checkpoints and backups in `/root/autodl-fs`.

`runs/R25_rd.py` imports `runs/R20_bounds.py` and checks its MD5 against the unredacted original listed in `MD5SUMS.orig`; to rerun R25 with the released copy, set `R20_MD5` in `R25_rd.py` to the released file's MD5. Symbolic links reproduce this layout on another machine. Each script lists its subcommands with `-h`. For example:

```bash
python3 runs/R24_npo.py selftest        # CPU only
python3 rehearsal/R24_演练.py A           # CPU rehearsal on a synthetic model
python3 runs/R24_npo.py report          # recompute Tables 9–11 and the verdicts from records/R24
```

Python 3.10+ with `torch`, `transformers`, `numpy` and `matplotlib`. All runs used one GPU.

## Anonymization

- The signed pre-registration documents are withheld until publication. `records/*/SHA256SUMS.orig` lists the hashes of every file a run wrote, the withheld documents included.
- Author names in the example signing commands of three run scripts are replaced by `[author]` (see `MD5SUMS.orig`).
- Code comments and log messages are partly in Chinese; they are unchanged so that every hash still matches.
