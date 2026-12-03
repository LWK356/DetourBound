# Records

One folder per experiment (R18–R24), copied from the backup directory that each run wrote when it finished. `R22_inputs/E24b_flags.json` lists the IDs of the 537 evaluation questions that the Qwen1.5-MoE run (R22) read; the question texts come from the public WMDP release through `lib/wmdp_split.py` and are not redistributed here.

| File | What it is |
|---|---|
| `R18_detour.json`, …, `R24_npo.json` | Run metadata: script and module fingerprints, start and end times, and the SHA-256 of the signed pre-registration document |
| `*_step0.json` | Step 0: the checks run on the real model before any new number was read |
| `*.jsonl` | The per-question record, one line per reading, appended during the run |
| `*_report.json` | The tables and verdicts, recomputed from the `.jsonl` by the script's `report` subcommand |
| `*.log` | The run log |
| `SHA256SUMS.orig` | Hashes of the files as the run wrote them |
| `SHA256SUMS.txt` | Hashes of the files as released |

The signed pre-registration documents are withheld until publication; `SHA256SUMS.orig` still lists their hashes, so the released documents can be checked against the hashes that the runs recorded. Every other file is released exactly as the run wrote it, so its hash matches `SHA256SUMS.orig`. Table 2 of the paper gives the predictions and their outcomes.
