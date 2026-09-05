# Independent randomized-shooting-v2 2x2 matrix on Bluejay

This experiment trains the four seed-0 cells independently from epoch 0. It
does not load or depend on the common epoch-14 B-TF trunk used by
`randomized_ms_b_v2_factorial`.

Each job uses two Accelerate/DDP ranks while preserving the original global
batch size of 32: 16 samples per rank, one accumulation step. All dataset,
config, output, and environment paths are under the shared
`/vol/bitbucket/lr4617` mount, so no code or dataset copy is needed on
Bluejay after this branch is merged into the shared checkout.

The launch topology is:

| Wave | GPUs | Cell | Port |
| --- | --- | --- | --- |
| 1 | 0,1 | B-Full-Abrupt-v2 | 29601 |
| 1 | 2,3 | B-Pos-Abrupt | 29602 |
| 2 | 0,1 | B-Full-Gentle | 29603 |
| 2 | 2,3 | B-Pos-Gentle | 29604 |

Wave 2 starts only if both Wave-1 processes exit successfully.

## Validate before using Bluejay

From the shared repository checkout:

```bash
/vol/bitbucket/lr4617/anaconda3/envs/ddlp/bin/python \
  experiments/generate_randomized_ms_b_v2_independent_2x2.py --check

bash scripts/run_bluejay_randomized_ms_b_v2_independent_2x2.sh --dry-run
```

Run the two-step, shooting-active smoke matrix on Bluejay before the full run:

```bash
tmux new -s randomized-ms-v2-smoke
bash scripts/run_bluejay_randomized_ms_b_v2_independent_2x2.sh --smoke
```

Inspect all four logs under
`outputs/randomized_ms_b_v2_independent_2x2/launcher_logs/`. A successful
smoke confirms two ranks per job, a resolved per-rank batch of 16, shooting
activation at epoch 0, finite losses, and a single sparse checkpoint writer.

## Launch the full matrix

Use a child shell (do not source the script), preferably inside `tmux`:

```bash
tmux new -s randomized-ms-v2
bash scripts/run_bluejay_randomized_ms_b_v2_independent_2x2.sh
```

The launcher refuses to overwrite a non-empty full-run directory. To resume
all cells that have a `stage1_sparse_ms_last.pth` checkpoint, use:

```bash
bash scripts/run_bluejay_randomized_ms_b_v2_independent_2x2.sh --resume
```

Resume checkpoints restore model, optimizer, scheduler, epoch, dynamics
iteration, optimizer-step, and the RNG state belonging to each DDP rank. Keep
the resume launch at two ranks per job.

Regenerate tracked configs only when changing the experiment definition:

```bash
/vol/bitbucket/lr4617/anaconda3/envs/ddlp/bin/python \
  experiments/generate_randomized_ms_b_v2_independent_2x2.py
```
