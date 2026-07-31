# Model Construction Parity Audit

## Canonical Contract

`utils.model_config.object_dynamics_model_kwargs()` is the canonical
`ObjectDynamicsDLP` constructor contract for:

- `train_ddlp.py`
- `train_ddlp_accelerate.py`
- `eval/eval_full_rollout_mse.py`

The contract is covered with the checked-in A, B, G-v4, fixed-attribute AE,
and framewise-attribute AE configurations. Specialized evaluators remain
unchanged until their output behavior has an evaluator-specific regression
test.

## Specialized Evaluators

| Path | Construction mode | Migration status |
| --- | --- | --- |
| `eval/eval_autoencoder_trajectory_metrics.py` | Equivariant DDLP via `eval_bounding_boxes` | Candidate after trajectory-output characterization |
| `eval/eval_bounding_boxes.py` | Large legacy extraction/export pipeline | Deferred; add coordinate and filtering golden tests first |
| `eval/eval_bounding_boxes_original.py` | Historical snapshot | Preserve unchanged |
| `eval/eval_autoencoder_trajectory_metrics_with_full_ddlp.py` | Dual legacy/full and equivariant backends | Migrate only the equivariant backend after backend-specific tests |
| `eval/eval_posterior_centering_diagnostics.py` | Equivariant diagnostic model | Candidate after centering-statistic characterization |
| `eval/train_probabilistic_encoder_route_f.py` | DDLP encoder plus Route-F training | Candidate after checkpoint-load and feature-shape tests |
| `eval/eval_gen_metrics.py` | Standalone CLI constructor | Candidate; the trainer-imported metric function does not use this constructor |
| `eval/eval_translation_equivariance_checkpoint.py` | Equivariance diagnostic model | Candidate after metric snapshot test |
| `eval/eval_proposal_selection_diagnostics.py` | Proposal diagnostic model | Candidate after selected-index and heatmap tests |

This staged migration avoids changing old checkpoint interpretation or
specialized backend selection as a side effect of trainer parity work.
