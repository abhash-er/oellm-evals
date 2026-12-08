# Static benchmarks on MareNostrum 5 for the Prelude ratio study

oellm-eval has no MN5 cluster profile, so these files run the harness by hand, following the recipe a colleague used on MN5
(container `eval_env-jureca.sif`, offline compute nodes, datasets pre-downloaded into a shared `HF_HOME`).

- `dl_datasets.py` — pre-download the dataset repos the chosen task groups need (run on the login node through the proxy, plain python with `huggingface_hub`; Singularity does not start on the MN5 login nodes).
- `make_jobs.py` — writes `jobs.csv` for 19 models (18 final SFT checkpoints + base): Global-MMLU, INCLUDE, Belebele, open-sci English suite (plain lm-eval), Global-MGSM, MMLU-ProX, GSM8K, IFEval, MBPP (lm-eval with `--apply_chat_template --fewshot_as_multiturn`, suite `lm_eval_chat`), FLORES-200 eng->xx for 35 languages (lighteval, chrF++).
- `submit_evals.sbatch` — the array job (1 GPU per task, adjacent lm-eval rows batched into one harness call, `add_bos_token=True` for the Prelude tokenizer).
- `submit.sh [NUM_JOBS] [PARALLEL] [LIMIT]` — fills the array size from `jobs.csv` and submits; `LIMIT=20 bash submit.sh 1 1` for a smoke run.

Cluster layout: `/gpfs/scratch/ehpc532/eit234648/oellm_eval/{oellm-eval, hf_home, run1}`.

## Offline gotchas found in the 2026-12-08 smoke run

- lm-eval needs the processed `datasets` Arrow cache, not just a Hub snapshot: build it on the login node with `build_caches.py repo[:config] ...` (a venv with `datasets` on `/usr/bin/python3`), with `HF_HOME` pointing at the shared cache.
- `google/IFEval` at the `main` ref fails to parse with datasets 4.5 ("Feature type 'Json' not found"); pinning the same commit as `revision=` works.
- The image lacks `langdetect` (IFEval) and the `code_eval` metric module (MBPP/HumanEval): a `pip --target` overlay on `PYTHONPATH` and a pre-cached `evaluate.load("code_eval")` under `HF_HOME/modules`, plus `HF_ALLOW_CODE_EVAL=1`.
- There is no `include_base_44_north_macedonian` task in the image's harness.
- `introspect.sbatch` + `introspect_tasks.py` print, from inside the image, the harness versions and each task's dataset repo/config.
