"""Write jobs.csv for the static-benchmark evaluation of the Prelude ratio-study checkpoints.

Rows are grouped by model, suite and shot count so that submit_evals.sbatch can batch adjacent
lm_eval rows into one harness call (one model load per batch).

Suites:
  lm_eval       loglikelihood / completion tasks, no chat template (same as the base-model evals)
  lm_eval_chat  generative tasks rendered with the checkpoint's chat template (--apply_chat_template);
                the base checkpoint has no chat template, so it gets these tasks as plain lm_eval
  lighteval     FLORES-200 eng->xx, 4-shot chrF++
"""
import csv, os, sys

M = "/gpfs/scratch/ehpc532/eit234648/judgearena/m"
RUNS = [
    "r01_dolci100_none", "r02_dolci75_synth12", "r03_dolci75_synth35", "r04_dolci75_transl12", "r05_dolci75_real12",
    "r06_dolci50_synth12", "r07_dolci50_synth35", "r08_dolci50_transl12", "r09_dolci50_real12",
    "r10_excel100_none", "r11_excel75_synth12", "r12_excel75_synth35", "r13_excel75_transl12", "r14_excel75_real12",
    "r15_excel50_synth12", "r16_excel50_synth35", "r17_excel50_transl12", "r18_excel50_real12",
]
BASE = "base_iter0500"

GLOBAL_MMLU = "cs de el en es fr it lt nl pl pt ro sr sv tr uk".split()
INCLUDE = ("albanian basque bulgarian croatian dutch estonian finnish french georgian german greek hungarian "
           "italian lithuanian polish portuguese serbian spanish turkish ukrainian").split()  # no north_macedonian task in the harness
BELEBELE = ("bul_Cyrl hrv_Latn ces_Latn dan_Latn nld_Latn eng_Latn est_Latn fin_Latn fra_Latn deu_Latn ell_Grek "
            "hun_Latn ita_Latn lvs_Latn lit_Latn mlt_Latn pol_Latn por_Latn ron_Latn slk_Latn slv_Latn spa_Latn "
            "swe_Latn nob_Latn").split()
OPEN_SCI = [("copa", 0), ("social_iqa", 0), ("openbookqa", 0), ("lambada_openai", 0), ("winogrande", 0),
            ("mmlu", 5), ("hellaswag", 10), ("arc_easy", 10), ("arc_challenge", 10), ("commonsense_qa", 10),
            ("piqa", 10), ("boolq", 10)]
GLOBAL_MGSM = "de fr es el cs hu en ca eu gl sr".split()
MMLU_PROX = "cs de en es fr hu it pt sr uk".split()
REASONING = [("gsm8k", 8), ("ifeval", 0), ("mbpp", 3)]
FLORES = ("bul_Cyrl hrv_Latn ces_Latn dan_Latn nld_Latn est_Latn fin_Latn fra_Latn deu_Latn ell_Grek hun_Latn "
          "gle_Latn ita_Latn lvs_Latn lit_Latn mlt_Latn pol_Latn por_Latn ron_Latn slk_Latn slv_Latn spa_Latn "
          "swe_Latn cat_Latn eus_Latn glg_Latn bos_Latn kat_Geor mkd_Cyrl als_Latn srp_Cyrl tur_Latn ukr_Cyrl "
          "isl_Latn nob_Latn").split()

def rows_for(alias, chat):
    path = f"{M}/{alias}"
    out = []
    # plain lm_eval, grouped by shots
    plain = [(f"global_mmlu_full_{l}", 5) for l in GLOBAL_MMLU] \
          + [(f"belebele_{l}", 5) for l in BELEBELE] \
          + [(f"include_base_44_{l}", 0) for l in INCLUDE] + OPEN_SCI
    for shots in (0, 5, 10):
        for t, s in plain:
            if s == shots:
                out.append((path, t, s, "lm_eval"))
    gen = [(f"global_mgsm_{l}", 0) for l in GLOBAL_MGSM] + [(f"mmlu_prox_{l}", 5) for l in MMLU_PROX] + REASONING
    suite = "lm_eval_chat" if chat else "lm_eval"
    for shots in (0, 3, 5, 8):
        for t, s in gen:
            if s == shots:
                out.append((path, t, s, suite))
    for l in FLORES:
        out.append((path, f"flores200:eng_Latn-{l}", 4, "lighteval"))
    return out

def main(out_csv, models=None):
    rows = []
    for r in (models or RUNS):
        rows += rows_for(r, chat=True)
    if models is None or BASE in models:
        rows += rows_for(BASE, chat=False)
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["model_path", "task_path", "n_shot", "eval_suite"]); w.writerows(rows)
    print(f"{out_csv}: {len(rows)} rows, {len(set(r[0] for r in rows))} models")

if __name__ == "__main__":
    out = sys.argv[1]
    models = sys.argv[2].split(",") if len(sys.argv) > 2 else None
    main(out, models)
