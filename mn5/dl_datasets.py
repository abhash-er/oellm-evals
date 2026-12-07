"""Pre-download the HF dataset repos that oellm-eval's chosen task groups need, into HF_HOME/hub (login node, proxy)."""
import os, sys
from huggingface_hub import snapshot_download
REPOS = [
    "CohereLabs/global-mgsm", "li-lab/MMLU-ProX",
    "cais/mmlu", "Rowan/hellaswag", "allenai/ai2_arc", "aps/super_glue", "allenai/social_i_qa",
    "allenai/openbookqa", "EleutherAI/lambada_openai", "allenai/winogrande", "tau/commonsense_qa",
    "ybisk/piqa", "google/boolq", "openai/gsm8k", "google/IFEval", "google-research-datasets/mbpp",
    "openai/openai_humaneval", "HuggingFaceH4/MATH-500",
]
ok, bad = [], []
for r in REPOS:
    try:
        p = snapshot_download(repo_id=r, repo_type="dataset", max_workers=4)
        ok.append(r); print("ok ", r, flush=True)
    except Exception as e:
        bad.append((r, str(e)[:160])); print("ERR", r, str(e)[:160], flush=True)
print("DONE ok=%d bad=%d" % (len(ok), len(bad)))
for r, e in bad: print("  ", r, e)
