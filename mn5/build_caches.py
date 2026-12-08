"""Build the processed `datasets` Arrow caches (what lm-eval reads offline) on the login node, online through the proxy.
Usage: python build_caches.py repo[:config] ...   e.g. CohereLabs/global-mgsm:de openai/gsm8k:main google/IFEval"""
import sys
from datasets import load_dataset
ok, bad = [], []
for spec in sys.argv[1:]:
    repo, _, cfg = spec.partition(":")
    try:
        d = load_dataset(repo, cfg or None, trust_remote_code=True)
        ok.append(spec); print("ok ", spec, {k: len(v) for k, v in d.items()}, flush=True)
    except Exception as e:
        bad.append(spec); print("ERR", spec, str(e)[:200], flush=True)
print("DONE ok=%d bad=%d" % (len(ok), len(bad)), bad)
