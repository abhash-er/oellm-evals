"""Inside the eval container: print harness versions and, for the tasks we schedule, the dataset repo/config each
task loads, so the offline caches can be built on the login node with the right names."""
import json, os, sys
import lm_eval, datasets, transformers
from lm_eval.tasks import TaskManager

print("versions", {"lm_eval": lm_eval.__version__, "datasets": datasets.__version__, "transformers": transformers.__version__})
include = sys.argv[1] if len(sys.argv) > 1 else None
tm = TaskManager(include_path=include)
names = sys.argv[2].split(",") if len(sys.argv) > 2 else []
out = {}
for n in names:
    try:
        d = tm.load_task_or_group(n)
        for key, task in d.items():
            if isinstance(task, tuple):  # (group, task) pairs in newer harnesses
                task = task[1]
            cfg = getattr(task, "config", None)
            if cfg is None:
                out[key] = "no-config"; continue
            out[key] = {"dataset_path": cfg.dataset_path, "dataset_name": cfg.dataset_name,
                        "test_split": cfg.test_split, "validation_split": cfg.validation_split,
                        "training_split": cfg.training_split, "fewshot_split": cfg.fewshot_split,
                        "output_type": cfg.output_type}
    except Exception as e:  # task missing, dataset missing offline, ...
        out[n] = "ERR " + str(e)[:200]
print("TASKS " + json.dumps(out, indent=1))
missing = [n for n in names if n not in tm.all_tasks]
print("NOT_IN_HARNESS", missing)
