#!/bin/bash
#SBATCH --job-name=oellm-introspect
#SBATCH --partition=acc
#SBATCH --qos=acc_debug
#SBATCH --account=ehpc532
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=20
#SBATCH --time=00:15:00
#SBATCH --output=/gpfs/scratch/ehpc532/eit234648/oellm_eval/run1/slurm_logs/%x-%j.out
module load singularity/4.1.5 >/dev/null 2>&1
E=/gpfs/scratch/ehpc532/eit234648/oellm_eval
export SINGULARITYENV_HF_HOME=$E/hf_home SINGULARITYENV_HF_HUB_OFFLINE=1 SINGULARITYENV_HF_DATASETS_OFFLINE=1
TASKS="copa,social_iqa,openbookqa,lambada_openai,winogrande,mmlu,hellaswag,arc_easy,arc_challenge,commonsense_qa,piqa,boolq,gsm8k,ifeval,mbpp,global_mgsm_de,mmlu_prox_de,global_mmlu_full_de,belebele_deu_Latn,include_base_44_german"
singularity exec --nv --bind /gpfs/scratch/ehpc532 /gpfs/scratch/ehpc532/ot/oellm/base/eval_env-jureca.sif \
  python $E/run1/introspect_tasks.py $E/oellm-eval/oellm/resources/custom_lm_eval_tasks "$TASKS"
