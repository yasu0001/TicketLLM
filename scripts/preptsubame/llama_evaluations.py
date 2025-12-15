import os
import glob

base_script_dir = '../train/yamls/models/scaling'
target_script_dir = '../../eval_ppl/scaling/'
base_chkpt_dir = '/work2/y-okoshi/llmfoundry/_slt-llm/work/scaling'
log_dir = "log/scaling"

num_params = [
    4846688,
    82164288,
    209627712 / 2,
    728876544 / 2,
]

_num_params = [
    4846688 / 2,
    82164288 / 2,
    209627712 / 2,
    728876544 / 2, 
]

billion = list(map(lambda x: round(x / 1e9, 3), num_params))

script_model_names = [
    'scripts/train/yamls/_base_/models/scaling/llama_0.01B_llamatokenizer.yaml',
    'scripts/train/yamls/_base_/models/scaling/llama_0.08B_llamatokenizer.yaml',
    'scripts/train/yamls/_base_/models/scaling/llama_0.15B_llamatokenizer.yaml',
    'scripts/train/yamls/_base_/models/scaling/llama_0.41B_llamatokenizer.yaml',
]

dataset_scales = [
    40
]

base_dir = 'llama'

template_script = f"#!/bin/bash\n"
for script, params in zip(script_model_names, billion):
    path = os.path.join(base_script_dir, base_dir)
    files = glob.glob(f"{path}/*.yaml")
    
    output_dir = os.path.join(target_script_dir, base_dir)
    
    for file in files:
        basename = os.path.splitext(os.path.basename(file))[0]
        
        for scale in dataset_scales:
            name = basename + f"_m{scale}.sh"
            run_name = f"{base_dir}-{basename}-m{scale}-{params}B"
            output_file = os.path.join(output_dir, name)
            _script = f"""MODEL_PATH="{script}" 
SCHEDULER_PATH="scripts/train/yamls/_base_/scheduler/eval_scheduler_llamatokenizer.yaml"
LOGGER_PATH="scripts/train/yamls/_base_/eval_logger_scaling.yaml"
PATCH_PATH="scripts/train/yamls/models/scaling/{base_dir}/{basename}.yaml"
RUN_NAME="{run_name}"
LOAD_PATH="{base_chkpt_dir}/{params}B/{base_dir}/{run_name}/checkpoints/latest-rank0.pt"
LOG_FILE_PATH="{log_dir}/{run_name}.log"
composer scripts/train/train_apptainer.py  ${{MODEL_PATH}} ${{SCHEDULER_PATH}} ${{LOGGER_PATH}} ${{PATCH_PATH}} run_name=${{RUN_NAME}} load_path="${{LOAD_PATH}}" load_weights_only=True # > ${{LOG_FILE_PATH}} 2>&1 &

"""
            template_script += _script

output_file = os.path.join(output_dir, basename, 'run_all_m40.sh')
os.makedirs(os.path.join(output_dir, basename), exist_ok=True)
with open(output_file, 'w') as f:
    f.write(template_script)
os.chmod(output_file, 0o755)