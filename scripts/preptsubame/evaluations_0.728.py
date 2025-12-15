import os
import glob
import math

base_script_dir = '../train/yamls/models/scaling'
target_script_dir = '../../eval_ppl/scaling/'
script_base_name = 'sltllama_0.728Bwonorm_llamatokenizer.yaml'
base_chkpt_dir = '/work2/y-okoshi/llmfoundry/_slt-llm/work/scaling'
eval_scripts = 'scripts/train/yamls/_base_/scheduler/eval_scheduler_llamatokenizer.yaml'
logger_scripts = 'scripts/train/yamls/_base_/eval_logger_scaling.yaml'
log_dir = "log/scaling"

num_params = 728876544
# pseudo_params = 4846688
billion = math.floor((num_params / 1e9)*1000) / 1000 # round 3 sig figs
# pseudo_billion = round(pseudo_params / 1e9, 3) # round 3 sig figs

dataset_scales = [
    10, 20, 40, 80, 160, 320
    # 40
]

base_dirs = [
    # 'edge_popup',
    # 'bitnet',
    'bitnet2',
    'bitnet3',
]


for base_dir in base_dirs:
    path = os.path.join(base_script_dir, base_dir)
    files = glob.glob(f"{path}/*.yaml")
    
    output_dir = os.path.join(target_script_dir, f"{billion}B", base_dir)
    template_script = f"#!/bin/bash\n"
    for file in files:
        # template_script = f"#!/bin/bash\n"
        basename = os.path.splitext(os.path.basename(file))[0]
     
        for scale in dataset_scales:
            name = basename + f"_m{scale}.sh"
            run_name = f"{base_dir}-{basename}-m{scale}-{billion}B"
            output_file = os.path.join(output_dir, name)
            _script = f"""MODEL_PATH="scripts/train/yamls/_base_/models/scaling/{script_base_name}"
SCHEDULER_PATH="scripts/train/yamls/_base_/scheduler/eval_scheduler_llamatokenizer.yaml"
LOGGER_PATH="scripts/train/yamls/_base_/eval_logger_scaling.yaml"
PATCH_PATH="scripts/train/yamls/models/scaling/{base_dir}/{basename}.yaml"
RUN_NAME="{run_name}"
LOAD_PATH="{base_chkpt_dir}/{billion}B/{base_dir}/{run_name}/checkpoints/latest-rank0.pt"
LOG_FILE_PATH="{log_dir}/{run_name}.log"
composer scripts/train/train_apptainer.py  ${{MODEL_PATH}} ${{SCHEDULER_PATH}} ${{LOGGER_PATH}} ${{PATCH_PATH}} run_name=${{RUN_NAME}} load_path="${{LOAD_PATH}}" load_weights_only=True # > ${{LOG_FILE_PATH}} 2>&1 &

"""
            template_script += _script

    output_file = os.path.join(output_dir, f'run_all_m40.sh')
    os.makedirs(output_dir, exist_ok=True)
    with open(output_file, 'w') as f:
        f.write(template_script)
    os.chmod(output_file, 0o755)