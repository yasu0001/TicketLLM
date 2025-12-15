import os
from datetime import timedelta
import glob
import math
base_script_dir = '../train/yamls/models/scaling'
target_script_dir = '../../tsubame/scaling/'
script_base_name = 'sltllama_0.728Bwonorm_llamatokenizer.yaml'


num_params = 728876544
# pseudo_params = 4846688
billion = math.floor((num_params / 1e9)*1000) / 1000 # round 3 sig figs
# pseudo_billion = round(pseudo_params / 1e9, 3) # round 3 sig figs

lr = 0.003239 - 0.0001395 * math.log(num_params)

node_gpu_map = dict(
    node_f=4,
    node_q=1
)

n_node = 8
node_type = 'node_f'
node = f"{node_type}={n_node}"
n_per_node = node_gpu_map[node_type]

base_dirs = [
    # 'edge_popup',
    'bitnet',
    'bitnet2',
    'bitnet3',
]

dataset_scales = [
#    80, 160, 320
    80
]

tokens_per_iterations = 512 * 2048 # batch_size * seq_len
time_per_iterations = 0.6 / n_node / n_per_node

for base_dir in base_dirs:
    path = os.path.join(base_script_dir, base_dir)
    files = glob.glob(f"{path}/*.yaml")
    
    output_dir = os.path.join(target_script_dir, f"{billion}B", base_dir)
    for file in files:
        basename = os.path.splitext(os.path.basename(file))[0]
        
        for scale in dataset_scales:
            name = basename + f"_m{scale}.sh"
            output_file = os.path.join(output_dir, name)
            max_iteration = int(num_params * scale / tokens_per_iterations)
            total_exp_minutes = int(max_iteration * time_per_iterations)
            h_rt = timedelta(minutes=total_exp_minutes)
            h_rt = f"{h_rt.days * 24 + h_rt.seconds // 3600}:{(h_rt.seconds // 60) % 60}:00"
            template_script = f"""#!/bin/sh
#$ -cwd
#$ -l {node}
#$ -l h_rt={h_rt}
#$ -m abe
#$ -M okoshi.yasuyuki@artic.iir.titech.ac.jp
#$ -o log/scaling/{billion}B/{base_dir}/
#$ -e log/scaling/{billion}B/{base_dir}/
node={n_node}
npernode={n_per_node}
procs=`expr $node \* $npernode`
# WORLD_SIZE=`expr $node \* $npernode`

source ~/.bashrc

module load openmpi/5.0.2-intel

# Setting up the training script
GIT_SSH_COMMAND="ssh -o StrictHostKeyChecking=no"

mpirun -npernode 1 -n ${{node}} cp /gs/bs/tga-artic/y-okoshi/container/container.sif /local/${{JOB_ID}}/
CONTAINER_PATH="/local/${{JOB_ID}}/container.sif"

mpirun -npernode 1 -n ${{node}} apptainer exec --env TRITON_LIBCUDA_PATH=/usr/local/cuda/compat/lib.real --nv ${{CONTAINER_PATH}} python -c "import streaming; streaming.base.util.clean_stale_shared_memory()"

export NCCL_DEBUG=INFO
ipaddr=$(ping -c 1 $HOSTNAME | grep -oP '(\d+\.\d+\.\d+\.\d+)' | head -1)

RUN_NAME="{base_dir}-{basename}-m{scale}-{billion}B"
MODEL_PATH="/scripts/train/yamls/_base_/models/scaling/{script_base_name}"
SCHEDULER_PATH="/scripts/train/yamls/_base_/scheduler/scaling/{script_base_name}"
LOGGER_PATH="/scripts/train/yamls/_base_/apptainer_logger_scaling.yaml"
PATCH_PATH="/scripts/train/yamls/models/scaling/{base_dir}/{basename}.yaml"
MAX_DURATION="{max_iteration}ba"
LR="{lr}"

mpirun -npernode ${{npernode}} -n ${{procs}} -x LD_LIBRARY_PATH -x PATH -x MASTER_ADDR=${{ipaddr}} -x MASTER_PORT=1234 -bind-to none -mca pml ob1 -mca btl ^openib apptainer exec --bind /gs/fs/tga-artic/Shared/Datasets/refinedweb-100B-llama:/datasets/redpajama_100B --bind ./scripts:/scripts --bind ./:/source --bind /gs/bs/tga-artic/y-okoshi/_slt-llm/work/scaling/{billion}B/{base_dir}:/work --env TRITON_LIBCUDA_PATH=/usr/local/cuda/compat/lib.real --nv ${{CONTAINER_PATH}} python /scripts/train/train_apptainer.py ${{MODEL_PATH}} ${{SCHEDULER_PATH}} ${{LOGGER_PATH}} ${{PATCH_PATH}} run_name=${{RUN_NAME}} save_interval=4000ba autoresume=True max_duration=${{MAX_DURATION}} optimizer.lr=${{LR}}

"""
            os.makedirs(output_dir, exist_ok=True)
            work_dir = os.path.join('/gs/bs/tga-artic/y-okoshi/_slt-llm/work/scaling', f"{billion}B", base_dir)
            os.makedirs(work_dir, exist_ok=True)
            with open(output_file, 'w') as f:
                f.write(template_script)
            os.chmod(output_file, 0o755)
