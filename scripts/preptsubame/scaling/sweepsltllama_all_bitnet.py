import os
from datetime import timedelta
import glob
import math
from omegaconf import OmegaConf as om

num_paramses = [
    54186504,
    109572864,
    334947336,
    728876544,
]

eta_m10s = [
    30,
    0.7 * 60,
    6 * 60,
    11.25 * 60,
]

for num_params, eta_m10 in zip(num_paramses, eta_m10s):

    base_script_dir = 'scripts/train/yamls/models/scaling'
    target_script_dir = './tsubame/scaling/'
    script_base_name = 'sltllama_0.050Bwonorm_llamatokenizer.yaml'

    billion = round(num_params / 1e9, 3) # round 3 sig figs

    script_base_name = f"sltllama_{billion:.3f}Bwonorm_llamatokenizer.yaml"
    _script_base_name = f"sltllama_{billion:.3f}Bwonorm_llamatokenizer_bitnet.yaml"
    scheduler_path = os.path.join('scripts/train/yamls/_base_/scheduler/scaling', _script_base_name)

    with open(scheduler_path, mode='r') as f:
        cfg = om.load(f)

    batch_size = int(cfg.global_train_batch_size)
    sequence_length = int(cfg.variables.max_seq_len)
    lr = (0.003239 - 0.0001395 * math.log(num_params)) * batch_size / 512
    multiplier = 1.0
    lr = lr * multiplier

    node_gpu_map = dict(
        node_f=4,
        node_q=1
    )

    n_node = 1
    node_type = 'node_f'
    node = f"{node_type}={n_node}"
    n_per_node = node_gpu_map[node_type]

    base_dirs = [
        # 'bitnet',
        # 'bitnet2',
        # 'bitnet3',
        # 'bitnetorig',
        # 'fixedth',
        # 'minmax',
        'edge_popup2',
        'edge_popup3'
    ]

    dataset_scales = [
        20
    ]

    tokens_per_iterations = batch_size * sequence_length # batch_size * seq_len
    eta_m10 = eta_m10 / n_node

    for base_dir in base_dirs:
        path = os.path.join(base_script_dir, base_dir)
        files = glob.glob(f"{path}/s50.yaml")
        
        output_dir = os.path.join(target_script_dir, f"{billion:.3f}B", base_dir)
        for file in files:
            basename = os.path.splitext(os.path.basename(file))[0]
            
            for scale in dataset_scales:
                name = base_dir + f"" + "_" + basename + f"_m{scale}_l{int(multiplier)}.sh"
                name = f"{base_dir}_{billion:.3f}B_{basename}_m{scale}_l{int(multiplier)}_bitnet.sh"
                output_file = os.path.join(output_dir, name)
                max_iteration = int(num_params * scale / tokens_per_iterations)
                stage = max_iteration // 2
                warmup = int(max_iteration * 0.01)
                total_exp_minutes = int(eta_m10 * (scale / 10)) + 5
                h_rt = str(timedelta(minutes=total_exp_minutes))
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

RUN_NAME="{base_dir}-{basename}-m{scale}-{billion}B-l{int(multiplier)}-bitnet"
MODEL_PATH="/scripts/train/yamls/_base_/models/scaling/{script_base_name}"
SCHEDULER_PATH="/scripts/train/yamls/_base_/scheduler/scaling/{_script_base_name}"
LOGGER_PATH="/scripts/train/yamls/_base_/apptainer_logger_scaling.yaml"
PATCH_PATH="/scripts/train/yamls/models/scaling/{base_dir}/{basename}.yaml"
MAX_DURATION="{max_iteration}ba"
LR="{lr}"
WARMUP="{warmup}ba"
STAGE="{stage}ba"

mpirun -npernode ${{npernode}} -n ${{procs}} -x LD_LIBRARY_PATH -x PATH -x MASTER_ADDR=${{ipaddr}} -x MASTER_PORT=1234 -bind-to none -mca pml ob1 -mca btl ^openib apptainer exec --bind /gs/fs/tga-artic/Shared/Datasets/refinedweb-100B-llama:/datasets/redpajama_100B --bind ./scripts:/scripts --bind ./:/source --bind /gs/bs/tga-artic/y-okoshi/_slt-llm/work/scaling/{billion}B/{base_dir}:/work --env TRITON_LIBCUDA_PATH=/usr/local/cuda/compat/lib.real --nv ${{CONTAINER_PATH}} python /scripts/train/train_apptainer.py ${{MODEL_PATH}} ${{SCHEDULER_PATH}} ${{LOGGER_PATH}} ${{PATCH_PATH}} run_name=${{RUN_NAME}} save_interval=4000ba autoresume=True max_duration=${{MAX_DURATION}} optimizer.lr=${{LR}} scheduler.t_warmup=${{WARMUP}} scheduler.t_stage=${{STAGE}} algorithms.weight_decay_scheduler.max_wd_iter=${{STAGE}}

"""
                # print(template_script)
                # exit(0)
                os.makedirs(output_dir, exist_ok=True)
                work_dir = os.path.join('/gs/bs/tga-artic/y-okoshi/_slt-llm/work/scaling', f"{billion}B", base_dir)
                os.makedirs(work_dir, exist_ok=True)
                with open(output_file, 'w') as f:
                    f.write(template_script)
                os.chmod(output_file, 0o755)