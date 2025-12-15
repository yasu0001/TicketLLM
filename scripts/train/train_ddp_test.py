import torch
from typing import Union
from composer.utils import dist, get_device
import logging
import os

log = logging.getLogger(__name__)

def _log_cuda_info(prefix: str = ""):
    if not torch.cuda.is_available():
        log.debug(f"{prefix} CUDA is not available.")
        return

    try:
        current_device = torch.cuda.current_device()
        log.debug(f"{prefix} CUDA device: {torch.cuda.get_device_name(current_device)}")
        log.debug(f"{prefix} CUDA memory allocated: {torch.cuda.memory_allocated(current_device) / 1024**2:.2f} MB")
        log.debug(f"{prefix} CUDA memory reserved: {torch.cuda.memory_reserved(current_device) / 1024**2:.2f} MB")
        log.debug(f"{prefix} CUDA max memory allocated: {torch.cuda.max_memory_allocated(current_device) / 1024**2:.2f} MB")
        log.debug(f"{prefix} CUDA max memory reserved: {torch.cuda.max_memory_reserved(current_device) / 1024**2:.2f} MB")
    except Exception as e:
        log.exception(f"{prefix} Failed to log CUDA info: {e}")

def _initialize_dist_with_barrier(dist_timeout: Union[int, float]):
    """Initialize distributed and test setup with a barrier.

    Args:
        dist_timeout (Union[int, float]): Timeout for initializing the process group
    """
    log.debug('Initializing dist with device...')
    _log_cuda_info("Before init")
    dist.initialize_dist(get_device(None), timeout=dist_timeout)
    _log_cuda_info("After init")

    log.debug('Testing barrier with device...')
    dist.barrier()
    _log_cuda_info("After barrier")
    log.debug('Barrier test passed with device.')

# def _init_mpi():
#     # copy environment variable from MPI to NCCL
#     print(os.environ['OMPI_COMM_WORLD_LOCAL_RANK'])
#     os.environ['WORLD_SIZE'] = os.environ['OMPI_COMM_WORLD_SIZE']
#     os.environ['RANK'] = os.environ['OMPI_COMM_WORLD_RANK']
#     os.environ['LOCAL_RANK'] = os.environ['OMPI_COMM_WORLD_LOCAL_RANK']
#     os.environ['LOCAL_WORLD_SIZE'] = os.environ['OMPI_COMM_WORLD_LOCAL_SIZE']
#     os.environ['NODE_RANK'] = str(int(os.environ['OMPI_COMM_WORLD_RANK']) // int(os.environ['OMPI_COMM_WORLD_LOCAL_SIZE']))
#     os.environ['CUDA_VISIBLE_DEVICES'] = os.environ['OMPI_COMM_WORLD_LOCAL_RANK']

if __name__ == '__main__':
    # _init_mpi()
    _initialize_dist_with_barrier(dist_timeout=300)
    print('success!')
    