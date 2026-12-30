"""Check single-node GPU collectives without loading the AGHRI model."""

import argparse
from datetime import timedelta

import torch
import torch.distributed as dist


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--local_rank', type=int, required=True)
    args = parser.parse_args()

    torch.cuda.set_device(args.local_rank)
    dist.init_process_group(backend='nccl', timeout=timedelta(minutes=2))
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    expected = world_size * (world_size + 1) / 2

    for num_elements in (1, 1_048_576, 16_777_216):
        values = torch.full((num_elements,), rank + 1,
                            device='cuda', dtype=torch.float32)
        dist.all_reduce(values)
        torch.cuda.synchronize()
        if not torch.all(values == expected).item():
            raise RuntimeError('Incorrect all-reduce result on rank %d' % rank)
        print('rank=%d world_size=%d elements=%d all_reduce=ok' %
              (rank, world_size, num_elements), flush=True)

    dist.barrier()
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
