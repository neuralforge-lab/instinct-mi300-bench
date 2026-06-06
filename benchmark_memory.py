#!/usr/bin/env python3
"""HBM3 Memory Benchmark for AMD Instinct MI300X."""
import torch
import time

def bench_hbm3():
    sizes_gb = [1, 4, 8, 16, 32]
    print(f"GPU: {torch.cuda.get_device_name()}")
    print(f"Memory: {torch.cuda.get_device_properties(0).total_mem / 1e9:.0f} GB\n")
    
    for size_gb in sizes_gb:
        elements = int(size_gb * 1e9 / 4)
        a = torch.randn(elements, dtype=torch.float32, device='cuda')
        b = torch.empty_like(a)
        
        # Warmup
        b.copy_(a)
        torch.cuda.synchronize()
        
        start = time.perf_counter()
        for _ in range(10):
            b.copy_(a)
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) / 10
        
        bandwidth = size_gb / elapsed
        print(f"  {size_gb:>3}GB: {elapsed*1000:>8.2f}ms, {bandwidth:>8.2f} GB/s")

if __name__ == '__main__':
    bench_hbm3()
