import torch, time
x = torch.randn(1024, 1024, device='cuda')
torch.cuda.synchronize()
t0 = time.time()
for _ in range(1000):
    x = x @ x.T
torch.cuda.synchronize()
t = time.time() - t0
print(f'GPU 矩阵乘法吞吐: {t:.3f}s (正常应 <0.5s)')
print(f'当前显存: {torch.cuda.memory_allocated()/1024**3:.1f}GB / {torch.cuda.get_device_properties(0).total_memory/1024**3:.0f}GB')