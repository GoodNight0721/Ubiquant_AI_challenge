import torch
print(torch.cuda.memory_allocated() / 1024**3)