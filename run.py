import torch

print('torch', torch.__version__)
print('cuda available', torch.cuda.is_available())
print('device count', torch.cuda.device_count())
if torch.cuda.is_available():
    print('device name', torch.cuda.get_device_name(0))

# Tiny matmul on GPU
x = torch.randn(2048, 2048, device='cuda' if torch.cuda.is_available() else 'cpu')
y = torch.randn(2048, 2048, device=x.device)
z = x @ y
print('matmul ok', z.shape, z.device)
