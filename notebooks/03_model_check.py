from src.model import BiomassNet
import torch

model = BiomassNet()
x = torch.randn(4, 3, 224, 224)  # Simulated batch
out = model(x)

for k, v in out.items():
    print(k, v.shape if hasattr(v, 'shape') else type(v))
