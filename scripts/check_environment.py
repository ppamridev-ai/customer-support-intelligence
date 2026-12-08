
import platform
import sys
import torch
import pandas as pd
import sklearn
import transformers

print("=" * 50)
print("SYSTEM INFORMATION")
print("=" * 50)

print("Operating system:", platform.system())
print("Architecture:", platform.machine())
print("Python version:", sys.version.split()[0])

print("\n" + "=" * 50)
print("LIBRARY VERSIONS")
print("=" * 50)

print("PyTorch:", torch.__version__)
print("Pandas:", pd.__version__)
print("Scikit-learn:", sklearn.__version__)
print("Transformers:", transformers.__version__)

print("\n" + "=" * 50)
print("GPU CONFIGURATION")
print("=" * 50)

print("CUDA available:", torch.cuda.is_available())
print("MPS built:", torch.backends.mps.is_built())
print("MPS available:", torch.backends.mps.is_available())

if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

print("Selected device:", device)

# Test GPU computation
x = torch.rand(1000, 1000, device=device)
y = torch.rand(1000, 1000, device=device)

result = torch.matmul(x, y)

if device.type == "mps":
    torch.mps.synchronize()

print("Result shape:", result.shape)
print("Result device:", result.device)

print("\nEnvironment verification completed.")
