import torch

print("Checking GPU status...")
cuda_available = torch.cuda.is_available()

if cuda_available:
    print("RESULT: GPU IS READY!")
    print("Device name:", torch.cuda.get_device_name(0))
else:
    print("RESULT: GPU NOT FOUND. Using CPU instead.")