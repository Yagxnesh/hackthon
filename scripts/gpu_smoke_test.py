import torch
import time
import sys

def main():
    print(f"{'='*50}")
    print("GPU SMOKE TEST")
    print(f"{'='*50}")

    print(f"PyTorch Version: {torch.__version__}")
    print(f"CUDA Build: {torch.version.cuda}")
    print(f"CUDA Available: {torch.cuda.is_available()}")

    if not torch.cuda.is_available():
        print("ERROR: CUDA is NOT available. Smoke test failed.")
        sys.exit(1)

    print(f"GPU Count: {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        print(f"GPU {i}: {torch.cuda.get_device_name(i)}")

    device = torch.device('cuda')

    # Allocate tensor
    size = (10000, 10000)
    print(f"\nAllocating {size} tensors on {device}...")
    try:
        a = torch.randn(*size, device=device)
        b = torch.randn(*size, device=device)
    except RuntimeError as e:
        print(f"ERROR: Failed to allocate tensors: {e}")
        sys.exit(1)

    # Warmup
    torch.cuda.synchronize()

    print("Performing matrix multiplication...")
    start_time = time.perf_counter()
    c = torch.matmul(a, b)
    torch.cuda.synchronize()
    end_time = time.perf_counter()

    print(f"Success! Matrix multiplication took {(end_time - start_time) * 1000:.2f} ms")

    # Memory info
    allocated = torch.cuda.memory_allocated() / (1024**2)
    reserved = torch.cuda.memory_reserved() / (1024**2)
    print(f"GPU Memory Allocated: {allocated:.2f} MB")
    print(f"GPU Memory Reserved:  {reserved:.2f} MB")

    print(f"{'='*50}")
    print("ALL TESTS PASSED")

if __name__ == "__main__":
    main()
