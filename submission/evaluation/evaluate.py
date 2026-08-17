"""
Critical Evaluation Script for KLA Image Restoration.

This script uses the exact same KLAInferenceEngine as the GUI,
ensuring 100% numerical consistency between CLI benchmark and GUI visualizer.

Must work with:
    python evaluate.py --input_dir PATH --output_dir PATH
"""

import sys
import argparse
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from inference.engine import KLAInferenceEngine


def main():
    parser = argparse.ArgumentParser(
        description='KLA Image Restoration - Evaluation Script',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python evaluate.py --input_dir test_images/ --output_dir restored/
  python evaluate.py --input_dir test_images/ --output_dir restored/ --weights weights/best_model.pt
  python evaluate.py --input_dir test_images/ --output_dir restored/ --device cpu
        """
    )
    parser.add_argument('--input_dir', type=str, required=True,
                        help='Directory containing degraded input images')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Directory to save restored output images')
    parser.add_argument('--weights', type=str, default=None,
                        help='Path to model weights (auto-detected if not specified)')
    parser.add_argument('--device', type=str, default=None,
                        help='Device: cuda or cpu (auto-detected if not specified)')
    parser.add_argument('--scale', type=str, default='auto',
                        help='SR scale factor (auto or integer)')
    parser.add_argument('--benchmark', action='store_true',
                        help='Run benchmark mode with metrics')

    args = parser.parse_args()

    # Initialize Engine
    engine = KLAInferenceEngine(weights_path=args.weights, device=args.device)
    
    info = engine.get_model_info()
    print(f"Device: {info['device']}")
    print(f"Model: SemiNAFNet ({info['parameters_M']} parameters)")
    if info['weights_file']:
        print(f"Loading weights: {info['weights_file']}")
    else:
        print("WARNING: No trained weights found. Using randomly initialized model.")
        print("  Place weights at: weights/best_model.pt")

    # Define a simple progress callback for the CLI
    def print_progress(current, total, res):
        print(f"  [{current}/{total}] {res['filename']} "
              f"({res['input_size'][0]}x{res['input_size'][1]} -> {res['output_size'][0]}x{res['output_size'][1]}) "
              f"| {res['inference_time_ms']:.1f}ms")

    # Run inference
    print(f"Processing images from {args.input_dir}...")
    results = engine.process_directory(
        input_dir=args.input_dir, 
        output_dir=args.output_dir,
        mode='fast',
        progress_callback=print_progress
    )

    if 'error' in results:
        print(f"ERROR: {results['error']}")
        return

    # Summary
    print(f"\n{'=' * 60}")
    print(f"Inference Complete")
    print(f"{'=' * 60}")
    print(f"Total images:          {results['total_images']}")
    print(f"Total inference time:  {results['total_time_s']:.3f}s")
    print(f"Average time/image:    {results['average_time_ms']:.1f}ms")
    print(f"Throughput:            {results['total_images']/max(results['total_time_s'], 1e-6):.1f} images/sec")
    print(f"Output directory:      {results['output_dir']}")
    print(f"{'=' * 60}")


if __name__ == '__main__':
    main()
