# CUDA Batch Image Preprocessing Project

This project performs GPU-based image preprocessing on a large dataset (200 grayscale images).  
It uses a custom CUDA kernel to run 3x3 box blur denoising followed by contrast stretching across the entire batch.

## Assignment Requirement Coverage

- **GPU computation included:** custom CUDA kernel (`processKernel`) in `src/batchImageProcessor.cu`
- **Large dataset included:** auto-generated synthetic dataset of **200 small images**
- **Proof of execution included:** output images in `data/output/` and a run log in `data/output/run_log.txt`

## Project Structure

- `src/batchImageProcessor.cu` - CUDA program that loads all `.pgm` files, preprocesses them on GPU, and writes outputs
- `src/generate_dataset.py` - creates 200 grayscale `.pgm` input images
- `run.sh` - end-to-end script (generate data, build, execute)
- `data/input/` - generated input images
- `data/output/` - preprocessed images + execution log

## Quick Start

```bash
chmod +x run.sh
./run.sh
```

## Example Output

After a successful run:

- `data/output/preprocessed_0.pgm ... preprocessed_199.pgm`
- `data/output/run_log.txt`

`run_log.txt` contains:

- timestamp
- input/output directories
- number of images processed
- image dimensions
- total pixels processed
- kernel+copy execution time in milliseconds
# image-edge-detection-cuda
# blur-images-cuda
