# Trajectory Drift Guides Dynamic Inference for Image Restoration

[![arXiv](https://img.shields.io/badge/arXiv-2612.02943-b31b1b.svg)](https://arxiv.org/abs/2612.02943)

Official PyTorch implementation of **DriftIR**, a continuous masked-autoregressive image restoration framework with trajectory-drift-guided dynamic inference.

![DriftIR framework](assets/figure2.png)

## Installation

```bash
conda create -n driftir python=3.10 -y
conda activate driftir
pip install numpy==1.26.4 setuptools==80.9.0 wheel==0.45.1 Cython==3.0.12 cmake==4.5.1
pip install --no-build-isolation -r requirements.txt
```

Tested on Linux with Python 3.10, PyTorch 2.9.1, and CUDA 12.8. A C++ compiler is required to build InsightFace and Dlib.

## Preparation

Download the pretrained weights from [Google Drive](https://drive.google.com/drive/folders/1zUFequE_-3MR4a10QIiO_SDC9hRYGulB) and place them in `pretrained_models/` (`confidence_stats.npz` is already included in this repo):

```text
pretrained_models/
├── driftir_large.pth
├── kl16.ckpt
└── confidence_stats.npz
```

Download the test sets and organize them as follows:

| Dataset | Input directory |
| --- | --- |
| [CelebA-Test](https://drive.google.com/file/d/1kb50EZfGRMA3YLGM-IFiJDWLfSDS8t44/view) | `data/datasets/CelebA-Test/LR/` |
| [WIDER-Test](https://huggingface.co/datasets/LIAGM/DAEFR_test_datasets/blob/main/Wider-Test.zip) | `data/datasets/WIDER-Test/` |
| [LFW-Test](https://huggingface.co/datasets/LIAGM/DAEFR_test_datasets/blob/main/lfw_cropped_faces.zip) | `data/datasets/LFW-Test/` |

For `CelebA-Test.zip` (paired `LR/` and `HR/`), extract directly into `data/datasets/`:

```bash
mkdir -p data/datasets
unzip CelebA-Test.zip -d data/datasets/
```

For `WIDER-Test` and `LFW-Test`, extract and rename the folders if needed so the test images sit directly inside `data/datasets/WIDER-Test/` and `data/datasets/LFW-Test/`.

## Inference

Run dynamic inference with the dataset presets:

```bash
CUDA_VISIBLE_DEVICES=0 DATASET=celeba bash scripts/infer.sh
CUDA_VISIBLE_DEVICES=0 DATASET=wider bash scripts/infer.sh
CUDA_VISIBLE_DEVICES=0 DATASET=lfw bash scripts/infer.sh
```

Outputs are written to `outputs/inference/`, with restored images in `sr_images/` and per-image round counts in `round_stats.csv`. Input images are automatically resized to 512 × 512.

To run on custom folders, override `LR_DATA_PATH` and `OUTPUT_DIR` (see [scripts/infer.sh](scripts/infer.sh) for all options).

To run the static 64-round baseline:

```bash
CUDA_VISIBLE_DEVICES=0 DATASET=celeba NUM_ITER=64 bash scripts/infer_static.sh
```

## Evaluation

Evaluate the restored images using the dataset presets:

```bash
CUDA_VISIBLE_DEVICES=0 DATASET=celeba bash scripts/eval.sh
CUDA_VISIBLE_DEVICES=0 DATASET=wider bash scripts/eval.sh
CUDA_VISIBLE_DEVICES=0 DATASET=lfw bash scripts/eval.sh
```

Metric weights for LPIPS, DISTS, NIQE, FID, Deg., and LMD are downloaded automatically on first run. Set `SR_DIR` and `REF_DIR` to evaluate custom folders (see [scripts/eval.sh](scripts/eval.sh)).

## Training

Download [FFHQ (512 × 512)](https://huggingface.co/datasets/LIAGM/FFHQ_datasets/blob/main/FFHQ_512.zip) and place the training images under `data/training/images/` (standard `ImageFolder` layout).

```bash
CUDA_VISIBLE_DEVICES=0,1 NUM_GPUS=2 HR_DATA_PATH=data/training bash scripts/train.sh
```

Checkpoints are saved to `outputs/checkpoints/driftir_large/`. To resume from a saved training checkpoint, pass `RESUME=<path>` (see [scripts/train.sh](scripts/train.sh)).

## Citation

```bibtex
@misc{yu2026trajectorydrift,
  title         = {Trajectory Drift Guides Dynamic Inference for Image Restoration},
  author        = {Yu, Qi and Wu, Hanlin and Sun, Xiaohui},
  year          = {2026},
  eprint        = {2612.02943},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.02943},
}
```

## License

This project is released under the [MIT License](LICENSE).

## Acknowledgements

We thank the authors of [MAR](https://github.com/LTH14/mar), [BasicSR](https://github.com/XPixelGroup/BasicSR), and [CodeFormer](https://github.com/sczhou/CodeFormer) for sharing their code.
