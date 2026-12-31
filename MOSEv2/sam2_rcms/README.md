# Reliable Conditioned Memory Selection (RCMS)
**RCMS** helps SAM2 recover targets after they disappear by selecting reliable memory frames from before the disappearance.

## Install

```shell
git clone https://github.com/henghuiding/MOSE-api
cd MOSE-api/MOSEv2/sam2_rcms

conda create -n sam2_rcms python=3.10 -y 
conda activate sam2_rcms
pip install torch==2.6.0 torchvision  # we recommend using pytorch version 2.6.0
pip install -e ".[dev]"
```
## Training
> Before training, set the dataset and checkpoint paths in both configuration files.

For `SAM2-B+`, train on 8-frame clips in the first stage with the image encoder unfrozen.

```shell
python training/train.py \
    -c configs/sam2.1_training/sam2.1_hiera_b+_MOSEv2_8frames_stage1.yaml \
    --use-cluster 0 \
    --num-gpus 8
```

In the second stage, load the first-stage checkpoint, freeze the image encoder, and train on 16-frame clips with `LVT` and `MSS`.

```shell
python training/train.py \
    -c configs/sam2.1_training/sam2.1_hiera_b+_MOSEv2_mss_lvt_16frames_stage2.yaml \
    --use-cluster 0 \
    --num-gpus 8
```

## Evaluation

The table lists MOSEv2 validation scores, pretrained weights, and submission files for both models.

| MODEL | <i>J</i> & <i>Ḟ</i> | <i>J</i> | <i>Ḟ</i> | <i>J</i>&<i>Ḟ</i><sub>d</sub> | <i>J</i>&<i>Ḟ</i><sub>r</sub> | <i>F</i> | <i>J</i>&<i>F</i> | Weights | Submission |
|-------|----|----|----|----|----|----|----|---------| ---------- |
| SAM2.1_B+_MOSEv2_MSS_LVT16 | 51.5 | 49.5 | 53.6 | 56.6 | 36.5 | 56.3 | 52.9 | [link](https://huggingface.co/FudanCVL/MOSEv2_baseline/blob/main/sam2.1_hiera_b%2B_MOSEv2_mss_lvt16.pt) | [link](https://huggingface.co/FudanCVL/MOSEv2_baseline/blob/main/sam2_b%2B_MOSEv2_rcms_mqf_mss_lvt_submission.zip) |
| SAM2.1_L_MOSEv2_MSS_LVT16 | 54.4 | 52.4 | 56.3 | 66.8 | 33.2 | 58.9 | 55.6 | [link](https://huggingface.co/FudanCVL/MOSEv2_baseline/blob/main/sam2.1_hiera_l_MOSEv2_mss_lvt16.pt) | [link](https://huggingface.co/FudanCVL/MOSEv2_baseline/blob/main/sam2_l_MOSEv2_rcms_mqf_mss_lvt_submission.zip) |

To run inference with the B+ checkpoint, set the paths to the weights, validation images, and first-frame masks.

```
python tools/vos_inference_ddp.py \
    --sam2_cfg configs/sam2.1/sam2.1_hiera_b+_rcms_mqf_mss_lvt.yaml \
    --sam2_checkpoint /path/to/weights \
    --output_mask_dir example_output \
    --num_gpus 8 \
    --base_video_dir /path/to/image \
    --input_mask_dir /path/to/annotation \
    --num_prev_frames_to_promote 4 \
    --low_quality_threshold 0.6
```

Run the following commands to place the video folders at the root of the ZIP archive.

```bash
cd example_output
zip -r ../example_submission.zip */
```

Upload `example_submission.zip` to [Codabench](https://www.codabench.org/competitions/10062/). See the [MOSEv2 evaluation guide](../README.md) for the metrics and a sample submission.

## Advanced Usage of RCMS

If you want to use RCMS in your model (e.g., SAM2 variants), you only need to follow the code snippets below to make the modifications:

**Step 1: Add disappearance detection and memory selection logic**

In [`sam2_video_predictor.py`](sam2/sam2_video_predictor.py#L621-L639), around lines 621-639, add the disappearance detection and memory selection logic to handle object disappearance and promote high-quality frames to conditioning memory.

**Step 2 (Optional): Add quality score computation**

In [`sam2_video_predictor.py`](sam2/sam2_video_predictor.py#L818-L831), around lines 818-831, add the quality score computation for memory frames to enable better memory selection.
