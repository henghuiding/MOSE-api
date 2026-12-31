# MOSEv2: A More Challenging Dataset for Video Object Segmentation in Complex Scenes

🔥 [Evaluation Server](https://www.codabench.org/competitions/10062/) | 🏠 [Homepage](https://mose.video) | 📄 [Paper (IEEE TPAMI 2027)](https://arxiv.org/abs/2508.05630) | 🔗 [GitHub](https://github.com/henghuiding/MOSE-api/tree/master/MOSEv2)

## 🔥🔥 Download
- 🤗 [Hugging Face](https://huggingface.co/datasets/FudanCVL/MOSEv2)
- ☁️ [Baidu Pan](https://pan.baidu.com/s/1QWzovOubI0Uvr2gEQChy7Q?pwd=p2m6) (pwd: p2m6)
- ☁️ [Google Drive](https://drive.google.com/drive/folders/1tb6duuZPrjfuHVvJLcWXItsqde3fup4n?usp=drive_link)
- ☁️ [OneDrive](https://1drv.ms/f/c/c2b61e01a0e33ea5/EvcaVXmxT0FCvkZOOa2fXvEBCwEhhwlNJt5jDdM2LMV59w?e=xSLFTf)

### Download and extract the data

Download the training and validation data from Hugging Face (about 85 GB). On Linux, run the following commands in a directory with enough space for both the archives and the extracted files.

```bash
python -m pip install -U huggingface_hub
hf download FudanCVL/MOSEv2 --repo-type dataset --local-dir ./MOSEv2-data
cd MOSEv2-data
sha256sum -c SHA256SUMS
```

Once all four checks pass, extract the three training parts as a single stream and unpack the validation archive.

```bash
cat train.tar.gz.aa train.tar.gz.ab train.tar.gz.ac | tar -xzf -
tar -xzf valid.tar.gz
```

## 🔥🔥 Baseline: RCMS
The [SAM2 baseline with Reliable Conditioned Memory Selection (RCMS)](sam2_rcms/README.md) includes pretrained weights and instructions for training, inference, and integrating RCMS into SAM2 variants.

## 🔥🔥 Evaluation

**Validation.** Submit predictions for all 433 videos to [Codabench](https://www.codabench.org/competitions/10062/). Place each video folder at the root of the ZIP archive. Match each PNG mask to the corresponding frame name, for example `<video_name>/00001.png` for `00001.jpg`. See the [sample submission](https://huggingface.co/datasets/FudanCVL/MOSEv2/blob/main/sample_submission_mosev2_valid.zip) and [packaging commands](sam2_rcms/README.md#evaluation).

**Metrics.** The primary metric **J&Ḟ** averages region intersection over union (J) and the boundary F-score with an object-size-dependent tolerance (Ḟ). We also report the standard boundary F-score (F), J&F, and separate J&Ḟ scores for disappearance and reappearance clips.

**Local evaluation.** The [scoring script](sam2_rcms/tools/score.py) requires ground-truth masks for every frame. You can use it on the training split. The public validation masks only initialize the targets, so use Codabench for validation scores.

## MOSEv2 Dataset

### Dataset Summary

MOSEv2 is a comprehensive video object segmentation dataset designed to advance VOS methods under real-world conditions. It consists of **5,024 videos** and **701,976 high-quality masks** for **10,074 objects** across **200 categories**.

The public release includes **3,666 training videos** with masks for every frame and **433 validation videos** with first-frame masks only. The metadata files are `meta_train.json` and `meta_valid.json`. The remaining videos comprise **614 test videos** for competitions and **311 videos** from the MOSEv1 validation set retained for compatibility.

### Dataset Description

Video object segmentation (VOS) aims to segment specified target objects throughout a video. Although state-of-the-art methods have achieved impressive performance (e.g., 90+% J&F) on existing benchmarks such as DAVIS and YouTube-VOS, these datasets primarily contain salient, dominant, and isolated objects, limiting their generalization to real-world scenarios. To advance VOS toward more realistic environments, coMplex video Object SEgmentation (MOSEv1) was introduced to facilitate VOS research in complex scenes. Building on the strengths and limitations of MOSEv1, we present MOSEv2, a significantly more challenging dataset designed to further advance VOS methods under real-world conditions.

MOSEv2 introduces significantly greater scene complexity compared to existing datasets, including:

- **More frequent object disappearance and reappearance**
- **Severe occlusions and crowding**
- **Smaller objects**
- **Adverse weather conditions** (rain, snow, fog)
- **Low-light scenes** (nighttime, underwater)
- **Multi-shot sequences**
- **Camouflaged objects**
- **Non-physical targets** (shadows, reflections)
- **Scenarios requiring external knowledge**

We benchmark 20 representative VOS methods under 5 different settings and observe consistent performance drops. For example, SAM2 drops from 76.4% on MOSEv1 to only 50.9% on MOSEv2. We further evaluate 9 video object tracking methods and find similar declines, demonstrating that MOSEv2 presents challenges across tasks. These results highlight that despite high accuracy on existing datasets, current VOS methods still struggle under real-world complexities.

### Benchmark Results

We evaluated 20 representative VOS methods and observed consistent performance drops compared to simpler datasets:
- **SAM2**: 76.4% (MOSEv1) → 50.9% (MOSEv2)
- Similar declines observed across 9 video object tracking methods




## BibTeX
If you find MOSE helpful to your research, please consider citing our papers.

```
@article{MOSEv2,
  title={{MOSEv2}: A More Challenging Dataset for Video Object Segmentation in Complex Scenes},
  author={Ding, Henghui and Ying, Kaining and Liu, Chang and He, Shuting and Jiang, Xudong and Jiang, Yu-Gang and Torr, Philip HS and Bai, Song},
  journal={IEEE Transactions on Pattern Analysis and Machine Intelligence},
  year={2027},
  publisher={IEEE}
}
@inproceedings{MOSE,
  title={{MOSE}: A New Dataset for Video Object Segmentation in Complex Scenes},
  author={Ding, Henghui and Liu, Chang and He, Shuting and Jiang, Xudong and Torr, Philip HS and Bai, Song},
  booktitle={ICCV},
  year={2023}
}
```
## License

The MOSEv2 dataset is available for non-commercial research under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).