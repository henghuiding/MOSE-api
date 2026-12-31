# MOSE: Complex Video Object Segmentation Dataset

## Quick Links

**🔥 MOSEv2: A More Challenging Dataset for Video Object Segmentation in Complex Scenes (IEEE TPAMI 2027)**

> If you want to test your VOS model's performance in real-world complex scenarios, MOSEv2 is the right choice. Here are some cases from MOSEv2.
<div align="center">
  <img src="assets/mosev2/1.webp" width="160px" height="105px"/>
  <img src="assets/mosev2/2.webp" width="160px" height="105px" />
  <img src="assets/mosev2/3.webp" width="160px" height="105px" />
  <img src="assets/mosev2/4.webp" width="160px" height="105px" />
  <img src="assets/mosev2/5.webp" width="160px" height="105px" />
</div>

<div align="center">
  <img src="assets/mosev2/6.webp" width="160px" height="105px" />
  <img src="assets/mosev2/7.webp" width="160px" height="105px" />
  <img src="assets/mosev2/8.webp" width="160px" height="105px" />
  <img src="assets/mosev2/9.webp" width="160px" height="105px" />
  <img src="assets/mosev2/10.webp" width="160px" height="105px" />
</div>

- [⬇️ Download Dataset](#mosev2-dataset)
- [🏠 Homepage](https://mose.video)
- [📄 MOSEv2 Paper (TPAMI 2027)](https://arxiv.org/abs/2508.05630)
- [🏆 Evaluation Server](https://www.codabench.org/competitions/10062/)
- [🤖 SAM2 with RCMS](MOSEv2/sam2_rcms)
- [⬇️ Download Baseline Model](https://huggingface.co/FudanCVL/MOSEv2_baseline)

MOSEv1: A New Dataset for Video Object Segmentation in Complex Scenes
- [⬇️ Download Dataset](#mosev1-dataset)
- [🏠 Homepage](https://mose.video/MOSEv1/)
- [📄 MOSEv1 Paper (ICCV 2023)](https://arxiv.org/abs/2302.01872)
- [🏆 Evaluation Server](https://www.codabench.org/competitions/12220/)

## News
- [2026/12] Our [**MOSEv2** paper](https://arxiv.org/abs/2508.05630) has been accepted for publication in **IEEE TPAMI**! 🎉
- [2026/04/01] **MOSEv2** is supported by [Fiftyone](https://github.com/voxel51/mose-v2) for visualize and downloading. Thanks.
- [2025/08/07] **MOSEv2** dataset has been released! 🔥🎉🚀✨🎊🌟💫🎈
- [2023/02/09] MOSEv1 dataset has been released!

## Download

### MOSEv2 Dataset

See the [MOSEv2 guide](MOSEv2/README.md) for download commands, dataset splits, evaluation metrics, and submission instructions.

- 🤗 [Hugging Face](https://huggingface.co/datasets/FudanCVL/MOSEv2)
- ☁️ [Baidu Pan](https://pan.baidu.com/s/1QWzovOubI0Uvr2gEQChy7Q?pwd=p2m6) (pwd: p2m6)
- ☁️ [Google Drive](https://drive.google.com/drive/folders/1tb6duuZPrjfuHVvJLcWXItsqde3fup4n?usp=drive_link)
- ☁️ [OneDrive](https://1drv.ms/f/c/c2b61e01a0e33ea5/EvcaVXmxT0FCvkZOOa2fXvEBCwEhhwlNJt5jDdM2LMV59w?e=xSLFTf)

### MOSEv1 Dataset
 - 🤗 [Hugging Face](https://huggingface.co/datasets/FudanCVL/MOSE)
 - ☁️ [OneDrive](https://entuedu-my.sharepoint.com/:f:/g/personal/liuc0058_e_ntu_edu_sg/EjXSfDF7QEZApAVpFJ5rfdABkHCf0k2Va6VDfUy7rpabNw?e=9BVkrz)
 - ☁️ [Google Drive](https://drive.google.com/drive/folders/1vChKHzbboP1k6wd6t95guxxURW3nIXBe?usp=sharing)
 - ☁️ [Baidu Pan](https://pan.baidu.com/s/116p3tQsUqObem8G8FOJ7cA) (pwd: MOSE)


## File Structure

The directory layout follows [DAVIS](https://davischallenge.org/) and [YouTube-VOS](https://youtube-vos.org/). `JPEGImages` contains video frames with five-digit filenames. `Annotations` contains the corresponding indexed PNG masks.

The example below shows the training split, which includes masks for every frame. The public validation split provides only the first-frame mask for each video.

```
<train>
│
├── Annotations
│ │ 
│ ├── <video_name_1>
│ │ ├── 00000.png
│ │ ├── 00001.png
│ │ └── ...
│ │ 
│ ├── <video_name_2>
│ │ ├── 00000.png
│ │ ├── 00001.png
│ │ └── ...
│ │ 
│ ├── <video_name_...>
│ 
└── JPEGImages
  │ 
  ├── <video_name_1>
  │ ├── 00000.jpg
  │ ├── 00001.jpg
  │ └── ...
  │ 
  ├── <video_name_2>
  │ ├── 00000.jpg
  │ ├── 00001.jpg
  │ └── ...
  │ 
  └── <video_name_...>

```

## BibTeX
If you use MOSEv2 or MOSEv1, please cite the corresponding paper.

```latex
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
The MOSEv1 and MOSEv2 datasets are available for non-commercial research under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). See the [repository license](LICENSE) and the [SAM2 license](MOSEv2/sam2_rcms/LICENSE) for the code.
