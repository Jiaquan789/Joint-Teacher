# Enhancing Night-time Object Detection via Joint-Teacher: An Unsupervised Domain Adaptation Approach

The official implementation for **JEnhancing Night-time Object Detection via Joint-Teacher: An Unsupervised Domain Adaptation Approach**

## Results

<img src="assets/image-20250831095107347.png" alt="image-20250831095107347" style="zoom: 67%;" />

download the [weight](https://pan.baidu.com/s/1D0Fy1beTYzuYdA7V4GFJcg?pwd=just) and [log]( https://pan.baidu.com/s/1ATbqzkuqxk7C4IhhdXgeew?pwd=just)

## Prerequisites

- [Detectron2 == 0.6](https://detectron2.readthedocs.io/en/latest/tutorials/install.html)
- Install the appropriate versions of PyTorch and torchvision for your machine.
- **In our setting:** 
  `Cuda==11.1, Python==3.9.21, Pytorch==1.9.0`

## Dataset download

1. Download the datasets (BDD100K / [DWD]((https://github.com/AmingWu/Single-DGOD)))
2. The BDD100K dataset needs to be split into two parts based on the labels ‘day’ and ‘night’. You can download split json file from [Baiduyun](https://pan.baidu.com/s/1t0HFtcj1Mq91eiBA4fGmUA?pwd=just). 
3. register datasets at file `twophase/data/datasets/builtin.py` with your path.

## Training

```shell
python train_net.py \
      --config configs/faster_rcnn_R50_bdd100k.yaml\
      OUTPUT_DIR output/bdd100k
```

## Resume the training

```shell
python train_net.py \
      --resume \
      --config configs/faster_rcnn_R50_bdd100k.yaml MODEL.WEIGHTS <your weight>.pth
```

## Evaluation

```shell
python train_net.py \
      --eval-only \
      --config configs/faster_rcnn_R50_bdd100k.yaml \
      MODEL.WEIGHTS <your weight>.pth
```

# Acknowledgements
Code is based on [Detectron2](https://github.com/facebookresearch/detectron2) and [2PCNet]([mecarill/2pcnet](https://github.com/mecarill/2pcnet)).

