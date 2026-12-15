# Signature Fraud Detection

A Siamese network built on SigNet (PyTorch) that compares a questioned signature with a reference
signature to flag forgeries. Part of a 2022 cheque-verification school project at ESPRIT, built with
Mohamed Ali Bouchhioua.

## Problem

A bank clerk checks that the signature on a cheque matches the account holder's reference signature.
A pair model compares any new signature with that customer's reference, so it doesn't need
retraining for each new customer. The handwritten fields of the same cheques are read by
[Hand-Written-Text-Recognition](https://github.com/Med-Amine-saighi/Hand-Written-Text-Recognition).

## Approach

- **Data:** the Kaggle
  [Signature Verification Dataset](https://www.kaggle.com/datasets/robinreni/signature-verification-dataset):
  pairs of a reference and a questioned signature, labelled genuine (0) or forged (1), with 23,205
  training pairs and 5,747 test pairs.
- **Preprocessing** (Hafemann et al.'s method): Otsu thresholding to find the ink, cropping, centring
  by centre of mass on a 952×1360 canvas, background removal, inversion, then resizing and
  centre-cropping to 150×220 grayscale.
- **Model:** SigNet (5 convolutional and 2 fully connected layers, 2,048-d embedding), initialised
  from the authors' pre-trained weights, with ReLU replaced by Mish. Both signatures go through the
  same network (shared weights).
- **Training:** contrastive loss (margin 1.0) on the two embeddings' cosine similarity; 15 epochs,
  batch 8, Adam (weight decay 1e-3) with a one-cycle learning-rate schedule (max 1e-3); about 27
  minutes per epoch on Kaggle, tracked with Weights & Biases.

## Results

Not evaluated on held-out data: the 5,747 test pairs were loaded but never scored, so there is no
accuracy or error rate. The notebook only records the training loss (0.197 after the first epoch,
0.038 after the last).

**Limitation:** the contrastive loss is applied to cosine similarity where the formula expects a
distance, so training pushes genuine pairs toward a similarity of 0 and forged pairs toward 1, the
reverse of the intent; the training loss above measures that objective.

## Credits

- **Mohamed Ali Bouchhioua** ([Kaggle](https://www.kaggle.com/medali1992)) built this project with me.
- **SigNet and the preprocessing:** Luiz G. Hafemann, Robert Sabourin and Luiz S. Oliveira, "Learning
  Features for Offline Handwritten Signature Verification using Deep Convolutional Neural Networks"
  ([arXiv 1705.05787](https://arxiv.org/abs/1705.05787)). The model definition, the preprocessing
  functions and the pre-trained weights come from their [sigver](https://github.com/luizgh/sigver)
  package (BSD-3-Clause).
- **Y. Nakama**: the training-loop skeleton, from his
  [PyTorch starter notebook](https://www.kaggle.com/code/yasufuminakama/herbarium-2020-pytorch-resnet18-train).

## How to run

[`notebooks/siamese-signature-verification.ipynb`](notebooks/siamese-signature-verification.ipynb)
runs on Kaggle with two inputs attached: the Signature Verification Dataset and the SigNet weights
(`signet.pth` from [sigver's pre-trained models](https://github.com/luizgh/sigver#pre-trained-models)).
It logs to Weights & Biases with a key stored as the Kaggle secret `wandb_key`. Local install:

```bash
pip install -r requirements.txt
```
