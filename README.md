# unet-learning

A from-scratch [U-Net](https://arxiv.org/abs/1505.04597) in PyTorch, written to learn how the architecture works. It is trained to separate pets from the background on the Oxford-IIIT Pet dataset.

This is a learning project: training is short (5 epochs on 160×160 images) and the results are rough.

## Files

| File | What it does |
|---|---|
| `model.py` | The U-Net: four down/up levels (64 to 512 channels), a 1024-channel bottleneck and skip connections. About 31 million parameters. |
| `train_animals.py` | Downloads the dataset, trains the model and saves `my_pet_model.pth` after each epoch. |
| `inference.py` | Predicts a mask for one image and saves it as `prediction_result.png`. |
| `train.py` | An early training skeleton with no data loader. Use `train_animals.py` instead. |

Differences from the paper: padded convolutions keep the output the same size as the input, batch normalization is added, and skip connections are resized instead of cropped.

## Run it

```bash
pip install -r requirements.txt
python train_animals.py
```

The first run downloads about 800 MB into `data/`. A GPU is used if there is one. Trained weights are not included in this repo, so train before predicting.

Then predict on your own photo:

```bash
python -c "from inference import predict_single_image; predict_single_image('photo.jpg', 'my_pet_model.pth', device='cpu')"
```

White pixels in `prediction_result.png` are pet, black pixels are background. The weights are always loaded from `my_pet_model.pth` in the current folder.

## License

[MIT](LICENSE)
