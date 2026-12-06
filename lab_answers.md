# Plant Species Detection - Lab Answers

## 1. Architecture and fine-tuning

| Metric | Baseline CNN | MobileNetV2 (fine-tuned) |
|---|---|---|
| Training time | 311.5 s | 195.2 s |
| Test accuracy | 24.77% | 90.81% |
| Most confused pair | Dandelion and tulips (135 errors) | Tulips and roses (19 errors) |

The times include model initialization and training, but not test evaluation. The test set contained 642 images.

MobileNetV2 already learned useful image features during its first training. Freezing most of the layers keeps those features, while training the last layers helps the model adapt to the flower dataset. The small learning rate limits changes to the pretrained weights.

## 2. Data augmentation and pooling

We use augmentation only for training to give the model more varied images. We keep the validation and test images unchanged so we can evaluate the model on held-out images without adding random changes.

GlobalAveragePooling2D turns each feature map into one value. Flatten keeps all the values, so a following dense layer usually needs more parameters. Global average pooling therefore makes the model smaller.

## 3. Confusion matrix and non-flower images

For MobileNetV2, tulips had the lowest precision (85.31%) and roses had the lowest recall (81.90%). In the confusion matrix, 16 roses were classified as tulips and 3 tulips were classified as roses.

We also tested the app with two images:

- A daisy from the dataset test split was correctly predicted as **daisy (99.1%)**.
- A photograph of Earth was predicted as **dandelion (72.1%)**, even though it is not a flower. No low-confidence warning appeared because the score was above 60%.

The model produces scores for its five flower classes. Softmax makes the five scores add up to 100%, even when the image belongs to none of those classes. A high score does not necessarily mean the prediction is correct.

**Daisy test**

![Daisy predicted by the app](flower_test.png)

**Non-flower test**

![Earth photograph predicted as dandelion](non_flower_test.png)

Earth photograph: [The Blue Marble, NASA / Wikimedia Commons](https://commons.wikimedia.org/wiki/File:The_Blue_Marble.jpg).

Live app: https://cnnlab-ffcnmetgdhjlfcwkstdwfw.streamlit.app/
