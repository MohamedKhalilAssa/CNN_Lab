# Plant Species Detection — Lab answers

## 1. Architecture and fine-tuning

Results from the full run, with 642 test images. Training time excludes test evaluation; MobileNetV2 time includes both training stages and model initialization.

| Metric | Baseline CNN | MobileNetV2, fine-tuned |
|---|---|---|
| Training time (seconds) | 311.5 | 195.2 |
| Test accuracy (%) | 24.77% | 90.81% |
| Most confused pair | Dandelion and tulips (135 errors) | Tulips and roses (19 errors) |

MobileNetV2 has already learned useful image features from ImageNet. Freezing most of its layers preserves many of those features, while updating the last layers lets it adapt higher-level features to flowers. A small learning rate makes the updates smaller, reducing the risk of damaging the pretrained features. It reduces this risk; it does not guarantee that the weights will be preserved perfectly.

## 2. Data augmentation and pooling

We augment only training images to expose the model to more varied examples. Validation and test images stay unchanged so they give a consistent evaluation on held-out data, without random transformations changing the measurement each time.

Global average pooling replaces each feature map with one average value. Flatten keeps every spatial value. A dense layer after global average pooling therefore usually needs far fewer weights than one after Flatten, which reduces model size and can help limit overfitting. The trade-off is that pooling discards detailed spatial information.

## 3. Confusion matrix and out-of-distribution images

- For the selected MobileNetV2, tulips had the lowest precision (85.31%), and roses had the lowest recall (81.90%). The confusion matrix shows 16 roses predicted as tulips and 3 tulips predicted as roses.
- For the baseline, daisy and sunflowers had no predictions and therefore precision was reported as zero with the chosen zero-division convention; both also had zero recall.
- In a local app-code test using a generated drawing of a house, the model predicted roses at 94.5%, tulips at 3.4%, and sunflowers at 0.9%. These are the top three of five scores. Despite the high score, the image is not a flower; the low-confidence warning did not trigger. This used a simulated upload, not a browser upload.

Precision asks: of the images predicted as a class, how many really belong to it? Recall asks: of the images that really belong to a class, how many did the model find? The confusion matrix shows which labels are mistaken for one another (rows are true classes, columns are predictions).

The softmax output is normalized over the five known classes, so its scores sum to 100% even if the input is not a flower. The model has no separate “unknown” class, and a high score does not prove that its input is in the training distribution. The app's 60% warning is a simple heuristic, not a reliable out-of-distribution detector.
