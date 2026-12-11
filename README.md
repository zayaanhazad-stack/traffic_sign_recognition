# Traffic sign recognition with PyTorch

Train the original traffic-sign CNN topology on the German Traffic Sign Recognition Benchmark (GTSRB). Use the trained checkpoint to classify a cropped sign from a webcam or a Flask upload.

## Results

The CNN trained for 20 epochs on an Intel Arc 140V GPU. The bundled checkpoint came from epoch 19, which had the lowest validation loss (0.1257) and 95.76% validation accuracy. The scores below come from the separate official GTSRB test set of 12,630 images.

| Test metric | Score |
| --- | ---: |
| Accuracy | **94.57%** |
| Macro precision | 92.56% |
| Macro recall | 92.78% |
| Macro F1 | 92.31% |

<p>
  <img src="results/accuracy.png" width="48%" alt="Training and validation accuracy across 20 epochs">
  <img src="results/loss.png" width="48%" alt="Training and validation loss across 20 epochs">
</p>

<details>
<summary>View the official test-set confusion matrix</summary>

![Confusion matrix with true GTSRB class IDs in rows and predicted IDs in columns](results/confusion_matrix.png)

</details>

[Per-class scores](results/classification_report.csv) · [Full run metrics](results/metrics.json)

## Install

Use Python 3.14 and an activated virtual environment. Run these commands from the repository root. On this machine, the existing interpreter is `..\.venv\Scripts\python.exe`. Substitute that path for `python` if the Windows alias takes precedence.

For Windows with Intel Arc, install the matching XPU wheels first:

```powershell
python -m pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/xpu
python -m pip install -r requirements.txt
python newcnn.py
```

For other systems, choose the appropriate backend from the [PyTorch install guide](https://pytorch.org/get-started/locally/), keeping the torch and torchvision versions paired, then install the remaining requirements. Device selection tries CUDA, Intel XPU, Apple MPS, then CPU.

## Train and test

```powershell
python main.py --smoke --epochs 2
python main.py
```

The first command checks the pipeline on 128 training, 64 validation, and 64 test images. The second uses the complete dataset and defaults to 10 epochs. On the Intel Arc 140V, this project was also exercised with a batch size of 128 using the command below. Use the default batch size of 32 if memory is limited. To run on CPU explicitly, pass `--device cpu`.

```powershell
python main.py --batch-size 128
```

Torchvision downloads both official GTSRB splits into `data/` on first use. The official training split is divided by sign track within each class so that neighboring frames of one physical sign stay together. The official test split is used only after the checkpoint with the lowest validation loss has been selected.

The smoke run writes to `runs/smoke/`. Full training writes to the repository root by default. Pass `--output-dir` to save a separate run.

| Output | What it contains |
| --- | --- |
| `model.pth` | The learned weights from the epoch with the lowest validation loss |
| `loss.png`, `accuracy.png` | Training and validation curves measured after each epoch |
| `confusion_matrix.png` | Official test predictions, with true classes in rows and predicted classes in columns |
| `classification_report.csv` | Per-class precision, recall, F1, and support, plus macro averages |
| `history.json` | Per-epoch loss, accuracy, and learning rate, saved after each epoch |
| `metrics.json` | Sample counts, device, seed, per-epoch history, and independent test metrics |

Precision measures how often predictions for a class are correct. Recall measures how many examples of that class the model finds. F1 combines precision and recall. The macro row gives each of the 43 classes equal weight and treats undefined scores as zero. Smoke metrics measure a small run and should be read as a pipeline check.

## Regenerate training curves

From the repository root, use the saved history to redraw both plots. Replace the run directory to plot another run.

```powershell
python -c "import json; from pathlib import Path; from report import save_curves; run = Path('runs/gtsrb-20-epochs'); save_curves(json.loads((run / 'history.json').read_text()), run)"
```

## Classify an image

```powershell
python test.py
python app.py
```

Run the webcam and Flask commands separately. Center a single sign in the webcam box and press **Q** to exit. For Flask, visit [localhost on port 5001](http://127.0.0.1:5001) and upload a cropped sign. A fresh clone uses the included 20-epoch checkpoint at `pretrained/model.pth` and can run inference after installing the dependencies. If you train and save `model.pth` in the repository root, both commands use that checkpoint by default. The webcam accepts `--checkpoint`, and Flask reads the `TRAFFIC_SIGN_MODEL` environment variable for another checkpoint. The model classifies a crop and expects one sign per image.

## Project files

| File | Role |
| --- | --- |
| `model.py` | Defines the CNN and loads saved weights onto the selected device |
| `data.py` | Wraps torchvision GTSRB, splits by sign track, and prepares or augments images |
| `main.py` | Trains and validates each epoch, saves the best checkpoint, then evaluates the official test split |
| `report.py` | Plots learning curves and computes the confusion matrix and classification metrics |
| `inference.py` | Shares preprocessing and class lookup between both inference entry points |
| `test.py` | Runs the OpenCV webcam window |
| `app.py`, `templates/`, `static/` | Serve the upload form and display predictions |
| `newcnn.py` | Prints the selected PyTorch device |
| `labels.csv` | Maps GTSRB class IDs to sign names |
| `Traffic_Sign_Recognition.ipynb` | Runs the small training example and displays the generated plots in Jupyter with the project environment selected |
| `requirements.txt`, `.gitignore` | Define package requirements and keep local data, environments, and generated outputs out of Git |
| `model.h5`, `uploads/` | Historical weights and sample images from the original repository |

## PyTorch concepts used here

- A `Dataset` gives one image and an integer class ID at a time. A `DataLoader` batches samples into an image tensor shaped `[batch, 1, 32, 32]` and a label tensor. Only the training loader shuffles and augments its inputs.
- An `nn.Module` contains the layers and describes how data flows through them. The original valid convolutions, pooling, 50% dropout, and 500-unit dense layer are preserved. The final 43 outputs are raw scores called logits.
- `CrossEntropyLoss` consumes logits and integer labels. Backpropagation computes gradients, and Adam uses those gradients to update the weights. `zero_grad()` clears the previous batch's gradients.
- `model.train()` enables dropout. Evaluation uses `model.eval()` and turns gradients off. Inference applies softmax to the logits to display a confidence score.
- `state_dict()` saves the tensors holding the model's weights. The same architecture is recreated before loading those tensors.

## Credits

The CNN architecture, label map, and original application are based on the work of Mishu Dhar Chando in [Chando0185/traffic_sign_recognition](https://github.com/Chando0185/traffic_sign_recognition). The data comes from the [German Traffic Sign Recognition Benchmark](https://benchmark.ini.rub.de/) through torchvision.
