# MNIST Deep MLP & Live Activation Explorer

A PyTorch implementation of a deep 6-layer Multi-Layer Perceptron (MLP) trained on MNIST with heavy data augmentation, achieving **99.25% test accuracy** in 25 epochs, paired with an interactive **Gradio + Plotly** dashboard to inspect perceptron activations and layer-by-layer image transformations in real time while drawing.

## Highlights

* **Architecture:** 6-layer MLP (`784 → 2500 → 2000 → 1500 → 1000 → 500 → 10`, \~11.99M parameters) inspired by Cireşan et al. (*"Deep, Big, Simple Neural Nets for Handwritten Digit Recognition"*), enhanced with `BatchNorm1d` and `Dropout(0.2)`.
* **Data Augmentation:** On-the-fly `RandomAffine` (rotation, translation, scaling, shear) and `ElasticTransform` applied strictly to the training split.
* **Clean Evaluation Split:** Reproducible 54,000 / 6,000 / 10,000 Train / Validation / Test split with automatic best-checkpoint saving (`mnist_best.pth`).
* **Live Interactive Explorer:** Draw digits with your mouse and watch:
  1. Real-time class probabilities.
  2. Reshaped 2D activation maps and backward projections into `28×28` pixel space for every hidden layer.
  3. An interactive network graph highlighting the top active perceptrons and strongest excitatory/inhibitory connections.

## Results

| Metric | Value |
| :--- | :--- |
| Parameters | `11,987,510` |
| Epochs | `25` (Adam + CosineAnnealingLR) |
| Best Validation Accuracy | `99.37%` (Epoch 24) |
| **Final Test Accuracy** | **`99.25%`** (0.75% error rate) |

## Live Dashboard Preview

### 1. Interactive Sketchpad & Live Prediction

Draw any digit (`0–9`) directly in the browser to get instant probability updates:

![Live Sketchpad and Prediction](Gradio.png)

### 2. Layer-by-Layer Transformation

* **Top row:** Input (`28×28`) and reshaped 2D activation grids (`50×50` down to `20×25`) showing how active neurons compress across layers.
* **Bottom row:** Backward projections of each hidden layer and the winning output class back into `28×28` pixel space (red = positive contribution, blue = inhibitory contribution).

![Layer-by-Layer Transformation](Plot.png)

### 3. Interactive Perceptron Graph

Displays the top-12 most active perceptrons per hidden layer, all 10 output neurons, and the strongest weighted signals (`activation × weight`) between consecutive layers. Hover over any node to inspect its exact perceptron ID and activation value.

![Interactive Perceptron Graph](Plot_2.png)

## Getting Started

### 1. Clone the repository and create a virtual environment

**Windows (PowerShell):**

```powershell
git clone [https://github.com/samkiwi18/mnist-mlp-classifier-ui.git](https://github.com/samkiwi18/mnist-mlp-classifier-ui.git)
cd mnist-mlp-classifier-ui
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch torchvision gradio plotly pillow numpy jupyter
```

**macOS / Linux:**

```bash
git clone [https://github.com/samkiwi18/mnist-mlp-classifier-ui.git](https://github.com/samkiwi18/mnist-mlp-classifier-ui.git)
cd mnist-mlp-classifier-ui
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install torch torchvision gradio plotly pillow numpy jupyter
```

### 2. Run the Notebook

```bash
jupyter notebook MNIST-Notebook.ipynb
```

* Run **Cells 1–5** to download MNIST, train the model, save `mnist_best.pth`, and evaluate on the test set.
* Run **Cell 6** to launch the Gradio + Plotly live explorer locally.
* If you already have `mnist_best.pth`, you only need to run **Cell 1**, **Cell 3**, and **Cell 6**.

## Project Structure

```text
.
├── MNIST-Notebook.ipynb   # Full training, evaluation, and live explorer notebook
├── mnist_best.pth         # Saved best model weights (generated after training)
├── Gradio.png           # Screenshot: Gradio sketchpad & prediction
├── Plot.png            # Screenshot: Layer-by-layer activation & projection maps
├── Plot_2.png         # Screenshot: Interactive perceptron graph
└── README.md
```

## License

This project is open-source and available under the MIT License.
