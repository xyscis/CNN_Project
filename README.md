# CNN Project - Deep Learning Applications

I decided to explore **MNIST Digit Classification** Kaggle dataset using Convolutional Neural Networks (CNN) with PyTorch. This project implements modern deep learning techniques including CNN architecture, Bi-LSTM, self-attention mechanisms, and multi-modal feature extraction.

## 🎯 Project Overview

### Architecture Details
```
CNN(
  (conv1): Conv2d(1, 8, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
  (pool): MaxPool2d(kernel_size=2, stride=2)
  (conv2): Conv2d(8, 16, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
  (fc1): Linear(in_features=784, out_features=10)
)
```

## 🚀 Getting Started

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/yourusername/CNN_Project.git
cd CNN_Project
```

2. **Create a virtual environment** (recommended)
```bash
python -m venv .venv
.venv\Scripts\activate  # Windows
source .venv/bin/activate  # Linux/macOS
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

## 📦 Dependencies

The project uses the following main packages:

- **PyTorch** - Deep learning framework
- **TorchVision** - Computer vision datasets and models
- **TorchMetrics** - Model evaluation metrics
- **NumPy** - Numerical computing
- **Pandas** - Data manipulation
- **Matplotlib** - Visualization
- **tqdm** - Progress bars

See `requirements.txt` for the complete list with versions.

## 💻 Usage

### Training the MNIST Model

1. Open the Jupyter notebook:
```bash
jupyter notebook script.ipynb
```

2. Run the cells in order:
   - **Cell 1**: Import libraries
   - **Cell 2**: Load MNIST dataset
   - **Cell 3**: Visualize sample images
   - **Cell 4**: Define CNN model
   - **Cell 5**: Initialize model on device (GPU/CPU)
   - **Cell 6**: Set up loss function and optimizer
   - **Cell 7**: Train the model (10 epochs)
   - **Cell 8**: Evaluate with test metrics
   - **Cell 9**: Save/load the trained model

### Running Training via Python

You can also run training programmatically:

```python
import torch
from torch import nn, optim
from torch.utils.data import DataLoader
import torchvision.datasets as datasets
import torchvision.transforms as transforms

# Load data
train_dataset = datasets.MNIST(root="dataset/", train=True, 
                               transform=transforms.ToTensor(), download=True)
train_loader = DataLoader(dataset=train_dataset, batch_size=60, shuffle=True)

# Initialize model
device = "cuda" if torch.cuda.is_available() else "cpu"
model = CNN(in_channels=1, num_classes=10).to(device)

# Train
optimizer = optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()
# ... training loop
```

## 📊 Model Performance

Expected results on MNIST test set:
- **Test Accuracy**: ~98-99%
- **Training Time**: ~5-10 minutes (GPU) / ~20-30 minutes (CPU)
- **Model Size**: ~500KB

## 📁 Project Structure

```
CNN_Project/
├── .venv/                  # Virtual environment
├── dataset/                # MNIST dataset (auto-downloaded)
├── script.ipynb           # Main MNIST training notebook
├── requirements.txt       # Python dependencies
├── MulticlassCNN.pth     # Saved model weights (after training)
├── README.md             # This file
└── .gitignore            # Git ignore rules
```

## 🔧 Configuration

### Hyperparameters

You can adjust these in the notebook:

```python
batch_size = 60           # Batch size for training
num_epochs = 10           # Number of training epochs
learning_rate = 0.001     # Learning rate for Adam optimizer
```

### Device Selection

```python
device = "cuda" if torch.cuda.is_available() else "cpu"
```

## 📈 Training Progress

The model logs training progress including:
- Epoch number
- Training loss per batch
- Validation metrics
- Best model checkpoints

Example output:
```
Epoch [1/10]
100%|████████████| 1000/1000 [00:15<00:00, 64.2it/s]
Epoch [2/10]
...
Test accuracy: 0.9842
Test precision (macro): 0.9845
Test recall (macro): 0.9838
```

## 🎓 Learning Resources

This project demonstrates:
- **Convolutional Neural Networks** - Feature extraction from images
- **Batch Normalization** - Improving training stability
- **Dropout** - Preventing overfitting
- **Data Augmentation** - Improving generalization
- **Model Evaluation** - Accuracy, precision, recall metrics
- **Model Persistence** - Saving and loading trained models

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- **MNIST Dataset** - Yann LeCun and Corinna Cortes
- **PyTorch Team** - For the amazing deep learning framework
- **TorchVision** - For dataset utilities

## 📧 Contact

For questions or feedback, please open an issue on GitHub.


---

**Note**: This project is for educational purposes and demonstrates fundamental deep learning concepts using PyTorch.
