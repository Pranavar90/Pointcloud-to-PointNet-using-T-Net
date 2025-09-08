# Point Cloud → PointNet (TensorFlow/Keras)

This repository contains an implementation of a **PointNet-like classifier** trained on the [ModelNet10 dataset](http://modelnet.cs.princeton.edu/).  
It is based on the notebook **`point-cloud-to-point-net.ipynb`** included here.

---

### Features

- ✅ Automatic download & extraction of ModelNet10.  
- ✅ Sampling of point clouds from `.off` CAD meshes using **trimesh**.  
- ✅ Normalization of point clouds (centering + unit sphere scaling).  
- ✅ Simple **data augmentation** (jittering + shuffling).  
- ✅ Implementation of **PointNet with T-Nets** (input & feature transforms).  
- ✅ Training, evaluation, and 3D scatter visualization of predictions.  

---

### Repository structure
````text
├──point-cloud-to-point-net.ipynb #Main Notebook
├──README.md  #Project documentation
└──requirement.txt
````
---
### Requirements
Create and activate a virtual environment, then install dependencies:

```bash
python -m venv venv
source venv/bin/activate   # Linux/macOS
# venv\Scripts\activate     # Windows

pip install -r requirements.txt
```
---

### Dependencies:
- tensorflow >= 2.10
- trimesh
- numpy
- matplotlib

GPU is recommended but not required

---
### Quick Start

run the notebook:

```bash
jupyter notebook point-cloud-to-point-net.ipynb
```
This will:
1. Download ModelNet10.zip
2. Parse ```.off mesh``` files and sample ```NUM_POINTS```
3. Build and compile the PointNet model.
4. Train for 35 epochs
5. Save the trained model (```.h5```)
6. Visualize predictions on test point clouds

---
### Model Architecture
PointNet implementation includes:

- Input T-Net: Learns affine transform of raw (x,y,z)
- Conv1d Layers: 32, 32, 32, 64, 512 filters
- Feature T-Net: Learns transform on intermediate features.
- Global Max Pooling: Aggregates point-wise features
- Dense Layers: 256 -> 128 with dropout.
- Output: Dense softmax over 10 classes.

Loss: ```` sparse_categorical_crossentropy````  
Optimizer: ```` Adam````

---
### Dataset  

**ModelNet10**: 10 object categories (bathtub, bed, chair, desk, dresser, monitor, nightstand, sofa, table, toilet)
- Training: ~ 3,991 models
- Testing: ~908 models
Each mesh is sampled to a fixed number of point (2048 by default).

---
### Results and Visualization

- Typical Validation accuracy ~85-90% after ~35 epochs
- Notebook visualizes predictions: 3D scatter plots of sampled points colored by predicted label vs. ground truth.

---
### Notes & Tips
- Switch to **ModelNet40** by changing the dataset URL in the notebook.
- Reduce ```NUM_POINTS``` (e.g., 1024) or ```BATCH_SIZE``` if running out of RAM/GPU memory.
- Training is stochastic (due to augmentation). Set ```np.random.seed``` and ```tf.random.set_seed``` for reproducibility.
- For larger runs, convert this into a ```train.py``` script with a ```tf.data pipeline```.
