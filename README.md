# smart-glove-ml
A deep learning implementation for recognizing hand gestures using smart glove sensor data, based on the research paper "Game Gesture Recognition through Flex and Inertial Sensors"

## Overview

This project implements a Convolutional Neural Network (CNN) to classify hand gestures captured by smart glove sensors. The model processes data from flex sensors (finger bend) and IMU sensors (orientation and acceleration) to recognize five distinct gaming gestures.

## Credits

- **Research Paper**: [Game Gesture Recognition through Flex and Inertial Sensors](https://www.mdpi.com/1424-8220/24/18/6157) - Sensors 2024
- **Tutorial Reference**: [CS6000 Machine Learning Course](https://www.youtube.com/watch?v=lOz__F6rHns&list=PLBLFLFNcISlDhxLacxk601MiRlKxe1CV3&index=14) by Marwan Kau
- **Original Repository**: [CS6000-Google-Colab-ML](https://github.com/marwankau/CS6000-Google-Colab-ML/tree/main)

## Features

- **Data Preprocessing**: Converts sensor string arrays to numerical features
- **Feature Extraction**: Statistical features (mean, std, max, min, median, percentiles) from sensor readings
- **CNN Architecture**: 
  - 3 Convolutional layers (32, 64, 64 filters)
  - Batch normalization
  - Dense layers with dropout
  - Softmax classification for 5 gestures
- **Training**: Early stopping and learning rate reduction callbacks
- **Visualization**: Training history plots

## Dataset

The model uses sensor data from a smart glove containing:
- **Flex sensors**: 5 sensors measuring finger bend (index, thumb, little, middle, ring)
- **Pressure sensors**: 5 sensors measuring finger pressure
- **IMU sensors**: Orientation (Euler angles and quaternions) and linear acceleration

## Model Performance

Achieved **70% test accuracy** on the gesture recognition task with 5 gesture classes.

## Installation
```bash
pip install numpy pandas tensorflow scikit-learn matplotlib seaborn joblib
```

## Usage

1. Upload the dataset (`game_gestures.db.csv`)
2. Run the training script:
```python
   data_path = 'game_gestures.db.csv'
   model, history, scaler = train_and_evaluate(data_path, epochs=50)
```
3. Visualize results:
```python
   plot_training_history(history)
```
4. Save the model:
```python
   save_results(model, scaler, history, 'results')
```

## Model Architecture

- **Input**: 142 features (age, gender, sensor statistics)
- **Reshape**: 71×2 grid for 2D convolution
- **Conv2D layers**: 3 layers with increasing filters
- **Dense layers**: 128 → 64 neurons with dropout
- **Output**: 5 classes (softmax activation)

## Requirements

- Python 3.x
- TensorFlow
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib

## Project Structure
```
smart-glove-ml/
├── glove_data_ml.ipynb          # Main notebook
├── README.md                     # This file
├── PROJECT_EXPLANATION.md        # Detailed project explanation
└── results/                      # Saved models and training history
```

## License

This implementation is for educational purposes. Please refer to the original paper and dataset for licensing information.

## Citation

If you use this code, please cite the original paper:
```bibtex
@article{sensors24186157,
  title={Game Gesture Recognition through Flex and Inertial Sensors},
  journal={Sensors},
  volume={24},
  number={18},
  pages={6157},
  year={2024},
  publisher={MDPI}
}
```
