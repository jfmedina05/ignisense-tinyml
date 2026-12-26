# IgniSense | Embedded TinyML Event Detection

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)
![C++](https://img.shields.io/badge/C++-00599C?style=flat-square&logo=cplusplus&logoColor=white)
![ESP32-S3](https://img.shields.io/badge/ESP32--S3-E7352C?style=flat-square&logo=espressif&logoColor=white)
![TinyML](https://img.shields.io/badge/TinyML-Edge%20AI-blue?style=flat-square)
![INT8](https://img.shields.io/badge/Quantization-INT8-purple?style=flat-square)
![Status](https://img.shields.io/badge/Status-Proof%20of%20Concept-yellow?style=flat-square)

## Overview

IgniSense is a firefighter smart health monitoring system developed as part of an engineering senior capstone project at Indiana University Bloomington.

The system is designed to provide an additional layer of situational awareness by monitoring firefighter movement, physiological measurements, and environmental conditions to identify potential safety-related events.

This repository focuses on the embedded machine learning subsystem, including multi-sensor data processing, synthetic dataset generation, neural network training, model evaluation, INT8 quantization, and preliminary ESP32-S3 hardware verification.

The long-term objective is to enable resource-efficient, on-device event detection and communicate potential emergencies to an incident command station through LoRa wireless communication.

> **Mission:** Build technology that improves people's lives.

## Project Objectives

- Develop a lightweight neural network for embedded event detection.
- Integrate inertial, physiological, and environmental sensor measurements.
- Perform inference directly on a resource-constrained microcontroller.
- Reduce model storage and computational requirements through INT8 quantization.
- Investigate class-specific confidence thresholds and false-alert mitigation.
- Support future integration with BLE and LoRa communication.
- Establish a reproducible framework for real-world sensor validation.

## Current Results

| Metric | Result |
|---|---:|
| Float32 synthetic test accuracy | 93.30% |
| INT8 synthetic test accuracy | 92.60% |
| Float32 macro F1-score | 93.36% |
| INT8 macro F1-score | 92.69% |
| Quantization accuracy reduction | 0.70 percentage points |
| INT8 model size | 27.85 KiB |
| ESP32-S3 initial inference time | 2.319 ms |
| Initial hardware golden-vector test | Passed |

**All reported classification metrics are based on synthetic data.** The hardware inference time is from an initial golden-vector test and does not represent total system or alert transmission latency.

## System Architecture

```mermaid
flowchart TD
    A["Six-Axis IMU"]
    B["ECG-Derived Heart Rate"]
    C["Skin Temperature"]
    D["Ambient Temperature"]

    A --> E["Multi-Sensor Synchronization"]
    B --> E
    C --> E
    D --> E

    E --> F["Sliding Window Buffer"]
    F --> G["Feature Normalization"]
    G --> H["INT8 Quantization"]
    H --> I["Embedded Neural Network"]
    I --> J["Four Classification Scores"]
    J --> K["Proposed Event Verification"]
    K --> L["Proposed LoRa Alert Transmission"]
    L --> M["Incident Command Station"]
```

The reference architecture uses an ESP32-S3 as the central processing platform. BLE is intended to support communication between sensor modules, while LoRa is intended to transmit processed event information to the incident command station.

The model executes locally on the microcontroller rather than requiring continuous transmission of raw sensor data or cloud-based inference.

## Input Features

The current model processes nine synchronized sensor features.

| Index | Feature | Unit |
|---:|---|---|
| 0 | X-axis acceleration | g |
| 1 | Y-axis acceleration | g |
| 2 | Z-axis acceleration | g |
| 3 | X-axis angular velocity | °/s |
| 4 | Y-axis angular velocity | °/s |
| 5 | Z-axis angular velocity | °/s |
| 6 | ECG-derived heart rate | bpm |
| 7 | Skin temperature | °C |
| 8 | Ambient temperature | °C |

Input data is represented as Float32 before normalization and INT8 quantization.

### Temporal Window Configuration

| Parameter | Value |
|---|---:|
| Effective sampling frequency | 25 Hz |
| Window duration | 2 seconds |
| Samples per window | 50 |
| Features per sample | 9 |
| Window hop | 10 samples |
| Inference interval | 400 ms |
| Window overlap | 80% |
| Input tensor shape | 1 × 50 × 9 |
| Input values per window | 450 |

Overlapping windows enable frequent classification while retaining two seconds of sensor context.

Slower physiological and environmental measurements are aligned with inertial measurements using a zero-order hold approach in the reference design.

## Event Classification

The neural network produces four classification scores representing potential operational states.

| Class | Operational State | Description |
|---:|---|---|
| 0 | Normal Activity | Routine movement or noncritical stationary activity |
| 1 | Fall Candidate | Sudden impact and orientation change |
| 2 | Stopped / Abnormal | Reduced movement combined with potentially abnormal physiological measurements |
| 3 | Heat Stress Candidate | Elevated exertion, heart rate, and temperature patterns |

Abnormal classifications represent preliminary event candidates rather than confirmed emergencies or medical diagnoses.

A separate event-verification layer is proposed to evaluate sensor quality, confidence thresholds, and temporal persistence before issuing alerts.

## Synthetic Dataset

Due to the limited availability of representative firefighter-specific multi-sensor datasets, the current development framework uses synthetic sensor windows.

The simulation includes:

- Normal walking, crawling, working, and stationary activity.
- Acceleration impulses and orientation changes.
- Reduced motion and abnormal heart-rate patterns.
- Elevated activity intensity and temperature patterns.
- Sensor noise and individual variability.
- Impact-like disturbances during normal activity.

### Dataset Distribution

| Dataset | Windows per Class | Total Windows |
|---|---:|---:|
| Training | 1,000 | 4,000 |
| Validation | 250 | 1,000 |
| Testing | 250 | 1,000 |
| **Total** | **1,500** | **6,000** |

Training, validation, and testing datasets are generated using separate random seeds.

Feature normalization is calculated using training data only to prevent information leakage into the validation and test datasets.

## Neural Network Architecture

The model uses a lightweight Multi-Layer Perceptron (MLP) selected for its relatively low computational complexity and suitability for microcontroller-based inference.

```mermaid
flowchart TD
    A["Input: 50 × 9"]
    B["Flatten: 450 Values"]
    C["Dense: 48 Neurons + ReLU"]
    D["Dense: 24 Neurons + ReLU"]
    E["Dense: 4 Neurons + Softmax"]

    A --> B --> C --> D --> E
```

| Layer | Output Size | Trainable Parameters |
|---|---:|---:|
| Input | 50 × 9 | 0 |
| Flatten | 450 | 0 |
| Dense + ReLU | 48 | 21,648 |
| Dense + ReLU | 24 | 1,176 |
| Dense + Softmax | 4 | 100 |
| **Total** | | **22,924** |

### Training Configuration

| Parameter | Configuration |
|---|---|
| Optimizer | Adam |
| Learning rate | 0.001 |
| Maximum epochs | 30 |
| Batch size | 64 |
| Loss function | Sparse categorical cross-entropy |
| Early stopping | Validation loss |
| Random seed | 42 |

## INT8 Model Quantization

The trained Float32 neural network is converted into a fully quantized INT8 TensorFlow Lite model using post-training quantization.

A representative calibration dataset containing 400 normalized training windows is used to determine activation quantization ranges.

The model conversion enforces INT8 input and output tensors.

### Quantization Parameters

| Parameter | Value |
|---|---:|
| Input scale | 0.122680448 |
| Input zero point | -2 |
| Output scale | 0.00390625 |
| Output zero point | -128 |
| Serialized INT8 model size | 28,520 bytes |
| Serialized INT8 model size | 27.85 KiB |

The exported C++ preprocessing header contains the training normalization parameters, input quantization parameters, feature definitions, and window configuration required for consistent embedded preprocessing.

The serialized model size represents model storage, not total firmware RAM consumption. Runtime tensor-arena requirements must be measured on the target hardware.

## Model Evaluation

Both models are evaluated using a held-out synthetic test dataset containing 1,000 sensor windows.

### Performance Comparison

| Metric | Float32 | INT8 |
|---|---:|---:|
| Test accuracy | 93.30% | 92.60% |
| Macro F1-score | 93.36% | 92.69% |

The quantized model demonstrates a reduction of only 0.70 percentage points in synthetic test accuracy following conversion to INT8.

### INT8 Class-Specific Performance

| Operational State | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| Normal Activity | 82.72% | 90.00% | 86.21% |
| Fall Candidate | 100.00% | 96.40% | 98.17% |
| Stopped / Abnormal | 92.50% | 88.80% | 90.61% |
| Heat Stress Candidate | 96.36% | 95.20% | 95.77% |

### INT8 Confusion Matrix

Rows represent true synthetic classes, and columns represent predicted classes.

| Actual / Predicted | Normal | Fall | Stopped | Heat Stress |
|---|---:|---:|---:|---:|
| Normal | 225 | 0 | 18 | 7 |
| Fall | 7 | 241 | 0 | 2 |
| Stopped / Abnormal | 28 | 0 | 222 | 0 |
| Heat Stress | 12 | 0 | 0 | 238 |

These results establish a preliminary performance baseline for future experiments using representative sensor recordings.

## Alert Threshold Analysis

Class-specific confidence threshold analysis is performed using the synthetic validation dataset.

The analysis evaluates:

- Precision
- Recall
- False-positive rate
- Confidence thresholds from 0.25 to 0.99
- 75 threshold values per abnormal event class

The objective is to investigate the trade-off between missed detections and unnecessary alerts.

Operational alert thresholds have not yet been established. Future threshold selection will require representative sensor data, controlled testing, academic research, and consultation with fire department personnel.

## ESP32-S3 Hardware Verification

An initial golden-vector test was conducted on ESP32-S3 hardware to verify basic embedded model execution.

A golden test vector contains a known sensor input, its quantized representation, and the expected model output.

| Verification Metric | Result |
|---|---|
| Expected classification | Class 2: Stopped / Abnormal |
| Predicted classification | Class 2: Stopped / Abnormal |
| Classification score | 99.61% |
| Initial inference time | 2.319 ms |
| Test result | Passed |

This test establishes preliminary agreement between the reference model and embedded inference for a known input.

It does not establish real-world detection accuracy, operational reliability, or complete end-to-end system performance.

## Repository Structure

| File | Description |
|---|---|
| `Smart_Health_Monitoring_System_For_Firefighters (1)(4).ipynb` | Current nine-feature model development and evaluation notebook |
| `Smart_Health_Monitoring_System_For_Firefighters(1).ipynb` | Legacy eight-feature model development notebook |
| `firefighter_float32.keras` | Trained Float32 Keras model |
| `firefighter_model_int8.tflite` | Quantized INT8 TensorFlow Lite model |
| `firefighter_model.h` | Aligned C++ model byte array for embedded integration |
| `firefighter_preprocessing.h` | Embedded normalization and quantization functions |
| `golden_test_vector.json` | Known input and expected output for inference verification |
| `model_operators.txt` | Exported TensorFlow Lite operator inspection results |
| `FIREFIGHTER_TINYML_TECHNICAL_MANUAL.md` | Detailed technical architecture and engineering documentation |

## Getting Started

### Development Environment

- Python
- TensorFlow / Keras
- NumPy
- Pandas
- Scikit-learn
- Plotly
- Matplotlib
- Jupyter Notebook or Google Colab

The current notebook was executed using TensorFlow 2.21.0.

Install the Python dependencies:

```bash
pip install tensorflow==2.21.0 numpy pandas scikit-learn plotly matplotlib ipywidgets jupyter
```

Launch Jupyter Notebook:

```bash
jupyter notebook
```

Alternatively, open the current nine-feature notebook in Google Colab.

### Reproducing the Model

1. Open the current nine-feature development notebook.
2. Configure the experimental parameters.
3. Generate the synthetic training, validation, and testing datasets.
4. Normalize the sensor features.
5. Train the Float32 neural network.
6. Evaluate its classification performance.
7. Convert the model to INT8.
8. Evaluate quantized model performance.
9. Perform confidence threshold analysis.
10. Export the embedded deployment artifacts.

For local notebook execution, update `OUTPUT_DIR` to a suitable local directory. The notebook's existing output path is configured for Google Colab.

The exported model, preprocessing parameters, and golden test vector should always be kept together as a version-matched set.

## Embedded Integration

The deployment artifacts are designed for integration into an ESP32-S3 firmware project using TensorFlow Lite Micro.

The intended inference workflow is:

1. Acquire and synchronize sensor measurements.
2. Maintain a rolling sensor window.
3. Normalize and quantize each input feature.
4. Populate the INT8 input tensor.
5. Execute embedded inference.
6. Dequantize the classification scores.
7. Evaluate event-specific verification criteria.
8. Communicate verified event information through the wireless subsystem.

The complete integrated sensor-acquisition firmware and LoRa communication implementation are outside the current scope of this repository.

## Development Roadmap

### Completed

- [x] Initial eight-feature neural network
- [x] Revised nine-feature sensor architecture
- [x] Synthetic multi-sensor dataset generation
- [x] Float32 model development
- [x] INT8 post-training quantization
- [x] Classification performance benchmarking
- [x] Confidence threshold analysis
- [x] Embedded deployment artifact generation
- [x] Initial ESP32-S3 golden-vector verification
- [x] TinyML technical documentation

### Future Development

- [ ] Collect representative six-axis motion and physiological sensor data
- [ ] Retrain and validate the model using real sensor measurements
- [ ] Integrate live sensor inputs and BLE communication
- [ ] Establish and validate class-specific alert thresholds
- [ ] Implement temporal event verification and sensor-quality checks
- [ ] Measure runtime RAM and tensor-arena requirements
- [ ] Integrate LoRa event transmission
- [ ] Evaluate end-to-end latency and communication reliability
- [ ] Conduct controlled, representative hardware testing

## Technical Documentation

For the complete engineering architecture, preprocessing equations, quantization methodology, firmware integration recommendations, and validation requirements, refer to the:

[IgniSense TinyML Technical Manual](FIREFIGHTER_TINYML_TECHNICAL_MANUAL.md)

## Technology Stack

| Category | Technologies |
|---|---|
| Machine Learning | TensorFlow, Keras, Scikit-learn |
| Data Processing | Python, NumPy, Pandas |
| Visualization | Plotly, Matplotlib |
| Embedded Inference | TensorFlow Lite Micro, C++ |
| Reference Microcontroller | ESP32-S3 |
| Planned Wireless Integration | BLE, LoRa |
| Development Environment | Jupyter Notebook, Google Colab |

## Limitations and Safety Disclaimer

IgniSense is an academic research and engineering proof of concept.

The current model has been trained and evaluated using synthetic data. Its performance has not been validated under representative firefighting conditions.

The system is not a certified medical device or life-safety system and is not intended to diagnose medical conditions, confirm unconsciousness, or replace established firefighter safety equipment and procedures.

Further data collection, engineering verification, and controlled testing are required before any operational use.

## Author

**Jaiden Medina**

- B.S. Computer Engineering — Indiana University Bloomington
- Accelerated M.S. Intelligent Systems Engineering
- Embedded Machine Learning and Wireless Communication Subsystem

Developed as part of the IgniSense engineering senior capstone project.

[GitHub](https://github.com/jfmedina05) |
[LinkedIn](https://www.linkedin.com/in/jaiden-medina/) |
[Portfolio](https://www.jaidenmedina.com)
