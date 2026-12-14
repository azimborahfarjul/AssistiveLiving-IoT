# mmWave Radar-Based Human Activity & Posture Recognition using TinyML

A privacy-friendly, contactless human activity recognition system built using **ESP32-S3-Pico, RD-03D mmWave Radar, and DFRobot C4001 Radar**. The system uses machine learning and TinyML to recognize human activities and static postures in real time.

## Project Overview

This project aims to develop an intelligent human activity recognition system using mmWave radar technology.

It combines two radar sensors to capture movement and posture-related information. The collected sensor data is processed using machine learning models deployed on the ESP32-S3, enabling real-time activity recognition directly on the edge device.

The recognized activity is displayed on an OLED screen, while sensor readings can be stored in CSV format for dataset collection and further analysis.

**The primary focus is human activity and posture recognition, not location tracking.**

## Hardware Components

| Component | Purpose |
|---|---|
| ESP32-S3-Pico | Main microcontroller and edge processing |
| RD-03D mmWave Radar | Human detection, position, distance and movement measurements |
| DFRobot C4001 Radar | Human presence, range, speed and echo-energy measurements |
| OLED Display | Displays recognized activities and system status |
| MicroSD Card Module | Stores sensor readings |
| Prototype PCB | Hardware integration |
| Li-Po Battery | Portable power supply |

## Hardware Prototype

The prototype integrates both radar sensors, an ESP32-S3-Pico and an OLED display into a compact embedded system.

<!-- Add your hardware photographs here -->
![Hardware Prototype](images/1.jpeg)

## System Architecture

```text
          Human Activity
                 |
                 v
       +-------------------+
       |   mmWave Sensors  |
       |  RD-03D + C4001   |
       +-------------------+
                 |
                 v
       +-------------------+
       |    ESP32-S3-Pico  |
       | Sensor Acquisition|
       +-------------------+
                 |
                 v
       +-------------------+
       | Feature Extraction|
       | Motion / Static   |
       +-------------------+
                 |
                 v
       +-------------------+
       |  TinyML Inference |
       | Motion Classifier |
       | Static Classifier |
       +-------------------+
                 |
                 v
          Final Prediction
             /       \
            v         v
       +---------+ +---------+
       |  OLED   | | SD Card |
       | Display | | CSV Log |
       +---------+ +---------+
```

## Recognized Activities

The system is designed to recognize eight activity classes:

| No. | Activity |
|---|---|
| 1 | No Person |
| 2 | Entry |
| 3 | Exit |
| 4 | Walking |
| 5 | Sit to Stand |
| 6 | Stand to Sit |
| 7 | Sitting |
| 8 | Standing |

## Machine Learning Approach

The project uses a **Two-Stage TinyML Classification Architecture**.

### Stage 1: Motion Classification

The first model identifies movement-related activities and detects when the subject is in a static state.

Classes:

- No Person
- Entry
- Exit
- Walking
- Sit to Stand
- Stand to Sit
- Static

Motion-related features include:

- Target detection ratio
- Radar distance variations
- Average and absolute speed
- Position variations
- C4001 range and speed statistics

### Stage 2: Static Posture Classification

When the first model identifies a static state, the second model distinguishes between:

- Sitting
- Standing

This model uses radar-related features such as C4001 echo energy and range to identify static human posture.

### TinyML Deployment

The models are trained using Python and TensorFlow. The trained models are converted into TensorFlow Lite format and optimized using INT8 quantization for embedded deployment.

The generated model data and feature-processing code are integrated into the ESP32-S3 firmware for real-time inference.

## Dataset Collection

Radar measurements are collected and labelled for each activity. The collected data is stored in CSV files for preprocessing, feature extraction and model training.

The dataset contains sensor measurements such as:

| Feature | Description |
|---|---|
| `timestamp_ms` | Sample timestamp |
| `activity` | Activity label |
| `repetition_id` | Recording repetition identifier |
| `rd_valid` | RD-03D target validity |
| `rd_x_mm` | RD-03D X-coordinate |
| `rd_y_mm` | RD-03D Y-coordinate |
| `rd_speed_cms` | RD-03D speed |
| `rd_distance_cm` | RD-03D distance |
| `rd_angle_deg` | RD-03D angle |
| `c4001_ok` | C4001 sensor status |
| `c4001_targets` | C4001 target information |
| `c4001_range_m` | C4001 measured range |
| `c4001_speed_mps` | C4001 measured speed |
| `c4001_energy` | C4001 echo energy |

## Hardware Pin Configuration

Current ESP32-S3 pin configuration:

| Module | Signal | GPIO |
|---|---|---|
| C4001 | SDA | GPIO 6 |
| C4001 | SCL | GPIO 7 |
| OLED | SDA | GPIO 8 |
| OLED | SCL | GPIO 9 |
| RD-03D | RX | GPIO 4 |
| RD-03D | TX | GPIO 5 |
| SD Card | CS | GPIO 10 |
| SD Card | SCK | GPIO 12 |
| SD Card | MISO | GPIO 13 |
| SD Card | MOSI | GPIO 11 |

## Technology Stack

- **Programming Languages:** C++, Python
- **Microcontroller:** ESP32-S3
- **Embedded Development:** Arduino IDE
- **Machine Learning:** TensorFlow, Keras
- **TinyML:** TensorFlow Lite
- **Data Processing:** NumPy, Pandas
- **Model Evaluation:** Scikit-learn
- **Communication:** UART, I2C, SPI
- **Dataset Format:** CSV


## Getting Started

### 1. Hardware Setup

1. Connect the RD-03D radar to the ESP32-S3 using UART.
2. Connect the C4001 radar using I2C.
3. Connect the OLED display.
4. Connect the microSD module using SPI.
5. Verify all power and ground connections.

### 2. Firmware Setup

1. Install Arduino IDE.
2. Install the ESP32 board package.
3. Select the appropriate ESP32-S3 board.
4. Install the required sensor and display libraries.
5. Add the required model header files.
6. Open the Arduino firmware.
7. Compile and upload the firmware.

### 3. Dataset Preparation and Training

1. Collect radar readings for each activity.
2. Save recordings as CSV files.
3. Inspect and preprocess the collected data.
4. Extract relevant sensor features.
5. Train the classification models.
6. Evaluate the models using appropriate metrics.

### 4. Model Deployment

1. Convert the trained models into TensorFlow Lite format.
2. Apply INT8 quantization where supported.
3. Export model data and preprocessing parameters.
4. Integrate the models into the ESP32-S3 firmware.
5. Upload the firmware and test real-time predictions.

## Model Evaluation

The classification models are evaluated using:

- Accuracy
- Precision (Macro)
- Recall (Macro)
- F1-score (Macro)
- F1-score (Weighted)
- Confusion Matrix

Use repetition-wise or session-wise splitting to reduce data leakage between training and testing datasets.

## Applications

- Assistive living systems
- Contactless human activity recognition
- Elderly activity monitoring
- Privacy-friendly indoor monitoring
- Smart healthcare applications
- Posture recognition systems

## Future Improvements

- Improve classification accuracy with additional data collection.
- Test the system across different users and sensor distances.
- Optimize inference latency and memory consumption.
- Improve battery life and power management.
- Add fall detection and emergency activity recognition.
- Develop long-term activity monitoring and analysis.

## Key Highlights

- Dual mmWave radar-based sensing.
- Camera-free and contactless activity recognition.
- Two-stage TinyML classification architecture.
- INT8 quantized TensorFlow Lite models.
- Real-time inference on ESP32-S3.
- OLED-based activity visualization.
- CSV-based dataset collection and analysis.

---

**Project Domain:** Embedded Systems | TinyML | Machine Learning | IoT | Human Activity Recognition
