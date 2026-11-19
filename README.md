# Network Intrusion Detection System

A machine learning model that detects malicious activity in network traffic and classifies it as normal or an attack.

## Overview

Network intrusion detection helps identify unauthorized access and attacks on a network. This project trains a machine learning model on network traffic data to automatically flag suspicious connections.

## Features

- Preprocessing of network traffic data
- Machine learning model for detecting intrusions
- Evaluation using accuracy, precision, recall, and F1-score
- Simple application interface for making predictions

## Project Structure

```
├── app/               # Application code
├── models/            # Trained model files
├── src/               # Preprocessing, training, and evaluation code
├── main.py            # Entry point
├── requirements.txt   # Python dependencies
└── .gitignore
```

## Installation

```bash
git clone https://github.com/sriram9632/Network-intrusive-detection-system.git
cd Network-intrusive-detection-system
pip install -r requirements.txt
```

## Usage

```bash
python main.py
```

## Tech Stack

Python, scikit-learn, pandas, NumPy

## Author

[sriram9632](https://github.com/sriram9632)
