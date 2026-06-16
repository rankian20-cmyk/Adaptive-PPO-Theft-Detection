# Adaptive PPO for Electricity Theft Detection

This repository contains the implementation of a Reinforcement Learning-based approach for detecting electricity theft. The core model utilizes an Adaptive Proximal Policy Optimization (PPO) algorithm to identify fraudulent consumption patterns.

## Repository Structure

Currently, the repository includes the following main scripts:

*   **`04.1_run_ppo_raw_binary.py`**: The main script for training and evaluating the PPO agent. It handles data preprocessing, sets up the Reinforcement Learning environment, trains the model, and generates evaluation metrics (such as Confusion Matrix, ROC curve, and PR curve).
*   **`05_run_baselines_comparison.py`**: A script used to train and evaluate standard baseline machine learning models to compare their performance against the proposed PPO model.

## Technologies and Libraries Used
*   Python 3.x
*   PyTorch (CUDA supported)
*   Pandas & NumPy (Data manipulation)
*   Scikit-learn (Metrics and baselines)
*   Matplotlib & Seaborn (Data visualization)

## How to Use
1.  Clone this repository to your local machine.
2.  Ensure you have the required libraries installed.
3.  Run the `04.1_run_ppo_raw_binary.py` script to train the main PPO model.
4.  Run `05_run_baselines_comparison.py` to test baseline models for performance comparison.

---
*Note: This repository is part of an ongoing research project on electricity theft detection using Deep Reinforcement Learning.*
