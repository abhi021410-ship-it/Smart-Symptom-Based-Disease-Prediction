# 🩺 Smart Symptom-Based Disease Prediction System

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://python.org)
[![Flask](https://img.shields.io/badge/Flask-2.3.3-green)](https://flask.palletsprojects.com)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3.0-orange)](https://scikit-learn.org)

**AI-powered web application** that predicts diseases from user‑selected symptoms using machine learning (Random Forest / Decision Tree). Built with Flask, Bootstrap, and Scikit‑learn.

## ✨ Features

- 🔍 **Searchable multi‑select symptom dropdown** – 133 symptoms available.
- 🤖 **High accuracy ML model** – 100% accuracy on test data (41 diseases).
- 📊 **Confidence scores** – Shows probability for the top prediction.
- 🏆 **Top 3 possible diseases** – Helps users understand alternatives.
- 🩹 **Precautions & disease description** – Actionable health advice.
- ⚕️ **Doctor consultation reminder** – Ethical medical disclaimer.
- 📱 **Fully responsive** – Works on mobile, tablet, and desktop.
- 🎨 **Modern dark theme** – Premium UI for portfolio/resume.

## 🧠 Tech Stack

**Backend**: Python, Flask, Scikit-learn, Pandas, NumPy, Joblib  
**Frontend**: HTML5, CSS3, Bootstrap 5, JavaScript, Select2 (searchable dropdown)  
**ML Models**: Decision Tree, Random Forest (ensemble)  
**Deployment**: Render, Railway, or any WSGI server (Gunicorn)

## 📊 Dataset

The model is trained on the [Disease Prediction Dataset from Kaggle](https://www.kaggle.com/datasets/kaushil268/disease-prediction-using-machine-learning) (`Training.csv`).  
It contains **4920 rows**, **133 binary symptoms**, and **41 unique diseases**.

## 🚀 Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/yourusername/Smart-Disease-Prediction.git
cd Smart-Disease-Prediction