# Iris ML API

## Overview

This project is a Flask-based REST API that predicts the species of Iris flowers using a trained Machine Learning classification model. The application is Dockerized and deployed on Render for easy access and testing.

---

## Live Demo

https://iris-ml-api-gyqn.onrender.com/

---

## GitHub Repository

https://github.com/JayantChaudhary1980/iris-ml-api

---

## Features

- RESTful API
- Iris species prediction
- Trained Machine Learning model
- Docker support
- JSON request and response
- Render deployment

---

## Technologies Used

- Python
- Flask
- Scikit-learn
- Pandas
- NumPy
- Docker

---

## Project Structure

```
iris-ml-api/

│── app.py
│── train_model.py
│── Dockerfile
│── requirements.txt
│── README.md
│
├── model/
└── saved_model/
```

---

## Installation

Clone the repository

```bash
git clone https://github.com/JayantChaudhary1980/iris-ml-api.git
```

Navigate to the project

```bash
cd iris-ml-api
```

Create a virtual environment

```bash
python -m venv venv
```

Activate the virtual environment

```bash
source venv/bin/activate
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the API

```bash
python app.py
```

---

## API Endpoint

**POST**

```
/predict
```

Example JSON

```json
{
  "sepal_length": 5.1,
  "sepal_width": 3.5,
  "petal_length": 1.4,
  "petal_width": 0.2
}
```

---

## Deployment

The API is deployed on Render and can be tested using the live deployment link above or through Postman/cURL.

---

## Author

**Name:** Jayant Chaudhary

**Application No.:** IN26011386

**University Registration No.:** 23BCE10085

**University:** VIT Bhopal University

**Internship:** Artificial Intelligence and Machine Learning Internship – Batch 2(B) - 6:00 PM - 8:00 PM