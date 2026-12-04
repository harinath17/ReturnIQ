# ReturnIQ – Product Return Likelihood Prediction System

ReturnIQ is a machine learning-based web application that predicts the likelihood of a customer returning a purchased product based on relevant purchase and customer-related factors.

The application provides a simple web interface where users can enter product details and receive a return likelihood prediction.

## Key Features

- Predicts the likelihood of product returns using machine learning.
- Simple and user-friendly web interface.
- Accepts relevant product and purchase-related inputs.
- Integrates machine learning models with a Flask backend.
- Helps understand factors that may influence product returns.

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Backend and machine learning |
| Flask | Web application framework |
| HTML | Frontend structure |
| CSS | Frontend styling |
| Pandas | Data processing |
| Scikit-learn | Machine learning |
| Git & GitHub | Version control |

## Machine Learning

The project explores multiple classification algorithms:

- Logistic Regression
- Decision Tree
- Random Forest

The models are evaluated using cross-validation to compare their performance.

## Project Structure

```text
ReturnIQ/
│
├── app.py
├── dataset.csv
├── requirements.txt
├── templates/
│   └── index.html
├── .gitignore
└── README.md
```

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/harinath17/ReturnIQ.git
```

### 2. Navigate to the project directory

```bash
cd ReturnIQ
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
python app.py
```

### 5. Open in your browser

```text
http://127.0.0.1:5000
```

## What I Learned

- Integrating machine learning models with Flask.
- Working with datasets and data preprocessing.
- Comparing classification algorithms.
- Connecting frontend interfaces with backend logic.
- Understanding the end-to-end workflow of a machine learning web application.

## Future Improvements

- Improve model evaluation and prediction reliability.
- Add interactive data visualizations.
- Enhance the user interface.
- Deploy the application for public access.

## Author

**Harinath**

Computer Science Engineering Student | Aspiring Java Full Stack Developer
