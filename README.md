# California Housing Price Prediction

A machine learning web application that predicts California housing prices using a trained Random Forest regression model and a Flask-based web interface.

This project demonstrates an end-to-end machine learning workflow, from preparing a dataset and building a preprocessing pipeline to training, evaluating, saving, and integrating a trained model into a web application.

## Project Overview

The project uses the California Housing dataset to develop a machine learning model capable of predicting housing prices based on housing-related features.

The implementation covers the major stages of a practical machine learning workflow:

1. Loading the dataset
2. Preparing the data
3. Building the preprocessing pipeline
4. Transforming numerical and categorical features
5. Training a Random Forest model
6. Evaluating the model
7. Saving the trained model
8. Loading the model into a Flask application
9. Receiving user input through a web interface
10. Generating and displaying predictions

## Dataset

The project uses the **California Housing dataset**.

The data is loaded and prepared before being passed through a preprocessing pipeline. The pipeline handles different types of features using separate transformers for numerical and categorical data.

## Data Preprocessing

A preprocessing pipeline is used to prepare the dataset before model training.

The project uses:

- A numerical transformer for numerical features.
- A categorical transformer for categorical features.

This ensures that the input data is transformed appropriately before being passed to the machine learning model.

The same preprocessing workflow is also used when new data is supplied to the trained model through the Flask application.

## Machine Learning Model

The project uses a **Random Forest** algorithm for housing price prediction.

The model is trained using the prepared California Housing dataset and evaluated using regression metrics.

### Evaluation Metrics

The model is evaluated using:

- **R² Score**
- **Mean Squared Error (MSE)**

These metrics are used to assess the model's predictive performance.

## Model Persistence

After training and evaluation, the trained model is saved using `joblib.dump`.

This allows the trained model to be reused without retraining it whenever the web application is started.

The saved model is loaded by the Flask application and used to generate predictions from user-provided housing information.

```python
joblib.dump(model, model_path)
```

## Flask Web Application

The trained machine learning model is integrated into a Flask web application.

The Flask backend provides routes for:

- Displaying the main application page.
- Receiving user-submitted housing information.
- Extracting and formatting the submitted data.
- Passing the formatted data to the trained model.
- Generating the predicted house price.
- Displaying the prediction to the user.

This connects the trained machine learning model to a user-facing application.

## User Interface

A web interface was created to allow users to enter the required housing information and receive a prediction.

The overall workflow is:

```text
User Input
    |
    v
Flask Web Interface
    |
    v
Data Extraction & Formatting
    |
    v
Preprocessing Pipeline
    |
    v
Trained Random Forest Model
    |
    v
Predicted House Price
    |
    v
Result Display
```

## Technology Stack

### Programming

- Python

### Machine Learning

- Scikit-learn
- Random Forest
- Regression
- R² Score
- Mean Squared Error (MSE)

### Data Processing

- Numerical preprocessing
- Categorical preprocessing
- Machine learning pipelines

### Model Persistence

- Joblib

### Web Application

- Flask
- HTML
- CSS

## Project Structure

```text
House_Price_Prediction_APP/
│
├── model/
│   └── ...
│
├── templates/
│   └── ...
│
├── app.py
├── model_building.py
├── train.csv
├── requirements.txt
└── ...
```

## Running the Project

### 1. Clone the repository

```bash
git clone https://github.com/chr454/House_Price_Prediction_APP.git
cd House_Price_Prediction_APP
```

### 2. Install the dependencies

```bash
pip install -r requirements.txt
```

### 3. Train the model

Run the model-building script to prepare the data, train and evaluate the Random Forest model, and save the trained model.

```bash
python model_building.py
```

### 4. Run the Flask application

```bash
python app.py
```

Open the local Flask address displayed in the terminal to access the application.

## Why I Built This

I built this project to gain practical experience with the complete machine learning workflow, rather than focusing only on training a model.

The project allowed me to work through the process of preparing data, creating preprocessing pipelines, training and evaluating a model, persisting the trained model, and integrating it into a web application where users can interact with the prediction system.

## What I Learned

This project strengthened my practical understanding of:

- Preparing datasets for machine learning.
- Building preprocessing pipelines for numerical and categorical features.
- Training a Random Forest regression model.
- Evaluating regression models using R² Score and MSE.
- Persisting trained models using Joblib.
- Loading a saved model into a separate application.
- Connecting a machine learning model to a Flask backend.
- Processing user input through a web interface.
- Serving machine learning predictions through a user-facing application.

One of the most important lessons from this project was that building a machine learning solution involves more than training a model. A useful ML system also needs appropriate data preparation, evaluation, model persistence, application integration, and a way for users to interact with the resulting system.

## Future Improvements

Potential improvements include:

- Comparing the Random Forest model with additional regression algorithms.
- Hyperparameter tuning to explore potential improvements in model performance.
- Adding data visualization and exploratory data analysis.
- Improving input validation and error handling.
- Adding more comprehensive model evaluation.
- Deploying the application to a production environment.
- Exploring model monitoring and performance tracking.

## Project Status

This project represents an end-to-end implementation of a machine learning prediction workflow, from dataset preparation and model training to deployment through a Flask web application.

## Author

**Ogochukwu (Christiana) Nwamata**

Computer Science | Data Science | AI/ML | AI Engineering | Research

[LinkedIn](https://www.linkedin.com/in/ogochukwu-nwamata-39a620235/)
