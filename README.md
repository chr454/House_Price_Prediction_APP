# California Housing Price Prediction

A machine learning web application that predicts California housing prices using a trained Random Forest regression model and a Flask-based web interface.

This project demonstrates an end-to-end machine learning workflow, from preparing a dataset and building a preprocessing pipeline to training, evaluating, saving, and deploying a trained model for user interaction.

## Project Overview

The project uses the California Housing dataset to build a machine learning model capable of predicting housing prices based on available housing features.

The workflow covers the major stages of a practical machine learning project:

1. Loading the dataset
2. Preparing the data
3. Building the preprocessing pipeline
4. Transforming numerical and categorical features
5. Training a Random Forest model
6. Evaluating model performance
7. Saving the trained model
8. Loading the model into a Flask application
9. Accepting user input through a web interface
10. Generating and displaying predictions

## Machine Learning Workflow

```text
California Housing Dataset
          |
          v
     Data Loading
          |
          v
     Data Preparation
          |
          v
  Preprocessing Pipeline
     /            \
    v              v
Numerical       Categorical
Transformer      Transformer
     \            /
      +----------+
           |
           v
     Random Forest
       Regressor
           |
           v
    Model Training
           |
           v
      Evaluation
     /           \
    v             v
 R² Score         MSE
           |
           v
     Trained Model
           |
       joblib.dump
           |
           v
      Saved Model
           |
           v
      Flask Backend
           |
           v
     Web Interface
           |
           v
    User Prediction
Dataset

The project uses the California Housing dataset.

The dataset is loaded and prepared before being passed through the machine learning preprocessing pipeline.

The project handles both:

Numerical features
Categorical features

Separate transformers are used to process the different feature types before they are passed to the machine learning model.

Preprocessing

A preprocessing pipeline is used to prepare the input data before model training.

The project uses:

A numerical transformer for numerical features.
A categorical transformer for categorical features.

This approach ensures that the data is transformed consistently during both training and prediction.

Machine Learning Model

The project uses a Random Forest algorithm for the prediction task.

The model is trained using the prepared California Housing dataset and subsequently evaluated using regression performance metrics.

Evaluation Metrics

The model is evaluated using:

R² Score
Mean Squared Error (MSE)

These metrics provide an indication of how well the trained model performs on the prediction task.

Model Persistence

After training and evaluation, the trained model is saved using joblib.dump.

This allows the trained model to be reused without having to retrain it every time the web application starts.

The saved model is subsequently loaded by the Flask application for making predictions.

joblib.dump(model, model_path)

The Flask backend loads the saved model and uses it to generate predictions from user-provided input.

Flask Web Application

The trained machine learning model is exposed through a Flask web application.

The Flask backend provides routes for:

Displaying the main interface.
Receiving user-submitted housing information.
Extracting and formatting the submitted data.
Passing the formatted data to the trained model.
Returning and displaying the predicted result.

The application therefore connects the machine learning model to a user-facing interface.

User Interface

A web interface was created to allow users to provide the required housing information and receive a prediction.

The overall interaction is:

User Input
    |
    v
Flask Web Form
    |
    v
Data Extraction & Formatting
    |
    v
Preprocessing
    |
    v
Trained Random Forest Model
    |
    v
Predicted House Price
    |
    v
Result Display
Technology Stack
Machine Learning
Python
Scikit-learn
Random Forest
R² Score
Mean Squared Error (MSE)
Data Processing
Numerical preprocessing
Categorical preprocessing
Machine learning pipelines
Model Persistence
Joblib
Web Application
Flask
HTML
CSS
Project Structure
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
Running the Project
1. Clone the repository
git clone https://github.com/chr454/House_Price_Prediction_APP.git
cd House_Price_Prediction_APP
2. Install the dependencies
pip install -r requirements.txt
3. Train the model

Run the model-building script to prepare the data, train and evaluate the Random Forest model, and save the trained model.

python model_building.py
4. Run the Flask application
python app.py

Open the local Flask address displayed in the terminal to access the application.

What I Learned

This project gave me practical experience with the complete machine learning development workflow.

In particular, I learned how to:

Prepare a real-world dataset for machine learning.
Build preprocessing pipelines for different feature types.
Train a Random Forest regression model.
Evaluate a regression model using R² Score and MSE.
Persist a trained machine learning model using Joblib.
Load a saved model into a separate application.
Connect a machine learning model to a Flask backend.
Accept and process user input through a web interface.
Serve machine learning predictions through a user-facing application.

One of the most important lessons from this project was that building a machine learning solution goes beyond training a model. The model also needs to be prepared, evaluated, persisted, integrated into an application, and made accessible to users.

Future Improvements

Potential improvements to the project include:

Adding more comprehensive model comparison.
Hyperparameter tuning for the Random Forest model.
Adding additional evaluation and visualization tools.
Improving input validation.
Adding more robust error handling.
Deploying the application to a production environment.
Adding monitoring for model performance.
Exploring alternative regression algorithms for comparison.
Author

Ogochukwu (Christiana) Nwamata

Computer Science | Data Science | AI/ML | AI Engineering | Research

LinkedIn
