# Sentiment Analysis Using Machine Learning

![Sentiment Analysis Example](image.png)

This project demonstrates end-to-end sentiment analysis on social media data using various machine learning models. It includes data cleaning, exploratory data analysis (EDA), feature extraction, model training, evaluation, and deployment of a prediction API.

## Features
- Data loading and inspection
- Exploratory Data Analysis (EDA) with visualizations
- Text cleaning and preprocessing
- Feature extraction using TF-IDF
- Model training and comparison (Logistic Regression, Naive Bayes, SVM, Random Forest)
- Model evaluation and accuracy comparison
- Saving the best model and vectorizer
- FastAPI-based local prediction API
- Example predictions and dataset export

## Project Structure
- `Analysis.ipynb`: Main Jupyter notebook with all steps
- `sentimentdataset.csv`: Raw dataset
- `cleaned_sentiment_dataset.csv`: Cleaned dataset after processing
- `best_sentiment_model.pkl`: Saved best-performing model
- `tfidf_vectorizer.pkl`: Saved TF-IDF vectorizer
- `app.py`: FastAPI app for local API inference

## Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com/Adetayo047/Sentiment_analysis.git
cd Sentiment-Analysis
```

### 2. Install Dependencies
You can install all required packages using pip:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn nltk wordcloud fastapi uvicorn joblib
```
Or run the following cell in the notebook:
```python
pip install Pandas NumPy Matplotlib Seaborn Scikit-learn NLTK WordCloud
```

### 3. Run the Notebook
Open `Analysis.ipynb` in Jupyter or VS Code and run the cells step by step to:
- Load and inspect the data
- Perform EDA and visualize trends
- Clean and preprocess text
- Extract features and train models
- Evaluate and save the best model

### 4. Run the FastAPI App
After saving the model and vectorizer, start the API:
```bash
uvicorn app:app --reload
```
- The API will be available at `http://127.0.0.1:8000/`
- Use the `/predict` endpoint with a POST request to get sentiment predictions for new text.

#### Example Request
```json
POST /predict
{
  "text": "I love this new feature!"
}
```
Response:
```json
{
  "sentiment": "Positive"
}
```

## Notebook Workflow Overview
1. **Import Libraries**: All necessary libraries for data handling, visualization, modeling, and evaluation.
2. **Load Dataset**: Read the CSV file and inspect its structure.
3. **Initial Data Inspection**: Check for missing values, class distribution, and summary statistics.
4. **EDA**: Visualize sentiment distribution, platform/country trends, and relationships between features.
5. **Text Cleaning**: Remove URLs, mentions, hashtags, punctuation, and stopwords.
6. **Text Analysis**: Word counts, most common words, and word clouds for each sentiment.
7. **Feature Extraction**: Use TF-IDF to convert text to numerical features.
8. **Model Training**: Train and compare multiple ML models.
9. **Evaluation**: Visualize and compare model accuracies, print classification reports.
10. **Save Model**: Export the best model and vectorizer for deployment.
11. **API Deployment**: Use FastAPI to serve predictions locally.
12. **Export Cleaned Data**: Save the cleaned dataset for future use.

## Limitations
- The notebook assumes the dataset is in the correct format and available in the working directory.
- The FastAPI app uses a simplified text cleaning function for deployment (no NLTK dependency).
- Model performance depends on data quality and class balance.

