# SMS Spam Detection System
## Machine Learning-Based SMS Classification

A machine learning-powered text classification system that detects spam messages in SMS texts. Built as part of the **AI/ML Engineer Intern Technical Assignment** at Ardentix.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.0+-red.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0+-orange.svg)

---

## 🎯 Why SMS Spam Detection?

SMS spam is a growing problem affecting millions of mobile users worldwide. Spam messages often contain:
- Phishing attempts and fraudulent links
- Unwanted promotional content
- Scam offers promising fake prizes

Building an automated spam detection system helps protect users from these threats and improves the mobile messaging experience.

---

## 📊 Dataset

**SMS Spam Collection Dataset**
- **Source**: [UCI Machine Learning Repository / Kaggle](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset)
- **Size**: 5,574 SMS messages
- **Classes**: Binary classification (Ham / Spam)
- **Distribution**: ~87% Ham, ~13% Spam
- **Split**: 80% Training, 20% Testing

| Column | Description |
|--------|-------------|
| `v1` (label) | ham or spam |
| `v2` (message) | Raw SMS text |

---

## 🔧 Approach

### 1. Text Preprocessing
- **Lowercasing**: Converts all text to lowercase for uniformity
- **Special Character Removal**: Keeps only alphabetic characters
- **Stopword Removal**: Filters out common English stopwords using NLTK

### 2. Feature Extraction
- **TF-IDF Vectorization**: Converts text to numerical features
  - Max features: 5,000 (optimized for short SMS messages)
  - N-gram range: (1, 2) - unigrams and bigrams
  - Minimum document frequency: 2

### 3. Models Implemented

| Model | Why Chosen |
|-------|------------|
| **Logistic Regression** | Fast, interpretable, works well with high-dimensional sparse text data |
| **Multinomial Naive Bayes** | Classic choice for text classification, performs well on short messages |
| **Linear SVM** | Effective for high-dimensional data, finds optimal decision boundary |

### 4. Evaluation Metrics
- **Accuracy**: Overall correctness of predictions
- **Precision**: How many predicted spam messages are actually spam
- **Recall**: How many actual spam messages were detected
- **F1-Score**: Harmonic mean of precision and recall
- **Confusion Matrix**: Visual representation of prediction results

---

## 📈 Results & Observations

- All three models achieve **>95% accuracy** on the test set
- **Naive Bayes** often has the highest recall, catching more spam messages
- **Logistic Regression** provides a good balance between precision and recall
- **Linear SVM** achieves competitive performance with fast training
- The high class imbalance (87% ham) makes precision and recall particularly important metrics

---

## ⚠️ Limitations

- Classical ML models using TF-IDF may struggle with emerging spam patterns
- Short messages with few words can be harder to classify accurately
- The model may misclassify legitimate messages containing common spam keywords

---

## 🚀 Setup & Installation

### Prerequisites
- Python 3.8 or higher
- pip (Python package manager)

### Installation Steps

1. **Clone the repository**
   ```bash
   git clone https://github.com/sohakousar/text-classification.git
   cd text-classification
   ```

2. **Create a virtual environment** (recommended)
   ```bash
   python -m venv venv
   
   # Windows
   venv\Scripts\activate
   
   # macOS/Linux
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Download the dataset**
   - Download `spam.csv` from [Kaggle](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset)
   - Place it in the project root directory

5. **Run the application**
   ```bash
   streamlit run app.py
   ```

6. **Access the app**
   - Open your browser and navigate to `http://localhost:8501`

---

## 📁 Project Structure

```
text-classification/
├── app.py                 # Main Streamlit application
├── requirements.txt       # Python dependencies
├── spam.csv               # SMS Spam Collection Dataset
└── README.md              # Project documentation
```

---

## 📦 Dependencies

| Library | Purpose |
|---------|---------|
| `numpy` | Numerical computations |
| `pandas` | Data manipulation |
| `scikit-learn` | ML models & evaluation |
| `nltk` | Natural language processing |
| `matplotlib` | Plotting & visualization |
| `seaborn` | Statistical visualizations |
| `streamlit` | Web application framework |

---

## 🎯 Features

- ✅ **Multi-Model Comparison**: Compare 3 different ML models side-by-side
- ✅ **Interactive Visualizations**: Bar charts and confusion matrices
- ✅ **Real-time Prediction**: Test any SMS message instantly
- ✅ **Detailed Metrics**: Full classification reports per model
- ✅ **User-Friendly Interface**: Clean Streamlit UI

---

## 🖥️ Screenshots

After running the application, you'll see:
1. Model evaluation metrics comparison table
2. Accuracy bar chart visualization
3. Confusion matrix heatmap for selected model
4. Interactive text input for spam prediction

---

## 👤 Author

**Soha Kousar**  
Computer Science Engineering  
AI/ML Engineer Intern Applicant – Ardentix

---

## 📄 License

This project is created for educational purposes as part of a technical assignment.
