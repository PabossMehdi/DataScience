# DataScience
# 🎓 IUIC AI Admission Assistant — Student Query Analytics & Intent Classification

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-NLP%20%26%20ML-orange?logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?logo=pandas&logoColor=white)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)

## 📌 Project Overview
During every admission cycle at **Iqra University Islamabad Campus (IUIC)**, prospective students ask hundreds of repetitive questions across multiple departments in both **English** and **Roman Urdu**. Without structured text analytics, admission teams lack visibility into which departments face the highest inquiry demand, what topics students ask about most, and which critical information is missing from static admission guides.

This end-to-end **Applied Data Science & Natural Language Processing (NLP)** project transforms raw student admission queries into actionable insights and builds a machine learning classifier to automatically categorize incoming student questions.

---

## 🛠️ Methodology & Pipeline

1. **Data Collection & Noise Filtering (`Pandas`)**
   * Collected structured admission survey responses across **8 IUIC departments**, capturing student background, target department, primary intent topic, two open-ended queries per respondent, language preference, and quick-suggestion chip usage.
   * Combined multi-query fields and filtered out short/noise entries (e.g., dummy inputs) to retain **32 high-quality valid queries** from **26 student respondents**.

2. **Exploratory Data Analysis (`Matplotlib` & `Seaborn`)**
   * Analyzed department-wise inquiry demand, student language preferences (English vs. Roman Urdu), and chatbot quick-suggestion chip engagement.

3. **Unsupervised Topic Discovery (`TF-IDF` + `K-Means Clustering`)**
   * Vectorized cleaned queries using uni-gram and bi-gram **TF-IDF** representations and grouped semantically similar questions into **4 distinct clusters** using **K-Means**.

4. **Knowledge Base Gap Detection**
   * Cross-referenced student queries against static admission guide coverage using keyword pattern matching to quantify unanswered questions requiring knowledge base updates.

5. **Supervised Intent Classification (`Character N-Grams` + `Multinomial Naive Bayes`)**
   * Engineered sublinear **Character N-gram (`3–5` char)** features to handle spelling variations and bilingual Roman Urdu/English phrasing, evaluated via **Stratified Cross-Validation** with live query inference.

---

## 📊 Key Findings & Results

* **Top Question Clusters (K-Means):**
  * **General Admission, Dates & Eligibility:** 19 queries (e.g., *"When new semester starts ??"*)
  * **Fee Structure & Payment Guidelines:** 8 queries (e.g., *"Fee structure"*)
  * **Scholarships & Financial Aid:** 3 queries (e.g., *"Regarding scholarships"*)
  * **Scholarship Criteria Inquiries:** 2 queries (e.g., *"I'll ask about Scholarship criteria."*)
* **Knowledge Base Gap Analysis:** Identified **12.5% (4 out of 32)** of student queries asking for details absent from static guides—including exact semester start dates, BSCS total credit hours, eligibility timelines, and portal fee voucher updates.
* **Live AI Inference Test:** Successfully classified unseen queries such as *"How much is the per semester fee and is there any scholarship?"* into **`Fee Structure & Payment Guidelines`**.

---

## 📈 Visualizations

### 1. Exploratory Data Analysis (Department Demand, Language & Chip Usage)
![IUIC EDA Charts](iuic_eda_charts.png)

### 2. NLP Question Topic Clusters
![IUIC NLP Clusters](iuic_nlp_clusters.png)

---

## 📂 Repository Structure

```text
DataScience/
├── Chatbot_Analysis.ipynb      # Complete Google Colab / Jupyter Notebook with step-by-step code & outputs
├── iuic_responses.csv          # Collected student admission query dataset
├── iuic_eda_charts.png         # High-resolution EDA visualizations (300 DPI)
├── iuic_nlp_clusters.png       # High-resolution K-Means topic cluster chart (300 DPI)
└── README.md                   # Project documentation
```

---

## 🚀 How to Run Locally or in Google Colab

1. Clone this repository:
   ```bash
   git clone [https://github.com/PabossMehdi/DataScience.git](https://github.com/PabossMehdi/DataScience.git)
   cd DataScience
   ```
2. Install required dependencies:
   ```bash
   pip install pandas matplotlib seaborn scikit-learn
   ```
3. Open `Chatbot_Analysis.ipynb` in **Jupyter Notebook** or **Google Colab**, ensure `iuic_responses.csv` is in the working directory, and run all cells sequentially.

---

## 👤 Author
**PabossMehdi** — [GitHub Profile](https://github.com/PabossMehdi)
