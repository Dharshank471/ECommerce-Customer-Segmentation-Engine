# 🛒 E-Commerce Customer Segmentation Engine

### End-to-End Data Analytics | RFM Analysis | Machine Learning | Power BI

An end-to-end customer analytics project built using the Brazilian Olist E-Commerce dataset. This project combines Python, RFM analysis, rule-based segmentation, K-Means clustering, and Power BI to identify customer behaviour patterns and generate actionable business insights.

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.13-blue?logo=python" />
  <img src="https://img.shields.io/badge/Pandas-Data%20Analysis-150458?logo=pandas" />
  <img src="https://img.shields.io/badge/Scikit--Learn-Machine%20Learning-orange?logo=scikitlearn" />
  <img src="https://img.shields.io/badge/Power%20BI-Dashboard-yellow?logo=powerbi" />
</p>

---

## 📌 Project Overview

Understanding customer purchasing behaviour is essential for e-commerce businesses to improve customer retention, identify valuable customers, and develop targeted marketing strategies.

This project analyses historical e-commerce transactions and applies two complementary customer segmentation approaches:

- **RFM Analysis:** Classifies customers based on Recency, Frequency, and Monetary value.
- **K-Means Clustering:** Uses unsupervised machine learning to discover customer groups based on purchasing patterns.

The results are presented through Python visualizations and an interactive Power BI dashboard.

## ⭐ Project Highlights

| Metric | Result |
|---|---:|
| Customers analysed | 93,357 |
| K-Means clusters | 4 |
| Rule-based segments | 7 |
| Average orders per customer | 1.03 |
| Average customer monetary value | R$165.20 |
| K-Means silhouette score (K=4) | 0.3733 |

*The silhouette score uses a 3,000-customer sample. K=4 was selected for business interpretability; K=2 had the highest sampled silhouette score.*

## 🔗 Quick Navigation

- [Project Overview](#-project-overview)
- [Business Problem](#-business-problem)
- [System Architecture](#-system-architecture)
- [Dataset](#-dataset)
- [Methodology](#-analytical-methodology)
- [Customer Segments](#-customer-segmentation-results)
- [Visualizations](#-data-visualizations)
- [Power BI Dashboard](#-power-bi-dashboard)
- [Business Insights](#-business-insights)
- [Repository Structure](#-repository-structure)
- [Installation and Execution](#-installation-and-execution)
- [Limitations](#-limitations)

---

## 🎯 Business Problem

E-commerce businesses serve customers with different purchasing behaviours. Treating all customers equally can result in ineffective marketing and retention campaigns.

This project explores:

1. Which customers have purchased recently?
2. Which customers make repeat purchases?
3. Which customers contribute relatively higher monetary value?
4. Which customer groups may need reactivation?
5. How can customer behaviour be communicated through business intelligence dashboards?

## 🏗️ System Architecture

```mermaid
flowchart TD
    A["Olist E-Commerce Dataset"] --> B["Data Exploration"]
    B --> C["Data Cleaning"]
    C --> D["Data Integration"]
    D --> E["Customer-Level Dataset"]
    E --> F["RFM Analysis"]
    E --> G["Feature Engineering"]
    F --> H["Rule-Based Segmentation"]
    G --> I["Feature Scaling"]
    I --> J["K-Means Clustering"]
    H --> K["Business Insights"]
    J --> K
    K --> L["Python Visualizations"]
    K --> M["Power BI Dashboard"]
```

## 🛠️ Technology Stack

| Category | Tools |
|---|---|
| Programming | Python |
| Data manipulation | Pandas, NumPy |
| Data visualization | Matplotlib |
| Machine learning | Scikit-learn |
| Customer analytics | RFM Analysis |
| Clustering | K-Means |
| Feature preprocessing | Log transformation, StandardScaler |
| Business intelligence | Microsoft Power BI |
| Dashboard calculations | DAX |
| Development | VS Code, Git, GitHub |

## 📂 Dataset

**Brazilian E-Commerce Public Dataset by Olist**

[View dataset on Kaggle](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)

The dataset contains historical order, customer, payment, product, seller, and delivery information.

- Original data: 9 CSV files
- Integrated order records: 99,441
- Unique customers in the RFM analysis: 93,357
- Unit of analysis: Unique customer (`customer_unique_id`)

Raw and processed datasets are excluded from GitHub to avoid uploading large data files.

## ⚙️ Analytical Methodology

### 1. Data Exploration and Cleaning

- Inspected missing values, duplicate records, and data types.
- Converted timestamps into datetime format.
- Calculated delivery duration only for valid delivered orders.
- Examined missing and inconsistent records.
- Retained delivery-duration outliers rather than removing them without evidence.

### 2. Data Integration

- Integrated customer and order information.
- Aggregated payment records by order ID before merging.
- Prevented duplicate rows caused by multiple payment records.
- Created an integrated customer-order-payment dataset.

### 3. RFM Analysis

| Feature | Definition |
|---|---|
| Recency | Days since the customer's most recent purchase |
| Frequency | Number of delivered orders |
| Monetary | Total payment value associated with delivered orders |

Reference date: 30 August 2018.

### 4. Rule-Based Segmentation

Applied business-defined RFM scoring to classify customers into seven segments.

### 5. K-Means Clustering

- Applied `log1p` transformation to Frequency and Monetary.
- Standardized the three RFM features using StandardScaler.
- Evaluated candidate cluster counts from K=2 to K=10.
- Used silhouette scores to evaluate cluster separation.
- Selected K=4 for business interpretability.
- Generated cluster profiles and visualizations.

---

## 📊 Customer Segmentation Results

### Rule-Based RFM Segments

| Customer Segment | Customers | Share |
|---|---:|---:|
| Hibernating | 36,227 | 38.80% |
| Recent One-Time Customers | 36,224 | 38.80% |
| Needs Attention | 18,672 | 20.00% |
| Potential Loyalists | 1,087 | 1.16% |
| At Risk | 988 | 1.06% |
| Champions | 117 | 0.13% |
| Loyal Customers | 42 | 0.04% |

### K-Means Cluster Profiles

| Cluster | Customer Group | Customers | Avg. Recency | Avg. Frequency | Avg. Monetary |
|---|---|---:|---:|---:|---:|
| 0 | Recent Low-Spending | 35,690 | 147.81 | 1.00 | R$69.05 |
| 1 | Lapsed | 27,010 | 425.36 | 1.00 | R$119.55 |
| 2 | Repeat High-Value | 2,801 | 220.29 | 2.11 | R$308.59 |
| 3 | High-Value One-Time | 27,856 | 173.45 | 1.00 | R$318.23 |

*Cluster IDs are model-generated identifiers and may change when the model is retrained.*

## 📈 Data Visualizations

The following Python visualizations are generated by the clustering pipeline.

### 1. Customer Distribution by Cluster

![Customer Distribution](reports/cluster_customer_distribution.png)

### 2. Average Customer Spending by Cluster

![Average Spending](reports/cluster_average_spending.png)

### 3. Average Recency by Cluster

![Average Recency](reports/cluster_average_recency.png)

### 4. Customer Cluster Scatter Plot

![Cluster Scatter Plot](reports/cluster_scatter_plot.png)

### 5. Elbow Method

![Elbow Method](reports/elbow_method.png)

---

## 📊 Power BI Dashboard

An interactive Power BI dashboard was developed to communicate the customer segmentation results.
![Power BI Dashboard](dashboard/dashboard_preview.png)

### Dashboard Features

- Total Customers
- Average Orders per Customer
- Average Customer Spending
- Total Customer Clusters
- Customer Distribution by Cluster
- Average Spending by Cluster
- Business Insights and Recommendations

### Download Dashboard

📥 **[Download Power BI Dashboard (.pbix)](dashboard/E-Commerce%20Customer%20Segmentation%20Dashboard.pbix)**

Open the downloaded file using Microsoft Power BI Desktop.

---

## 💡 Business Insights

| Customer Group | Business Opportunity |
|---|---|
| Recent Low-Spending | Encourage second purchases with affordable recommendations and cross-selling. |
| Lapsed | Develop targeted customer reactivation campaigns. |
| Repeat High-Value | Focus on customer retention, loyalty rewards, and personalized experiences. |
| High-Value One-Time | Encourage repeat purchases through related product recommendations. |

These recommendations are analytical opportunities, not measured campaign outcomes.

## 📁 Repository Structure

```text
ECommerce-Customer-Segmentation-Engine/
│
├── data/
│   ├── raw/                 # Original datasets (not tracked)
│   └── processed/           # Processed datasets (not tracked)
│
├── src/
│   ├── data_exploration.py
│   ├── data_cleaning.py
│   ├── data_integration.py
│   ├── rfm_analysis.py
│   ├── rfm_scoring.py
│   ├── customer_segmentation.py
│   ├── kmeans_clustering.py
│   └── cluster_visualization.py
│
├── reports/
│   ├── cluster_average_recency.png
│   ├── cluster_average_spending.png
│   ├── cluster_customer_distribution.png
│   ├── cluster_scatter_plot.png
│   └── elbow_method.png
│
├── dashboard/
│   └── E-Commerce Customer Segmentation Dashboard.pbix
│
├── notebooks/
├── outputs/
├── tests/
├── docs/
├── requirements.txt
└── README.md
```

## 🚀 Installation and Execution

### Prerequisites

- Python 3.13
- Git
- VS Code (recommended)
- Microsoft Power BI Desktop (for the dashboard)

### 1. Clone the Repository

```bash
git clone https://github.com/Dharshank471/ECommerce-Customer-Segmentation-Engine.git
cd ECommerce-Customer-Segmentation-Engine
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

### 3. Activate the Environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Add the Dataset

Download the Olist dataset from Kaggle and place the nine CSV files in:

```text
data/raw/
```

### 6. Run the Analysis Pipeline

Execute the project scripts in the required order:

```powershell
python src/data_exploration.py
python src/data_cleaning.py
python src/data_integration.py
python src/rfm_analysis.py
python src/rfm_scoring.py
python src/customer_segmentation.py
python src/kmeans_clustering.py
python src/cluster_visualization.py
```

Follow the individual script dependencies and use the generated processed datasets between stages.

### 7. Open the Power BI Dashboard

Open:

```text
dashboard/E-Commerce Customer Segmentation Dashboard.pbix
```

---

## 📦 Generated Artifacts

| Artifact | Purpose |
|---|---|
| `cleaned_customers.csv` | Cleaned customer data |
| `cleaned_orders.csv` | Cleaned order data |
| `merged_customer_orders_payments.csv` | Integrated transactional data |
| `rfm_customer_data.csv` | Customer-level RFM features |
| `rfm_scored_customers.csv` | RFM scores |
| `segmented_customers.csv` | Rule-based segments |
| `kmeans_clustered_customers.csv` | K-Means cluster assignments |
| `kmeans_cluster_summary.csv` | Cluster-level metrics |
| `business_insights.csv` | Cluster business summaries |

Generated CSV files are stored locally in `data/processed/` and are not committed to the repository.

## ⚠️ Limitations

- The dataset represents historical transactions rather than current customer activity.
- Monetary value represents customer payment value, not profit.
- Most customers in the dataset have only one delivered order.
- K-Means cluster labels are not permanent and may change after retraining.
- Silhouette score measures cluster separation, not business success or predictive accuracy.
- No campaign experiments were conducted to validate the proposed marketing recommendations.

## 🔮 Future Improvements

- Add customer retention and cohort analysis.
- Develop repeat-purchase prediction.
- Evaluate clustering stability.
- Integrate additional customer and product analytics.
- Improve dashboard interactivity with additional filters and drill-through pages.

## 🏁 Conclusion

This project demonstrates an end-to-end customer analytics workflow combining data cleaning, data integration, RFM analysis, rule-based segmentation, unsupervised machine learning, Python visualization, and Power BI reporting.

The analysis identifies distinct customer purchasing patterns and provides actionable opportunities for customer retention, reactivation, and repeat-purchase strategies.

---

## 👨‍💻 Author

**K Dharshan**

Aspiring Data Analyst

- GitHub: [Dharshank471](https://github.com/Dharshank471)
- Project Repository: [E-Commerce Customer Segmentation Engine](https://github.com/Dharshank471/ECommerce-Customer-Segmentation-Engine)

