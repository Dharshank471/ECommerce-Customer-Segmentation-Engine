# E-Commerce Customer Segmentation Engine

## Project Overview
The E-Commerce Customer Segmentation Engine is a data analytics and machine learning project that analyzes customer purchasing behavior using the Brazilian E-Commerce Public Dataset by Olist.

The project applies **RFM Analysis (Recency, Frequency, Monetary)** and **K-Means Clustering** to identify different customer groups and generate useful business insights.

## Objectives
- Understand customer purchasing behavior.
- Calculate Recency, Frequency, and Monetary values.
- Perform RFM scoring and rule-based segmentation.
- Apply K-Means clustering to identify customer groups.
- Visualize customer segments.
- Generate actionable business insights.

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- VS Code
- Git and GitHub

## Project Workflow
1. Data Exploration
2. Data Cleaning
3. Data Integration
4. RFM Analysis
5. RFM Scoring
6. Rule-Based Customer Segmentation
7. K-Means Clustering
8. Cluster Visualization
9. Business Insights Generation

## K-Means Clustering Results

The project uses four customer clusters.

| Cluster | Customers | Average Recency | Average Frequency | Average Monetary |
|---|---:|---:|---:|---:|
| 0 | 27,854 | 173.43 | 1.00 | R$318.24 |
| 1 | 27,021 | 425.31 | 1.00 | R$119.54 |
| 2 | 2,801 | 220.29 | 2.11 | R$308.59 |
| 3 | 35,681 | 147.78 | 1.00 | R$69.05 |

### Preliminary Cluster Interpretation
- **Cluster 0:** Higher-spending customers, mostly one-time buyers.
- **Cluster 1:** Less-recent customers with lower average spending.
- **Cluster 2:** Repeat customers with the highest average purchase frequency.
- **Cluster 3:** Lower-spending customers.

These interpretations are preliminary and based on the calculated cluster averages.

## Business Insights
- Most customers made only one delivered purchase.
- Repeat customers represent a relatively small group.
- Cluster 2 has the highest average purchase frequency.
- Customer retention and repeat-purchase campaigns may provide opportunities for business growth.

## Project Structure

```text
ECommerce-Customer-Segmentation-Engine/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── reports/
│   ├── elbow_method.png
│   ├── cluster_customer_distribution.png
│   ├── cluster_average_spending.png
│   ├── cluster_average_recency.png
│   └── cluster_scatter_plot.png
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
├── .gitignore
├── requirements.txt
└── README.md
```

## Future Improvements
- Build an interactive Power BI dashboard.
- Evaluate clustering quality using Silhouette Score.
- Develop customer retention strategies.
- Explore additional customer behavior patterns.

## Author
**K. Dharshan**

Aspiring Data Analyst

GitHub: [Dharshank471](https://github.com/Dharshank471)