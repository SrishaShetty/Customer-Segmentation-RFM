# Customer Segmentation

A Python-based customer segmentation project that uses RFM analysis and K-Means clustering to group customers based on their purchasing behavior. The project analyzes customer recency, purchase frequency, and spending to identify different customer segments and generate business recommendations.

# Features

- Cleans and prepares customer transaction data.
- Calculates Recency, Frequency, and Monetary (RFM) values.
- Creates customer segments using RFM scores.
- Uses K-Means clustering to identify customer groups.
- Generates customer segmentation visualizations.
- Provides business recommendations for each customer segment.

# How to Use

- Open the project in Python 3.x.
- Install the required libraries such as Pandas, NumPy, Matplotlib, and Scikit-learn.
- Run `01_clean_and_rfm.py` to clean the data and create RFM scores.
- Run `02_kmeans_clustering.py` to perform customer clustering.
- Run `03_dashboard.py` to generate the final dashboard.
- The generated charts will be saved in the `output` folder.

# Dataset

The project uses an online retail transaction dataset containing customer purchase information.

The original dataset is not included in this repository. Place the dataset as `data.csv` in the project folder before running the scripts.

# Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- RFM Analysis
- K-Means Clustering
