## Netflix Similar Show Recommender
This project groups Netflix titles into similar clusters using unsupervised learning. It combines text embeddings, numerical features, and clustering algorithms to uncover patterns within the catalog and provides a simple content-based recommendation experience through a Streamlit interface.

## Dataset 
The dataset used in this project is the Netflix Movies and TV Shows dataset from Kaggle. It includes fields such as title, description, genre, rating, duration, cast, and release year. This dataset served as the basis for feature extraction, embedding generation, and clustering.

## Modeling
The data was cleaned by handling missing values, standardizing duration formats, and preparing genre information. BERT embeddings were generated from the genre and description fields to capture semantic relationships between shows. These embeddings were combined with numerical features like duration and rating, scaled, and then used to train a K-Means clustering model. UMAP was applied to reduce the high-dimensional features into two dimensions for visualization. All trained components, including the clustering model, scaler, embeddings, and UMAP reducer, were saved and integrated into a Streamlit application that allows users to receive similar show recommendations based on cluster membership.
