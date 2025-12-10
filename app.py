import streamlit as st
import pandas as pd
import numpy as np
import pickle
from sklearn.metrics.pairwise import cosine_similarity

#Load assets
#---------------------------------

df = pd.read_csv('netflix_titles.csv')
embeddings = np.load("model/embeddings.npy")
kmeans = pickle.load(open("model/kmeans_model.pkl","rb"))
umap_2d = pickle.load(open("model/umap_model.pkl","rb"))

X_2d = umap_2d.transform(embeddings)

df["x"] = X_2d[:,0]
df["y"] = X_2d[:,1]
df["cluster"] = kmeans.labels_

#Straeamlit UI

st.title("Netflix Recommendation")
st.write("Explore Netflix Shows")

#Show selection
selected_title = st.selectbox("Choose a show:", df['title'].tolist())

#Find recommendations
def recommend(title, n=5):
    idx = df.index[df['title']==title][0]
    scores = cosine_similarity([embeddings[idx]],embeddings)[0]
    top_indices = scores.argsort()[::-1][1:n+1]
    return df.iloc[top_indices][["title", "listed_in", "rating"]]

st.subheader('Similar Shows')
recs = recommend(selected_title)
st.table(recs)

