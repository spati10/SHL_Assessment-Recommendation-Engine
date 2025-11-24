import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

# Column name constants from the uploaded CSV
ASSESSMENT_NAME_COL = 'Individual Test Solutions'
DESCRIPTION_COL = 'Description'
JOB_LEVELS_COL = 'Job Levels'

# 1. Load Data
@st.cache_data
def load_data():
    # Load the CSV.
    try:
        # Use the name of the file you uploaded
        df = pd.read_csv("shl_catalog_detailed.csv") 
        
        # Fill missing values to prevent the code from crashing during text concatenation
        df[DESCRIPTION_COL] = df[DESCRIPTION_COL].fillna('')
        df[JOB_LEVELS_COL] = df[JOB_LEVELS_COL].fillna('')
        return df
    except Exception as e:
        # If the file fails to load, let the user know.
        st.error(f"Error loading CSV file: {e}")
        return None

df = load_data()

if df is None or df.empty:
    st.error("Data frame is empty or could not be loaded. Please check your 'shl_catalog_.csv' file.")
    st.stop()

# 2. Build the Recommendation Engine
# We combine the Test Name, Description, and Job Levels for matching
df['combined_text'] = (
    df[ASSESSMENT_NAME_COL] + " " + 
    df[DESCRIPTION_COL] + " " + 
    df[JOB_LEVELS_COL]
)

# Create the TF-IDF Matrix
tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(df['combined_text'])

def get_recommendations(query):
    # Transform the user's query into a vector
    query_vec = tfidf.transform([query])
    
    # Calculate Cosine Similarity
    cosine_scores = linear_kernel(query_vec, tfidf_matrix).flatten()
    
    # Get top 5 matches (the indices with the highest scores)
    related_docs_indices = cosine_scores.argsort()[:-6:-1] 
    
    results = df.iloc[related_docs_indices].copy() # Use .copy() to avoid SettingWithCopyWarning
    
    # Add similarity score for transparency (useful in explainer)
    results['Similarity Score'] = cosine_scores[related_docs_indices]
    results = results[results['Similarity Score'] > 0]
    
    return results

# 3. The Streamlit Interface
st.title(" SHL Assessment Recommender")
st.markdown("Enter a job role ( *'Manager'*), a skill ('.NET'), or a level ( *'Entry-Level'*).")

user_query = st.text_input("Search for an Assessment:")

if st.button("Find Assessments"):
    if user_query:
        st.write(f"Searching for: **{user_query}**")
        recommendations = get_recommendations(user_query)
        
        st.subheader("Recommended Assessments:")
        if not recommendations.empty:
            for index, row in recommendations.iterrows():
                # Displaying the Assessment Name and details
                score = round(row['Similarity Score'], 3)
                with st.expander(f"**{row[ASSESSMENT_NAME_COL]}** (Score: {score})"):
                    st.write(f"**Description:** {row[DESCRIPTION_COL]}")
                    st.write(f"**Suitable for:** {row[JOB_LEVELS_COL]}")
                    st.write(f"**Link:** {row['URL']}")
        else:
            st.info("No close matches found. Try a different query.")
    else:
        st.warning("Please enter a keyword to search.")