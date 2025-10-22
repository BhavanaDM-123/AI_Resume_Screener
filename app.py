import streamlit as st
import PyPDF2
import re
import spacy
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------------
# Load NLP model
# -----------------------------
nlp = spacy.load("en_core_web_sm")

# -----------------------------
# Helper Functions
# -----------------------------
def extract_text_from_pdf(uploaded_file):
    """Extracts all text from an uploaded PDF file."""
    text = ""
    reader = PyPDF2.PdfReader(uploaded_file)
    for page in reader.pages:
        text += page.extract_text()
    return text


def clean_text(text):
    """Basic cleaning for the extracted text."""
    text = re.sub(r'\s+', ' ', text)
    return text.lower()


def extract_skills(text):
    """Finds predefined skills inside text."""
    skills = [
        "python", "django", "flask", "fastapi", "machine learning", "ai",
        "deep learning", "sql", "html", "css", "javascript", "react",
        "data analysis", "nlp", "opencv", "tensorflow", "pandas", "numpy"
    ]
    found = [skill for skill in skills if skill in text]
    return list(set(found))


def match_resume_to_job(resume_text, job_desc):
    """Calculates cosine similarity between resume and job description."""
    documents = [resume_text, job_desc]
    tfidf = TfidfVectorizer()
    tfidf_matrix = tfidf.fit_transform(documents)
    similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])
    return round(similarity[0][0] * 100, 2)


def analyze_resume(resume_text, job_desc):
    """Runs full analysis pipeline."""
    resume_text = clean_text(resume_text)
    found_skills = extract_skills(resume_text)
    match_score = match_resume_to_job(resume_text, job_desc)

    return {
        "match_score": match_score,
        "skills_found": found_skills
    }

# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="AI Resume Screener", page_icon="🤖")
st.title("🤖 AI Resume Screener & Job Matcher")
st.markdown(
    "Upload your **resume (PDF)** and paste a **job description** to see how well you match the role!"
)

job_desc = st.text_area("📝 Paste Job Description Here:")

uploaded_file = st.file_uploader("📄 Upload Resume (PDF)", type=["pdf"])

if uploaded_file and job_desc:
    with st.spinner("Analyzing resume... ⏳"):
        resume_text = extract_text_from_pdf(uploaded_file)
        result = analyze_resume(resume_text, job_desc)

    st.success("✅ Analysis Complete!")
    st.subheader("📊 Match Report")
    st.write(f"**Match Score:** {result['match_score']}%")
    st.write(f"**Skills Found:** {', '.join(result['skills_found']) if result['skills_found'] else 'No common skills detected.'}")

    # Optional missing skill check
    job_skills = extract_skills(clean_text(job_desc))
    missing_skills = [skill for skill in job_skills if skill not in result['skills_found']]
    if missing_skills:
        st.write(f"**Missing Skills:** {', '.join(missing_skills)}")

    # Simple message based on score
    if result['match_score'] >= 80:
        st.success("Excellent match! 🎯 Perfect for this job role.")
    elif result['match_score'] >= 60:
        st.info("Good match. Add a few more relevant skills to improve.")
    else:
        st.warning("Low match. Update your resume with relevant keywords.")
