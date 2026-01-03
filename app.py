import streamlit as st
import requests
import uuid
import random
from streamlit.components.v1 import html

## Page Configuration
st.set_page_config(page_title="InsightEd AI Tutor", layout="wide")

## App Title
st.title("InsightEd AI Tutor")

with st.sidebar:
    st.header("Select Your Preferences")
    subject=st.selectbox("Subject",["Mathematics","Physics","Computer Science","History",
                                           "Biology","Programming"])
    level=st.selectbox("Learning Level",["Beginner","Intermediate","Advanced"])
    learning_style=st.selectbox("Learning Style",["Visual","Text-Based","Hands-on"])
    language=st.selectbox("Preferred Language",["English","Hindi","Spanish","French"])
    background=st.selectbox("Background Knowledge",["Beginner","Experienced"])

API_ENDPOINT = "http://127.0.0.1:8000"

tab1, tab2 = st.tabs(["Ask Your Question","Test Your Knowledge"])

with tab1:
    st.header("Ask Your Question")
    question = st.text_area("What would you like to learn today?",
                            
                            "Explain Law of Thermodynamics.")
    
    # Tutor Section
    if st.button("Explain Me"):
        with st.spinner("Generating Personalized Explanation..."):
            try:
                response = requests.post(f"{API_ENDPOINT}/tutor",
                    json = {"subject" : subject,
                            "level" : level,     
                            "question" : question,                       
                             "learning_style" : learning_style,
                             "background" : background,
                             "language" : language                            
                            }).json()
                st.success("Here's your personalized explanation:")
                st.markdown(response["response"],unsafe_allow_html=True)

                col1, col2, col3 = st.columns(3)
                col1.metric("Response Time", f"{response['metrics']['total_latency_s']:.1f}s")
                col2.metric("AI Time", f"{response['metrics']['ai_latency_s']:.1f}s")
                col3.metric("Tokens Used", f"{response['metrics']['input_tokens'] + response['metrics']['output_tokens']}")
            except Exception as e:
                st.error(f"Error getting Explanation: {str(e)}")
                st.info(f"Make sure backend server is running at {API_ENDPOINT}")

with tab2:
    st.header("Test Your Knowledge")
    col1, col2 = st.columns([2,1])

    with col1:
        num_questions = st.slider("No.of Questions", min_value=1, max_value=10, value=5)

    with col2:
        quiz_button = st.button("Generate Quiz", use_container_width= True)

    if quiz_button:
        with st.spinner("Creating quiz questions..."):
            try:
                response1 = requests.post(f"{API_ENDPOINT}/quiz", json= {
                            "subject" : subject,
                            "level" : level,
                            "num_questions" : num_questions,
                            "reveal_format" :True
                        }).json()  
                st.success("Quiz Generated ! Try answering these questions:")
                if "formatted_quiz" in response1 and response1["formatted_quiz"]:
                    html(response1["formatted_quiz"], height=num_questions * 600)
                else:
                    for i, q in enumerate(response1["quiz"]):
                        with st.expander(f"Question {i+1}: {q['question']}", expanded=True):
                            session_id = str(uuid.uuid4()) 
                            selected = st.radio("Select your answer:",q["options"],key=f"q_{session_id}")
                            if st.button("Check Answer", key=f"check_{session_id}"):
                                if selected == q['correct_answer']:
                                    st.success(f"Correct! ✅ {q.get('explanation','')}")                                 
                                else:
                                    st.error(f"Incorrect. ❌ The correct answer is: {q['correct_answer']}")
                                    if "explanation" in q:
                                        st.info(q["explanation"])
            except Exception as e:
                st.error(f"Error generating quiz: {str(e)}")
                st.info(f"Make sure the backend server is running at {API_ENDPOINT}")


#Footer
st.markdown("---")
st.markdown("***AI Powered App : Your Personalized Learning Assistant***")




