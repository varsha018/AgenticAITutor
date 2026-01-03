from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
import os
from typing import List,Dict,Any,Optional
from dotenv import load_dotenv
from aiengine import generate_tutoring_response, generate_quiz

## load environment variables
load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")

if not groq_api_key:
    raise ValueError("Missing GROQ Key. Please set GROQ_API_KEY  in your .env file")

app = FastAPI(
    title = "AITutorApp",
    description = "API for generating personalized tutoring content and Quiz data",
    version = "1.0.0"
)

origins = [
    "http://localhost:8000",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

class TutorRequest(BaseModel):
    subject: str = Field(..., description="Academic Subject")
    level: str = Field(..., description="Learning Level (Beginner, Intermediate, Advanced)")
    question: str = Field(..., description="User's Question")
    learning_style: str = Field("Text-Based", description="Preferred Learning style")
    background: str = Field("Beginner", description="Background Knowledge Level")
    language: str = Field("English", description="Preferred Language")

class TutorResponse(BaseModel):
    response: str
    metrics: Dict[str, Any] = {}

class QuizRequest(BaseModel):
    subject: str = Field(..., description="Academic Subject")
    level: str =  Field(...,description="Learning Level")
    num_questions: int= Field(5,description="No. of quiz questions" , ge=1, le=10)
    reveal_format: Optional[bool] =Field(True, description="Whether to format with hidden answers")

class QuizQuestion(BaseModel):
    question:str
    options: List[str]
    correct_answer: str
    explanation: Optional[str] = None

class QuizResponse(BaseModel):
    quiz: List[Dict[str, Any]]
    formatted_quiz: Optional[str] = None

## create Endpoint for tutor
@app.post("/tutor", response_model = TutorResponse)
async def get_tutoring_response(data: TutorRequest):
    """Generate a personalized tutoring Explanation based on User Preference"""
    try:
        explanation = generate_tutoring_response(
                    data.subject, 
                    data.level, 
                    data.question,
                    data.learning_style, 
                    data.background, 
                    data.language)
        
        return TutorResponse(
            response=explanation["formatted_response"],    
            metrics=explanation["metrics"]                
        ) 
        
                                                    
    except Exception as e:
        raise HTTPException(status_code=500, detail = f"Error Generating Explanation: {str(e)} ")
    

@app.post("/quiz", response_model= QuizResponse)
async def generate_quiz_api(data: QuizRequest):
    """Generate a quiz with multiple choice question based on subject and level"""

    try:
        quiz_result = generate_quiz(
                        data.subject,
                        data.level,
                        data.num_questions,
                        reveal_answer=data.reveal_format)
        
        if data.reveal_format:
            return{
                "quiz": quiz_result["quiz_data"],
                "formatted_quiz" : quiz_result["formatted_quiz"]
            }
        else:
            return{"quiz" : quiz_result["quiz_data"]}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generating quiz: {str(e)}") 

@app.get("/quiz-html/{subject}/{level}/{num_questions}", response_class=HTMLResponse)
async def get_quiz_html(subject:str, level:str, num_questions:int=5):
    """Get a formatted HTML quiz page"""
    try:
        quiz_result = generate_quiz(subject, level,num_questions, reveal_answer=True)
        return quiz_result["formatted_quiz"]
    except Exception as e:
        raise HTTPException(status_code=500, detail = f"Error generating quiz HTML: {str(e)}")


## create endpoint for APIHealthCheck
@app.get("/health")
async def health_check():
    """Health Check Endpoint to verify the API is running"""
    return{"status" : "Healthy"}


@app.get("/hello/{name}")
async def hello(name):
    return f"welcome {name}"