from groq import Groq
from dotenv import load_dotenv
import os
import json
import re
import logging
import time, csv
from pathlib import Path
from typing import Dict, Any
from datetime import datetime, timezone

## configure Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

METRICS_CSV_PATH = Path("ai_engine_metrics.csv")

## load environment variables
load_dotenv()
groq_API_key = os.getenv("GROQ_API_KEY")

def log_metrics_to_csv(metrics: Dict[str, Any], kind: str):
    file_exists = METRICS_CSV_PATH.exists()
    with METRICS_CSV_PATH.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow([
                "timestamp",
                "kind",
                "ai_latency_s",
                "total_latency_s",
                "input_tokens",
                "output_tokens",
                "error",
                "fallback_used"
            ])
        writer.writerow([
           datetime.now(timezone.utc).isoformat(),
            kind,
            metrics.get("ai_latency_s", 0),
            metrics.get("total_latency_s", 0),
            metrics.get("input_tokens", 0),
            metrics.get("output_tokens", 0),
            metrics.get("error", ""),
            metrics.get("fallback_used", False)
        ])

def get_llm():
    try:
        if not groq_API_key:
            raise ValueError("GROQ_API_KEY is not set in environment variables")
        client = Groq(api_key=groq_API_key)

        class GroqLLMWrapper:
            def __init__(self, client, model, temperature=0.1, verbose=True):
                self.client = client
                self.model = model
                self.temperature = temperature
                self.verbose = verbose

            def call(self, prompt: str) -> Dict[str, Any]:
                llm_start = time.perf_counter()
                try:
                    response = self.client.chat.completions.create(
                        model=self.model,
                        temperature=self.temperature,
                        messages=[{"role": "user", "content": prompt}],
                    )
                    llm_end = time.perf_counter()
                    latency_s = llm_end - llm_start                
                    usage = getattr(response.usage, '__dict__', {})                   
                    return {
                        "content": response.choices[0].message.content,
                        "usage": {
                            "input_tokens": usage.get("prompt_tokens", 0),
                            "output_tokens": usage.get("completion_tokens", 0),
                            "total_tokens": usage.get("total_tokens", 0)
                        },
                        "latency_s": latency_s
                    }
                except Exception as e:
                    logger.error(f"LLM call failed: {str(e)}")
                    raise

        # Return a configured LLM object using llama-3.3-70b-versatile
        return GroqLLMWrapper(
            client=client,
            model="llama-3.3-70b-versatile",
            temperature=0.1,
            verbose=True
        )
    except Exception as e:
        logger.error(f"Error initiating LLM : {str(e)}")
        raise Exception(f"Failed to initialize AI Model : {str(e)}")

def generate_tutoring_response(
    subject: str,
    level: str,
    question: str,
    learning_style: str,
    background: str,
    language: str,
) -> Dict[str, Any]:
    """generate a personalized tutoring response based on user preferences
        Args:
            Subject(str) : the academic subject
            Level(str) : Learning Level(Beginner/Intermediate/Advanced)
            question(str) : User's Specific question
            learning_style (str)  : Preferred learning style (visual/text-based/hands-on)
            background(str) : user's background knowledge
            language(str) : preferred language for response
            
        Returns:
        {
            "formatted_response": str,
            "metrics": {
                "total_latency_s": float,
                "ai_latency_s": float,
                "input_tokens": int,
                "output_tokens": int,
                "error": str or None,
                "fallback_used": bool
            }
        }
    """
    total_start = time.perf_counter()
    fallback_used = False
    error_msg = None

    try:
        llm = get_llm()
        prompt = create_tutoring_prompt(subject, level, question, learning_style, background, language)
        logger.info(f"Generating Tutoring response for subject: {subject}, level:{level}")
        raw_response = llm.call(prompt)
        ai_latency_s = raw_response["latency_s"]    
        usage = raw_response["usage"]       
        logger.info(f"Generating Tutoring response for subject: {subject}, level: {level}")
        formatted_response = format_tutoring_response(raw_response.content if hasattr(raw_response, 'content') else raw_response, learning_style)       
    except Exception as e:
        error_msg = str(e)
        fallback_used = True
        formatted_response = f"Fallback explanation: {question} (Error: {error_msg})"
        ai_latency_s = 0
        usage = {"input_tokens": 0, "output_tokens": 0}
    total_end = time.perf_counter()
    total_latency_s = total_end - total_start

    # Compile metrics
    metrics = {
        "total_latency_s": total_latency_s,
        "ai_latency_s": ai_latency_s,
        "input_tokens": usage["input_tokens"],
        "output_tokens": usage["output_tokens"],
        "error": error_msg,
        "fallback_used": fallback_used
    }

    log_metrics_to_csv(metrics, kind="tutor")

    logger.info(
        "Tutor metrics | total=%.3fs | ai=%.2fs | tokens=%d/%d | fallback=%s",
        total_latency_s,
        ai_latency_s,
        usage["input_tokens"],
        usage["output_tokens"],
        fallback_used
    )   

    return {
        "formatted_response": formatted_response,
        "metrics": metrics
    }

def create_tutoring_prompt(subject, level, question, learning_style, background, language):
    """Helper function to create a well structured tutoring prompt"""
    #Build the prompt with all necessary context and instruction

    prompt = f"""
    you are an expert tutor in {subject} at the {level} level.

    Student Profile:
    Background knowledge : {background}
    Learning style preference : {learning_style}
    Language preference : {language}

    Question:
    {question}

    Instructions:
    1. Provide a clear, educational explanations that directly addresses the question.
    2. Tailor your explanation to a {background} student at a {level} level
    3. Use {language} as the primary language and give answer in that language only.
    4. Format your response with appropriate markdown for readability
    5. Use {learning_style} for explaining the content

    Learning Style Adaptation:
    1. For Visual Learners : Include description of visual concepts, diagrams or mental models
    2. For Text Based Learners : Provide clear, stuctued explanations with defined concepts
    3. For Hands-on Learners :  Include practical examples, exercises or applications

    Your explanation should be educational, accurate and engaging.
    """

    return prompt

def format_tutoring_response(llm_result: dict, learning_style: str) -> str:
    if not llm_result or 'content' not in llm_result:
        return "AI response unavailable."
    
    raw_text = llm_result['content'].strip()

    tips = {
        "Visual": "\n\n**VISUAL LEARNER TIP*\nVisualize the diagrams above. Sketch them on paper!\n\n",
        "Hands-on": "\n\n**HANDS-ON TIP**\nTry the examples yourself. Solve 2 practice problems!\n\n",
        "Text-Based": "\n\n**REVIEW TIP**\nSummarize main points in your own words!\n\n",
    }
    
    tip = tips.get(learning_style, "")
    
    return raw_text + tip


def create_quiz_prompt(subject,level,num_questions):
    """Helper function to create a well structured quiz generation prompt"""

    return f"""
    Create a {level}-level quiz on {subject} with exactly {num_questions} multiple choice question.

    INSTRUCTIONS:
    1. Each question should be appropriate for {level} level students.
    2. Each question must have exactly 4 answer option
    3. Clearly indicate the correct answer
    4. Cover diverse aspects of {subject}

    FORMAT YOUR RESPONSE AS JSON:
    ```json
    [
        {{
            "question" : "Question Text",
            "options" : ["A","B","C","D"],
            "correct_answer": "Option A",
            "explanation": "Brief explanation of why this answer is correct"
        }},
        ... 
    ]```

    IMPORTANT : Make sure to return valid JSON that can be parsed.Do not include any text outside the JSON array.
    Include a brief explanation for each correct answer.
"""

def create_fallback_quiz(subject,num_questions):
    """Helper function to create a fallback quiz if parsing fails"""

    logger.warning(f"Using fallback quiz for {subject}")

    return[
        {
           "question": f"Sample {subject} question #{i+1}" ,
           "options": ["A","B","C","D"],
           "correct_answer": "Option A",
            "explanation": "This is fallback explanation"
        }
        for i in range (num_questions)
    ]

def validate_quiz_data(quiz_data):
    """Helper function to validate quiz data structure"""

    if not isinstance(quiz_data,list):
        raise ValueError("Quiz data must be a list of questions")
    
    for question in quiz_data:
        if not isinstance(question,dict):
            raise ValueError("Each quiz item must be a dictionary")
        
        if not all (key in question for key in ["question","options","correct_answer"]):
            raise ValueError("Each quiz item must have question,option and correct answer")
        
        if not isinstance(question["options"],list) or len (question["options"]) != 4:
            raise ValueError("Each question must have exactly 4 options")


def parse_quiz_response(response_content, subject,num_questions):
    """Helper function to parse and validate the quiz response"""

    try:
        #try to find json content using regex
        json_match = re.search(r'```json\s*(\[[\s\S]*?\])\s*```',response_content)

        if json_match:
            #extract json from code block
            quiz_json=json_match.group(1)
        else:
            #try to find raw json array
            json_match=re.search(r'\[\s*\{.*\}\s*\]', response_content,re.DOTALL)
            if json_match:
                quiz_json=json_match.group(0)
            else:
                #assume entire response is json
                quiz_json=response_content

        #parse the json
        quiz_data = json.loads(quiz_json)

        validate_quiz_data(quiz_data)

        if len(quiz_data) > num_questions:
            quiz_data = quiz_data[:num_questions]

        for question in  quiz_data:
            if "explanation" not in question:
                question["explanation"] = f"The correct answer is {question['correct_answer']}"

        return quiz_data

    except (json.JSONDecodeError,ValueError) as e:
        logger.error(f"Error parsing quiz response: {str(e)}")

        return create_fallback_quiz(subject,num_questions)


def generate_quiz(subject,level,num_questions=5,reveal_answer=True):

    """Generate a quiz with multiple choice question based on subject and level   
    Args:
         subject(str): The academic subject
         level(str): Learning Level(Beginner,Intermediate,Advanced)
         num_questions(int): Number of questions to generate
         reveal_answer(bool):whether to format the response with hidden answers that can be revealed

    Returns:
        dict: Contains quiz data(list of questions) and formatted HTML if reveal_answer is True
    """

    try:
        llm = get_llm()
        prompt = create_quiz_prompt(subject,level,num_questions)

        logger.info(f"Generating quiz for subject : {subject}, level : {level}, questions : {num_questions}") 
        llm_result  = llm.call(prompt)
        response = llm_result["content"]
        quiz_data = parse_quiz_response(response,subject,num_questions)

        if reveal_answer:
            formatted_quiz = format_quiz_with_reveal(quiz_data)
            return{
                "quiz_data" : quiz_data,
                "formatted_quiz" : formatted_quiz
            }
        else:
            return{
                "quiz_data" : quiz_data
            }
    except Exception as e:
        logger.error(f"Error generating quiz : {str(e)}")
        raise Exception(f"Failed to generate quiz : {str(e)}")

def format_quiz_with_reveal(quiz_data):
    """Format quiz data into HTML with hidden answers that can be revealed on click
    
    Args:
        quiz data (list): List of question dictionaries 

    Returns:
        str: HTML String with quiz questions and hidden answers
    """
    html = """
    <!DOCTYPE html>
    <html>
    <head>  
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width,initial-scale=1.0">
        <style>
            body{
                font-family: Arial, sans-serif;
                color:white;
                background-color: #121212;
            }
            
            .quiz-container{
                max-width:800px;
                margin: 0 auto;
                padding: 20px;                      
            }
            
            .question{
                margin-bottom:30px;
                padding:20px;
                border:1px solid #444;
                border-radius:10px;
                background-color:#1e1e2f;
            }

            .question h3{
                margin-top:0;
                color: #90caf3;
            }

            .options{
                margin-left:10px;
            }

            .option{
                margin: 10px 0;
                padding: 12px;
                border:1 px solid #555;
                border-radius:6px;
                cursor:pointer;
                background-color: #2d2d44;
                transition: background-color 0.2s;
            }

            .option:hover{
                background-color: #3a3a5a;
            }

            .reveal-btn{
                background-color: #2196f3;
                color:white;
                border:none;
                padding: 10px 20px;
                border-radius:5px;
                cursor:pointer;
                font-weight : bold;
                margin-top:15px;
                transition:background-color 0.2s;
            }

            .reveal-btn:hover{
                background-color: #0d8bf2;
            }

            .answer-section{
                margin-top: 20px;
                border: 2px solid #ffeb3b;
                border-radius:8px;
                padding: 0;
                overflow:hidden;
                display:none; 
            }

            .answer-header{
                background-color : #ffeb3b;
                color : #000 ;
                padding : 10px ;
                font-weight : bold;
                font-size : 16px;
                text-align :centre;
            }


            .correct-answer{
                font-size:18px;
                font-weight: bold;
                color:white;
                margin-bottom:15px;           
            }
    
            .explanation{
                color: #e1f5fe;
                font-size: 16px;
                line-height :1.5
            }

            .selected-correct{
                background-color: #1b5e20 !important;
                border-color: #4caf50 !important;
            }

            .selected-incorrect{
                background-color: #b71c1c !important;
                border-color: #f44336 !important;
            }
        </style>
    </head>
    
    <body>
        <div class="quiz-container">
            <h2 style="color: #2196f3; text-align:center;margin-bottom:30px;">Interactive Quiz</h2>
    """

    for i, question in enumerate(quiz_data,1):
        option_letters=["A","B","C","D"]
        correct_index = (question["options"].index(question["correct_answer"]) 
                        if question["correct_answer"] in question["options"] 
                        else 0)

        html += f"""
            <div class="question" id="question-{i}">
                <h3>Question {i}</h3>
                <p>{question["question"]}</p>
                <div class="options">
        """

        for j ,option in enumerate(question["options"]):
            is_correct = j == correct_index

            html += f"""
                    <div class="option" id="option-{i}-{j}"
                        onclick="selectOption({i},{j},{str(is_correct).lower()})">
                        <strong>{option_letters[j]}.</strong>
                        {option}
                    </div>
            """

        html += f"""
                </div>
                <button class="reveal-btn" onclick="revealAnswer({i})">SHOW ANSWER</button>
                <div class ="answer-section" id="answer-{i}">
                    <div class="answer-header">CORRECT ANSWER</div>
                    <div class="answer-content">
                        <div class="correct-answer">
                        {option_letters[correct_index]}.{question["correct_answer"]}</div>
                        <div class ="explanation">{question.get("explanation","")}</div>
                    </div>
                </div>
            </div>
        """

    html += """
        </div>
        <script>
            function selectOption(questionNum,optionNum, isCorrect){
                const questionId = `question-${questionNum}`;
                const options = document.querySelectorAll(`#${questionId}.option`);
                
                //Reset all options
                options.forEach(option => {
                    option.className = 'option';
                });

                //Highlight selected option
                const selectedOption = document.getElementById(`option-${questionNum}-${optionNum}`);
                if(isCorrect){
                    selectedOption.className = 'option selected-correct';
                }else{
                    selectedOption.className ='option selected-incorrect';
                    //show answer if incorrect
                    revealAnswer(questionNum); 
                }
            }

            function revealAnswer(questionNum){
                const answerDiv = document.getElementById(`answer-${questionNum}`);
                answerDiv.style.display= 'block'

                //Scroll to answer
                setTimeout(() => {answerDiv.scrollIntoView({behavior : 'smooth', block:'nearest'});
                                 },100);

                //Add animation for attention
                answerDiv.animate([
                            {transform:'scale(1)', boxShadow: '0 0 0 rgba (255, 235, 59, 0)'},
                            {transform:'scale(1.03)' , boxShadow: '0 0  20px rgba(255, 235,59,0.7)'},
                            {transform:'scale(1)', boxShadow: '0 0 10px rgba (255, 235, 59, 0.3)'}],
                            {
                               duration:1000,
                               iterations:1 
                            }
                );
            }
        </script>
    </body>
    </html>           
    """
    return html

def export_quiz_to_html(quiz_data, file_path="quiz.html"):
    """Export the formatted quiz to an html file
    
    Args:
        quiz-data (list) :List of question dictionaries
        file-path (str) :Path to save the HTML file

    """

    try:
        html_content = format_quiz_with_reveal(quiz_data)

        with open(file_path,"w",encoding="utf-8") as f:
            f.write(html_content)

        logger.info(f"Quiz exported successfully to {file_path}")
        return True
    except Exception as e:
        logger.error(f"Error exporting Quiz to html: {str(e)}")
        return False
