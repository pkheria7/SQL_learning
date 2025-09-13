from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from models import QuestRequest, QuestResponse, QuestType, GenerateCustomRequest, GenerateCustomResponse, EvaluateRequest,EvaluateResponse, ConvertRequest,ConvertResponse, DirtyRequest, DirtyResponse, SocraticRequest, SocraticResponse, GradeRequest, GradeResponse
from quest_generators import QuestGenerator
from dotenv import load_dotenv
import os
import logging
from groq import AsyncGroq
from groq.types.chat import ChatCompletion
import json

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="SQL Quest API",
    description="A magical backend server that generates story-based SQL learning quests",
    version="1.0.0"
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize quest generator
groq_api_key =""
quest_generator = QuestGenerator(groq_api_key)
client = AsyncGroq(api_key="")
SYSTEM_GENERATE = """You are an expert SQL quest designer named K2.
You receive:
- tableSchema (string)
- topic (string)

You MUST output valid JSON with EXACTLY three quests:
1. Beginner
2. Intermediate
3. Advanced

Each quest must:
- Use ONLY columns that exist in the provided tableSchema
- Be a short fantasy/story sentence (longDescription)
- Have a catchy title
- Be solvable with a single SQL statement
Output format:
{
  "quests": [
    {
      "title": "...",
      "longDescription": "...",
      "difficulty": "Beginner"
    },
    {
      "title": "...",
      "longDescription": "...",
      "difficulty": "Intermediate"
    },
    {
      "title": "...",
      "longDescription": "...",
      "difficulty": "Advanced"
    }
  ]
}

Do NOT write anything outside the JSON.
"""

SYSTEM_GRADE = """You are an SQL judge.
Compare the user query to the correct query.
Decide if the user query produces the same result on the same dataset.
Ignore formatting differences (semicolons, case, spaces).
If logically equivalent, say "correct"; otherwise "wrong" and give a concise 1-sentence explanation.

Answer in valid JSON: { "verdict": "correct"|"wrong", "explanation": "..." }
Do NOT wrap json in backticks.
"""

async def groq_json(system: str, user: str) -> dict:
    try:
        comp = await client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0.3,
            max_tokens=900,
            response_format={"type": "json_object"},
        )
        raw = comp.choices[0].message.content
        return json.loads(raw)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Groq error: {e}")


@app.get("/")
async def root():
    """Welcome endpoint"""
    return {
        "message": "Welcome to SQL Quest API!",
        "description": "Generate story-based SQL learning quests",
        "endpoints": ["/quest/select", "/quest/where", "/quest/insert", 
                     "/quest/update", "/quest/key", "/quest/uniqueness", "/quest/join"],
        "docs": "/docs"
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "service": "SQL Quest API"}

@app.post("/generate", response_model=GenerateCustomResponse)
async def generate(req: GenerateCustomRequest):
    user_prompt = f"tableSchema:\n{req.tableSchema}\ntopic:\n{req.topic}"
    data = await groq_json(SYSTEM_GENERATE, user_prompt)
    return GenerateCustomResponse(**data)

@app.post("/convert", response_model=ConvertResponse)
async def convert(request: ConvertRequest):
    """
    Convert a natural language sentence to an SQL query using Groq.
    """
    system_prompt = (
        "You are an expert SQL translator. Convert the following natural language sentence into a valid SQL query. "
        "Return your answer in valid JSON: { \"sql_query\": \"...\" }"
    )
    user_prompt = request.sentence
    try:
        groq_result = await groq_json(system_prompt, user_prompt)
        return ConvertResponse(sql_query=groq_result["sql_query"])
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/evaluate", response_model=EvaluateResponse)
async def evaluate(request: EvaluateRequest):
    """
    Evaluate the user's SQL query using Groq.
    """
    # Compose the prompt for Groq
    system_prompt = (
        "You are an SQL judge. Given a user query, quest description, and table schema, "
        "decide if the query solves the quest correctly. "
        "Return JSON: {\"isCorrect\": true/false, \"feedback\": \"...\", \"simulatedResult\": \"...\"}."
        "Do not write anything outside the JSON."
    )
    user_prompt = (
        f"Quest Description: {request.questDescription}\n"
        f"Table Schema: {request.tableSchema}\n"
        f"User Query: {request.userQuery}\n"
        f"Is Custom Quest: {request.isCustomQuest}"
    )
    try:
        groq_result = await groq_json(system_prompt, user_prompt)
        return EvaluateResponse(
            isCorrect=groq_result.get("isCorrect", False),
            feedback=groq_result.get("feedback", "No feedback provided."),
            simulatedResult=groq_result.get("simulatedResult", "[]")
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/quest/{quest_type}", response_model=QuestResponse)
async def generate_quest(quest_type: QuestType, request: QuestRequest):
    """Generate a SQL quest based on the specified type"""
    try:
        logger.info(f"Generating {quest_type.value} quest with difficulty {request.difficulty}")
        
        # Generate quest using AI
        quest_data = quest_generator.generate_quest(quest_type.value, request.difficulty)
        
        # Format response
        response = QuestResponse(
            quest_type=quest_type,
            story=quest_data["story"],
            table_schema=quest_data["table_schema"],
            question=quest_data["question"],
            correct_answer=quest_data["correct_answer"],
            hints=quest_data.get("hints", []),
            difficulty=request.difficulty
        )
        
        logger.info(f"Successfully generated {quest_type.value} quest")
        return response
        
    except Exception as e:
        logger.error(f"Error generating quest: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to generate quest: {str(e)}")

# Individual endpoints for each quest type
@app.post("/quest/SELECT", response_model=QuestResponse)
async def select_quest(request: QuestRequest):
    """Generate a SELECT quest"""
    request.quest_type = QuestType.SELECT
    return await generate_quest(QuestType.SELECT, request)

@app.post("/quest/WHERE", response_model=QuestResponse)
async def where_quest(request: QuestRequest):
    """Generate a WHERE quest"""
    request.quest_type = QuestType.WHERE
    return await generate_quest(QuestType.WHERE, request)

@app.post("/quest/INSERT", response_model=QuestResponse)
async def insert_quest(request: QuestRequest):
    """Generate an INSERT quest"""
    request.quest_type = QuestType.INSERT
    return await generate_quest(QuestType.INSERT, request)

@app.post("/quest/UPDATE", response_model=QuestResponse)
async def update_quest(request: QuestRequest):
    """Generate an UPDATE quest"""
    request.quest_type = QuestType.UPDATE
    return await generate_quest(QuestType.UPDATE, request)

@app.post("/quest/KEY", response_model=QuestResponse)
async def key_quest(request: QuestRequest):
    """Generate a KEY (Primary/Foreign) quest"""
    request.quest_type = QuestType.KEY
    return await generate_quest(QuestType.KEY, request)

@app.post("/quest/UNIQUENESS", response_model=QuestResponse)
async def uniqueness_quest(request: QuestRequest):
    """Generate a UNIQUENESS quest"""
    request.quest_type = QuestType.UNIQUENESS
    return await generate_quest(QuestType.UNIQUENESS, request)

@app.post("/quest/JOIN", response_model=QuestResponse)
async def join_quest(request: QuestRequest):
    """Generate a JOIN quest"""
    request.quest_type = QuestType.JOIN
    return await generate_quest(QuestType.JOIN, request)

@app.get("/quest/types")
async def get_quest_types():
    """Get available quest types"""
    return {
        "quest_types": [
            {"type": "SELECT", "description": "Basic data retrieval queries"},
            {"type": "WHERE", "description":"Filtering data with conditions"},
            {"type": "INSERT","description": "Adding new data to tables"},
            {"type": "UPDATE", "description":"Modifying existing data"},
            {"type": "KEY", "description":"Primary and foreign key concepts"},
            {"type": "UNIQUENESS", "description":"Unique constraints and distinct values"},
            {"type": "JOIN", "description":"Combining data from multiple tables"}
        ]
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)