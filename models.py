from pydantic import BaseModel,Field
from typing import List, Optional, Dict, Any, Literal
from enum import Enum

class QuestType(str, Enum):
    SELECT = "SELECT"
    WHERE = "WHERE"
    INSERT = "INSERT"
    UPDATE = "UPDATE"
    KEY = "KEY"
    UNIQUENESS = "UNIQUENESS"
    JOIN = "JOIN"

class QuestRequest(BaseModel):
    # Make quest_type optional for endpoints like /quest/where, /quest/select, etc.
    quest_type: Optional[QuestType] = None
    difficulty: Optional[str] = "medium"  # easy, medium, hard

class QuestResponse(BaseModel):
    quest_type: QuestType
    story: str
    table_schema: Dict[str, Any]
    question: str
    correct_answer: str
    hints: Optional[list[str]] = []
    difficulty: str

class GenerateCustomRequest(BaseModel):
    tableSchema: str
    topic: str

class Quest(BaseModel):
    title: str
    longDescription: str
    difficulty: Literal["Beginner", "Intermediate", "Advanced"]

class GenerateCustomResponse(BaseModel):
    quests: List[Quest]

class EvaluateRequest(BaseModel):
    userQuery: str
    questDescription: str
    tableSchema: str
    isCustomQuest: bool

class EvaluateResponse(BaseModel):
    isCorrect: bool
    feedback: str
    simulatedResult: str

class ConvertRequest(BaseModel):
    sentence: str

class ConvertResponse(BaseModel):
    sql_query: str

NF = Literal["1NF", "2NF", "3NF", "BCNF"]

class DirtyRequest(BaseModel):
    nf: NF
    rows: int = Field(5, ge=3, le=20)

class DirtyResponse(BaseModel):
    csv: str
    primary_key: list[str] | None = None
    anomaly_hint: str

class SocraticRequest(BaseModel):
    nf: NF
    csv: str
    primary_key: list[str] | None = None

class SocraticResponse(BaseModel):
    questions: list[str]

class GradeRequest(BaseModel):
    nf: NF
    original_csv: str
    fixed_csv: str
    fixed_ddl: str | None = None   # optional CREATE TABLE statement

class GradeResponse(BaseModel):
    passed: bool
    reason: str