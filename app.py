import os
from typing import Literal
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from groq import Groq
from groq.types.chat import ChatCompletion
from fastapi.middleware.cors import CORSMiddleware

# ---------- config ----------
GROQ_KEY = ""
if not GROQ_KEY:
    raise RuntimeError("export GROQ_API_KEY first")
client = Groq(api_key=GROQ_KEY)

app = FastAPI(title="Groq-SQL-Normalisation-Workshop", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------- request/response models ----------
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

# ---------- helper ----------
def groq_chat(system: str, user: str, temp: float = 0.6) -> str:
    comp: ChatCompletion = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=temp,
    )
    return comp.choices[0].message.content.strip()

# ---------- 1. DIRTY DATA ----------
@app.post("/dirty", response_model=DirtyResponse)
def create_dirty(req: DirtyRequest):
    system = "You are a database that intentionally violates normal forms."
    if req.nf == "1NF":
        user = f"""
Create a {req.rows}-row CSV (no code block, just raw CSV) for table Students(student_id, name, phone_numbers)
that clearly violates 1NF by storing multiple phone numbers in one cell.
Return ONLY the CSV."""
        csv = groq_chat(system, user)
        return DirtyResponse(csv=csv, anomaly_hint="phone_numbers contains comma-separated values")

    if req.nf == "2NF":
        user = f"""
Create a {req.rows}-row CSV table Orders(order_id, product_id, product_name, customer_id, customer_name)
with composite primary key (order_id, product_id).
Include exactly one partial dependency: customer_name depends only on customer_id.
Return ONLY the CSV."""
        csv = groq_chat(system, user)
        return DirtyResponse(csv=csv, primary_key=["order_id", "product_id"],
                             anomaly_hint="customer_name repeats for same customer_id")

    if req.nf == "3NF":
        user = f"""
Create a {req.rows}-row CSV table Students(student_id, student_name, dept, building)
with student_id as primary key.
Include exactly one transitive dependency: building depends on dept.
Return ONLY the CSV."""
        csv = groq_chat(system, user)
        return DirtyResponse(csv=csv, primary_key=["student_id"],
                             anomaly_hint="building repeats for same dept")

    if req.nf == "BCNF":
        user = f"""
Create a {req.rows}-row CSV table StudentCourseInstructor(student_id, course_code, instructor)
with (student_id, course_code) as primary key.
Include exactly one BCNF violation: course_code → instructor  but course_code is not a super-key.
Return ONLY the CSV."""
        csv = groq_chat(system, user)
        return DirtyResponse(csv=csv, primary_key=["student_id", "course_code"],
                             anomaly_hint="same course_code always same instructor")

# ---------- 2. SOCRATIC QUESTIONS ----------
@app.post("/socratic", response_model=SocraticResponse)
def socratic_questions(req: SocraticRequest):
    system = "You ask short, open questions that guide students to discover normal-form violations."
    user = f"""
The table has this CSV:
{req.csv}
Primary key: {req.primary_key}
Normal form target: {req.nf}
Give three open questions (no answers) that lead students to spot the anomaly.
Number them 1. 2. 3."""
    text = groq_chat(system, user)
    questions = [q.strip() for q in text.split("\n") if q.strip()]
    return SocraticResponse(questions=questions)

# ---------- 3. GRADING ----------
@app.post("/grade", response_model=GradeResponse)
def grade_fix(req: GradeRequest):
    system = "You are a strict database professor. Answer only YES or NO, then one sentence."
    user = f"""
Original CSV:
{req.original_csv}

Student's fixed CSV:
{req.fixed_csv}

Optional fixed DDL:
{req.fixed_ddl}

Target normal form: {req.nf}
Does the fixed version satisfy {req.nf}?  Answer YES or NO, then one sentence."""
    verdict = groq_chat(system, user)
    passed = verdict.startswith("YES")
    reason = verdict.split(".", 1)[-1].strip() if "." in verdict else verdict
    return GradeResponse(passed=passed, reason=reason)

# ---------- health ----------
@app.get("/")
def root():
    return {"message": "Groq-SQL-Normalisation-Workshop alive"}