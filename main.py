import os
import json
import time
import asyncio
from datetime import datetime
from typing import TypedDict, Optional, List, Any
from contextlib import asynccontextmanager

import asyncpg
import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")

# Fix asyncpg SSL
def get_db_url():
    url = DATABASE_URL.replace("?sslmode=require", "").replace("&sslmode=require", "")
    return url

db_pool = None

# ─── LangGraph State ───────────────────────────────────────────────────────────

class CreditState(TypedDict):
    borrower_id: int
    borrower_data: dict
    assessment_id: int
    data_analysis: str
    lenient_case: str
    cautious_case: str
    debate_round: int
    risk_assessment: str
    final_decision: str
    credit_tier: str
    default_probability: float
    recommendation: str

# ─── AI Call (Gemini → OpenRouter → Mock) ──────────────────────────────────────

async def call_ai(system_prompt: str, user_message: str) -> str:
    full_prompt = f"{system_prompt}\n\n{user_message}"
    # Gemini 2.0 Flash
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            r = await client.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={GEMINI_API_KEY}",
                json={"contents": [{"parts": [{"text": full_prompt}]}]}
            )
            if r.status_code == 200:
                return r.json()["candidates"][0]["content"]["parts"][0]["text"]
    except Exception:
        pass
    # OpenRouter fallback
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            r = await client.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={"Authorization": f"Bearer {OPENROUTER_API_KEY}"},
                json={"model": "anthropic/claude-3-haiku", "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message}
                ]}
            )
            if r.status_code == 200:
                return r.json()["choices"][0]["message"]["content"]
    except Exception:
        pass
    return "[Analysis: Based on the data, this appears to be a moderate risk case requiring careful evaluation.]"

# ─── Agent Nodes ───────────────────────────────────────────────────────────────

async def data_analyst_node(state: CreditState) -> CreditState:
    b = state["borrower_data"]
    dti = (b.get("loan_amount", 0) / 12) / max(b.get("monthly_income", 1), 1)
    system_prompt = """You are a financial data analyst for an Indian NBFC. Analyze the borrower profile and compute key metrics.
Output a structured analysis with: debt-to-income ratio, alternative data signals assessment, employment stability score, and key risk flags.
Format as a markdown table with clear sections."""

    user_message = f"""Borrower Profile:
- Name: {b.get('name')}
- Age: {b.get('age')}
- Employment: {b.get('employment_type')}
- Monthly Income: ₹{b.get('monthly_income'):,}
- Years Employed: {b.get('years_employed')}
- Loan Amount Requested: ₹{b.get('loan_amount'):,}
- Loan Purpose: {b.get('loan_purpose')}
- Credit History Years: {b.get('credit_history_years')}
- Existing Loans: {b.get('existing_loans')}
- UPI Monthly Transactions: {b.get('upi_monthly_txns')}
- GST Filing Consistency: {b.get('gst_filing_consistency', 'N/A')}%
- Utility Payment Score: {b.get('utility_payment_score')}/100
- Computed DTI Ratio: {dti:.2f}

Provide comprehensive data analysis with all key metrics."""

    result = await call_ai(system_prompt, user_message)
    state["data_analysis"] = result
    return state


async def lenient_analyst_node(state: CreditState) -> CreditState:
    b = state["borrower_data"]
    system_prompt = """You are a growth-oriented credit analyst at an Indian NBFC. Based on the data analysis, make the strongest possible case FOR approving this loan.
Focus on: income growth potential, positive UPI transaction patterns, employment stability, business opportunity.
Be data-driven. Counter any risk concerns with growth arguments. Format your response clearly with bullet points."""

    user_message = f"""Data Analysis:
{state['data_analysis']}

Borrower: {b.get('name')}, ₹{b.get('monthly_income'):,}/mo, {b.get('employment_type')}, requesting ₹{b.get('loan_amount'):,}

Make the strongest case FOR APPROVING this loan."""

    result = await call_ai(system_prompt, user_message)
    state["lenient_case"] = result
    return state


async def cautious_analyst_node(state: CreditState) -> CreditState:
    b = state["borrower_data"]
    system_prompt = """You are a risk-focused credit analyst at an Indian NBFC. Based on the data analysis and the lenient analyst's arguments, make the case for CAUTION or REJECTION.
Focus on: default risk indicators, income volatility, thin credit file risks, RBI provisioning requirements.
Be specific about risk exposure. Format with clear risk flags and bullet points."""

    user_message = f"""Data Analysis:
{state['data_analysis']}

Lenient Analyst's Case FOR Approval:
{state['lenient_case']}

Borrower: {b.get('name')}, ₹{b.get('monthly_income'):,}/mo, {b.get('employment_type')}, requesting ₹{b.get('loan_amount'):,}

Counter the lenient case and make the case for CAUTION or REJECTION."""

    result = await call_ai(system_prompt, user_message)
    state["cautious_case"] = result
    state["debate_round"] = 1
    return state


async def risk_manager_node(state: CreditState) -> CreditState:
    b = state["borrower_data"]
    system_prompt = """You are the Risk Manager at an Indian NBFC. You've heard both the lenient and cautious cases.
Assess: (1) probability of default (0.0-1.0 as decimal), (2) appropriate credit tier (A/B/C/D/E where A=lowest risk),
(3) portfolio risk exposure, (4) recommended monitoring conditions if approved.
Consider RBI NBFC regulations and provisioning norms. Be quantitative."""

    user_message = f"""Lenient Case:
{state['lenient_case']}

Cautious Case:
{state['cautious_case']}

Borrower: {b.get('name')}, ₹{b.get('monthly_income'):,}/mo, {b.get('employment_type')}, requesting ₹{b.get('loan_amount'):,}

Provide risk assessment with explicit default probability and credit tier."""

    result = await call_ai(system_prompt, user_message)
    state["risk_assessment"] = result

    # Extract credit tier and default probability from response
    tier = "C"
    for t in ["A", "B", "C", "D", "E"]:
        if f"Tier {t}" in result or f"tier {t}" in result or f"TIER {t}" in result:
            tier = t
            break
    state["credit_tier"] = tier

    # Estimate default probability
    prob = 0.3
    if "0." in result:
        import re
        matches = re.findall(r'0\.\d+', result)
        if matches:
            prob = float(matches[0])
            if prob > 1.0:
                prob = 0.3
    state["default_probability"] = prob
    return state


async def credit_judge_node(state: CreditState) -> CreditState:
    b = state["borrower_data"]
    system_prompt = """You are the Chief Credit Officer at an Indian NBFC. Based on all analysis, make the FINAL credit decision.
Decision MUST be one of: APPROVE, REJECT, or CONDITIONAL (with specific conditions).
Provide: credit tier (A/B/C/D/E), interest rate recommendation, loan amount adjustment if needed, monitoring requirements.
Be decisive — no vague holds. Start your response with the decision in ALL CAPS."""

    user_message = f"""Complete Analysis Chain:

DATA ANALYSIS:
{state['data_analysis']}

LENIENT CASE (For Approval):
{state['lenient_case']}

CAUTIOUS CASE (For Caution):
{state['cautious_case']}

RISK ASSESSMENT:
{state['risk_assessment']}
Credit Tier: {state['credit_tier']} | Default Probability: {state['default_probability']:.2f}

Borrower: {b.get('name')}, ₹{b.get('monthly_income'):,}/mo, {b.get('employment_type')}, requesting ₹{b.get('loan_amount'):,}

Make the FINAL CREDIT DECISION."""

    result = await call_ai(system_prompt, user_message)
    state["final_decision"] = result

    # Extract recommendation
    if "APPROVE" in result.upper():
        if "CONDITIONAL" in result.upper():
            state["recommendation"] = "CONDITIONAL"
        else:
            state["recommendation"] = "APPROVE"
    elif "REJECT" in result.upper():
        state["recommendation"] = "REJECT"
    else:
        state["recommendation"] = "CONDITIONAL"

    return state

# ─── LangGraph Pipeline ────────────────────────────────────────────────────────

async def run_credit_assessment_pipeline(borrower_data: dict, borrower_id: int, assessment_id: int) -> CreditState:
    state: CreditState = {
        "borrower_id": borrower_id,
        "borrower_data": borrower_data,
        "assessment_id": assessment_id,
        "data_analysis": "",
        "lenient_case": "",
        "cautious_case": "",
        "debate_round": 0,
        "risk_assessment": "",
        "final_decision": "",
        "credit_tier": "C",
        "default_probability": 0.3,
        "recommendation": "CONDITIONAL",
    }

    agents = [
        ("DataAnalyst", data_analyst_node),
        ("LenientAnalyst", lenient_analyst_node),
        ("CautiousAnalyst", cautious_analyst_node),
        ("RiskManager", risk_manager_node),
        ("CreditJudge", credit_judge_node),
    ]

    for agent_name, agent_fn in agents:
        start = int(time.time() * 1000)
        state = await agent_fn(state)
        duration = int(time.time() * 1000) - start

        # Save agent run
        try:
            async with db_pool.acquire() as conn:
                await conn.execute("""
                    INSERT INTO creditforge.agent_runs (assessment_id, agent_name, input_summary, output, duration_ms)
                    VALUES ($1, $2, $3, $4, $5)
                """, assessment_id, agent_name,
                    f"Borrower: {borrower_data.get('name')}, Loan: ₹{borrower_data.get('loan_amount'):,}",
                    state.get(agent_name.lower().replace("analyst", "_case").replace("dataanalyst", "data_analysis")
                               .replace("lenient_case", "lenient_case")
                               .replace("cautious_case", "cautious_case")
                               .replace("riskmanager", "risk_assessment")
                               .replace("creditjudge", "final_decision"), ""),
                    duration
                )
        except Exception:
            pass

    return state

# ─── DB Setup ──────────────────────────────────────────────────────────────────

async def setup_db():
    global db_pool
    db_pool = await asyncpg.create_pool(get_db_url(), ssl="require", min_size=1, max_size=5)

    async with db_pool.acquire() as conn:
        await conn.execute("CREATE SCHEMA IF NOT EXISTS creditforge")
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS creditforge.borrowers (
                id SERIAL PRIMARY KEY,
                name VARCHAR(200) NOT NULL,
                age INT,
                employment_type VARCHAR(50),
                monthly_income NUMERIC,
                years_employed NUMERIC,
                loan_amount NUMERIC,
                loan_purpose VARCHAR(200),
                credit_history_years NUMERIC,
                existing_loans INT DEFAULT 0,
                upi_monthly_txns INT DEFAULT 0,
                gst_filing_consistency NUMERIC,
                utility_payment_score NUMERIC DEFAULT 75,
                created_at TIMESTAMP DEFAULT NOW()
            )
        """)
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS creditforge.assessments (
                id SERIAL PRIMARY KEY,
                borrower_id INT REFERENCES creditforge.borrowers(id),
                data_analysis TEXT,
                lenient_case TEXT,
                cautious_case TEXT,
                risk_assessment TEXT,
                final_decision TEXT,
                credit_tier VARCHAR(5),
                default_probability NUMERIC,
                recommendation VARCHAR(20),
                agent_debate JSONB,
                created_at TIMESTAMP DEFAULT NOW()
            )
        """)
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS creditforge.agent_runs (
                id SERIAL PRIMARY KEY,
                assessment_id INT REFERENCES creditforge.assessments(id),
                agent_name VARCHAR(100),
                input_summary TEXT,
                output TEXT,
                duration_ms INT,
                created_at TIMESTAMP DEFAULT NOW()
            )
        """)

async def seed_demo_data():
    async with db_pool.acquire() as conn:
        count = await conn.fetchval("SELECT COUNT(*) FROM creditforge.borrowers")
        if count > 0:
            return

    demo_borrowers = [
        {
            "name": "Priya Sharma", "age": 32, "employment_type": "salaried",
            "monthly_income": 75000, "years_employed": 3.0, "loan_amount": 500000,
            "loan_purpose": "Home renovation", "credit_history_years": 5.0,
            "existing_loans": 0, "upi_monthly_txns": 45, "gst_filing_consistency": None,
            "utility_payment_score": 92
        },
        {
            "name": "Ravi Kumar", "age": 38, "employment_type": "self_employed",
            "monthly_income": 45000, "years_employed": 1.5, "loan_amount": 800000,
            "loan_purpose": "Business expansion", "credit_history_years": 3.0,
            "existing_loans": 1, "upi_monthly_txns": 28, "gst_filing_consistency": 70.0,
            "utility_payment_score": 78
        },
        {
            "name": "Anita Singh", "age": 26, "employment_type": "gig",
            "monthly_income": 28000, "years_employed": 0.5, "loan_amount": 300000,
            "loan_purpose": "Education", "credit_history_years": 1.0,
            "existing_loans": 0, "upi_monthly_txns": 12, "gst_filing_consistency": None,
            "utility_payment_score": 65
        },
        {
            "name": "Suresh Patel", "age": 45, "employment_type": "business",
            "monthly_income": 180000, "years_employed": 8.0, "loan_amount": 2000000,
            "loan_purpose": "Business acquisition", "credit_history_years": 12.0,
            "existing_loans": 1, "upi_monthly_txns": 120, "gst_filing_consistency": 95.0,
            "utility_payment_score": 98
        },
        {
            "name": "Meera Nair", "age": 35, "employment_type": "salaried",
            "monthly_income": 55000, "years_employed": 2.0, "loan_amount": 600000,
            "loan_purpose": "Debt consolidation", "credit_history_years": 4.0,
            "existing_loans": 2, "upi_monthly_txns": 35, "gst_filing_consistency": None,
            "utility_payment_score": 82
        },
    ]

    borrower_ids = []
    async with db_pool.acquire() as conn:
        for b in demo_borrowers:
            bid = await conn.fetchval("""
                INSERT INTO creditforge.borrowers
                (name, age, employment_type, monthly_income, years_employed, loan_amount,
                 loan_purpose, credit_history_years, existing_loans, upi_monthly_txns,
                 gst_filing_consistency, utility_payment_score)
                VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12) RETURNING id
            """, b["name"], b["age"], b["employment_type"], b["monthly_income"],
                b["years_employed"], b["loan_amount"], b["loan_purpose"],
                b["credit_history_years"], b["existing_loans"], b["upi_monthly_txns"],
                b.get("gst_filing_consistency"), b["utility_payment_score"])
            borrower_ids.append((bid, b))

    # Run assessments for all demo borrowers
    for bid, b in borrower_ids:
        try:
            await run_assessment_for_borrower(bid, b)
        except Exception as e:
            print(f"Seed assessment error for {b['name']}: {e}")

async def run_assessment_for_borrower(borrower_id: int, borrower_data: dict) -> dict:
    async with db_pool.acquire() as conn:
        assessment_id = await conn.fetchval("""
            INSERT INTO creditforge.assessments
            (borrower_id, data_analysis, lenient_case, cautious_case,
             risk_assessment, final_decision, credit_tier, default_probability,
             recommendation, agent_debate)
            VALUES ($1,'','','','','','C',0.3,'CONDITIONAL','{}') RETURNING id
        """, borrower_id)

    state = await run_credit_assessment_pipeline(borrower_data, borrower_id, assessment_id)

    debate_log = {
        "data_analysis": state["data_analysis"],
        "lenient_case": state["lenient_case"],
        "cautious_case": state["cautious_case"],
        "risk_assessment": state["risk_assessment"],
        "final_decision": state["final_decision"],
    }

    async with db_pool.acquire() as conn:
        await conn.execute("""
            UPDATE creditforge.assessments SET
                data_analysis=$1, lenient_case=$2, cautious_case=$3,
                risk_assessment=$4, final_decision=$5,
                credit_tier=$6, default_probability=$7,
                recommendation=$8, agent_debate=$9
            WHERE id=$10
        """, state["data_analysis"], state["lenient_case"], state["cautious_case"],
            state["risk_assessment"], state["final_decision"],
            state["credit_tier"], state["default_probability"],
            state["recommendation"], json.dumps(debate_log), assessment_id)

    return {
        "assessment_id": assessment_id,
        "credit_tier": state["credit_tier"],
        "default_probability": state["default_probability"],
        "recommendation": state["recommendation"],
        "data_analysis": state["data_analysis"],
        "lenient_case": state["lenient_case"],
        "cautious_case": state["cautious_case"],
        "risk_assessment": state["risk_assessment"],
        "final_decision": state["final_decision"],
        "agent_debate": debate_log,
    }

# ─── Lifespan ──────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    await setup_db()
    asyncio.create_task(seed_demo_data())
    yield
    await db_pool.close()

# ─── FastAPI App ───────────────────────────────────────────────────────────────

app = FastAPI(
    title="CreditForge AI API",
    description="Multi-Agent Credit Risk Assessment for Indian NBFCs",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Pydantic Models ───────────────────────────────────────────────────────────

class BorrowerCreate(BaseModel):
    name: str
    age: int
    employment_type: str  # salaried/self_employed/business/gig
    monthly_income: float
    years_employed: float
    loan_amount: float
    loan_purpose: str
    credit_history_years: float
    existing_loans: int = 0
    upi_monthly_txns: int = 0
    gst_filing_consistency: Optional[float] = None
    utility_payment_score: float = 75.0

# ─── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {"status": "ok", "service": "CreditForge AI API", "version": "1.0.0"}

@app.post("/api/borrowers")
async def create_borrower(borrower: BorrowerCreate):
    async with db_pool.acquire() as conn:
        row = await conn.fetchrow("""
            INSERT INTO creditforge.borrowers
            (name, age, employment_type, monthly_income, years_employed, loan_amount,
             loan_purpose, credit_history_years, existing_loans, upi_monthly_txns,
             gst_filing_consistency, utility_payment_score)
            VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12) RETURNING *
        """, borrower.name, borrower.age, borrower.employment_type,
            borrower.monthly_income, borrower.years_employed, borrower.loan_amount,
            borrower.loan_purpose, borrower.credit_history_years,
            borrower.existing_loans, borrower.upi_monthly_txns,
            borrower.gst_filing_consistency, borrower.utility_payment_score)
    return dict(row)

@app.get("/api/borrowers")
async def list_borrowers():
    async with db_pool.acquire() as conn:
        rows = await conn.fetch("""
            SELECT b.*, a.recommendation, a.credit_tier, a.default_probability
            FROM creditforge.borrowers b
            LEFT JOIN LATERAL (
                SELECT recommendation, credit_tier, default_probability
                FROM creditforge.assessments
                WHERE borrower_id = b.id
                ORDER BY created_at DESC LIMIT 1
            ) a ON true
            ORDER BY b.created_at DESC
        """)
    return [dict(r) for r in rows]

@app.get("/api/borrowers/{borrower_id}")
async def get_borrower(borrower_id: int):
    async with db_pool.acquire() as conn:
        borrower = await conn.fetchrow(
            "SELECT * FROM creditforge.borrowers WHERE id=$1", borrower_id)
        if not borrower:
            raise HTTPException(status_code=404, detail="Borrower not found")
        assessments = await conn.fetch("""
            SELECT id, credit_tier, default_probability, recommendation, created_at
            FROM creditforge.assessments WHERE borrower_id=$1 ORDER BY created_at DESC
        """, borrower_id)
    return {
        "borrower": dict(borrower),
        "assessments": [dict(a) for a in assessments]
    }

@app.post("/api/assess/{borrower_id}")
async def run_assessment(borrower_id: int):
    async with db_pool.acquire() as conn:
        borrower = await conn.fetchrow(
            "SELECT * FROM creditforge.borrowers WHERE id=$1", borrower_id)
        if not borrower:
            raise HTTPException(status_code=404, detail="Borrower not found")
        borrower_data = dict(borrower)

    result = await run_assessment_for_borrower(borrower_id, borrower_data)
    return result

@app.get("/api/assessments/{assessment_id}")
async def get_assessment(assessment_id: int):
    async with db_pool.acquire() as conn:
        assessment = await conn.fetchrow(
            "SELECT * FROM creditforge.assessments WHERE id=$1", assessment_id)
        if not assessment:
            raise HTTPException(status_code=404, detail="Assessment not found")
        borrower = await conn.fetchrow(
            "SELECT * FROM creditforge.borrowers WHERE id=$1", assessment["borrower_id"])
        agent_runs = await conn.fetch(
            "SELECT * FROM creditforge.agent_runs WHERE assessment_id=$1 ORDER BY created_at",
            assessment_id)
    result = dict(assessment)
    result["borrower"] = dict(borrower) if borrower else {}
    result["agent_runs"] = [dict(r) for r in agent_runs]
    return result

@app.get("/api/stats")
async def get_stats():
    async with db_pool.acquire() as conn:
        total_borrowers = await conn.fetchval("SELECT COUNT(*) FROM creditforge.borrowers")
        total_assessments = await conn.fetchval("SELECT COUNT(*) FROM creditforge.assessments")
        approval_stats = await conn.fetch("""
            SELECT recommendation, COUNT(*) as count
            FROM creditforge.assessments
            GROUP BY recommendation
        """)
        tier_stats = await conn.fetch("""
            SELECT credit_tier, COUNT(*) as count, AVG(default_probability) as avg_prob
            FROM creditforge.assessments
            GROUP BY credit_tier ORDER BY credit_tier
        """)
        employment_stats = await conn.fetch("""
            SELECT b.employment_type, a.recommendation, COUNT(*) as count
            FROM creditforge.borrowers b
            JOIN creditforge.assessments a ON a.borrower_id = b.id
            GROUP BY b.employment_type, a.recommendation
        """)

    approve_count = sum(r["count"] for r in approval_stats if r["recommendation"] == "APPROVE")
    total_with_assessment = sum(r["count"] for r in approval_stats)
    approval_rate = round((approve_count / total_with_assessment * 100) if total_with_assessment > 0 else 0, 1)

    return {
        "total_borrowers": total_borrowers,
        "total_assessments": total_assessments,
        "approval_rate": approval_rate,
        "decision_distribution": [dict(r) for r in approval_stats],
        "tier_distribution": [dict(r) for r in tier_stats],
        "employment_stats": [dict(r) for r in employment_stats],
    }
