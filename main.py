import os, smtplib, json, io, time, random, re
from typing import List
from datetime import datetime
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

import requests
from bs4 import BeautifulSoup
from fake_useragent import UserAgent
import pandas as pd
from dotenv import load_dotenv
from jobspy import scrape_jobs

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from pypdf import PdfReader

from langchain_core.output_parsers import PydanticOutputParser

from pathlib import Path
from html import escape
from urllib.parse import urlparse, parse_qs

load_dotenv()

# ── Config ────────────────────────────────────────────────
SEARCH_TERMS = [
    "Design Engineer",
    "IP Design Engineer",
    "Digital Design Engineer",
    "RTL Design",
    "RTL Design Engineer"
]
LOCATIONS        = ["Bengaluru"]
RESULT_LIMIT     = 8
HOURS_OLD        = 24
SCORE_THRESHOLD  = int(os.getenv("SCORE_THRESHOLD", "45"))
TAILOR_THRESHOLD = 75
PROXY_URL        = os.getenv("PROXY_URL") or None
RESUME           = os.getenv("RESUME_TEXT") or None
API_KEY = os.getenv("API_KEY")
BASE_URL = os.getenv(
    "API_BASE",
    "https://generativelanguage.googleapis.com/v1beta/openai/"
)
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")
if not API_KEY:
    raise SystemExit("ERROR: API_KEY is missing.")

if not BASE_URL:
    raise SystemExit("ERROR: API_BASE is missing.")

if not LLM_MODEL:
    raise SystemExit("ERROR: LLM_MODEL is missing.")
CRITERIA         = os.getenv("CRITERIA", "")
GOOGLE_SHEET_ID  = os.getenv("GOOGLE_SHEET_ID") or None

# Persistent job reporting history
HISTORY_FILE = Path("data/reported_jobs.json")


def normalize_job_url(url: str) -> str:
    """Create a stable identifier for a LinkedIn job."""

    if not url:
        return ""

    parsed = urlparse(str(url))

    if "linkedin.com" not in parsed.netloc.lower():
        return str(url).strip()

    path = parsed.path.rstrip("/")

    # Extract LinkedIn job ID when available
    import re

    match = re.search(
        r"/(?:view|jobs/view)/(\d+)",
        path
    )

    if match:
        return f"linkedin:{match.group(1)}"

    job_id = parse_qs(parsed.query).get(
        "currentJobId", [None]
    )[0]

    if job_id:
        return f"linkedin:{job_id}"

    return f"{parsed.netloc.lower()}{path}"


def load_reported_jobs() -> set:
    """Load previously emailed job identifiers."""

    if not HISTORY_FILE.exists():
        return set()

    try:
        with HISTORY_FILE.open(
            "r", encoding="utf-8"
        ) as file:
            data = json.load(file)

        return set(data.get("reported_jobs", []))

    except (OSError, ValueError, TypeError):
        print("Warning: Could not load job history.")
        return set()


def save_reported_jobs(job_ids: set) -> None:
    """Save previously emailed job identifiers."""

    HISTORY_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary = HISTORY_FILE.with_suffix(".tmp")

    with temporary.open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(
            {
                "reported_jobs": sorted(job_ids),
                "updated_at": datetime.now().isoformat()
            },
            file,
            indent=2
        )

    temporary.replace(HISTORY_FILE)

# ── Resume: Google Drive fallback ─────────────────────────
def load_resume_from_google_drive() -> str:
    from google.oauth2 import service_account
    from googleapiclient.discovery import build
    from googleapiclient.http import MediaIoBaseDownload
    creds_json_str = os.getenv("GCP_CREDENTIALS_JSON")
    file_id        = os.getenv("RESUME_FILE_ID")
    if not creds_json_str or not file_id:
        return None
    print("Loading resume from Google Drive...")
    try:
        creds_dict = json.loads(creds_json_str)
        creds      = service_account.Credentials.from_service_account_info(
                        creds_dict, scopes=["https://www.googleapis.com/auth/drive.readonly"])
        service    = build('drive', 'v3', credentials=creds)
        req        = service.files().get_media(fileId=file_id)
        file_io    = io.BytesIO()
        downloader = MediaIoBaseDownload(file_io, req)
        done = False
        while not done:
            _, done = downloader.next_chunk()
        file_io.seek(0)
        return "".join(p.extract_text() + "\n" for p in PdfReader(file_io).pages)
    except Exception as e:
        print(f"Google Drive load failed: {e}")
        return None

if not RESUME:
    RESUME = load_resume_from_google_drive()

# ── Guards ────────────────────────────────────────────────
if not RESUME:
    raise SystemExit("ERROR: No resume. Set RESUME_TEXT in .env or configure Google Drive.")
if not API_KEY:
    raise SystemExit("ERROR: No API_KEY set in .env")

# ── LLM setup ─────────────────────────────────────────────
llm = ChatGoogleGenerativeAI(
    model=LLM_MODEL,
    google_api_key=API_KEY,
    temperature=0,
    max_retries=2,
    timeout=60
)

class JobEvaluation(BaseModel):
    score:  int = Field(description="Relevance score 0-100 based on resume match.")
    reason: str = Field(description="One-sentence reason for the score.")
    yoe:    str = Field(description="Years of experience required, or 'Not Specified'.")

output_parser = PydanticOutputParser(
    pydantic_object=JobEvaluation
)

structured_llm = llm | output_parser

system_template = """You are an expert career coach.

Evaluate how well a job description matches a candidate's resume.

Scoring criteria:
1. Skill Match (50%): Alignment of required skills with the resume.
2. Seniority Fit (30%): Suitability of the role for the candidate.
3. Domain Fit (20%): Alignment with the candidate's background.

Penalize roles requiring 3 or more years of experience when
the candidate does not meet that requirement.

Return ONLY valid JSON using this exact structure:

{{
    "score": 75,
    "reason": "One sentence explaining the match.",
    "yoe": "Not Specified"
}}

Rules:
- Calculate the actual score between 0 and 100.
- The example score of 75 is illustrative, not a default.
- The score must be an integer.
- Extract years of experience from the job description.
- If years of experience are not mentioned, use "Not Specified".
- Do not include Markdown formatting.
- Do not include explanations outside the JSON.
- Do not invent candidate qualifications.

""" + CRITERIA

eval_prompt = ChatPromptTemplate.from_messages([
    ("system", system_template),
    ("user", "RESUME:\n{resume}\n\nJOB TITLE: {title}\nJOB DESCRIPTION:\n{description}\n\nBe strict. Penalise roles requiring 3+ years experience.")
])
evaluation_chain = eval_prompt | structured_llm

# — Tailoring model —
tailor_llm = ChatGoogleGenerativeAI(
    model=LLM_MODEL,
    google_api_key=API_KEY,
    temperature=0.4
)

tailor_prompt = ChatPromptTemplate.from_messages([
    ("system", """You are an expert CV writer. Given a resume and a job description, rewrite 3-4 of the
most relevant bullet points from the candidate's experience to better mirror the job's language and keywords.
Keep the same facts — do NOT invent achievements or numbers. Output ONLY the rewritten bullet points as a
short HTML unordered list (<ul><li>...</li></ul>). No preamble, no explanation."""),
    ("user", "RESUME:\n{resume}\n\nJOB TITLE: {title}\nJOB DESCRIPTION:\n{description}")
])
tailor_chain = tailor_prompt | tailor_llm

def tailor_resume_for_job(title: str, description: str) -> str:
    try:
        result = tailor_chain.invoke({
            "resume":      RESUME[:2000],
            "title":       title,
            "description": description[:1500]
        })
        return result.content.strip()
    except Exception as e:
        print(f"  Tailoring failed for '{title}': {e}")
        return ""

def test_ai_connection():
    print("Testing Gemini API connection...")

    try:
        response = llm.invoke(
            "Reply with exactly: CONNECTION_OK"
        )

        print("AI response:", response.content)
        print("Gemini API connection successful.")
        return True

    except Exception as e:
        print("Gemini API connection failed.")
        print("Error type:", type(e).__name__)
        print("Configured model:", LLM_MODEL)
        print("Error details:", str(e))
        return False

# ── Scraping ──────────────────────────────────────────────
def get_jobs_data(location: str, search_term: str) -> pd.DataFrame:
    proxies = [PROXY_URL] if PROXY_URL else None
    print(f"\nSearching: '{search_term}' in '{location}'")
    for attempt in range(1, 4):
        try:
            jobs = scrape_jobs(
                site_name=["linkedin"],
                search_term=search_term,
                location=location,
                results_wanted=RESULT_LIMIT,
                hours_old=HOURS_OLD,
                proxies=proxies
            )
            print(f"  → {len(jobs)} jobs scraped")
            return jobs
        except Exception as e:
            print(f"  Attempt {attempt} failed: {e}")
            if attempt < 3:
                time.sleep(random.uniform(3, 6))
    return pd.DataFrame()

def fetch_missing_description(url: str) -> str:
    """
    Retrieve a description from a publicly accessible
    LinkedIn job page.

    Returns an empty string if unavailable or blocked.
    """

    if not url or "linkedin.com" not in url:
        return ""

    try:
        time.sleep(random.uniform(2, 4))

        headers = {
            "User-Agent": "Mozilla/5.0",
            "Accept-Language": "en-US,en;q=0.9",
        }

        response = requests.get(
            url,
            headers=headers,
            timeout=15,
            allow_redirects=True,
        )

        print(
            f"Description request HTTP status: "
            f"{response.status_code}"
        )

        if response.status_code in (401, 403, 429):
            print("LinkedIn access restricted. Skipping.")
            return ""

        if response.status_code != 200:
            return ""

        soup = BeautifulSoup(response.text, "html.parser")

        # Option 1: LinkedIn HTML description elements
        selectors = [
            "div.show-more-less-html__markup",
            "div.description__text",
            "div.jobs-description__content",
            "div.jobs-box__html-content",
        ]

        for selector in selectors:
            element = soup.select_one(selector)

            if element:
                description = element.get_text(
                    separator="\n",
                    strip=True
                )

                if len(description) >= 50:
                    return description

        # Option 2: JSON-LD structured job data
        for script in soup.find_all(
            "script",
            type="application/ld+json"
        ):
            try:
                data = json.loads(script.string or "{}")
            except (json.JSONDecodeError, TypeError):
                continue

            items = data if isinstance(data, list) else [data]

            for item in items:
                if not isinstance(item, dict):
                    continue

                if item.get("@type") == "JobPosting":
                    raw_description = item.get(
                        "description", ""
                    )

                    description = BeautifulSoup(
                        raw_description,
                        "html.parser"
                    ).get_text(separator="\n", strip=True)

                    if len(description) >= 50:
                        return description

        print("No usable description found in public page.")
        return ""

    except requests.RequestException as e:
        print(
            "Description request failed:",
            type(e).__name__
        )
        return ""

# ── Evaluation ────────────────────────────────────────────
def evaluate_job(title: str, description: str) -> dict:
    if not description or len(str(description)) < 50:
        return {
            "score": 0,
            "reason": "No description",
            "yoe": "N/A",
            "status": "NO_DESCRIPTION"
        }

    try:
        result = evaluation_chain.invoke({
            "resume": RESUME[:2000],
            "title": title,
            "description": description[:1500]
        })

        score = max(0, min(100, int(result.score)))

        return {
            "score": score,
            "reason": result.reason,
            "yoe": result.yoe,
            "status": "SUCCESS"
        }

    except Exception as e:
        print(f"AI error for '{title}'")
        print(f"Exception type: {type(e).__name__}")
        print(f"Error details: {str(e)}")
        print(f"HTTP status: {getattr(e, 'status_code', 'Unknown')}")

        return {
            "score": None,
            "reason": "AI evaluation failed",
            "yoe": "N/A",
            "status": "AI_ERROR"
        }

# ── Google Sheets export ──────────────────────────────────
def get_sheets_service():
    """Initialise Google Sheets API client from service account JSON in GCP_CREDENTIALS_JSON."""
    creds_json_str = os.getenv("GCP_CREDENTIALS_JSON")
    if not creds_json_str:
        print("No GCP_CREDENTIALS_JSON set — skipping Sheets export.")
        return None
    try:
        from google.oauth2 import service_account
        from googleapiclient.discovery import build

        creds_dict = json.loads(creds_json_str)
        creds = service_account.Credentials.from_service_account_info(
            creds_dict,
            scopes=["https://www.googleapis.com/auth/spreadsheets"],
        )
        return build("sheets", "v4", credentials=creds)
    except Exception as e:
        print(f"Sheets service init failed: {e}")
        return None


def export_to_sheets(jobs: List[dict]):
    """Sheets export disabled by configuration."""
    return


# ── Email ─────────────────────────────────────────────────
def send_email(top_jobs: List[dict],unscored_jobs: List[dict]) -> bool:

    if not top_jobs and not unscored_jobs:
        print("No new jobs to report.")
        return False
    sender   = os.getenv("EMAIL_SENDER")
    password = os.getenv("EMAIL_PASSWORD")
    receiver = os.getenv("EMAIL_RECEIVER")
    subject = (f"Job Sniper: {len(top_jobs)} Matches, "f"{len(unscored_jobs)} Unscored Jobs - "f"{datetime.now().strftime('%d %b %Y')}")

    rows = ""
    unscored_rows = ""

    for job in top_jobs:
        score_color = "#27ae60" if job['score'] >= 75 else "#e67e22"

        tailor_html = ""
        if job.get("tailored_bullets"):
            tailor_html = f"""
            <tr>
                <td colspan="6" style="padding:8px 10px 14px 10px;background:#f0fff4;border-bottom:2px solid #27ae60;">
                    <b style="color:#27ae60;">✨ Tailored CV Bullets for this role:</b><br>
                    <div style="font-size:13px;color:#2c3e50;margin-top:4px;">{job['tailored_bullets']}</div>
                </td>
            </tr>"""

        rows += f"""
        <tr>
            <td style="padding:10px;border-bottom:1px solid #eee;font-weight:bold;color:{score_color};">{job['score']}</td>
            <td style="padding:10px;border-bottom:1px solid #eee;">{job['title']}</td>
            <td style="padding:10px;border-bottom:1px solid #eee;">{job['company']}</td>
            <td style="padding:10px;border-bottom:1px solid #eee;">{job['yoe']}</td>
            <td style="padding:10px;border-bottom:1px solid #eee;font-size:13px;color:#555;">{job['reason']}</td>
            <td style="padding:10px;border-bottom:1px solid #eee;">
                <a href="{job['job_url']}" style="background:#0a66c2;color:white;padding:6px 12px;text-decoration:none;border-radius:4px;font-size:12px;">Apply</a>
            </td>
        </tr>{tailor_html}"""
        

    for job in unscored_jobs:

        title = escape(job["title"])
        company = escape(job["company"])
        reason = escape(job["reason"])
        url = escape(job["job_url"], quote=True)

        unscored_rows += f"""
        <tr>
            <td style="padding:10px;border-bottom:1px solid #ddd;">
                {title}
            </td>
            <td style="padding:10px;border-bottom:1px solid #ddd;">
                {company}
            </td>
            <td style="padding:10px;border-bottom:1px solid #ddd;">
                {reason}
            </td>
            <td style="padding:10px;border-bottom:1px solid #ddd;">
                <a href="{url}">View on LinkedIn</a>
            </td>
        </tr>
        """

    unscored_section = ""

    if unscored_jobs:
        unscored_section = f"""
        <h2>Unscored LinkedIn Jobs ({len(unscored_jobs)})</h2>

        <p>
            These jobs were discovered on LinkedIn but could not
            be evaluated because their descriptions were unavailable
            or AI evaluation failed.
        </p>

        <table style="border-collapse:collapse;width:100%;">
            <tr style="background:#f8f9fa;">
                <th>Job Title</th>
                <th>Company</th>
                <th>Reason</th>
                <th>LinkedIn</th>
            </tr>

            {unscored_rows}
        </table>
        """

    sheets_note = ""
    if GOOGLE_SHEET_ID:
        sheets_note = f'<p style="font-size:12px;color:#555;">📊 All jobs exported to <a href="https://docs.google.com/spreadsheets/d/{GOOGLE_SHEET_ID}">your tracking sheet</a> — mark Applied when done!</p>'

    html = f"""<html><body style="font-family:Arial,sans-serif;max-width:900px;margin:auto;">
        <h2 style="color:#2c3e50;">🎯 LinkedIn Job Sniper — Daily Report</h2>
        <p><b>{len(top_jobs)}</b> roles scored ≥{SCORE_THRESHOLD} today · ✨ = tailored CV bullets included</p>
        {sheets_note}
        <table style="border-collapse:collapse;width:100%;">
            <tr style="background:#f8f9fa;">
                <th style="padding:10px;border-bottom:2px solid #ddd;text-align:left;">Score</th>
                <th style="padding:10px;border-bottom:2px solid #ddd;text-align:left;">Title</th>
                <th style="padding:10px;border-bottom:2px solid #ddd;text-align:left;">Company</th>
                <th style="padding:10px;border-bottom:2px solid #ddd;text-align:left;">YoE</th>
                <th style="padding:10px;border-bottom:2px solid #ddd;text-align:left;">Why a Match</th>
                <th style="padding:10px;border-bottom:2px solid #ddd;text-align:left;">Link</th>
            </tr>{rows}
        </table>
        {unscored_section}
        <p style="margin-top:20px;font-size:11px;color:#aaa;">Powered by LinkedIn Job Sniper · LangChain · Gemini</p>
    </body></html>"""

    msg = MIMEMultipart()
    msg['Subject'] = subject
    msg['From']    = sender
    msg['To']      = receiver
    msg.attach(MIMEText(html, 'html'))
    try:
        with smtplib.SMTP_SSL('smtp.gmail.com', 465) as server:
            server.login(sender, password)
            server.send_message(msg)
        print(f"Email sent to {receiver}")
        return True
    except Exception as e:
        print(f"Email failed: {type(e).__name__}")
        return False

def list_available_gemini_models():
    import requests

    api_key = os.getenv("API_KEY")

    if not api_key:
        print("ERROR: Gemini API key is missing.")
        return

    url = "https://generativelanguage.googleapis.com/v1beta/models"

    try:
        response = requests.get(
            url,
            headers={"x-goog-api-key": api_key},
            timeout=30
        )

        print("Model listing HTTP status:", response.status_code)

        response.raise_for_status()

        models = response.json().get("models", [])

        print("Available Gemini generation models:")

        for model in models:
            methods = model.get(
                "supportedGenerationMethods", []
            )

            if "generateContent" in methods:
                print(model["name"])

    except requests.RequestException as e:
        print("Model listing failed:", type(e).__name__)

# ── Main ──────────────────────────────────────────────────
def main():
    list_available_gemini_models()

    if not test_ai_connection():
        raise SystemExit(
            "Stopping: Gemini API connection failed."
        )

    df = pd.DataFrame()

    for location in LOCATIONS:
        for term in SEARCH_TERMS:
            jobs = get_jobs_data(location, term)

            df = pd.concat(
                [df, jobs],
                ignore_index=True,
                sort=False
            )

    if df.empty:
        print("No jobs found. Check proxy/network.")
        return

    df = df.drop_duplicates(
        subset=["job_url"]
    ).reset_index(drop=True)

    print(f"\nTotal unique jobs to evaluate: {len(df)}")

    scored_jobs = []
    unscored_jobs = []

    reported_jobs = load_reported_jobs()
    current_run_ids = set()

    for _, row in df.iterrows():

        title = row.get("title", "Unknown")
        description = row.get("description", "")
        job_url = row.get("job_url", "")

        job_id = normalize_job_url(job_url)

        if not job_id:
            print(f"Skipping '{title}' - missing job URL")
            continue

        if job_id in reported_jobs or job_id in current_run_ids:
            print(f"Already reported: {title}")
            continue

        current_run_ids.add(job_id)

        # Retrieve missing LinkedIn description
        if not description or len(str(description)) < 50:
            description = (
                fetch_missing_description(job_url)
                if job_url else ""
            )

        # Preserve jobs with missing descriptions
        if len(str(description)) < 50:

            unscored_jobs.append({
                "title": str(title),
                "company": str(
                    row.get("company", "Unknown")
                ),
                "job_url": str(job_url),
                "job_id": job_id,
                "status": "DESCRIPTION_UNAVAILABLE",
                "reason": "LinkedIn description unavailable"
            })

            print(f"Preserving unscored job: '{title}'")
            continue

        # Evaluate using Gemini
        result = evaluate_job(title, description)

        if result["status"] != "SUCCESS":

            unscored_jobs.append({
                "title": str(title),
                "company": str(
                    row.get("company", "Unknown")
                ),
                "job_url": str(job_url),
                "job_id": job_id,
                "status": result["status"],
                "reason": result.get(
                    "reason",
                    "AI evaluation unavailable"
                )
            })

            print(
                f"Preserving unscored job: '{title}' "
                f"({result['status']})"
            )

            continue

        print(
            f"  [{result['score']:3d}] {title} "
            f"@ {row.get('company', '?')} | "
            f"{result['reason'][:60]}"
        )

        if result["score"] >= SCORE_THRESHOLD:

            scored_jobs.append({
                "title": title,
                "company": row.get(
                    "company", "Unknown"
                ),
                "job_url": job_url,
                "job_id": job_id,
                "score": result["score"],
                "reason": result["reason"],
                "yoe": result["yoe"],
                "tailored_bullets": "",
                "description": description,
            })

    # Sort scored jobs
    scored_jobs.sort(
        key=lambda x: x["score"],
        reverse=True
    )

    top_15 = scored_jobs[:15]

    # Tailor high-scoring jobs
    for job in top_15:

        if job["score"] >= TAILOR_THRESHOLD:

            print(
                f"Tailoring CV for: "
                f"{job['title']} @ {job['company']}"
            )

            job["tailored_bullets"] = (
                tailor_resume_for_job(
                    job["title"],
                    job["description"]
                )
            )

    export_to_sheets(top_15)

    print(
        f"\n{len(top_15)} scored jobs and "
        f"{len(unscored_jobs)} unscored jobs to report."
    )

    email_sent = send_email(
        top_15,
        unscored_jobs
    )

    # Update history only after successful email
    if email_sent:

        newly_reported = {
            job["job_id"]
            for job in top_15 + unscored_jobs
        }

        reported_jobs.update(newly_reported)

        save_reported_jobs(reported_jobs)

        print(
            f"Saved {len(newly_reported)} jobs "
            f"to reporting history."
        )

if __name__ == "__main__":
    main()
