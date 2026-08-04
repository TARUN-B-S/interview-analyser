#!/usr/bin/env python3
"""Resume analyser: grade a resume against a job description using an Ollama model.

Pipeline:
  1. Extract resume text natively in Python by format (.docx/.pdf/.txt/.md).
  2. Stage 1 - LLM extraction: normalize the resume into canonical JSON
     (certifications, experience, projects, skills), robust to any layout.
  3. Stage 2 - LLM grading: score Projects / Experience / Certifications
     against the job description and emit a weighted overall SCORE.
"""

import argparse
import json
import os
import re
import sys

import requests
import fitz
import docx

OLLAMA_URL = "http://localhost:11434/api/chat"
WEIGHTS = {"projects": 0.4, "experience": 0.4, "certifications": 0.2}

SUPPORTED_FORMATS = ".docx .pdf .txt .md"


def extract_pdf_text(pdf_path):
    doc = fitz.open(pdf_path)
    text = "\n".join(page.get_text() for page in doc)
    doc.close()
    return text


def extract_docx_text(docx_path):
    document = docx.Document(docx_path)
    parts = [p.text for p in document.paragraphs if p.text.strip()]
    for table in document.tables:
        for row in table.rows:
            for cell in row.cells:
                if cell.text.strip():
                    parts.append(cell.text)
    return "\n".join(parts)


def resume_to_text(resume_path):
    ext = os.path.splitext(resume_path)[1].lower()
    if ext == ".pdf":
        return extract_pdf_text(resume_path)
    if ext == ".docx":
        return extract_docx_text(resume_path)
    if ext in (".txt", ".md"):
        with open(resume_path, encoding="utf-8", errors="replace") as f:
            return f.read()
    sys.exit(f"Unsupported resume format '{ext}'. Supported formats: {SUPPORTED_FORMATS}")


def call_model(model, prompt, json_format=False):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": {"temperature": 0, "seed": 42},
    }
    if json_format:
        payload["format"] = "json"
    resp = requests.post(OLLAMA_URL, json=payload, timeout=600)
    resp.raise_for_status()
    return resp.json()["message"]["content"]


EXTRACT_PROMPT = """
You are a resume parser. Read the resume text below and convert it into a JSON object.
Output ONLY valid JSON, no commentary.

The JSON schema:
{{
  "candidate": "full name if visible, else empty string",
  "certifications": ["name of each certification/license found, e.g. PMP, OCP, ITIL, AWS, ..."],
  "experience": [
    {{
      "role": "job title",
      "company": "employer or client",
      "duration": "start - end, e.g. Apr 2017 - Present",
      "industry": "domain/industry, e.g. healthcare, oil & gas",
      "responsibilities": "condensed summary of the key responsibilities/achievements"
    }}
  ],
  "projects": [
    {{
      "client": "client or project name",
      "role": "role on the project",
      "duration": "start - end",
      "domain": "domain, e.g. health insurance",
      "summary": "one-line summary of what was done"
    }}
  ],
  "skills": ["list of technical and soft skills mentioned"]
}}

Rules:
- Every job/role/engagement the person held becomes one entry in "experience".
- If a resume lists roles under headings like "CLIENT:", "Role:", "Duration:",
  "WORK EXPERIENCE", "EMPLOYMENT HISTORY", or similar, capture all of them.
- If the same engagement is both an experience entry and a project, put it in
  both arrays as appropriate.
- Use empty lists (not null) when a field has no content. Never invent data.
- Do not include certifications that are clearly missing; only those explicitly stated.

RESUME TEXT:
{resume_text}
""".strip()


GRADE_PROMPT = """
You are an expert technical recruiter. Grade the candidate against the job
description by evaluating their PROJECTS, EXPERIENCE and CERTIFICATIONS.
Do NOT score based on keyword overlap alone. Base every claim on the extracted
facts below and cite them in your reasoning.

JOB DESCRIPTION:
{jd_text}

EXTRACTED RESUME (canonical, parsed from the raw resume):
{parsed_json}

Output exactly in this format:

PROJECTS: N/100
<reasoning grounded in specific projects from the resume: domain relevance, skills demonstrated, scope>

EXPERIENCE: N/100
<reasoning grounded in roles, durations, seniority progression, industries, and responsibility depth>

CERTIFICATIONS: N/100
<reasoning listing which certifications match or are missing relative to the job description>

OVERALL: N/100
SCORE: N/100

Scoring rules:
- 100 is reserved for a genuinely perfect match across all three dimensions.
- Missing required items must clearly reduce the score.
- Consider the relative seniority the job description asks for.
- Overall = 40% projects + 40% experience + 20% certifications; keep it consistent.
""".strip()


def parse_extraction(content):
    content = content.strip()
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        pass
    match = re.search(r"```(?:json)?\s*(.*?)```", content, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            pass
    match = re.search(r"\{.*\}", content, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass
    sys.exit("Stage 1 extraction did not return parseable JSON.")


def print_breakdown(parsed):
    print("Extracted resume summary:")
    print(f"  Candidate:       {parsed.get('candidate') or '(not found)'}")
    print(f"  Certifications:  {', '.join(parsed.get('certifications') or []) or 'none'}")
    print(f"  Experience:      {len(parsed.get('experience') or [])} entries")
    print(f"  Projects:        {len(parsed.get('projects') or [])} entries")
    skills = parsed.get("skills") or []
    print(f"  Skills:          {', '.join(skills[:15]) if skills else 'none'}")
    print("-" * 60)


def main():
    parser = argparse.ArgumentParser(description="Grade a resume against a job description using Ollama.")
    parser.add_argument("resume", help="Path to the resume file (docx, pdf, txt, md)")
    parser.add_argument("--jd", required=True, help="Path to the job description file")
    parser.add_argument("--model", default="gpt-oss:20b-cloud", help="Ollama model to use")
    parser.add_argument("--weights", default="40/40/20", help="Projects/Experience/Certifications weights (default 40/40/20)")
    args = parser.parse_args()

    if not os.path.isfile(args.resume):
        sys.exit(f"Resume file not found: {args.resume}")
    if not os.path.isfile(args.jd):
        sys.exit(f"Job description file not found: {args.jd}")

    with open(args.jd, encoding="utf-8", errors="replace") as f:
        jd_text = f.read().strip()
    if not jd_text:
        sys.exit("Job description file is empty.")

    resume_text = resume_to_text(args.resume).strip()
    if not resume_text:
        sys.exit("Could not extract any text from the resume.")

    print(f"Model: {args.model}")
    print(f"Job description: {args.jd} ({len(jd_text)} chars)")
    print(f"Resume: {args.resume} ({len(resume_text)} chars of extracted text)")
    print("-" * 60)

    try:
        extract_prompt = EXTRACT_PROMPT.format(resume_text=resume_text)
        extraction = call_model(args.model, extract_prompt, json_format=True)
        parsed = parse_extraction(extraction)

        grade_prompt = GRADE_PROMPT.format(jd_text=jd_text, parsed_json=json.dumps(parsed))
        grade = call_model(args.model, grade_prompt)
    except requests.RequestException as e:
        sys.exit(f"Failed to reach Ollama at {OLLAMA_URL}: {e}")

    print_breakdown(parsed)
    print(grade)
    print("-" * 60)

    match = re.search(r"SCORE:\s*(\d+(?:\.\d+)?)\s*/?\s*100", grade)
    if match:
        print(f"Score: {float(match.group(1)):.0f}/100")
    else:
        match = re.search(r"OVERALL:\s*(\d+(?:\.\d+)?)\s*/?\s*100", grade)
        if match:
            print(f"Score (parsed from OVERALL): {float(match.group(1)):.0f}/100")
        else:
            print("Score: not found in model output")


if __name__ == "__main__":
    main()
