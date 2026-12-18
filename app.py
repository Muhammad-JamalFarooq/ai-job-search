"""
ResearchMatch AI - CV to job matcher (Streamlit)

Reads a CV, pulls job-title search queries with Groq, searches job APIs
(Remotive and RemoteOK need no key; Jooble covers Pakistan and needs a free key),
then scores every post against the CV.
"""

import io
import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import fitz  # PyMuPDF
import requests
import streamlit as st
from bs4 import BeautifulSoup
from docx import Document
from groq import Groq

MODEL = "openai/gpt-oss-120b"
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json",
}


# ---------------------------------------------------------------- CV reading

def extract_pdf(data: bytes) -> str:
    parts = []
    with fitz.open(stream=data, filetype="pdf") as pdf:
        for page in pdf:
            parts.append(page.get_text("text"))
    return "\n".join(parts).strip()


def extract_docx(data: bytes) -> str:
    doc = Document(io.BytesIO(data))
    parts = [p.text for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            parts.append(" | ".join(cell.text.strip() for cell in row.cells))
    return "\n".join(parts).strip()


def read_cv(uploaded) -> str:
    data = uploaded.getvalue()
    name = uploaded.name.lower()
    if name.endswith(".pdf"):
        text = extract_pdf(data)
    elif name.endswith(".docx"):
        text = extract_docx(data)
    else:
        raise ValueError("Please upload a PDF or DOCX file.")
    if not text:
        raise ValueError("No text could be extracted from the CV (scanned PDF?).")
    return text


# ---------------------------------------------------------------------- Groq

def secret_or_env(name: str, typed: str = "") -> Optional[str]:
    if typed.strip():
        return typed.strip()
    try:
        value = st.secrets.get(name, "")
        if value:
            return str(value).strip()
    except Exception:
        pass
    return os.getenv(name, "").strip() or None


def ask_groq(prompt: str, system_prompt: str, api_key: str, json_mode: bool = False) -> str:
    client = Groq(api_key=api_key)
    kwargs: Dict[str, Any] = {
        "model": MODEL,
        "temperature": 0.1,
        "max_tokens": 2500,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
    }
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    response = client.chat.completions.create(**kwargs)
    return response.choices[0].message.content or ""


def extract_cv_keywords(cv_text: str, api_key: str) -> Dict[str, List[str]]:
    prompt = (
        "Read this CV and work out which job titles to search for on job boards. "
        "Base everything on the candidate's real experience.\n"
        "Return ONLY valid JSON:\n"
        "{\n"
        '  "keywords": ["keyword1", "keyword2"],\n'
        '  "search_queries": ["job title 1", "job title 2"]\n'
        "}\n"
        "Rules: up to 8 keywords (skills/topics from the CV) and 4 search_queries. "
        "Each query is a realistic job title of 2-3 words, such as "
        '"machine learning engineer" or "data scientist".\n\n'
        f"CV:\n{cv_text[:16000]}"
    )
    raw = ask_groq(
        prompt,
        "Extract concise job search keywords from CVs without inventing anything.",
        api_key,
        json_mode=True,
    )
    data = json.loads(raw)
    return {
        "keywords": [str(x).strip() for x in data.get("keywords", []) if str(x).strip()][:8],
        "search_queries": [str(x).strip() for x in data.get("search_queries", []) if str(x).strip()][:4],
    }


def score_post(cv_text: str, post: Dict[str, str], api_key: str) -> Dict[str, Any]:
    if not post.get("text"):
        return {"match_score": 0, "report": "No job details were available for this post."}

    prompt = f"""
Evaluate how well the applicant's CV matches this job post.
Use ONLY facts stated in the CV and job text. Write "Not stated" for anything missing.

APPLICANT CV:
{cv_text[:10000]}

JOB TITLE: {post['title']}
SOURCE: {post['source']}
URL: {post['url']}
JOB TEXT:
{post['text'][:14000]}

Return ONLY valid JSON with these exact keys:
{{
  "match_score": 0,
  "verdict": "Strong Match - Apply | Moderate Match - Check Gaps | Low Match",
  "company_location": "...",
  "salary": "...",
  "experience_required": "...",
  "deadline": "...",
  "summary": "2-3 sentences on the role and main responsibilities",
  "requirements": "Key degree, technical skills and experience requirements",
  "matched_skills": "Specific skills/experience from the CV that match",
  "gaps": "Missing requirements or risks",
  "how_to_apply": "How to apply as stated in the post"
}}
"""
    raw = ask_groq(
        prompt,
        "You score CV-to-vacancy fit and summarise vacancies accurately without inventing facts.",
        api_key,
        json_mode=True,
    )
    data = json.loads(raw)
    try:
        score = int(data.get("match_score", 0))
    except (TypeError, ValueError):
        score = 0
    g = lambda k: data.get(k, "Not stated")
    report = (
        f"- **Verdict:** {g('verdict')}\n"
        f"- **Company / Location:** {g('company_location')}\n"
        f"- **Salary:** {g('salary')}\n"
        f"- **Experience required:** {g('experience_required')}\n"
        f"- **Deadline:** {g('deadline')}\n"
        f"- **Summary:** {g('summary')}\n"
        f"- **Requirements:** {g('requirements')}\n"
        f"- **Matched CV evidence:** {g('matched_skills')}\n"
        f"- **Gaps / risks:** {g('gaps')}\n"
        f"- **How to apply:** {g('how_to_apply')}"
    )
    return {"match_score": score, "report": report}


# ---------------------------------------------------------------- Job sources

def html_to_text(html: str) -> str:
    soup = BeautifulSoup(html or "", "html.parser")
    return "\n".join(l.strip() for l in soup.get_text("\n").splitlines() if l.strip())


def make_post(source: str, query: str, title: str, url: str, company: str = "",
              location: str = "", salary: str = "", date: str = "", body: str = "") -> Dict[str, str]:
    header = [
        f"Source: {source}",
        f"Company: {company or 'Not stated'}",
        f"Location: {location or 'Not stated'}",
        f"Salary: {salary or 'Not stated'}",
        f"Posted: {date or 'Not stated'}",
    ]
    return {
        "source": source,
        "query": query,
        "title": (title or "Untitled").strip(),
        "url": url,
        "text": "\n".join(header) + "\n\n" + body,
    }


def search_remotive(query: str, limit: int, log: List[str]) -> List[Dict[str, str]]:
    try:
        r = requests.get(
            "https://remotive.com/api/remote-jobs",
            params={"search": query, "limit": limit},
            headers=HEADERS,
            timeout=25,
        )
        log.append(f"Remotive '{query}': HTTP {r.status_code}")
        if r.status_code != 200:
            return []
        jobs = r.json().get("jobs", [])
    except (requests.RequestException, ValueError) as exc:
        log.append(f"Remotive '{query}': failed ({type(exc).__name__})")
        return []
    posts = []
    for j in jobs[:limit]:
        posts.append(make_post(
            "Remotive", query, j.get("title", ""), j.get("url", ""),
            company=j.get("company_name", ""),
            location=j.get("candidate_required_location", ""),
            salary=j.get("salary", ""),
            date=str(j.get("publication_date", ""))[:10],
            body=html_to_text(j.get("description", "")),
        ))
    return posts


@st.cache_data(ttl=1800, show_spinner=False)
def load_remoteok() -> Tuple[str, List[Dict[str, Any]]]:
    try:
        r = requests.get("https://remoteok.com/api", headers=HEADERS, timeout=30)
        if r.status_code != 200:
            return f"HTTP {r.status_code}", []
        data = r.json()
        return "HTTP 200", [d for d in data if isinstance(d, dict) and d.get("position")]
    except (requests.RequestException, ValueError) as exc:
        return f"failed ({type(exc).__name__})", []


def search_remoteok(query: str, limit: int, log: List[str]) -> List[Dict[str, str]]:
    status, jobs = load_remoteok()
    log.append(f"RemoteOK '{query}': {status}, {len(jobs)} jobs in feed")
    tokens = [t for t in re.findall(r"[a-z0-9+#.]+", query.lower()) if len(t) > 1]
    if not tokens:
        return []
    scored = []
    for j in jobs:
        hay = (str(j.get("position", "")) + " " + " ".join(j.get("tags", []) or [])).lower()
        hit = sum(1 for t in tokens if t in hay)
        if hit / len(tokens) >= 0.6:
            scored.append((hit, j))
    scored.sort(key=lambda x: x[0], reverse=True)
    posts = []
    for _, j in scored[:limit]:
        lo, hi = j.get("salary_min"), j.get("salary_max")
        salary = f"{lo}-{hi} USD" if lo and hi else ""
        posts.append(make_post(
            "RemoteOK", query, j.get("position", ""), j.get("url", ""),
            company=j.get("company", ""),
            location=j.get("location", "") or "Remote",
            salary=salary,
            date=str(j.get("date", ""))[:10],
            body=html_to_text(j.get("description", "")),
        ))
    return posts


def search_jooble(query: str, limit: int, location: str, key: str, log: List[str]) -> List[Dict[str, str]]:
    try:
        r = requests.post(
            f"https://jooble.org/api/{key}",
            json={"keywords": query, "location": location, "page": 1, "ResultOnPage": limit},
            timeout=25,
        )
        log.append(f"Jooble '{query}' in {location}: HTTP {r.status_code}")
        if r.status_code != 200:
            return []
        jobs = r.json().get("jobs", [])
    except (requests.RequestException, ValueError) as exc:
        log.append(f"Jooble '{query}': failed ({type(exc).__name__})")
        return []
    posts = []
    for j in jobs[:limit]:
        posts.append(make_post(
            "Jooble", query, j.get("title", ""), j.get("link", ""),
            company=j.get("company", ""),
            location=j.get("location", ""),
            salary=j.get("salary", ""),
            date=str(j.get("updated", ""))[:10],
            body=html_to_text(j.get("snippet", "")),
        ))
    return posts


def collect_posts(queries: List[str], per_query: int, use_remotive: bool, use_remoteok: bool,
                  jooble_key: Optional[str], jooble_location: str, status) -> List[Dict[str, str]]:
    log: List[str] = []
    posts: List[Dict[str, str]] = []
    seen = set()
    for q in queries:
        batch: List[Dict[str, str]] = []
        if jooble_key:
            batch += search_jooble(q, per_query, jooble_location, jooble_key, log)
        if use_remotive:
            batch += search_remotive(q, per_query, log)
        if use_remoteok:
            batch += search_remoteok(q, per_query, log)
        for p in batch:
            if p["url"] and p["url"] not in seen:
                seen.add(p["url"])
                posts.append(p)
    for line in log:
        status.write(line)
    return posts


# ------------------------------------------------------------------------ UI

def main() -> None:
    st.set_page_config(page_title="ResearchMatch AI", page_icon="🔎", layout="wide")
    st.title("ResearchMatch AI: CV job matcher")
    st.caption("Upload your CV. The app searches job boards and ranks the posts by how well they fit.")

    with st.sidebar:
        st.header("Settings")
        groq_typed = st.text_input("Groq API key", type="password", help="Leave empty if set in Streamlit secrets.")
        st.subheader("Job sources")
        use_remotive = st.checkbox("Remotive (remote jobs, no key)", value=True)
        use_remoteok = st.checkbox("RemoteOK (remote jobs, no key)", value=True)
        jooble_typed = st.text_input("Jooble API key (optional)", type="password",
                                     help="Free key from jooble.org/api/about. Adds jobs located in the country below.")
        jooble_location = st.text_input("Jooble location", value="Pakistan")
        per_query = st.slider("Posts per query per source", 1, 8, 3)

    uploaded = st.file_uploader("CV (PDF or DOCX)", type=["pdf", "docx"])
    run = st.button("Find matching jobs", type="primary", disabled=uploaded is None)

    if run and uploaded:
        groq_key = secret_or_env("GROQ_API_KEY", groq_typed)
        jooble_key = secret_or_env("JOOBLE_API_KEY", jooble_typed)
        if not groq_key:
            st.error("No Groq API key found. Add it in the sidebar or in Streamlit secrets as GROQ_API_KEY.")
            st.stop()
        if not (use_remotive or use_remoteok or jooble_key):
            st.error("Select at least one job source.")
            st.stop()

        try:
            cv_text = read_cv(uploaded)
        except Exception as exc:
            st.error(str(exc))
            st.stop()

        with st.status("Working...", expanded=True) as status:
            status.write(f"CV loaded ({len(cv_text):,} characters). Extracting keywords...")
            try:
                kw = extract_cv_keywords(cv_text, groq_key)
            except Exception as exc:
                st.error(f"Keyword extraction failed: {exc}")
                st.stop()
            status.write("Keywords: " + ", ".join(kw["keywords"]))
            status.write("Queries: " + ", ".join(kw["search_queries"]))
            if not kw["search_queries"]:
                st.error("No search queries could be built from this CV.")
                st.stop()

            posts = collect_posts(kw["search_queries"], per_query, use_remotive, use_remoteok,
                                  jooble_key, jooble_location, status)
            if not posts:
                status.update(label="No posts found", state="error")
                st.warning("No posts came back. The lines above show the response from each source.")
                st.stop()

            status.write(f"Scoring {len(posts)} posts against your CV...")
            scored = []
            bar = st.progress(0.0)
            for i, post in enumerate(posts, start=1):
                try:
                    result = score_post(cv_text, post, groq_key)
                except Exception as exc:
                    result = {"match_score": 0, "report": f"Scoring failed: {exc}"}
                scored.append({**post, **result})
                bar.progress(i / len(posts), text=f"Scored {i} of {len(posts)}")
            bar.empty()
            status.update(label="Done", state="complete", expanded=False)

        scored.sort(key=lambda x: x["match_score"], reverse=True)
        st.session_state["results"] = scored
        st.session_state["keywords"] = kw

    if "results" in st.session_state:
        kw = st.session_state["keywords"]
        results = st.session_state["results"]
        st.subheader(f"{len(results)} posts, highest match first")
        st.caption("Keywords used: " + ", ".join(kw["keywords"]))
        for idx, item in enumerate(results, start=1):
            with st.expander(f"[{idx}] {item['title']}  |  {item['match_score']}/100  |  {item['source']}",
                             expanded=idx <= 3):
                st.markdown(f"[Open job post]({item['url']})  \nFound with query: *{item['query']}*")
                st.markdown(item["report"])


main()
