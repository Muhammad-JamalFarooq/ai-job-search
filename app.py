"""
ResearchMatch AI - Rozee.pk job finder (Streamlit)

Reads a CV, pulls search keywords with Groq, searches Rozee.pk, then scores
each job post against the CV.
"""

import io
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional
from urllib.parse import quote, urljoin, urlparse

import fitz  # PyMuPDF
import requests
import streamlit as st
from bs4 import BeautifulSoup
from docx import Document
from groq import Groq

MODEL = "openai/gpt-oss-120b"
ROZEE_BASE = "https://www.rozee.pk"
ROZEE_SEARCH = ROZEE_BASE + "/job/jsearch/q/{}"
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}
# Job pages look like /company-job-title-city-jobs-1234567 (optionally under /EN/)
JOB_PATH_RE = re.compile(r"^/(?:EN/)?([a-z0-9\-]+-jobs-(\d+))/?$", re.IGNORECASE)
NOISE_MARKERS = ("Similar Job Titles", "Try Rozee Premium", "What is your Competitive Advantage")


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

def get_api_key(sidebar_key: str = "") -> Optional[str]:
    if sidebar_key.strip():
        return sidebar_key.strip()
    try:
        key = st.secrets.get("GROQ_API_KEY", "")
        if key:
            return str(key).strip()
    except Exception:
        pass
    return os.getenv("GROQ_API_KEY", "").strip() or None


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
        "Read this CV and work out which job titles and skills to search for on Rozee.pk, "
        "a Pakistani job portal. Base everything on the candidate's real experience.\n"
        "Return ONLY valid JSON:\n"
        "{\n"
        '  "keywords": ["keyword1", "keyword2"],\n'
        '  "search_queries": ["job title query 1", "job title query 2"]\n'
        "}\n"
        "Rules: up to 8 keywords (skills/topics from the CV) and 4 search_queries. "
        "Each query is a realistic job title or skill of 2-3 words, such as "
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
        return {"match_score": 0, "report": "Could not read the details of this job page."}

    prompt = f"""
Evaluate how well the applicant's CV matches this Rozee.pk job post.
Use ONLY facts stated in the CV and job text. Write "Not stated" for anything missing.

APPLICANT CV:
{cv_text[:10000]}

JOB TITLE: {post['title']}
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
  "how_to_apply": "How to apply as stated in the post (Rozee apply button, email, documents)"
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


# -------------------------------------------------------------- Rozee access

FETCH_LOG: Dict[str, str] = {}


def _fetch_requests(url: str) -> str:
    try:
        r = requests.get(url, headers=HEADERS, timeout=25)
        FETCH_LOG[url] = f"HTTP {r.status_code}, {len(r.text):,} chars"
        return r.text if r.status_code == 200 else ""
    except requests.RequestException as exc:
        FETCH_LOG[url] = f"request failed: {type(exc).__name__}"
        return ""


def _fetch_browser(urls: List[str]) -> Dict[str, str]:
    """Optional fallback: headless Chromium via Playwright (needs `playwright install chromium`)."""
    from playwright.sync_api import sync_playwright

    pages: Dict[str, str] = {}
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, args=["--no-sandbox"])
        context = browser.new_context(user_agent=HEADERS["User-Agent"])
        page = context.new_page()
        for url in urls:
            try:
                page.goto(url, wait_until="networkidle", timeout=35000)
                page.wait_for_timeout(1500)
                for _ in range(3):  # trigger lazy-loaded listings
                    page.mouse.wheel(0, 2500)
                    page.wait_for_timeout(600)
                pages[url] = page.content()
                FETCH_LOG[url] = f"browser, {len(pages[url]):,} chars"
            except Exception as exc:
                pages[url] = ""
                FETCH_LOG[url] = f"browser failed: {type(exc).__name__}"
        browser.close()
    return pages


def fetch_pages(urls: List[str], use_browser: bool) -> Dict[str, str]:
    if not urls:
        return {}
    if use_browser:
        # separate thread so Playwright's sync API does not clash with Streamlit's event loop
        with ThreadPoolExecutor(max_workers=1) as ex:
            return ex.submit(_fetch_browser, urls).result()
    with ThreadPoolExecutor(max_workers=4) as ex:
        return dict(zip(urls, ex.map(_fetch_requests, urls)))


def parse_job_links(html: str) -> List[Dict[str, str]]:
    soup = BeautifulSoup(html, "html.parser")
    found: Dict[str, Dict[str, str]] = {}
    for a in soup.find_all("a", href=True):
        full = urljoin(ROZEE_BASE, a["href"].strip())
        parsed = urlparse(full)
        if parsed.netloc.replace("www.", "") != "rozee.pk":
            continue
        m = JOB_PATH_RE.match(parsed.path)
        if not m:
            continue
        slug, job_id = m.group(1), m.group(2)
        title = " ".join(a.get_text(" ").split())
        if len(title) < 5:
            title = re.sub(r"-jobs-\d+$", "", slug).replace("-", " ").title()
        if job_id not in found:
            found[job_id] = {"id": job_id, "title": title, "url": f"{ROZEE_BASE}/{slug}"}
    if not found:
        # links may sit in scripts or data attributes instead of <a> tags
        for m in re.finditer(r"/(?:EN/)?([a-z0-9\-]+-jobs-(\d+))", html, re.IGNORECASE):
            slug, job_id = m.group(1), m.group(2)
            if job_id not in found and not slug.startswith("jobs-"):
                title = re.sub(r"-jobs-\d+$", "", slug).replace("-", " ").title()
                found[job_id] = {"id": job_id, "title": title, "url": f"{ROZEE_BASE}/{slug}"}
    return list(found.values())


def parse_job_page(html: str) -> Dict[str, str]:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "header", "footer", "nav", "form"]):
        tag.decompose()
    h1 = soup.find("h1")
    title = " ".join(h1.get_text(" ").split()) if h1 else ""
    text = "\n".join(l.strip() for l in soup.get_text("\n").splitlines() if l.strip())
    for marker in NOISE_MARKERS:
        idx = text.find(marker)
        if idx > 500:
            text = text[:idx]
    return {"title": title, "text": text}


def collect_posts(queries: List[str], per_query: int, use_browser: bool, status) -> List[Dict[str, str]]:
    search_urls = [ROZEE_SEARCH.format(quote(q)) for q in queries]
    status.write(f"Searching Rozee.pk for {len(queries)} queries...")
    search_html = fetch_pages(search_urls, use_browser)

    # Rozee fills its job list with JavaScript, so plain requests usually find no links.
    # If that happens and Playwright is installed, switch to the headless browser.
    if not use_browser and not any(parse_job_links(h) for h in search_html.values()):
        try:
            import playwright  # noqa: F401
            status.write("No job links in the plain HTML (listings load with JavaScript). Switching to headless browser...")
            use_browser = True
            search_html = fetch_pages(search_urls, True)
        except ImportError:
            status.write(
                "No job links in the plain HTML. Rozee loads listings with JavaScript, so a browser is needed: "
                "run `pip install playwright` and `playwright install chromium`, then try again."
            )

    posts: List[Dict[str, str]] = []
    seen = set()
    for q, url in zip(queries, search_urls):
        html = search_html.get(url, "")
        links = parse_job_links(html)
        status.write(f"  '{q}': {FETCH_LOG.get(url, 'no response')}, {len(links)} job links found")
        if not links and html:
            snippet = " ".join(BeautifulSoup(html, "html.parser").get_text(" ").split())[:300]
            status.write(f"  Page text starts with: {snippet}")
        added = 0
        for item in links:
            if item["id"] in seen:
                continue
            seen.add(item["id"])
            posts.append({"query": q, **item, "text": ""})
            added += 1
            if added >= per_query:
                break
        status.write(f"  '{q}': {added} posts")

    if not posts:
        return []

    status.write(f"Reading {len(posts)} job pages...")
    detail_html = fetch_pages([p["url"] for p in posts], use_browser)
    for post in posts:
        parsed = parse_job_page(detail_html.get(post["url"], ""))
        post["text"] = parsed["text"]
        if parsed["title"] and len(parsed["title"]) > 4:
            post["title"] = parsed["title"]
    return posts


# ------------------------------------------------------------------------ UI

def main() -> None:
    st.set_page_config(page_title="ResearchMatch AI - Rozee.pk", page_icon="🔎", layout="wide")
    st.title("ResearchMatch AI: Rozee.pk job matcher")
    st.caption("Upload your CV. The app searches Rozee.pk and ranks the posts by how well they fit.")

    with st.sidebar:
        st.header("Settings")
        sidebar_key = st.text_input("Groq API key", type="password", help="Leave empty if it is set in Streamlit secrets.")
        per_query = st.slider("Posts per search query", 1, 8, 3)
        use_browser = st.checkbox(
            "Use headless browser (slower)",
            value=False,
            help="Turn on only if the normal search returns no jobs. Needs Playwright and Chromium installed.",
        )

    uploaded = st.file_uploader("CV (PDF or DOCX)", type=["pdf", "docx"])
    run = st.button("Find matching jobs", type="primary", disabled=uploaded is None)

    if run and uploaded:
        api_key = get_api_key(sidebar_key)
        if not api_key:
            st.error("No Groq API key found. Add it in the sidebar or in Streamlit secrets as GROQ_API_KEY.")
            st.stop()

        try:
            cv_text = read_cv(uploaded)
        except Exception as exc:
            st.error(str(exc))
            st.stop()

        with st.status("Working...", expanded=True) as status:
            status.write(f"CV loaded ({len(cv_text):,} characters). Extracting keywords...")
            try:
                kw = extract_cv_keywords(cv_text, api_key)
            except Exception as exc:
                st.error(f"Keyword extraction failed: {exc}")
                st.stop()
            status.write("Keywords: " + ", ".join(kw["keywords"]))
            status.write("Queries: " + ", ".join(kw["search_queries"]))

            if not kw["search_queries"]:
                st.error("No search queries could be built from this CV.")
                st.stop()

            try:
                posts = collect_posts(kw["search_queries"], per_query, use_browser, status)
            except Exception as exc:
                st.error(f"Could not fetch Rozee.pk: {exc}")
                st.stop()

            if not posts:
                status.update(label="No posts found", state="error")
                st.warning(
                    "No job links came back from Rozee.pk. The site may be blocking the request "
                    "or loading results with JavaScript. Try the headless browser option in the sidebar."
                )
                st.stop()

            scored = []
            bar = st.progress(0.0, text="Scoring posts against your CV...")
            for i, post in enumerate(posts, start=1):
                try:
                    result = score_post(cv_text, post, api_key)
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
            with st.expander(f"[{idx}] {item['title']}  |  {item['match_score']}/100", expanded=idx <= 3):
                st.markdown(f"[Open on Rozee.pk]({item['url']})  \nFound with query: *{item['query']}*")
                st.markdown(item["report"])


main()
