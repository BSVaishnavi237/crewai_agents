y"""
CrewAI assignment backend: FastAPI server exposing the 10 CrewAI projects.

Every route is POST /agentN, takes {"input": "<text>"} and returns {"output": "<text>"}.
Input formats for the multi-field projects (2, 4, 6, 7, 9) are documented in README.md.

Environment variables:
    GEMINI_API_KEY (or GOOGLE_API_KEY)  required
    GEMINI_MODEL                        optional, default "gemini-3.5-flash-lite"
    MAX_CONCURRENT_RUNS                 optional, default 3
"""

import os
import re
import json
import shutil
import asyncio
import tempfile
from io import StringIO
from datetime import datetime

# Keep CrewAI from writing to read-only home dirs and from phoning home.
os.environ.setdefault("CREWAI_STORAGE_DIR", os.path.join(tempfile.gettempdir(), "crewai_storage"))
os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")

import pandas as pd
from ddgs import DDGS
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from crewai import Agent, Task, Crew, Process, LLM
from crewai.tools import tool
from crewai.flow.flow import Flow, start, listen, router, or_, and_
from crewai_tools import ScrapeWebsiteTool, FileWriterTool, FileReadTool

MODEL_NAME = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
SEM = asyncio.Semaphore(int(os.environ.get("MAX_CONCURRENT_RUNS", "3")))


# ============================================================
# SHARED HELPERS
# ============================================================

class InputError(ValueError):
    """Bad or missing request input (returned as HTTP 422)."""


def make_llm(temperature=None, **kwargs):
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY environment variable is not set on the server.")
    os.environ["GEMINI_API_KEY"] = key
    params = {"model": f"gemini/{MODEL_NAME}", "api_key": key}
    if temperature is not None:
        params["temperature"] = temperature
    params.update(kwargs)
    return LLM(**params)


def raw(result):
    return str(getattr(result, "raw", result))


def parse_labeled(text, keys):
    """Parse 'Key: value' blocks (values may span lines). Returns {lowercase_key: value}."""
    keys = sorted(keys, key=len, reverse=True)
    pattern = r"(?im)^[ \t]*(" + "|".join(re.escape(k) for k in keys) + r")[ \t]*:[ \t]*"
    matches = list(re.finditer(pattern, text))
    out = {}
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        out[m.group(1).lower()] = text[m.end():end].strip()
    return out


@tool("DuckDuckGo Search")
def duckduckgo_search(query: str) -> str:
    """Search the web using DuckDuckGo and return relevant results.

    Args:
        query: The subject or question to research.
    """
    try:
        results = DDGS().text(query, max_results=5)
        if not results:
            return "No search results were returned. Use available knowledge cautiously."
        return "\n\n".join(
            f"Title: {r.get('title', 'N/A')}\nURL: {r.get('href', 'N/A')}\nSnippet: {r.get('body', 'N/A')}"
            for r in results
        )
    except Exception as exc:
        return f"Search failed: {type(exc).__name__}: {exc}"


@tool("DuckDuckGo News Search")
def search_company_news(query: str) -> str:
    """Search the web for recent company news and return available results."""
    try:
        results = list(DDGS().text(query, max_results=5))
        if not results:
            return "No search results returned for: " + query
        return "\n\n".join(
            f"Title: {r.get('title', 'Not available')}\n"
            f"URL: {r.get('href', 'Not available')}\n"
            f"Summary: {r.get('body', 'Not available')}"
            for r in results
        )
    except Exception as e:
        return f"Search failed for {query}: {str(e)}"


# ============================================================
# PROJECT 1: BLOG POST CREW (sequential: Researcher -> Writer -> Editor)
# Input: blog topic
# ============================================================

async def project1(topic: str) -> str:
    tmp = tempfile.mkdtemp(prefix="p1_")
    try:
        llm = make_llm(0.3, max_retries=5)
        file_writer = FileWriterTool()

        researcher = Agent(
            role="Blog Researcher",
            goal=("Research the given topic using DuckDuckGo, identify useful "
                  "facts and explanations, and provide reliable source URLs."),
            backstory=("You are a careful research assistant who gathers relevant "
                       "information before an article is written. You distinguish "
                       "supported facts from assumptions and never invent sources."),
            tools=[duckduckgo_search], llm=llm, verbose=False, allow_delegation=False,
        )
        writer = Agent(
            role="Blog Writer",
            goal=("Write an engaging, well-structured blog post of approximately "
                  "600 words using the research supplied by the researcher."),
            backstory=("You are a professional blog writer who explains technical "
                       "and everyday topics in clear, accessible language. You create "
                       "useful headings, examples, introductions and conclusions."),
            llm=llm, verbose=False, allow_delegation=False,
        )
        editor = Agent(
            role="Blog Editor and File Publisher",
            goal=("Edit the draft for clarity, tone, structure and factual "
                  "consistency, and save the final article as blog_post.md."),
            backstory=("You are a meticulous editor. You remove repetition, correct "
                       "awkward wording, preserve supported facts and produce a "
                       "polished final article in Markdown format."),
            tools=[file_writer], llm=llm, verbose=False, allow_delegation=False,
        )

        research_task = Task(
            description=(
                f"Research the blog topic: {topic}.\n\n"
                "Use the DuckDuckGo Search tool to investigate the topic. "
                "Find relevant facts, practical examples, benefits, limitations "
                "and recent developments where available. Include the URLs "
                "returned by search. Clearly identify information that could "
                "not be verified. Do not write the complete blog post yet."
            ),
            expected_output=("Research notes containing key findings, factual details, "
                             "examples and source URLs, organized under clear headings."),
            agent=researcher,
        )
        draft_task = Task(
            description=(
                f"Write an approximately 600-word blog post about {topic}, "
                "using the research from the preceding task.\n\n"
                "Requirements:\n"
                "1. Create an interesting title.\n"
                "2. Write a clear introduction.\n"
                "3. Use descriptive Markdown headings.\n"
                "4. Explain the main ideas with examples.\n"
                "5. Include benefits and limitations where relevant.\n"
                "6. End with a useful conclusion.\n"
                "7. Include relevant source URLs supplied by the researcher.\n"
                "8. Do not invent statistics, quotations or citations.\n"
                "Return the complete article in Markdown."
            ),
            expected_output="A complete blog draft of approximately 600 words in Markdown, based on the research task.",
            agent=writer, context=[research_task],
        )
        edit_task = Task(
            description=(
                f"Edit the draft about {topic} into a publication-ready blog.\n\n"
                "Check grammar, readability, headings, repetition, tone and "
                "consistency with the supplied research. Preserve useful source "
                "URLs. Do not introduce unsupported facts. Keep the article "
                "close to 600 words.\n\n"
                "IMPORTANT: Use your FileWriterTool to save the final article "
                f"as blog_post.md in the directory '{tmp}' (set overwrite to true). "
                "Supply the complete edited Markdown content to the tool. Do not save "
                "only a summary. Return the complete final article as well."
            ),
            expected_output="The polished blog article in Markdown, saved as blog_post.md using FileWriterTool.",
            agent=editor, context=[research_task, draft_task],
        )

        crew = Crew(agents=[researcher, writer, editor],
                    tasks=[research_task, draft_task, edit_task],
                    process=Process.sequential, verbose=False)
        result = await crew.kickoff_async()

        final_blog = str(edit_task.output.raw) if edit_task.output else str(result)
        if not final_blog.strip():
            final_blog = str(result)
        return final_blog
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ============================================================
# PROJECT 2: COMPETITOR ANALYSIS CREW (hierarchical)
# Input: up to three website URLs separated by commas/spaces/newlines.
#        Missing slots are filled with amazon.in / flipkart.com / meesho.com.
# ============================================================

DEFAULT_SITES = ["https://www.amazon.in", "https://www.flipkart.com", "https://www.meesho.com"]


def _host(u: str) -> str:
    return re.sub(r"^https?://(www\.)?", "", u, flags=re.I).rstrip("/").lower()


def parse_sites(text: str):
    sites = []
    for u in re.split(r"[\s,]+", text or ""):
        u = u.strip()
        if not u:
            continue
        if not re.match(r"^https?://", u, re.I):
            u = "https://" + u
        if _host(u) not in [_host(x) for x in sites]:
            sites.append(u)
    for d in DEFAULT_SITES:
        if len(sites) >= 3:
            break
        if _host(d) not in [_host(x) for x in sites]:
            sites.append(d)
    return sites[:3]


async def project2(text: str) -> str:
    tmp = tempfile.mkdtemp(prefix="p2_")
    try:
        llm = make_llm(0.2)
        website1, website2, website3 = parse_sites(text)
        websites = [website1, website2, website3]

        scrape_tools = []
        for url in websites:
            try:
                scrape_tools.append(ScrapeWebsiteTool(website_url=url))
            except Exception as e:
                print(f"Could not initialize scraper for {url}: {e}")

        file_writer = FileWriterTool()

        site_scraper = Agent(
            role="Website Research Specialist",
            goal="Collect and summarize relevant information from all three competitor websites.",
            backstory=("You inspect website content and identify products, services, "
                       "business models, features, customer segments, and value "
                       "propositions. You distinguish observed facts from assumptions."),
            tools=scrape_tools, llm=llm, verbose=False, allow_delegation=False,
        )
        pricing_analyst = Agent(
            role="Pricing and Product Analyst",
            goal="Compare products, pricing information, offers, and value propositions across the three competitors.",
            backstory=("You are a careful market analyst. You compare available "
                       "evidence and never invent prices or claim that products "
                       "are cheaper without comparable evidence."),
            tools=scrape_tools, llm=llm, verbose=False, allow_delegation=False,
        )
        news_analyst = Agent(
            role="Company News Research Analyst",
            goal="Find relevant company news and industry developments for all three competitors.",
            backstory=("You research company announcements and business developments. "
                       "You provide source URLs and dates when available, and "
                       "clearly report when information cannot be verified."),
            tools=[search_company_news], llm=llm, verbose=False, allow_delegation=False,
        )
        strategist = Agent(
            role="Competitive Strategy Specialist",
            goal="Produce a detailed competitor analysis with individual SWOT analyses and practical strategic recommendations.",
            backstory=("You turn research into structured business insights. "
                       "You compare competitors fairly, use evidence from the "
                       "research tasks, and identify information gaps."),
            tools=[file_writer], llm=llm, verbose=False, allow_delegation=False,
        )

        scrape_task = Task(
            description=f"""
    Research these three competitor websites:

    1. {website1}
    2. {website2}
    3. {website3}

    For EACH website, report:
    - Company name and business overview
    - Main products and services
    - Target customers
    - Important website features
    - Value proposition
    - Observable strengths and weaknesses
    - Evidence and source URLs

    Use the website scraping tools to gather information.
    Do not invent facts. Explain when a website blocks scraping
    or when information is unavailable.
    """,
            expected_output=("A separate, detailed research profile for each of the "
                             "three competitors, with observed findings and source URLs."),
            agent=site_scraper,
        )
        pricing_task = Task(
            description=f"""
    Analyze the pricing and product positioning of these competitors:

    1. {website1}
    2. {website2}
    3. {website3}

    Use the website tools and the website research findings.

    Include:
    - Product categories and examples
    - Visible prices, only where actually observed
    - Discounts, offers, or subscription plans if verified
    - Pricing and value-positioning comparison
    - Important limitations of the comparison

    Compare similar products only when the evidence supports it.
    If prices cannot be accessed, state "Price not verified".
    Do not fabricate prices, discounts, or product details.
    """,
            expected_output=("A competitor-by-competitor pricing analysis, a comparison "
                             "table, evidence, and explicit missing-data notes."),
            agent=pricing_analyst, context=[scrape_task],
        )
        news_task = Task(
            description=f"""
    Research recent company news and business developments for:

    1. Company associated with {website1}
    2. Company associated with {website2}
    3. Company associated with {website3}

    Use DuckDuckGo search for each competitor separately.
    Look for business strategy, expansion, product launches,
    partnerships, financial developments, and industry changes.

    Include headlines, dates where available, short summaries,
    and source URLs. Prefer recent and relevant results.
    Never invent news. If no reliable result is found,
    clearly say that the search did not verify recent news.
    """,
            expected_output=("A separate news summary for each competitor, including "
                             "headlines, dates where available, and source URLs."),
            agent=news_analyst,
        )
        strategy_task = Task(
            description=f"""
    Create the COMPLETE final competitor analysis report in Markdown.

    Competitors:
    1. {website1}
    2. {website2}
    3. {website3}

    Use the findings from ALL previous tasks. Include these sections:

    1. Title and Research Scope
    2. Executive Summary
    3. Individual Company Profiles
    4. Products and Services Comparison
    5. Pricing and Value Comparison
    6. Marketing and Business Strategies
    7. Company News and Developments
    8. SWOT Analysis for EACH competitor
       - Strengths
       - Weaknesses
       - Opportunities
       - Threats
    9. Competitor Comparison Table
    10. Key Competitive Insights
    11. Strategic Recommendations
    12. Limitations and Missing Data
    13. References and Source URLs

    REQUIREMENTS:
    - Include actual findings from the previous tasks.
    - Write detailed sections, not just headings.
    - Include Markdown tables where appropriate.
    - Make a separate SWOT analysis for every competitor.
    - Do not invent prices, statistics, news, or company facts.
    - Mark unavailable or unverified information clearly.
    - Cite relevant source URLs next to findings.
    - Do not return only a message saying that the report was saved.

    Save the report using the File Writer tool as report.md in the
    directory '{tmp}' (set overwrite to true).
    Also return the FULL report content as your final answer.
    """,
            expected_output=("A complete, detailed Markdown competitor analysis with "
                             "all requested sections, comparison tables, three SWOT "
                             "analyses, recommendations, and references."),
            agent=strategist, context=[scrape_task, pricing_task, news_task],
        )

        competitor_crew = Crew(
            agents=[site_scraper, pricing_analyst, news_analyst, strategist],
            tasks=[scrape_task, pricing_task, news_task, strategy_task],
            process=Process.hierarchical, manager_llm=llm, verbose=False, max_iter=12,
        )
        result = await competitor_crew.kickoff_async()
        final_report = raw(result)

        # If the final synthesis is just a short completion message, fall back to task outputs.
        task_sections = []
        for t in competitor_crew.tasks:
            out = getattr(t, "output", None)
            if out is not None:
                content = getattr(out, "raw", str(out))
                if content and len(content.strip()) > 100:
                    task_sections.append(content.strip())

        if len(final_report.strip()) < 800 and task_sections:
            final_report = (
                "# Competitor Analysis Report\n\n"
                "> The final synthesis was too short. The sections below "
                "contain the available task outputs and should be reviewed.\n\n"
                + "\n\n---\n\n".join(task_sections)
            )
        return final_report
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ============================================================
# PROJECT 3: MEETING NOTES CREW (3 parallel async tasks -> formatter)
# Input: the meeting transcript text
# ============================================================

async def project3(transcript: str) -> str:
    tmp = tempfile.mkdtemp(prefix="p3_")
    try:
        llm = make_llm(0.2)
        transcript_path = os.path.join(tmp, "transcript.txt")
        with open(transcript_path, "w", encoding="utf-8") as f:
            f.write(transcript)

        file_reader = FileReadTool(file_path=transcript_path)
        file_writer = FileWriterTool()

        summarizer = Agent(
            role="Meeting Summarizer",
            goal="Create an accurate five-line summary of the meeting.",
            backstory=("You are a professional meeting secretary. "
                       "You identify the main topics, discussion points, "
                       "and outcomes without adding unsupported information."),
            tools=[file_reader], llm=llm, verbose=False, allow_delegation=False,
        )
        action_finder = Agent(
            role="Action Item Finder",
            goal="Extract all action items and their responsible owners.",
            backstory=("You carefully examine meeting transcripts to identify "
                       "tasks, responsible people, deadlines, and pending work. "
                       "You never invent owners or deadlines."),
            tools=[file_reader], llm=llm, verbose=False, allow_delegation=False,
        )
        decision_logger = Agent(
            role="Meeting Decision Logger",
            goal="Identify and record the decisions made during the meeting.",
            backstory=("You distinguish confirmed decisions from suggestions, "
                       "open questions, and unresolved discussions."),
            tools=[file_reader], llm=llm, verbose=False, allow_delegation=False,
        )
        formatter = Agent(
            role="Meeting Notes Formatter",
            goal="Combine analysis outputs into complete, readable meeting notes.",
            backstory=("You produce professional Markdown meeting minutes. "
                       "You preserve details, remove unnecessary repetition, "
                       "and clearly label missing information."),
            tools=[file_writer], llm=llm, verbose=False, allow_delegation=False,
        )

        summary_task = Task(
            description=f"""
    Analyze the meeting transcript below.

    TRANSCRIPT:
    {transcript}

    Write an accurate summary in EXACTLY five concise bullet points.
    Cover the main topics, important discussion points, and outcomes.
    Do not invent details.
    """,
            expected_output="A five-bullet meeting summary.",
            agent=summarizer, async_execution=True,
        )
        action_task = Task(
            description=f"""
    Analyze the meeting transcript below.

    TRANSCRIPT:
    {transcript}

    Extract every action item you can identify.

    Present a Markdown table with these columns:
    - Action item
    - Responsible person
    - Deadline
    - Status or notes

    Use "Not specified" when the owner or deadline is missing.
    Do not convert suggestions into confirmed assignments.
    If no action items exist, state that clearly.
    """,
            expected_output="A Markdown action-item table with tasks, owners, deadlines, and status notes.",
            agent=action_finder, async_execution=True,
        )
        decision_task = Task(
            description=f"""
    Analyze the meeting transcript below.

    TRANSCRIPT:
    {transcript}

    Extract:
    1. Confirmed decisions
    2. Important agreements
    3. Unresolved questions
    4. Items requiring follow-up

    Separate confirmed decisions from proposals that were not approved.
    If no decision is explicitly recorded, state that.
    Do not invent decisions.
    """,
            expected_output="A structured list of confirmed decisions, agreements, open questions, and follow-up items.",
            agent=decision_logger, async_execution=True,
        )
        format_task = Task(
            description=f"""
    Combine the results of the three completed analysis tasks
    into a complete meeting-notes document.

    Use the outputs provided in the task context.

    Required sections:

    # Meeting Notes
    ## 1. Meeting Overview
    ## 2. Five-Line Summary
    ## 3. Discussion Highlights
    ## 4. Action Items
    ## 5. Decisions Made
    ## 6. Open Questions
    ## 7. Follow-Up Items

    Use Markdown headings, bullet points, and tables.

    Preserve all meaningful findings from the three analyses.
    Do not invent meeting dates, attendees, owners, deadlines,
    or decisions. Use "Not specified" where appropriate.

    Save the finished document as notes.md in the directory '{tmp}'
    using the File Writer tool (set overwrite to true).

    Return the FULL Markdown document as your final task output.
    Do not return only a message saying that the file was saved.
    """,
            expected_output=("Complete Markdown meeting notes with summary, discussion "
                             "highlights, action-item table, decisions, open questions, "
                             "and follow-up items."),
            agent=formatter, context=[summary_task, action_task, decision_task],
        )

        meeting_crew = Crew(
            agents=[summarizer, action_finder, decision_logger, formatter],
            tasks=[summary_task, action_task, decision_task, format_task],
            process=Process.sequential, verbose=False,
        )
        result = await meeting_crew.kickoff_async()
        return raw(result)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ============================================================
# PROJECT 4: DATA REPORT CREW (pandas statistics + 3 CrewAI agents)
# Input: the CSV file contents as text. Empty input -> built-in demo sales data.
# ============================================================

async def project4(csv_text: str) -> str:
    if csv_text.strip():
        try:
            df = pd.read_csv(StringIO(csv_text))
        except Exception as e:
            raise InputError(f"Could not parse the input as CSV: {e}")
        if df.empty:
            raise InputError("The CSV has no data rows.")
    else:
        df = pd.DataFrame({
            "Date": pd.date_range("2026-10-01", periods=10),
            "Product": ["Laptop", "Phone", "Tablet", "Headphones", "Phone",
                        "Laptop", "Tablet", "Phone", "Headphones", "Laptop"],
            "Region": ["North", "South", "East", "West", "North",
                       "South", "East", "West", "North", "South"],
            "Units": [2, 5, 3, 4, 6, 1, 2, 7, 3, 2],
            "Sales": [90000, 75000, 45000, 12000, 90000, 45000, 30000, 105000, 9000, 90000],
        })

    # Statistics are calculated by pandas, not invented by an agent.
    numeric_summary = {}
    for column in df.select_dtypes(include="number").columns:
        series = df[column].dropna()
        numeric_summary[str(column)] = {
            "mean": float(series.mean()) if len(series) else None,
            "median": float(series.median()) if len(series) else None,
            "minimum": float(series.min()) if len(series) else None,
            "maximum": float(series.max()) if len(series) else None,
        }

    top_categories = {}
    for column in df.select_dtypes(include=["object", "category", "bool"]).columns:
        top_categories[str(column)] = {
            str(value): int(count)
            for value, count in df[column].value_counts().head(5).items()
        }

    verified_stats = {
        "row_count": int(df.shape[0]),
        "column_count": int(df.shape[1]),
        "column_names": [str(c) for c in df.columns],
        "missing_values": {str(c): int(n) for c, n in df.isnull().sum().items()},
        "numeric_summary": numeric_summary,
        "top_categories": top_categories,
    }
    stats_json = json.dumps(verified_stats, indent=2, ensure_ascii=False, default=str)
    llm = make_llm(0.2)

    data_analyst = Agent(
        role="Data Analyst",
        goal="Identify meaningful patterns using verified CSV statistics.",
        backstory=("You are a careful data analyst. You use only the statistics "
                   "provided to you and never invent data or calculations."),
        llm=llm, verbose=False, allow_delegation=False, max_iter=5,
    )
    insight_writer = Agent(
        role="Insight Writer",
        goal="Convert verified statistics into three useful business insights.",
        backstory=("You explain data in simple language. You distinguish facts "
                   "from interpretations and never invent numerical values."),
        llm=llm, verbose=False, max_iter=5, allow_delegation=False,
    )
    report_reviewer = Agent(
        role="Report Reviewer",
        goal="Check the findings and insights for unsupported claims.",
        backstory=("You are a strict report reviewer. You flag claims that are "
                   "not supported by the supplied statistics."),
        llm=llm, verbose=False, max_iter=5, allow_delegation=False,
    )

    analyst_task = Task(
        description=f"""
    Analyze this sales dataset using ONLY the verified statistics below.

    VERIFIED STATISTICS:
    {stats_json}

    Write 3 to 5 evidence-based findings.
    Do not change or invent any numbers.
    If the statistics do not support a conclusion, say so.
    """,
        expected_output="Three to five concise findings grounded in the verified statistics.",
        agent=data_analyst,
    )
    insight_task = Task(
        description=f"""
    Use the Data Analyst's findings and these verified statistics
    to produce the three most useful business insights.

    VERIFIED STATISTICS:
    {stats_json}

    Explain what the evidence shows and why it may matter.
    Do not invent causes, trends, or numerical values.
    Mention limitations where appropriate.
    """,
        expected_output="Three numbered business insights with evidence and limitations.",
        agent=insight_writer,
    )
    review_task = Task(
        description=f"""
    Review the analyst findings and business insights from the
    previous tasks against the verified statistics below.

    VERIFIED STATISTICS:
    {stats_json}

    Identify unsupported claims, numerical inconsistencies, or
    conclusions that need qualification. If no issues are found,
    state that the text is consistent with the supplied statistics.
    Do not invent new calculations.
    """,
        expected_output="A concise quality review of the findings and insights.",
        agent=report_reviewer,
    )

    crew = Crew(agents=[data_analyst, insight_writer, report_reviewer],
                tasks=[analyst_task, insight_task, review_task],
                process=Process.sequential, verbose=False)

    analyst_text = insight_text = review_text = ""
    try:
        crew_result = await crew.kickoff_async()
        if hasattr(crew_result, "tasks_output"):
            outputs = crew_result.tasks_output
            if len(outputs) > 0:
                analyst_text = str(outputs[0].raw)
            if len(outputs) > 1:
                insight_text = str(outputs[1].raw)
            if len(outputs) > 2:
                review_text = str(outputs[2].raw)
        else:
            review_text = str(crew_result)
    except Exception as error:
        print("CrewAI execution error:", type(error).__name__, str(error)[:1500])

    return f"""# Sales Data Analysis Report

## 1. Dataset Overview

- **Rows:** {verified_stats["row_count"]}
- **Columns:** {verified_stats["column_count"]}
- **Column names:** {", ".join(verified_stats["column_names"])}

## 2. Missing Values

```json
{json.dumps(verified_stats["missing_values"], indent=2)}
```

## 3. Numeric Summary

```json
{json.dumps(verified_stats["numeric_summary"], indent=2)}
```

## 4. Top Categories

```json
{json.dumps(verified_stats["top_categories"], indent=2, ensure_ascii=False)}
```

## 5. Verified Statistics (Structured JSON)

```json
{stats_json}
```

## 6. Data Analyst Findings

{analyst_text if analyst_text else "CrewAI findings were unavailable. Refer to the verified statistics above."}

## 7. Business Insights

{insight_text if insight_text else "CrewAI insights were unavailable. No additional conclusions have been generated."}

## 8. Quality Review

{review_text if review_text else "Automated CrewAI review was unavailable. Treat the statistics above as the source of truth and review any additional conclusions manually."}

## 9. Methodology

- Pandas was used to calculate dataset dimensions, missing values,
  numeric summaries, and category frequencies.
- CrewAI agents were used to interpret the verified statistics.
- Numerical statistics in this report were calculated directly from the CSV.
"""


# ============================================================
# PROJECT 5: CUSTOMER SUPPORT FLOW (CrewAI Flow + router)
# Input: the customer's support message
# ============================================================

class SupportState(BaseModel):
    ticket_text: str = ""
    category: str = ""
    resolution: str = ""
    report: str = ""


async def project5(ticket: str) -> str:
    llm = make_llm(0.1)

    class CustomerSupportFlow(Flow[SupportState]):

        @start()
        def receive_ticket(self):
            ticket_text = self.state.ticket_text.strip() or "I need help with my account."
            self.state.ticket_text = ticket_text
            return ticket_text

        @listen(receive_ticket)
        def categorize_ticket(self, ticket_text):
            prompt = f"""
You are a customer support ticket classifier.

Classify the following customer message into EXACTLY ONE category:

billing
account_access
other

Rules:
- billing: payment, invoice, refund, subscription charges.
- account_access: login, password, locked account, sign-in problems.
- other: technical issues, bugs, feature requests, and all other issues.

Return only the category label. Do not write an explanation.

Customer message:
{ticket_text}
"""
            try:
                response = llm.call(messages=[{"role": "user", "content": prompt}])
                response_text = str(response).strip().lower()
                match = re.search(r"\b(billing|account_access|other)\b", response_text)
                if match:
                    category = match.group(1)
                elif "account access" in response_text:
                    category = "account_access"
                else:
                    category = "other"
            except Exception as error:
                print("Gemini classification failed:", str(error))
                text = ticket_text.lower()
                if any(w in text for w in ["payment", "bill", "billing", "refund",
                                           "invoice", "charged", "subscription"]):
                    category = "billing"
                elif any(w in text for w in ["login", "log in", "password", "sign in",
                                             "account locked", "account access"]):
                    category = "account_access"
                else:
                    category = "other"

            self.state.category = category
            return category

        @router(categorize_ticket)
        def route_by_category(self, category):
            if category == "billing":
                return "billing"
            elif category == "account_access":
                return "account_access"
            return "other"

        @listen("billing")
        def handle_billing(self):
            response = (
                "Billing Support\n\n"
                "We have categorized your request as a billing issue. "
                "Please check your invoice and payment history. "
                "If you notice an incorrect charge, contact the billing "
                "team with the transaction ID and invoice details. "
                "Do not share your password or full payment card details."
            )
            self.state.resolution = response
            return response

        @listen("account_access")
        def handle_access(self):
            response = (
                "Account Access Support\n\n"
                "We have categorized your request as an account-access issue. "
                "Try using the password-reset option and confirm that you "
                "are using the correct registered email address. "
                "If the problem continues, contact support for account "
                "verification. Never share your password or verification codes."
            )
            self.state.resolution = response
            return response

        @listen("other")
        def handle_other(self):
            response = (
                "General Support\n\n"
                "We have categorized your request as a technical, feature, "
                "or other support issue. Please provide the steps that led "
                "to the problem, the expected result, and any error message. "
                "The support team can use these details to investigate."
            )
            self.state.resolution = response
            return response

        @listen(or_(handle_billing, handle_access, handle_other))
        def resolve_ticket(self, branch_response):
            self.state.resolution = str(branch_response)
            self.state.report = f"""# Customer Support Ticket Report

## Ticket
{self.state.ticket_text}

## Category
{self.state.category}

## Resolution
{self.state.resolution}

## Workflow
Receive Ticket -> Categorize Ticket -> Router ->
Handle Ticket -> Return Resolution

## Generated At
{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
"""
            return self.state.report

    flow = CustomerSupportFlow()
    flow.state.ticket_text = ticket
    await flow.kickoff_async()
    return flow.state.report


# ============================================================
# PROJECT 6: RESUME SCREENING FLOW (router: score >= 7 shortlist else reject)
# Input format (plain text):
#     <job description>
#     === RESUME: candidate1.txt ===
#     <resume text>
#     === RESUME: candidate2.txt ===
#     <resume text>
# Output: results.csv content as text.
# ============================================================

class ResumeState(BaseModel):
    resume_name: str = ""
    job_description: str = ""
    resume_text: str = ""
    candidate_name: str = ""
    score: float = 0.0
    decision: str = ""
    summary: str = ""
    gaps: str = ""
    rejection_email: str = ""
    error: str = ""


RESUME_SPLIT = re.compile(r"(?im)^[ \t]*===[ \t]*RESUME[ \t]*:?[ \t]*([^\n=]*?)[ \t]*(?:===)?[ \t]*$")


def parse_resume_input(text: str):
    parts = RESUME_SPLIT.split(text)
    job_description = re.sub(r"(?i)^\s*job description\s*:\s*", "", parts[0]).strip()
    resumes = []
    for i in range(1, len(parts) - 1, 2):
        name = parts[i].strip() or f"resume_{(i + 1) // 2}"
        body = parts[i + 1].strip()
        if body:
            resumes.append((name, body[:15000]))
    if not job_description:
        raise InputError("Put the job description before the first '=== RESUME: name ===' marker.")
    if not resumes:
        raise InputError("Add at least one resume after a line like '=== RESUME: candidate1.txt ==='.")
    return job_description, resumes


async def project6(text: str) -> str:
    job_description, resumes = parse_resume_input(text)
    llm = make_llm(0.2)

    class ResumeScreeningFlow(Flow[ResumeState]):

        @start()
        def load_resumes(self):
            if not self.state.resume_text.strip():
                raise ValueError(f"No readable text found in {self.state.resume_name}")
            return self.state.resume_text

        @listen(load_resumes)
        def score_resume(self, resume_text):
            prompt = f"""
You are an objective resume screening assistant.

Compare the resume with the job description.

JOB DESCRIPTION:
{self.state.job_description}

RESUME:
{resume_text}

Evaluate based on:
1. Relevant technical skills
2. Educational qualifications
3. Relevant projects
4. Work experience or internships
5. Evidence of job-related abilities

Give a score from 0 to 10.

Scoring guide:
0-2: Very little relevant evidence
3-4: Limited match
5-6: Moderate match
7-8: Strong match
9-10: Excellent match

Important:
- Use only information actually present in the resume.
- Do not assume missing skills or experience.
- Do not penalize protected personal characteristics.
- Do not use age, gender, religion, caste, photograph,
  marital status or other protected information.
- Assess job-related qualifications only.

Return exactly this format:

SCORE: [number from 0 to 10]
CANDIDATE: [name if clearly available, otherwise Unknown]
REASON: [short explanation]
"""
            response = llm.call(messages=[{"role": "user", "content": prompt}])
            response_text = str(response).strip()

            score_match = re.search(r"SCORE\s*:\s*(10(?:\.0+)?|[0-9](?:\.\d+)?)",
                                    response_text, re.IGNORECASE)
            if not score_match:
                raise ValueError("Could not extract a valid score from Gemini response.")
            score = float(score_match.group(1))
            if not 0 <= score <= 10:
                raise ValueError("Score must be between 0 and 10.")

            candidate_match = re.search(r"CANDIDATE\s*:\s*(.+)", response_text, re.IGNORECASE)
            candidate = candidate_match.group(1).strip() if candidate_match else "Unknown"
            reason_match = re.search(r"REASON\s*:\s*(.*)", response_text, re.IGNORECASE | re.DOTALL)
            reason = reason_match.group(1).strip() if reason_match else "No reason returned."

            self.state.score = score
            self.state.candidate_name = candidate
            self.state.summary = reason
            return score

        @router(score_resume)
        def check_score(self, score):
            return "shortlist" if float(score) >= 7 else "reject"

        @listen("shortlist")
        async def shortlisted_candidate(self):
            summary_agent = Agent(
                role="Resume Summary Analyst",
                goal="Identify the candidate's job-related strengths and gaps using resume evidence.",
                backstory=("You are an experienced recruitment analyst. "
                           "You evaluate only job-related evidence and "
                           "never invent qualifications."),
                llm=llm, verbose=False, allow_delegation=False,
            )
            summary_task = Task(
                description=f"""
Analyze this shortlisted candidate.

JOB DESCRIPTION:
{self.state.job_description}

RESUME:
{self.state.resume_text}

SCREENING SCORE:
{self.state.score}/10

Identify:
1. Relevant skills
2. Relevant projects and experience
3. Educational qualifications
4. Strengths related to the job
5. Missing or unclear job requirements

Do not invent information.
Do not make assumptions about personal characteristics.
Clearly distinguish missing evidence from lack of ability.
End with a recommendation for human recruiter review.
""",
                expected_output=("A structured candidate summary with strengths, "
                                 "gaps and a recommendation for human review."),
                agent=summary_agent,
            )
            summary_crew = Crew(agents=[summary_agent], tasks=[summary_task],
                                process=Process.sequential, verbose=False)
            result = await summary_crew.kickoff_async()
            self.state.decision = "Shortlisted"
            self.state.gaps = str(result)
            return str(result)

        @listen("reject")
        def draft_rejection(self):
            candidate = self.state.candidate_name
            email = f"""
Subject: Update on Your Job Application

Dear {candidate},

Thank you for taking the time to apply for this position.

After reviewing your application against the current
job requirements, we will not be progressing your
application to the next stage at this time.

We appreciate your interest and the effort you put
into your application.

We wish you the best in your future career opportunities.

Regards,
Recruitment Team
"""
            self.state.decision = "Not shortlisted"
            self.state.rejection_email = email
            return email

        @listen(or_(shortlisted_candidate, draft_rejection))
        def save_results(self, branch_result):
            return {
                "candidate_name": self.state.candidate_name,
                "resume_file": self.state.resume_name,
                "score": self.state.score,
                "decision": self.state.decision,
            }

    all_results = []
    for name, resume_text in resumes:
        flow = ResumeScreeningFlow()
        flow.state.resume_name = name
        flow.state.resume_text = resume_text
        flow.state.job_description = job_description
        try:
            await flow.kickoff_async()
            all_results.append({
                "candidate_name": flow.state.candidate_name,
                "resume_file": name,
                "score": flow.state.score,
                "decision": flow.state.decision,
                "screening_reason": flow.state.summary,
                "strengths_and_gaps": flow.state.gaps,
                "rejection_email": flow.state.rejection_email,
                "error": "",
            })
        except Exception as error:
            all_results.append({
                "candidate_name": "Unknown",
                "resume_file": name,
                "score": None,
                "decision": "Processing Error",
                "screening_reason": "",
                "strengths_and_gaps": "",
                "rejection_email": "",
                "error": str(error),
            })

    return pd.DataFrame(all_results).to_csv(index=False)


# ============================================================
# PROJECT 7: BUG TRIAGE FLOW (router: bug / feature / question)
# Input: labeled fields, e.g.
#     TITLE: Login button does nothing
#     DESCRIPTION: When I click ... (may span lines)
#     DOCUMENTATION: optional product docs
# Without labels: first line = title, remaining lines = description.
# ============================================================

class BugTriageState(BaseModel):
    title: str = ""
    description: str = ""
    documentation: str = ""
    category: str = ""
    crew_result: str = ""
    final_reply: str = ""


async def project7(text: str) -> str:
    fields = parse_labeled(text, ["title", "description", "documentation"])
    if fields.get("title") or fields.get("description"):
        issue_title = fields.get("title", "")
        issue_description = fields.get("description", "")
        documentation = fields.get("documentation", "")
    else:
        first, _, rest = text.partition("\n")
        issue_title, issue_description, documentation = first.strip(), rest.strip(), ""
    if not issue_title.strip() or not issue_description.strip():
        raise InputError("Provide 'TITLE:' and 'DESCRIPTION:' (optionally 'DOCUMENTATION:').")
    if not documentation.strip():
        documentation = ("No product documentation was supplied. "
                         "Do not invent product-specific instructions.")
    llm = make_llm()

    async def run_crew(agent_role, agent_goal, task_description, expected_output):
        agent = Agent(
            role=agent_role, goal=agent_goal,
            backstory=("You are an experienced software product team member. "
                       "You provide accurate, clear and practical responses."),
            llm=llm, verbose=False,
        )
        task = Task(description=task_description, expected_output=expected_output, agent=agent)
        crew = Crew(agents=[agent], tasks=[task], process=Process.sequential, verbose=False)
        return str(await crew.kickoff_async())

    class BugTriageFlow(Flow[BugTriageState]):

        @start()
        def read_issue(self):
            return "Issue loaded"

        @listen(read_issue)
        def classify_issue(self):
            prompt = f"""
        Classify the following software issue into exactly
        ONE of these categories:

        bug
        feature
        question

        Definitions:
        - bug: Something is broken or not working correctly.
        - feature: A request for new functionality or improvement.
        - question: A request for information or help.

        ISSUE TITLE:
        {self.state.title}

        ISSUE DESCRIPTION:
        {self.state.description}

        Return ONLY one word:
        bug, feature, or question.
        """
            response = llm.call(messages=[{"role": "user", "content": prompt}])
            answer = str(response).strip().lower()
            match = re.search(r"\b(bug|feature|question)\b", answer)
            self.state.category = match.group(1) if match else "question"
            return self.state.category

        @router(classify_issue)
        def route_type(self):
            if self.state.category == "bug":
                return "bug"
            elif self.state.category == "feature":
                return "feature"
            return "question"

        @listen("bug")
        async def handle_bug(self):
            prompt = f"""
        Analyze this software bug.

        TITLE:
        {self.state.title}

        DESCRIPTION:
        {self.state.description}

        Provide:

        1. Bug summary
        2. Suggested severity:
           Critical, High, Medium, or Low
        3. Why this severity was selected
        4. Possible cause (clearly mark it as a hypothesis)
        5. Steps to reproduce, based only on supplied information
        6. Recommended next debugging steps

        Do not invent facts or claim the bug is fixed.
        """
            result = await run_crew(
                "Software Bug Analyst",
                "Analyze bugs and suggest severity and debugging steps.",
                prompt,
                "A structured bug analysis with severity and next steps.",
            )
            self.state.crew_result = result
            return result

        @listen("feature")
        async def handle_feature(self):
            prompt = f"""
        Convert this feature request into a user story.

        TITLE:
        {self.state.title}

        DESCRIPTION:
        {self.state.description}

        Provide:

        1. Feature summary
        2. User story in this format:
           As a [user], I want [feature], so that [benefit].
        3. Acceptance criteria
        4. Suggested implementation considerations
        5. Questions that need clarification

        Do not invent requirements that were not supplied.
        """
            result = await run_crew(
                "Product Feature Analyst",
                "Convert feature requests into clear user stories.",
                prompt,
                "A user story with acceptance criteria and questions.",
            )
            self.state.crew_result = result
            return result

        @listen("question")
        async def handle_question(self):
            prompt = f"""
        Answer the user's software-related question.

        ISSUE TITLE:
        {self.state.title}

        QUESTION:
        {self.state.description}

        DOCUMENTATION:
        {self.state.documentation}

        Instructions:
        - Use the supplied documentation when available.
        - If documentation is missing, explain the limitation.
        - Do not invent product-specific instructions.
        - Give a clear and helpful answer.
        """
            result = await run_crew(
                "Technical Support Specialist",
                "Answer user questions using supplied documentation.",
                prompt,
                "A clear and accurate support response.",
            )
            self.state.crew_result = result
            return result

        @listen(or_(handle_bug, handle_feature, handle_question))
        def post_reply(self):
            self.state.final_reply = f"""
# Bug Triage Result

## Issue Details

**Title:** {self.state.title}

**Description:** {self.state.description}

## Assigned Label

{self.state.category.upper()}

## Team Analysis

{self.state.crew_result}

## Status

Analysis completed. This issue has been classified
and prepared for review by the development team.

Note: No issue tracker was modified automatically.
"""
            return self.state.final_reply

    flow = BugTriageFlow()
    flow.state.title = issue_title
    flow.state.description = issue_description
    flow.state.documentation = documentation
    await flow.kickoff_async()
    return flow.state.final_reply


# ============================================================
# PROJECT 8: CONTENT REPURPOSING FLOW (fan-out to 3 crews, and_ join)
# Input: the article text (min 100 characters)
# ============================================================

class ContentState(BaseModel):
    article: str = ""
    key_points: str = ""
    linkedin_post: str = ""
    twitter_thread: str = ""
    newsletter: str = ""
    final_pack: str = ""


async def project8(article_text: str) -> str:
    if len(article_text.strip()) < 100:
        raise InputError("Article is too short. Please provide at least 100 characters.")
    llm = make_llm()

    async def run_content_crew(role, goal, backstory, task_description, expected_output):
        agent = Agent(role=role, goal=goal, backstory=backstory, llm=llm, verbose=False)
        task = Task(description=task_description, expected_output=expected_output, agent=agent)
        crew = Crew(agents=[agent], tasks=[task], process=Process.sequential, verbose=False)
        return str(await crew.kickoff_async())

    class ContentRepurposingFlow(Flow[ContentState]):

        @start()
        def load_article(self):
            return "Article loaded"

        @listen(load_article)
        async def extract_points(self):
            prompt = f"""
        Carefully analyze the following article.

        ARTICLE:
        {self.state.article}

        Extract:

        1. Main topic
        2. Central message
        3. Five to eight important points
        4. Important facts and examples
        5. Main conclusion
        6. Intended audience

        Do not invent facts, statistics, or examples.
        Preserve the original meaning.
        """
            result = await run_content_crew(
                "Content Research Analyst",
                "Extract accurate and useful information from articles.",
                "You are skilled at analyzing long-form content.",
                prompt,
                "A structured list of key points from the article.",
            )
            self.state.key_points = result
            return result

        @listen(extract_points)
        async def create_linkedin(self):
            prompt = f"""
        Create a professional LinkedIn post.

        ARTICLE:
        {self.state.article}

        EXTRACTED KEY POINTS:
        {self.state.key_points}

        Requirements:

        - Start with an engaging hook.
        - Explain the main idea clearly.
        - Use a professional but natural tone.
        - Keep it around 150 words.
        - Use short paragraphs.
        - End with a meaningful question or call to action.
        - Add 3 to 5 relevant hashtags.
        - Do not invent information.

        Return only the LinkedIn post.
        """
            result = await run_content_crew(
                "LinkedIn Content Creator",
                "Transform articles into engaging LinkedIn posts.",
                "You understand professional social media writing.",
                prompt,
                "One polished LinkedIn post of approximately 150 words.",
            )
            self.state.linkedin_post = result
            return result

        @listen(extract_points)
        async def create_twitter(self):
            prompt = f"""
        Convert the article into a Twitter/X thread.

        ARTICLE:
        {self.state.article}

        KEY POINTS:
        {self.state.key_points}

        Requirements:

        - Create exactly 6 numbered tweets.
        - Tweet 1 must have an interesting hook.
        - Each tweet should communicate one clear idea.
        - Keep each tweet concise.
        - Make the thread flow logically.
        - The final tweet should summarize the message.
        - Do not invent facts or statistics.

        Return only the numbered thread.
        """
            result = await run_content_crew(
                "Twitter Content Creator",
                "Create concise and engaging Twitter/X threads.",
                "You specialize in short-form social media content.",
                prompt,
                "A numbered thread containing exactly six tweets.",
            )
            self.state.twitter_thread = result
            return result

        @listen(extract_points)
        async def create_newsletter(self):
            prompt = f"""
        Convert the article into an email newsletter.

        ARTICLE:
        {self.state.article}

        KEY POINTS:
        {self.state.key_points}

        Requirements:

        1. Write an interesting subject line.
        2. Start with a friendly introduction.
        3. Explain the main topic.
        4. Include three important takeaways.
        5. End with a conclusion and call to action.
        6. Use clear, readable language.
        7. Preserve the original meaning.
        8. Do not invent facts.

        Return the complete newsletter.
        """
            result = await run_content_crew(
                "Email Newsletter Writer",
                "Transform articles into readable email newsletters.",
                "You write informative and reader-friendly newsletters.",
                prompt,
                "A complete email newsletter with subject and takeaways.",
            )
            self.state.newsletter = result
            return result

        @listen(and_(create_linkedin, create_twitter, create_newsletter))
        def publish_pack(self):
            self.state.final_pack = f"""
# CONTENT REPURPOSING PACK

## 1. ORIGINAL ARTICLE: KEY POINTS

{self.state.key_points}


---

## 2. LINKEDIN POST

{self.state.linkedin_post}


---

## 3. TWITTER / X THREAD

{self.state.twitter_thread}


---

## 4. EMAIL NEWSLETTER

{self.state.newsletter}


---

## END OF CONTENT PACK
"""
            return self.state.final_pack

    flow = ContentRepurposingFlow()
    flow.state.article = article_text
    await flow.kickoff_async()
    return flow.state.final_pack


# ============================================================
# PROJECT 9: LEAD QUALIFICATION FLOW (router: score >= 7 qualified)
# Input: 'Key: value' lines. Keys: Lead Name, Company, Interest, Budget,
#        Timeline (or Purchase Timeline), Requirement (or Business Requirement).
#        If no keys are found, the whole text is used as the lead description.
# ============================================================

class LeadState(BaseModel):
    lead_details: str = ""
    score: int = 0
    category: str = ""
    reason: str = ""
    final_message: str = ""
    final_report: str = ""


LEAD_KEYS = ["lead name", "name", "company", "company name", "interest", "budget",
             "timeline", "purchase timeline", "requirement", "business requirement"]


def build_lead_details(text: str) -> str:
    f = parse_labeled(text, LEAD_KEYS)
    if not f:
        return text.strip()
    g = lambda *ks: next((f[k] for k in ks if f.get(k)), "Not provided")
    return f"""
Lead Name: {g("lead name", "name")}
Company: {g("company", "company name")}
Interest: {g("interest")}
Budget: {g("budget")}
Purchase Timeline: {g("purchase timeline", "timeline")}
Requirement: {g("business requirement", "requirement")}
"""


async def project9(text: str) -> str:
    llm = make_llm()
    lead_details = build_lead_details(text)

    class LeadQualificationFlow(Flow[LeadState]):

        @start()
        def receive_lead(self):
            return self.state.lead_details

        @listen(receive_lead)
        def evaluate_lead(self):
            prompt = f"""
        You are an experienced sales lead qualification expert.

        Evaluate this potential customer:

        {self.state.lead_details}

        Assign a score from 0 to 10.

        Consider:
        1. Interest in the product.
        2. Available budget.
        3. Purchase timeline.
        4. Business requirement.
        5. Likelihood of becoming a customer.

        Return exactly this format:

        SCORE: [integer from 0 to 10]
        REASON: [brief explanation]

        Do not invent missing information.
        """
            response = str(llm.call(prompt))
            score_match = re.search(r"SCORE:\s*(\d+)", response, re.IGNORECASE)
            reason_match = re.search(r"REASON:\s*(.*)", response, re.IGNORECASE | re.DOTALL)
            if not score_match:
                raise ValueError("Could not extract lead score. Response: " + response)
            self.state.score = max(0, min(10, int(score_match.group(1))))
            self.state.reason = reason_match.group(1).strip() if reason_match else response
            return self.state.score

        @router(evaluate_lead)
        def route_lead(self):
            if self.state.score >= 7:
                self.state.category = "Qualified"
                return "qualified"
            self.state.category = "Unqualified"
            return "unqualified"

        @listen("qualified")
        async def handle_qualified(self):
            agent = Agent(
                role="Sales Follow-up Specialist",
                goal="Create a personalized sales follow-up message.",
                backstory=("You are an experienced sales professional "
                           "who communicates clearly and professionally."),
                llm=llm, verbose=False,
            )
            task = Task(
                description=f"""
            Prepare a personalized sales follow-up message.

            Lead details:
            {self.state.lead_details}

            Qualification score: {self.state.score}/10
            Reason: {self.state.reason}

            The message should:
            - Address the lead by name.
            - Acknowledge their requirement.
            - Explain the next step.
            - Suggest arranging a product discussion.
            - Be professional and concise.

            Do not invent product features or promises.
            """,
                expected_output="A personalized sales follow-up message.",
                agent=agent,
            )
            crew = Crew(agents=[agent], tasks=[task], process=Process.sequential, verbose=False)
            result = await crew.kickoff_async()
            self.state.final_message = str(result)
            return self.state.final_message

        @listen("unqualified")
        async def handle_unqualified(self):
            agent = Agent(
                role="Lead Nurturing Specialist",
                goal="Create a polite message to maintain customer interest.",
                backstory=("You specialize in building long-term customer "
                           "relationships without pressuring potential buyers."),
                llm=llm, verbose=False,
            )
            task = Task(
                description=f"""
            Prepare a polite lead nurturing message.

            Lead details:
            {self.state.lead_details}

            Qualification score: {self.state.score}/10
            Reason: {self.state.reason}

            The message should:
            - Be polite and respectful.
            - Acknowledge the customer's interest.
            - Offer helpful information or a future discussion.
            - Avoid pressuring the customer to buy.

            Do not invent product features or promises.
            """,
                expected_output="A polite lead nurturing message.",
                agent=agent,
            )
            crew = Crew(agents=[agent], tasks=[task], process=Process.sequential, verbose=False)
            result = await crew.kickoff_async()
            self.state.final_message = str(result)
            return self.state.final_message

        @listen(handle_qualified)
        def save_qualified_report(self):
            self.save_final_report()

        @listen(handle_unqualified)
        def save_unqualified_report(self):
            self.save_final_report()

        def save_final_report(self):
            self.state.final_report = f"""
# LEAD QUALIFICATION REPORT

## Lead Details
{self.state.lead_details}

## Evaluation
- Score: {self.state.score}/10
- Category: {self.state.category}
- Reason: {self.state.reason}

## AI Generated Message
{self.state.final_message}

## Result
The lead was classified as {self.state.category}.
"""

    flow = LeadQualificationFlow()
    flow.state.lead_details = lead_details
    await flow.kickoff_async()
    return flow.state.final_report


# ============================================================
# PROJECT 10: APPROVAL REPORT FLOW (review -> decision -> router)
# Input: the report text (min 30 characters)
# ============================================================

class ApprovalState(BaseModel):
    report: str = ""
    review: str = ""
    decision: str = ""
    feedback: str = ""
    final_report: str = ""


async def project10(report_text: str) -> str:
    if len(report_text.strip()) < 30:
        raise InputError("Please enter a longer report (at least 30 characters).")
    llm = make_llm()

    class ApprovalReportFlow(Flow[ApprovalState]):

        @start()
        def receive_report(self):
            return self.state.report

        @listen(receive_report)
        def review_report(self):
            agent = Agent(
                role="Report Quality Reviewer",
                goal="Evaluate the quality and completeness of submitted reports.",
                backstory=("You are an experienced reviewer who checks "
                           "reports for clarity, structure, completeness, "
                           "consistency and unsupported claims."),
                llm=llm, verbose=False,
            )
            task = Task(
                description=f"""
            Review the following report:

            {self.state.report}

            Evaluate:
            1. Clarity
            2. Organization
            3. Completeness
            4. Grammar and readability
            5. Evidence and consistency

            Give a score out of 10.

            Return:
            SCORE: [number from 0 to 10]
            FINDINGS: [important findings]
            SUGGESTIONS: [improvements if needed]

            Do not invent facts.
            """,
                expected_output="A structured quality review.",
                agent=agent,
            )
            crew = Crew(agents=[agent], tasks=[task], process=Process.sequential, verbose=False)
            self.state.review = str(crew.kickoff())
            return self.state.review

        @listen(review_report)
        def make_decision(self):
            agent = Agent(
                role="Approval Manager",
                goal="Decide whether the report meets approval standards.",
                backstory=("You are a careful manager who approves "
                           "clear and sufficiently complete reports."),
                llm=llm, verbose=False,
            )
            task = Task(
                description=f"""
            Review the report and quality findings.

            REPORT:
            {self.state.report}

            REVIEW:
            {self.state.review}

            Approval rules:
            - Approve if the quality score is 7 or above.
            - Otherwise request revision.
            - Do not approve a report with major contradictions
              or clearly unsupported claims.

            Return exactly:
            DECISION: APPROVED or REVISION
            FEEDBACK: [brief explanation]
            """,
                expected_output="Decision and feedback.",
                agent=agent,
            )
            crew = Crew(agents=[agent], tasks=[task], process=Process.sequential, verbose=False)
            response = str(crew.kickoff())

            self.state.decision = (
                "APPROVED"
                if "APPROVED" in response.upper() and "REVISION" not in response.upper()
                else "REVISION"
            )
            self.state.feedback = response
            return self.state.decision

        @router(make_decision)
        def route_decision(self):
            return "approved" if self.state.decision == "APPROVED" else "revision"

        @listen("approved")
        def approve_report(self):
            self.state.final_report = f"""
# REPORT APPROVAL RESULT

## Decision
APPROVED

## Submitted Report
{self.state.report}

## Quality Review
{self.state.review}

## Manager Feedback
{self.state.feedback}

The report has passed the approval process.
"""
            return self.state.final_report

        @listen("revision")
        def request_revision(self):
            self.state.final_report = f"""
# REPORT REVIEW RESULT

## Decision
REVISION REQUIRED

## Submitted Report
{self.state.report}

## Quality Review
{self.state.review}

## Manager Feedback
{self.state.feedback}

Please improve the report based on the feedback.
"""
            return self.state.final_report

    flow = ApprovalReportFlow()
    flow.state.report = report_text
    await flow.kickoff_async()
    return flow.state.final_report


# ============================================================
# FASTAPI APP
# ============================================================

app = FastAPI(title="CrewAI Agents API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class Query(BaseModel):
    input: str


# (handler, allow_empty_input)
PROJECTS = {
    1: (project1, False),
    2: (project2, True),    # empty -> default competitor sites
    3: (project3, False),
    4: (project4, True),    # empty -> demo sales data
    5: (project5, False),
    6: (project6, False),
    7: (project7, False),
    8: (project8, False),
    9: (project9, False),
    10: (project10, False),
}


async def execute(handler, allow_empty: bool, text: str):
    text = (text or "").strip()
    if not text and not allow_empty:
        return JSONResponse(status_code=422, content={"output": "Error: 'input' must not be empty."})
    async with SEM:
        try:
            return {"output": await handler(text)}
        except InputError as e:
            return JSONResponse(status_code=422, content={"output": f"Error: {e}"})
        except Exception as e:
            return JSONResponse(status_code=500,
                                content={"output": f"Error: {type(e).__name__}: {str(e)[:500]}"})


def register(n: int, handler, allow_empty: bool):
    async def route(q: Query):
        return await execute(handler, allow_empty, q.input)
    route.__name__ = f"agent{n}"
    app.post(f"/agent{n}")(route)


for _n, (_handler, _allow_empty) in PROJECTS.items():
    register(_n, _handler, _allow_empty)


@app.get("/")
def health():
    return {"status": "ok", "routes": [f"/agent{n}" for n in PROJECTS]}
