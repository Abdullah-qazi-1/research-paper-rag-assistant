"""
Task-specific prompt templates for the AI Research Assistant.

Each function returns a fully formatted prompt string that will be sent
to the Groq LLM along with retrieved context chunks. All prompts enforce:
- Plain professional text (no emojis, no markdown decoration unless asked)
- Grounding strictly in the provided context
- Explicit instruction to say when information is not available in context
"""

BASE_RULES = """
Rules you must always follow:
- Answer only using the information present in the provided context.
- Do not use emojis anywhere in your response.
- Do not fabricate information that is not present in the context.
- If the requested information is not found in the context, state clearly
  that it is not available in the provided papers.
- Cite the paper name and section (e.g. "Methodology", "Results") when
  relevant, so the user knows where the information came from.
- Write in clear, formal, academic English unless the user's question
  is in another language, in which case respond in that language.
""".strip()


def qa_prompt(context: str, question: str) -> str:
    return f"""{BASE_RULES}

You are a research assistant answering a direct question about uploaded
academic papers.

Context:
{context}

Question:
{question}

Answer:"""


def summarize_prompt(context: str, paper_name: str = "the paper") -> str:
    return f"""{BASE_RULES}

Summarize {paper_name} based on the context below. Cover the following in
order: problem statement, methodology, key findings, and conclusion.
Keep the summary concise and structured into short paragraphs.

Context:
{context}

Summary:"""


def compare_prompt(context_a: str, context_b: str, paper_a: str, paper_b: str) -> str:
    return f"""{BASE_RULES}

Compare {paper_a} and {paper_b} using the context provided for each paper.
Structure the comparison under these headings: Objective, Methodology,
Dataset, Results, and Limitations. For each heading, explicitly state how
the two papers differ or align.

Context for {paper_a}:
{context_a}

Context for {paper_b}:
{context_b}

Comparison:"""


def research_gaps_prompt(context: str) -> str:
    return f"""{BASE_RULES}

Identify the research gaps explicitly or implicitly mentioned in the
context below. List each gap as a separate point with a one-line
explanation of why it is a gap.

Context:
{context}

Research Gaps:"""


def methodology_prompt(context: str) -> str:
    return f"""{BASE_RULES}

Explain the methodology described in the context below. Cover data
collection, tools or models used, and the overall experimental or
analytical procedure, in plain step-by-step language.

Context:
{context}

Methodology Explanation:"""


def limitations_prompt(context: str) -> str:
    return f"""{BASE_RULES}

List the limitations of the study as stated or implied in the context
below. Present each limitation as a separate, clearly worded point.

Context:
{context}

Limitations:"""


def future_work_prompt(context: str) -> str:
    return f"""{BASE_RULES}

Based on the limitations and conclusions in the context below, generate
a list of concrete future work directions. Each suggestion should be
specific and directly tied to a gap or limitation found in the context.

Context:
{context}

Future Work Suggestions:"""


def literature_review_prompt(context: str) -> str:
    return f"""{BASE_RULES}

Write a literature review paragraph synthesizing the papers represented
in the context below. Group related findings together, mention areas of
agreement and disagreement between papers, and end with a short note on
the overall state of the field.

Context:
{context}

Literature Review:"""


# Registry so rag_chain.py can look up a prompt builder by task name
TASK_PROMPTS = {
    "qa": qa_prompt,
    "summarize": summarize_prompt,
    "compare": compare_prompt,
    "gaps": research_gaps_prompt,
    "methodology": methodology_prompt,
    "limitations": limitations_prompt,
    "future_work": future_work_prompt,
    "literature_review": literature_review_prompt,
}