"""
generate_sample_data.py

Generates a synthetic dataset matching the schema of the real-world
"LinkedIn Job Postings" dataset (Kaggle: arshkon/linkedin-job-postings),
which is what this project was originally built against (postings.csv).

Since this environment can't reach Kaggle to pull the real dataset, this
script creates a realistic synthetic stand-in with deliberately injected
"ghost job" patterns (duplicate listings, suspiciously long-open postings
with zero engagement, vague/templated descriptions) so the detection logic
in analysis.py has real signal to find — not just clean, easy data.

To use the REAL dataset instead: download postings.csv from
https://www.kaggle.com/datasets/arshkon/linkedin-job-postings and point
analysis.py at it directly (same column names are used here).
"""

import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)

TITLES = [
    "Data Scientist", "Software Engineer", "Machine Learning Engineer",
    "Data Analyst", "Backend Engineer", "Frontend Engineer", "DevOps Engineer",
    "Product Manager", "Business Analyst", "Data Engineer",
    "AI Research Scientist", "Full Stack Developer", "QA Engineer",
    "Cloud Engineer", "Site Reliability Engineer",
]

COMPANIES = [
    "Northwind Analytics", "Bluepeak Systems", "Cortexa AI", "Vertex Cloud",
    "Lumen Data Co", "Granite Software", "Pinecrest Technologies",
    "Riverstone Labs", "Aurora Health Tech", "Meridian Financial",
    "Sable Robotics", "Crestline Logistics",
]

LOCATIONS = [
    "Chicago, IL", "New York, NY", "Austin, TX", "Remote",
    "San Francisco, CA", "Seattle, WA", "Boston, MA", "Denver, CO",
]

SKILLS_POOL = [
    "Python", "SQL", "AWS", "TensorFlow", "PyTorch", "React", "Docker",
    "Kubernetes", "Spark", "Scikit-learn", "Java", "Tableau", "Power BI",
    "NLP", "Git", "FastAPI", "Airflow", "Snowflake", "Excel", "REST APIs",
]

LEGIT_DESC_TEMPLATE = (
    "We are looking for a {title} to join our growing team at {company}. "
    "Responsibilities include building and maintaining {skill1}-based systems, "
    "collaborating cross-functionally with product and engineering, and "
    "delivering measurable business impact. Required skills: {skills}. "
    "{years}+ years of experience preferred."
)

VAGUE_GHOST_DESC = (
    "Great opportunity! Join our team. Competitive pay. Apply now to learn more "
    "about this exciting role at our company."
)


def _make_skills_string(n=4):
    chosen = RNG.choice(SKILLS_POOL, size=n, replace=False)
    return ", ".join(chosen), list(chosen)


def generate(n_postings: int = 600) -> pd.DataFrame:
    rows = []
    job_id = 100000

    n_ghost_duplicate_groups = int(n_postings * 0.06)
    n_ghost_vague = int(n_postings * 0.05)
    n_legit = n_postings - (n_ghost_duplicate_groups * 3) - n_ghost_vague

    # --- Legitimate postings ---
    for _ in range(n_legit):
        title = RNG.choice(TITLES)
        company = RNG.choice(COMPANIES)
        location = RNG.choice(LOCATIONS)
        skills_str, skills_list = _make_skills_string(RNG.integers(3, 6))
        years = RNG.integers(0, 8)
        days_open = RNG.integers(3, 45)  # legit postings close in a reasonable window
        views = RNG.integers(20, 800)
        applies = max(0, int(views * RNG.uniform(0.01, 0.08)))

        rows.append({
            "job_id": job_id,
            "title": title,
            "company_name": company,
            "location": location,
            "description": LEGIT_DESC_TEMPLATE.format(
                title=title, company=company, skill1=skills_list[0],
                skills=skills_str, years=years,
            ),
            "skills_desc": skills_str,
            "days_open": days_open,
            "views": views,
            "applies": applies,
            "remote_allowed": location == "Remote",
            "is_ghost_synthetic_label": False,  # ground truth, for evaluation only
        })
        job_id += 1

    # --- Ghost type 1: duplicate listings from the same company (reposted repeatedly) ---
    for _ in range(n_ghost_duplicate_groups):
        title = RNG.choice(TITLES)
        company = RNG.choice(COMPANIES)
        location = RNG.choice(LOCATIONS)
        skills_str, skills_list = _make_skills_string(3)
        desc = LEGIT_DESC_TEMPLATE.format(
            title=title, company=company, skill1=skills_list[0],
            skills=skills_str, years=2,
        )
        for _dup in range(3):  # same posting appears 3 times
            rows.append({
                "job_id": job_id,
                "title": title,
                "company_name": company,
                "location": location,
                "description": desc,
                "skills_desc": skills_str,
                "days_open": RNG.integers(60, 180),  # suspiciously long-open
                "views": RNG.integers(5, 40),
                "applies": 0,  # zero hires despite being open a long time
                "remote_allowed": location == "Remote",
                "is_ghost_synthetic_label": True,
            })
            job_id += 1

    # --- Ghost type 2: vague/templated descriptions, no real skill content ---
    for _ in range(n_ghost_vague):
        title = RNG.choice(TITLES)
        company = RNG.choice(COMPANIES)
        rows.append({
            "job_id": job_id,
            "title": title,
            "company_name": company,
            "location": RNG.choice(LOCATIONS),
            "description": VAGUE_GHOST_DESC,
            "skills_desc": "",
            "days_open": RNG.integers(90, 200),
            "views": RNG.integers(10, 60),
            "applies": 0,
            "remote_allowed": False,
            "is_ghost_synthetic_label": True,
        })
        job_id += 1

    df = pd.DataFrame(rows).sample(frac=1, random_state=42).reset_index(drop=True)
    return df


if __name__ == "__main__":
    df = generate(600)
    df.to_csv("postings.csv", index=False)
    print(f"Generated {len(df)} synthetic job postings -> postings.csv")
    print(f"Ground-truth ghost postings: {df['is_ghost_synthetic_label'].sum()} "
          f"({df['is_ghost_synthetic_label'].mean()*100:.1f}%)")
