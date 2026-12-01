"""Find common technical skills with case-insensitive word-boundary matching."""

import re

SKILL_ALIASES = {
    "Python": ["python"], "SQL": ["sql"], "Pandas": ["pandas"],
    "NumPy": ["numpy"], "R": [r"R programming", r"\bR\b"],
    "Excel": ["excel", "microsoft excel"], "Power BI": ["power bi"],
    "Tableau": ["tableau"], "Statistics": ["statistics", "statistical analysis"],
    "Generative AI": ["generative ai", "gen ai"],
    "Machine Learning": ["machine learning", r"\bml\b"],
    "Deep Learning": ["deep learning"], "NLP": ["natural language processing", r"\bnlp\b"],
    "TensorFlow": ["tensorflow"], "PyTorch": ["pytorch"], "Scikit-learn": ["scikit-learn", "sklearn"],
    "Matplotlib": ["matplotlib"], "Seaborn": ["seaborn"], "Spark": ["apache spark", r"\bspark\b"],
    "Hadoop": ["hadoop"], "AWS": ["amazon web services", r"\baws\b"],
    "Azure": ["microsoft azure", r"\bazure\b"], "GCP": ["google cloud platform", r"\bgcp\b"],
    "Docker": ["docker"], "Kubernetes": ["kubernetes", r"\bk8s\b"],
    "Git": [r"\bgit\b"], "Linux": ["linux"], "Java": [r"\bjava\b"],
    "JavaScript": ["javascript"], "TypeScript": ["typescript"], "C++": [r"c\+\+"],
    "C#": [r"c#", "c sharp"], ".NET": [r"\.net", "dotnet"], "HTML": [r"\bhtml\b"],
    "CSS": [r"\bcss\b"], "React": ["react", "reactjs"], "Node.js": ["node.js", "nodejs"],
    "Angular": ["angular"], "Spring Boot": ["spring boot"], "Microservices": ["microservices"],
    "REST API": ["rest api", "restful api"], "MongoDB": ["mongodb"],
    "PostgreSQL": ["postgresql", "postgres"], "MySQL": ["mysql"], "Oracle": ["oracle database"],
    "ETL": [r"\betl\b"], "Data Visualization": ["data visualization", "data visualisation"],
    "SAS": [r"\bsas\b"], "Jupyter": ["jupyter"], "Airflow": ["apache airflow", r"\bairflow\b"],
    "Snowflake": ["snowflake"], "Databricks": ["databricks"], "Jenkins": ["jenkins"],
    "Agile": ["agile"], "Communication": ["communication skills"],
}

SKILL_PATTERNS = {
    skill: [re.compile(r"(?<!\w)" + alias + r"(?!\w)", flags=re.IGNORECASE) for alias in aliases]
    for skill, aliases in SKILL_ALIASES.items()
}


def extract_skills(text):
    """Return each canonical skill whose alias appears in the text."""
    content = str(text or "")
    found = []
    for skill, patterns in SKILL_PATTERNS.items():
        if any(pattern.search(content) for pattern in patterns):
            found.append(skill)
    return found
