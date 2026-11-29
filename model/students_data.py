from dataclasses import dataclass


@dataclass(frozen=True)
class StudentTopic:
    title: str
    category: str
    keywords: tuple[str, ...]
    summary: str
    details: str


STUDENT_TOPICS: tuple[StudentTopic, ...] = (
    # --- Study Techniques & Exam Preparation ---
    StudentTopic(
        title="Active Recall & Spaced Repetition",
        category="Study Methods",
        keywords=("study", "active recall", "spaced repetition", "flashcards", "memorize", "memory", "retain", "revision", "exam prep"),
        summary="Active recall (testing yourself without looking at notes) paired with spaced repetition (reviewing at increasing intervals: 1d, 3d, 7d, 14d, 30d) is the highest-efficiency way to retain material.",
        details="Close your book and write or speak everything you know on a topic, then check gaps. Combine with flashcards or practice papers instead of passive re-reading or highlighting.",
    ),
    StudentTopic(
        title="Pomodoro Technique & Focus",
        category="Productivity",
        keywords=("pomodoro", "focus", "concentrate", "procrastination", "time management", "schedule", "timetable", "distraction"),
        summary="The Pomodoro Technique structures study into 25-minute deep-focus intervals followed by 5-minute breaks (with a 15-30 minute break after 4 cycles).",
        details="Keep your phone in another room, pick one clear task per block (e.g., solve 5 problems or summarize 1 chapter), and protect 7-9 hours of sleep for memory consolidation.",
    ),
    StudentTopic(
        title="Feynman Technique & Cornell Notes",
        category="Note-Taking",
        keywords=("feynman", "cornell", "notes", "note taking", "understand", "explain simply", "concept"),
        summary="The Feynman Technique tests true understanding by explaining a concept in plain, simple language as if teaching a beginner, exposing any hidden gaps.",
        details="For Cornell Notes, divide a page into a wide right column (lecture notes), a narrow left cue column (questions/keywords), and a bottom summary box written in your own words.",
    ),
    StudentTopic(
        title="Exam Strategy & CGPA/GPA Tips",
        category="Exams",
        keywords=("exam", "test", "marks", "grades", "cgpa", "gpa", "score", "pass", "semester", "finals"),
        summary="Score higher by practicing past-year question papers under timed conditions, prioritizing high-weightage syllabus units, and reviewing mistakes immediately.",
        details="During the exam: scan all questions first, answer high-confidence questions to build momentum, show step-by-step derivations for partial credit, and reserve 10 minutes to verify units and edge cases. GPA/CGPA is the credit-weighted average of grade points across courses.",
    ),
    # --- Mathematics ---
    StudentTopic(
        title="Algebra & Quadratic Equations",
        category="Mathematics",
        keywords=("algebra", "quadratic", "equation", "formula", "roots", "polynomial", "discriminant", "factor"),
        summary="For ax^2 + bx + c = 0 (a != 0), the quadratic formula is x = (-b +/- sqrt(b^2 - 4ac)) / (2a).",
        details="The discriminant D = b^2 - 4ac tells root nature: D > 0 gives two distinct real roots, D = 0 gives one repeated real root, and D < 0 gives two complex conjugate roots.",
    ),
    StudentTopic(
        title="Calculus: Derivatives & Integrals",
        category="Mathematics",
        keywords=("calculus", "derivative", "differentiation", "integral", "integration", "limit", "chain rule", "slope", "area"),
        summary="Derivatives measure instantaneous rate of change (slope of tangent), while integrals accumulate quantities (area under a curve); they are inverses by the Fundamental Theorem of Calculus.",
        details="Key rules: d/dx(x^n) = n*x^(n-1), Chain Rule d/dx[f(g(x))] = f'(g(x))*g'(x), Product Rule (fg)' = f'g + fg', and Power Rule for integrals: int(x^n dx) = x^(n+1)/(n+1) + C (n != -1).",
    ),
    StudentTopic(
        title="Trigonometry & Geometry Formulas",
        category="Mathematics",
        keywords=("trigonometry", "sin", "cos", "tan", "pythagorean", "triangle", "circle", "geometry", "area", "volume"),
        summary="In a right triangle, SOH-CAH-TOA defines sin = Opp/Hyp, cos = Adj/Hyp, tan = Opp/Adj, and a^2 + b^2 = c^2 (Pythagoras), with sin^2(x) + cos^2(x) = 1.",
        details="Common geometry formulas: Circle area = pi*r^2, circumference = 2*pi*r; Triangle area = (1/2)*base*height; Sphere volume = (4/3)*pi*r^3; Cylinder volume = pi*r^2*h.",
    ),
    StudentTopic(
        title="Probability & Statistics",
        category="Mathematics",
        keywords=("probability", "statistics", "mean", "median", "mode", "variance", "standard deviation", "bayes", "distribution"),
        summary="Mean is the arithmetic average, median is the middle sorted value, mode is the most frequent value, and standard deviation measures spread around the mean.",
        details="Bayes' Theorem: P(A|B) = P(B|A) * P(A) / P(B). For independent events A and B, P(A and B) = P(A) * P(B).",
    ),
    # --- Physics ---
    StudentTopic(
        title="Newton's Laws & Kinematics",
        category="Physics",
        keywords=("newton", "force", "motion", "kinematics", "velocity", "acceleration", "inertia", "momentum", "gravity", "physics"),
        summary="Newton's 3 Laws: (1) Inertia — objects maintain velocity unless acted on by net force; (2) F = m*a; (3) Every action has an equal and opposite reaction.",
        details="Uniform acceleration kinematics: v = u + a*t, s = u*t + (1/2)*a*t^2, v^2 = u^2 + 2*a*s. Kinetic energy KE = (1/2)*m*v^2; gravitational potential energy PE = m*g*h (g ≈ 9.81 m/s^2).",
    ),
    StudentTopic(
        title="Electricity, Magnetism & Thermodynamics",
        category="Physics",
        keywords=("ohm", "voltage", "current", "resistance", "circuit", "thermodynamics", "entropy", "energy", "heat", "wave", "optics"),
        summary="Ohm's Law relates voltage, current, and resistance as V = I * R (power P = V * I = I^2 * R). Thermodynamics governs energy conservation (1st law) and entropy increase (2nd law).",
        details="In series circuits, R_total = R1 + R2; in parallel, 1/R_total = 1/R1 + 1/R2. Wave speed satisfies v = frequency * wavelength (v = f * lambda).",
    ),
    # --- Chemistry ---
    StudentTopic(
        title="Chemistry Basics: Periodic Table, Bonds & pH",
        category="Chemistry",
        keywords=("chemistry", "periodic table", "atom", "bond", "ionic", "covalent", "ph", "acid", "base", "mole", "avogadro"),
        summary="Atoms bond via ionic transfer (metal + nonmetal), covalent sharing (nonmetals), or metallic electron seas. The pH scale runs 0-14 (<7 acidic, 7 neutral, >7 basic).",
        details="One mole equals Avogadro's number: 6.022 x 10^23 particles. Concentration Molarity M = moles of solute / liters of solution. Ideal Gas Law: PV = nRT.",
    ),
    # --- Biology ---
    StudentTopic(
        title="Biology: Cells, DNA & Photosynthesis",
        category="Biology",
        keywords=("biology", "cell", "dna", "rna", "mitochondria", "photosynthesis", "respiration", "mitosis", "meiosis", "genetics"),
        summary="Cells are the basic unit of life: prokaryotes lack a nucleus, while eukaryotes have membrane-bound organelles like mitochondria (ATP production) and a nucleus storing DNA.",
        details="Photosynthesis (6CO2 + 6H2O + light -> C6H12O6 + 6O2) converts light into glucose; cellular respiration converts glucose into ATP. Mitosis yields 2 identical diploid cells; meiosis yields 4 haploid gametes.",
    ),
    # --- Computer Science & Programming ---
    StudentTopic(
        title="Data Structures & Algorithms (DSA)",
        category="Computer Science",
        keywords=("dsa", "data structure", "algorithm", "big o", "complexity", "array", "linked list", "stack", "queue", "tree", "graph", "hash", "sort", "binary search"),
        summary="DSA pairs storage layouts (Arrays, Hash Maps, Stacks/Queues, Trees, Graphs) with efficient algorithms evaluated by Big-O time and space complexity.",
        details="Key complexities: Hash table lookup O(1) avg, Binary Search O(log n), Merge Sort / Quick Sort avg O(n log n), Linear scan O(n), Nested loop O(n^2). Stacks are LIFO; Queues are FIFO; BFS uses a queue, DFS uses recursion/stack.",
    ),
    StudentTopic(
        title="Object-Oriented Programming (OOP)",
        category="Computer Science",
        keywords=("oop", "object oriented", "encapsulation", "inheritance", "polymorphism", "abstraction", "class", "object"),
        summary="The 4 pillars of OOP are Encapsulation (bundling data + methods), Abstraction (hiding complexity), Inheritance (reusing parent behavior), and Polymorphism (same interface, different implementations).",
        details="Favor composition over deep inheritance hierarchies and keep classes small with single responsibility.",
    ),
    StudentTopic(
        title="Databases, SQL & Operating Systems",
        category="Computer Science",
        keywords=("sql", "database", "dbms", "join", "normalization", "acid", "operating system", "process", "thread", "deadlock", "http", "tcp", "dns"),
        summary="Relational databases use SQL (SELECT, WHERE, JOIN, GROUP BY) with ACID transactions (Atomicity, Consistency, Isolation, Durability).",
        details="OS basics: a Process has isolated memory, while Threads share process memory; Deadlock occurs under mutual exclusion, hold-and-wait, no preemption, and circular wait. Networking: DNS maps domains to IPs; TCP ensures reliable ordered delivery; HTTP/HTTPS powers web APIs.",
    ),
    StudentTopic(
        title="Git & Version Control for Students",
        category="Computer Science",
        keywords=("git", "github", "commit", "branch", "merge", "pull request", "clone", "push", "version control"),
        summary="Git tracks code snapshots locally with branches and commits, letting students collaborate safely via pull requests on GitHub.",
        details="Core workflow: `git status`, `git add <file>`, `git commit -m \"message\"`, `git pull`, `git push origin main`. Never commit secrets, `.env`, `.venv/`, or `node_modules/` — list them in `.gitignore`.",
    ),
    # --- Career, Internships, Research & Student Life ---
    StudentTopic(
        title="Student Resume, Portfolio & Projects",
        category="Career & Placements",
        keywords=("resume", "cv", "portfolio", "project", "github", "ats", "internship", "placement", "job"),
        summary="Keep a student resume to 1 page with crisp bullet points: Action Verb + What you built/did + Measurable Outcome (metrics, latency, users, accuracy).",
        details="Highlight 2-3 real projects with live links or clean GitHub READMEs, list core skills honestly, and tailor keywords to the job description for ATS screening.",
    ),
    StudentTopic(
        title="Technical & Behavioral Interview Prep",
        category="Career & Placements",
        keywords=("interview", "star method", "behavioral", "coding interview", "leetcode", "placement prep", "hr"),
        summary="Prepare coding interviews by practicing core DSA patterns (two pointers, sliding window, BFS/DFS, DP) while thinking aloud, and answer behavioral questions using STAR (Situation, Task, Action, Result).",
        details="Before coding: clarify constraints, trace an example, state brute-force vs optimal Big-O complexity, write clean code, and walk through edge cases.",
    ),
    StudentTopic(
        title="Academic Writing, Lab Reports & Citations",
        category="Academics",
        keywords=("research paper", "assignment", "essay", "report", "lab report", "citation", "apa", "ieee", "bibliography", "thesis", "abstract"),
        summary="Standard academic papers follow IMRaD: Introduction (problem & gap), Methods (reproducible setup), Results (objective data/tables), and Discussion (interpretation & limitations), preceded by an Abstract.",
        details="Cite every external idea or dataset consistently (IEEE, APA, or MLA) and avoid plagiarism by paraphrasing with proper attribution.",
    ),
    StudentTopic(
        title="Student Wellbeing, Scholarships & Budget",
        category="Student Life",
        keywords=("stress", "burnout", "sleep", "mental health", "scholarship", "budget", "hostel", "college", "university", "student"),
        summary="Sustainable academic performance relies on 7-9 hours of sleep, short movement breaks, realistic daily goals, and reaching out early to professors, mentors, or peers when stuck.",
        details="For scholarships and grants, track deadlines early, prepare a clear statement of purpose linking past projects to future goals, and gather strong faculty recommendation letters.",
    ),
)


def build_students_training_corpus() -> str:
    """Generate Q&A training pairs across all student topics for YUGMA."""
    lines: list[str] = []
    for topic in STUDENT_TOPICS:
        lines.append(
            f"Q: Explain {topic.title} for students.\n"
            f"A: [{topic.category}] {topic.summary} {topic.details}"
        )
    return "\n".join(lines)
