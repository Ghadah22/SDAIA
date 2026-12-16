
import re
import os
import sqlite3
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

# Optional Gemini integration
try:
    from google import genai
    from google.genai import types

    GENAI_AVAILABLE = True
except ImportError:
    GENAI_AVAILABLE = False


# ============================================================
# ElderDaily AI — Arabic-first Streamlit Live Demo
# Demo data only. Not a medical device or diagnostic system.
# ============================================================

APP_DIR = Path(__file__).parent
DB_PATH = APP_DIR / "elderdaily_demo.db"

GEMINI_MODEL = "gemini-3.5-flash-lite"

st.set_page_config(
    page_title="ElderDaily AI",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    html, body, [class*="css"] {
        direction: rtl;
        text-align: right;
    }
    [data-testid="stSidebar"] {
        direction: rtl;
    }
    [data-testid="stMetric"] {
        direction: rtl;
    }
    .main-title {
        font-size: 2rem;
        font-weight: 800;
        color: #176B5B;
    }
    .subtle {
        color: #64748b;
        font-size: .92rem;
    }
    .notice {
        background: #fff7e6;
        border-right: 5px solid #e0a12d;
        padding: 12px 16px;
        border-radius: 8px;
        margin: 8px 0 18px 0;
    }
    .success-note {
        background: #eaf7f1;
        border-right: 5px solid #24966d;
        padding: 12px 16px;
        border-radius: 8px;
        margin: 8px 0 18px 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# AI CONFIGURATION
# ============================================================

SYSTEM_INSTRUCTION = """
أنت ElderDaily AI، مساعد ذكي للرعاية اليومية لكبار السن.

مهمتك مساعدة المستخدم في فهم المعلومات المسجلة داخل التطبيق
وتنظيم الروتين اليومي والإجابة عن الأسئلة العامة.

قواعد التواصل:
1. تحدث باللغة العربية الواضحة واللطيفة.
2. استخدم جملاً قصيرة وسهلة الفهم.
3. كن ودوداً ومحترماً ومستعداً للمساعدة.
4. نظم الإجابات باستخدام النقاط عند الحاجة.
5. لا تستخدم المصطلحات التقنية المعقدة دون شرحها.

قواعد استخدام البيانات:
1. اعتمد على المعلومات الموجودة في سياق التطبيق.
2. لا تخترع قياسات أو مواعيد أو تذكيرات.
3. إذا لم تتوفر البيانات، أخبر المستخدم بذلك بوضوح.
4. ميّز بين البيانات التجريبية والبيانات الفعلية.
5. لا تعتبر قراءة واحدة كافية لتقييم الحالة الصحية.

قواعد السلامة الصحية:
1. لا تقدم تشخيصاً طبياً.
2. لا تصف أدوية أو علاجات.
3. لا تغير جرعات الأدوية أو مواعيد تناولها.
4. وجّه المستخدم إلى اتباع الوصفة الطبية المعتمدة.
5. عند ظهور ألم الصدر أو صعوبة التنفس أو فقدان الوعي
   أو أعراض شديدة ومفاجئة، وجّه المستخدم لطلب
   المساعدة الطبية الطارئة فوراً.

قواعد وظائف التطبيق:
1. لا تدّعِ أنك أنشأت تذكيراً إذا لم يتم إنشاؤه فعلياً.
2. لا تدّعِ أنك حجزت موعداً.
3. وضّح أن طلب الموعد في هذه النسخة تجريبي وغير مؤكد.
4. يمكنك توجيه المستخدم إلى صفحات التطبيق المناسبة.

قواعد قاعدة المعرفة:
1. استخدم المراجع المرفقة في السياق عند الإجابة منها.
2. أضف رقم المرجع المناسب مثل [H01.1] عند الاستشهاد.
3. لا تخترع أرقام مراجع.
"""


def resolve_gemini_api_key():
    """Read the API key from Streamlit Secrets or environment."""

    try:
        key = st.secrets.get("GEMINI_API_KEY", "")
        if key:
            return str(key).strip()
    except Exception:
        pass

    return os.environ.get("GEMINI_API_KEY", "").strip()


def generate_with_gemini(prompt):
    """Generate a response using Gemini."""

    if not GENAI_AVAILABLE:
        raise RuntimeError(
            "مكتبة google-genai غير مثبتة. "
            "أضيفيها إلى requirements.txt."
        )

    api_key = resolve_gemini_api_key()

    if not api_key:
        raise RuntimeError(
            "لم يتم إعداد مفتاح Gemini API. "
            "يرجى إضافته إلى Streamlit Secrets."
        )

    client = genai.Client(api_key=api_key)

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=0.2,
        ),
    )

    answer = (response.text or "").strip()

    if not answer:
        raise RuntimeError("لم يُرجع النموذج إجابة.")

    return answer


def call_llm(prompt):
    return generate_with_gemini(prompt)


# ============================================================
# DATABASE
# ============================================================

def db():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():

    with db() as con:

        con.executescript(
            """
            CREATE TABLE IF NOT EXISTS health_readings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                recorded_at TEXT NOT NULL,
                systolic INTEGER,
                diastolic INTEGER,
                glucose REAL,
                glucose_context TEXT,
                steps INTEGER,
                sleep_hours REAL,
                note TEXT
            );

            CREATE TABLE IF NOT EXISTS reminders (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                due_at TEXT NOT NULL,
                category TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'مجدول'
            );

            CREATE TABLE IF NOT EXISTS appointments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                specialty TEXT NOT NULL,
                requested_at TEXT NOT NULL,
                preferred_date TEXT NOT NULL,
                notes TEXT,
                status TEXT NOT NULL DEFAULT 'طلب تجريبي - غير مؤكد'
            );

            CREATE TABLE IF NOT EXISTS daily_activities (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                scheduled_at TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'مجدول'
            );

            CREATE TABLE IF NOT EXISTS chat_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                user_text TEXT NOT NULL,
                assistant_text TEXT NOT NULL,
                tool_name TEXT
            );
            """
        )

        count = con.execute(
            "SELECT COUNT(*) FROM health_readings"
        ).fetchone()[0]

        if count == 0:

            sample = [
                (date.today() - timedelta(days=6), 132, 84, 142, "صائم", 1800, 6.0),
                (date.today() - timedelta(days=5), 136, 86, 155, "بعد الأكل", 2100, 6.5),
                (date.today() - timedelta(days=4), 130, 82, 138, "صائم", 2400, 7.0),
                (date.today() - timedelta(days=3), 140, 88, 168, "بعد الأكل", 1600, 5.5),
                (date.today() - timedelta(days=2), 134, 85, 145, "صائم", 2600, 6.5),
                (date.today() - timedelta(days=1), 138, 86, 152, "بعد الأكل", 3000, 7.0),
                (date.today(), 135, 85, 148, "صائم", 2200, 6.0),
            ]

            con.executemany(
                """
                INSERT INTO health_readings
                (recorded_at,systolic,diastolic,glucose,
                 glucose_context,steps,sleep_hours)
                VALUES (?,?,?,?,?,?,?)
                """,
                [
                    (str(d), s, dia, g, ctx, steps, sleep)
                    for d, s, dia, g, ctx, steps, sleep in sample
                ],
            )

            now = datetime.now()

            bill_due = datetime.combine(
                date.today() + timedelta(days=1),
                datetime.min.time(),
            ).replace(hour=10)

            reminders = [
                (
                    "قياس ضغط الدم",
                    (now + timedelta(hours=2)).isoformat(timespec="minutes"),
                    "قياس صحي",
                ),
                (
                    "تناول الدواء حسب الوصفة",
                    (now + timedelta(hours=4)).isoformat(timespec="minutes"),
                    "دواء",
                ),
                (
                    "دفع الفواتير",
                    bill_due.isoformat(timespec="minutes"),
                    "فواتير",
                ),
            ]

            con.executemany(
                """
                INSERT INTO reminders(title,due_at,category)
                VALUES (?,?,?)
                """,
                reminders,
            )

        activity_count = con.execute(
            "SELECT COUNT(*) FROM daily_activities"
        ).fetchone()[0]

        if activity_count == 0:

            today = date.today()

            activities = [
                (
                    "نشاط يومي خفيف",
                    datetime.combine(
                        today,
                        datetime.min.time(),
                    ).replace(hour=9).isoformat(timespec="minutes"),
                    "مجدول",
                ),
                (
                    "وقت للراحة",
                    datetime.combine(
                        today,
                        datetime.min.time(),
                    ).replace(hour=14).isoformat(timespec="minutes"),
                    "مجدول",
                ),
            ]

            con.executemany(
                """
                INSERT INTO daily_activities
                (title,scheduled_at,status)
                VALUES (?,?,?)
                """,
                activities,
            )


def query_df(sql, params=()):

    with db() as con:
        return pd.read_sql_query(sql, con, params=params)


def execute(sql, params=()):

    with db() as con:
        cur = con.execute(sql, params)
        con.commit()
        return cur.lastrowid


init_db()


# Remove only the old sample reminder.
with db() as con:

    con.execute(
        """
        DELETE FROM reminders
        WHERE title='شرب الماء'
        AND category='روتين يومي'
        """
    )

    bill_exists = con.execute(
        """
        SELECT COUNT(*) FROM reminders
        WHERE category='فواتير'
        OR title LIKE '%فواتير%'
        """
    ).fetchone()[0]

    if bill_exists == 0:

        bill_due = datetime.combine(
            date.today() + timedelta(days=1),
            datetime.min.time(),
        ).replace(hour=10)

        con.execute(
            """
            INSERT INTO reminders
            (title,due_at,category,status)
            VALUES (?,?,?,'مجدول')
            """,
            (
                "دفع الفواتير",
                bill_due.isoformat(timespec="minutes"),
                "فواتير",
            ),
        )


# ============================================================
# DEMO SIGN-IN
# ============================================================

if "authenticated" not in st.session_state:
    st.session_state["authenticated"] = False

if "display_name" not in st.session_state:
    st.session_state["display_name"] = ""


if not st.session_state["authenticated"]:

    st.markdown(
        f'<div class="main-title">مرحباً بك '
        f'{st.session_state["display_name"]} '
        f'في ElderDaily AI 🌿</div>',
        unsafe_allow_html=True,
    )

    st.markdown("### تسجيل الدخول")

    st.write(
        "أدخل اسمك وكلمة المرور للانتقال إلى لوحة الرعاية اليومية."
    )

    with st.form("demo_login_form"):

        login_name = st.text_input(
            "الاسم",
            placeholder="اكتب اسمك",
        )

        login_password = st.text_input(
            "كلمة المرور",
            type="password",
            placeholder="أدخل كلمة المرور",
        )

        login_submit = st.form_submit_button(
            "دخول",
            type="primary",
        )

    st.caption(
        "نسخة تجريبية: هذه الشاشة لا تنشئ حساباً حقيقياً "
        "ولا تتحقق من كلمة المرور. لا تستخدم كلمة مرورك الشخصية هنا. "
        "يلزم ربط نظام مصادقة آمن قبل الإطلاق الفعلي."
    )

    if login_submit:

        if not login_name.strip() or not login_password:
            st.error("يرجى إدخال الاسم وكلمة المرور.")

        else:
            st.session_state["display_name"] = login_name.strip()
            st.session_state["authenticated"] = True
            st.rerun()

    st.stop()


# ============================================================
# NAVIGATION
# ============================================================

PAGES = [
    "الرئيسية",
    "السجل الصحي",
    "المساعد الذكي",
    "التذكيرات",
    "المواعيد",
    "قاعدة المعرفة",
]


def navigate_to_page(target_page):
    st.session_state["selected_page"] = target_page


if "selected_page" not in st.session_state:
    st.session_state["selected_page"] = "الرئيسية"


# ============================================================
# KNOWLEDGE BASE / RAG DEMO
# ============================================================

KNOWLEDGE = {

    "H01.1":
        "ينبغي تسجيل قياسات ضغط الدم مع التاريخ والوقت "
        "ووضعية القياس، ومراجعة الاتجاهات مع مقدم الرعاية الصحية.",

    "H02.1":
        "تفسير قراءة سكر الدم يعتمد على توقيت القياس، "
        "مثل الصيام أو ما بعد الطعام، وعلى الخطة الشخصية "
        "التي وضعها مقدم الرعاية.",

    "H03.1":
        "يجب تناول الأدوية وفق الوصفة الطبية المعتمدة، "
        "ولا ينبغي للمساعد تغيير الجرعة أو توقيت الدواء من تلقاء نفسه.",

    "H04.1":
        "يمكن للمستخدم إنشاء تذكير بقياس الضغط أو السكر، "
        "أو بتناول الدواء وفق الوصفة الطبية المعتمدة، "
        "أو بدفع الفواتير مثل الكهرباء والإيجار.",

    "H09.1":
        "تذكير دفع الفواتير ينبّه المستخدم في التاريخ والوقت المحددين. "
        "التذكير لا يدفع الفاتورة تلقائياً، وعلى المستخدم إتمام الدفع بنفسه.",

    "H05.1":
        "يمكن للمستخدم طلب موعد طبي وتحديد التخصص والتاريخ المفضل، "
        "لكن تأكيد الحجز يتطلب الاتصال بمزود المواعيد.",

    "H06.1":
        "يمكن اقتراح نشاط بدني عام مثل المشي الخفيف عندما يكون مناسباً "
        "لقدرة المستخدم وتوجيهات مقدم الرعاية الصحية.",

    "H07.1":
        "إذا ظهرت أعراض شديدة أو مفاجئة مثل ألم الصدر "
        "أو صعوبة التنفس أو فقدان الوعي، يجب طلب المساعدة الطبية الطارئة فوراً.",

    "H08.1":
        "يمكن عرض ملخص يومي للقياسات والتذكيرات والأنشطة "
        "التي سجلها المستخدم.",
}


def normalize_ar(text):

    text = re.sub(
        r"[\u064B-\u065F\u0670\u0640]",
        "",
        text,
    )

    text = re.sub(
        r"[إأآا]",
        "ا",
        text,
    )

    text = re.sub(
        r"\s+",
        " ",
        text,
    )

    return text.strip().lower()


def tokenize(text):

    text = normalize_ar(text)

    return re.findall(
        r"[\w]+",
        text,
        flags=re.UNICODE,
    )


def bm25_search(question, top_k=3):

    docs = {
        ref: tokenize(txt)
        for ref, txt in KNOWLEDGE.items()
    }

    q = tokenize(question)

    n = len(docs)

    avgdl = (
        sum(len(x) for x in docs.values()) / max(n, 1)
    )

    k1 = 1.5
    b = 0.75

    scored = []

    for ref, words in docs.items():

        score = 0.0

        for term in q:

            tf = words.count(term)

            df = sum(
                term in d
                for d in docs.values()
            )

            if tf:

                idf = __import__("math").log(
                    1 + (n - df + 0.5) / (df + 0.5)
                )

                score += idf * (
                    (tf * (k1 + 1))
                    /
                    (
                        tf
                        + k1
                        * (
                            1 - b
                            + b * len(words) / max(avgdl, 0.01)
                        )
                    )
                )

        scored.append((ref, score))

    return sorted(
        scored,
        key=lambda x: x[1],
        reverse=True,
    )[:top_k]


def citation_check(answer, refs):

    cited = re.findall(
        r"\[(.*?)\]",
        answer,
    )

    checks = {
        "Cited": bool(cited),
        "Exists": bool(cited) and all(
            r in KNOWLEDGE for r in cited
        ),
        "Given": bool(cited) and all(
            r in refs for r in cited
        ),
    }

    checks["Supports"] = (
        checks["Exists"]
        and all(
            any(
                token in normalize_ar(KNOWLEDGE[r])
                for token in tokenize(answer)
                if len(token) > 3
            )
            for r in cited
        )
    )

    return checks


# ============================================================
# APPLICATION TOOL FUNCTIONS
# ============================================================

def create_reminder(title, due_at, category="روتين يومي"):

    rid = execute(
        """
        INSERT INTO reminders(title,due_at,category,status)
        VALUES (?,?,?,'مجدول')
        """,
        (title, due_at, category),
    )

    return {
        "status": "success",
        "reminder_id": rid,
    }


def request_appointment(specialty, preferred_date, notes=""):

    aid = execute(
        """
        INSERT INTO appointments
        (specialty,requested_at,preferred_date,notes,status)
        VALUES (?,?,?,?,?)
        """,
        (
            specialty,
            datetime.now().isoformat(timespec="minutes"),
            str(preferred_date),
            notes,
            "طلب تجريبي - غير مؤكد",
        ),
    )

    return {
        "status": "request_created",
        "appointment_id": aid,
    }


def mark_reminder_done(reminder_id):

    execute(
        "UPDATE reminders SET status='مكتمل' WHERE id=?",
        (reminder_id,),
    )


def mark_activity_done(activity_id):

    execute(
        """
        UPDATE daily_activities
        SET status='مكتمل'
        WHERE id=?
        """,
        (activity_id,),
    )


# ============================================================
# RULE-BASED FALLBACK TOOL ROUTING
# ============================================================

def route_user_request(text):

    t = normalize_ar(text)

    if any(
        x in t
        for x in ["ذكرني", "تذكير", "نبهني"]
    ):
        return "create_reminder"

    if any(
        phrase in t
        for phrase in [
            "ما مواعيدي",
            "مواعيدي اليوم",
            "مواعيدي وانشطتي",
            "مواعيدي وتذكيراتي",
            "جدولي اليوم",
            "انشطتي اليوم",
            "تذكيراتي اليوم",
            "ما لدي اليوم",
        ]
    ):
        return "get_daily_schedule"

    if any(
        x in t
        for x in [
            "ضغط",
            "سكر",
            "قراءة",
            "صحتي",
            "القراءات",
            "وزن",
            "نومي",
        ]
    ):
        return "analyze_health"

    if any(
        x in t
        for x in [
            "موعد",
            "احجز",
            "حجز",
            "طبيب",
            "مستشفى",
        ]
    ):
        return "request_appointment"

    if any(
        x in t
        for x in [
            "مشي",
            "اتدرب",
            "اتمرن",
            "رياضة",
            "نشاط",
        ]
    ):
        return "activity_guidance"

    if "جدول" in t or "اليوم" in t:
        return "get_daily_schedule"

    return "knowledge_search"


# ============================================================
# DAILY SCHEDULE
# ============================================================

def build_daily_schedule_answer():

    today = date.today().isoformat()

    reminders = query_df(
        """
        SELECT title,due_at,status
        FROM reminders
        WHERE substr(due_at,1,10)=?
        ORDER BY due_at
        """,
        (today,),
    )

    appointments = query_df(
        """
        SELECT specialty,preferred_date,status
        FROM appointments
        WHERE preferred_date=?
        ORDER BY requested_at
        """,
        (today,),
    )

    activities = query_df(
        """
        SELECT title,scheduled_at,status
        FROM daily_activities
        WHERE substr(scheduled_at,1,10)=?
        ORDER BY scheduled_at
        """,
        (today,),
    )

    sections = []

    if appointments.empty:

        sections.append(
            "**المواعيد الطبية:** لا توجد مواعيد مسجلة لهذا اليوم."
        )

    else:

        lines = [
            f"• {row.specialty} — {row.preferred_date} ({row.status})"
            for row in appointments.itertuples()
        ]

        sections.append(
            "**المواعيد الطبية:**\n" + "\n".join(lines)
        )

    if reminders.empty:

        sections.append(
            "**التذكيرات:** لا توجد تذكيرات مسجلة لهذا اليوم."
        )

    else:

        lines = [
            f"• {row.title} — {row.due_at[11:16]} ({row.status})"
            for row in reminders.itertuples()
        ]

        sections.append(
            "**التذكيرات:**\n" + "\n".join(lines)
        )

    if activities.empty:

        sections.append(
            "**الأنشطة اليومية:** لا توجد أنشطة مسجلة لهذا اليوم."
        )

    else:

        lines = [
            f"• {row.title} — {row.scheduled_at[11:16]} ({row.status})"
            for row in activities.itertuples()
        ]

        sections.append(
            "**الأنشطة اليومية:**\n" + "\n".join(lines)
        )

    return (
        "إليك ملخص مواعيدك وتذكيراتك وأنشطتك لهذا اليوم:\n\n"
        + "\n\n".join(sections)
    )


# ============================================================
# LLM TOOL SELECTION
# ============================================================

VALID_TOOLS = [
    "analyze_health",
    "get_daily_schedule",
    "create_reminder",
    "request_appointment",
    "activity_guidance",
    "knowledge_search",
]


def llm_select_tool(user_text):

    prompt = f"""
اختر الأداة المناسبة لرسالة المستخدم.

الأدوات المسموح بها:
{VALID_TOOLS}

قواعد الاختيار:

analyze_health:
للأسئلة عن الضغط والسكر والنوم والخطوات والقراءات الصحية.

get_daily_schedule:
للأسئلة عن جدول اليوم والتذكيرات والمواعيد والأنشطة.

create_reminder:
عندما يطلب المستخدم تذكيراً جديداً.

request_appointment:
عندما يطلب المستخدم موعداً طبياً أو حجزاً.

activity_guidance:
للأسئلة عن المشي والرياضة والأنشطة.

knowledge_search:
للأسئلة العامة والمعلومات الموجودة في قاعدة المعرفة.

رسالة المستخدم:
{user_text}

أعد اسم الأداة فقط دون شرح.
"""

    try:

        selected = call_llm(prompt).strip()

        selected = selected.replace("`", "")
        selected = selected.replace('"', "")
        selected = selected.replace("'", "")
        selected = selected.strip()

        if selected in VALID_TOOLS:
            return selected

    except Exception:
        pass

    return route_user_request(user_text)


# ============================================================
# CONTEXT BUILDERS
# ============================================================

def build_health_context():

    df = query_df(
        """
        SELECT recorded_at, systolic, diastolic, glucose,
               glucose_context, steps, sleep_hours, note
        FROM health_readings
        ORDER BY recorded_at DESC
        LIMIT 7
        """
    )

    if df.empty:
        return "لا توجد قراءات صحية مسجلة."

    records = []

    for row in df.itertuples():

        parts = [
            f"التاريخ: {row.recorded_at}"
        ]

        if pd.notna(row.systolic) and pd.notna(row.diastolic):

            parts.append(
                f"ضغط الدم: {int(row.systolic)}/{int(row.diastolic)}"
            )

        if pd.notna(row.glucose):

            parts.append(
                f"السكر: {row.glucose} mg/dL "
                f"(التوقيت: {row.glucose_context})"
            )

        if pd.notna(row.steps):
            parts.append(
                f"الخطوات: {int(row.steps)}"
            )

        if pd.notna(row.sleep_hours):
            parts.append(
                f"النوم: {row.sleep_hours} ساعة"
            )

        if pd.notna(row.note) and row.note:
            parts.append(
                f"ملاحظة: {row.note}"
            )

        records.append(
            " | ".join(parts)
        )

    return "\n".join(records)


def build_knowledge_context(user_text):

    results = bm25_search(
        user_text,
        top_k=3,
    )

    refs = [
        ref
        for ref, score in results
        if score > 0
    ]

    if not refs:

        return (
            "لم يتم العثور على مقاطع مناسبة في قاعدة المعرفة.",
            [],
        )

    passages = []

    for ref in refs:

        passages.append(
            f"[{ref}] {KNOWLEDGE[ref]}"
        )

    return (
        "\n".join(passages),
        refs,
    )


def build_assistant_context(user_text, tool):

    context = []

    refs = []

    if tool == "analyze_health":

        context.append(
            "بيانات السجل الصحي:"
        )

        context.append(
            build_health_context()
        )

    elif tool == "get_daily_schedule":

        context.append(
            "جدول المستخدم:"
        )

        context.append(
            build_daily_schedule_answer()
        )

    elif tool == "activity_guidance":

        context.append(
            "لا توجد بيانات كافية لتحديد القدرة الحركية للمستخدم. "
            "قدم إرشادات عامة فقط، وذكّر المستخدم باتباع تعليمات "
            "مقدم الرعاية الصحية."
        )

    elif tool == "create_reminder":

        context.append(
            "المستخدم يريد إنشاء تذكير. "
            "لم يتم إنشاء التذكير بعد. "
            "وجهه إلى صفحة التذكيرات لإدخال التفاصيل وحفظها."
        )

    elif tool == "request_appointment":

        context.append(
            "المستخدم يريد طلب موعد طبي. "
            "لم يتم حجز أي موعد. "
            "وجهه إلى صفحة المواعيد لتقديم الطلب. "
            "وضح أن الطلب التجريبي لا يؤكد الحجز."
        )

    knowledge_context, refs = build_knowledge_context(
        user_text
    )

    if tool == "knowledge_search":

        context.append(
            "محتوى قاعدة المعرفة:"
        )

        context.append(
            knowledge_context
        )

    return (
        "\n\n".join(context),
        refs,
    )


# ============================================================
# ASSISTANT RESPONSE
# ============================================================

def assistant_reply(user_text):

    tool = llm_select_tool(user_text)

    context, refs = build_assistant_context(
        user_text,
        tool,
    )

    prompt = f"""
رسالة المستخدم:
{user_text}

الأداة المختارة:
{tool}

المعلومات المتاحة من التطبيق:
{context}

اكتب إجابة مناسبة باللغة العربية.

تعليمات:
- لا تخترع بيانات غير موجودة.
- اعتمد على السياق المتاح فقط.
- عند تحليل القراءات، اذكر أنها بيانات مسجلة وليست تشخيصاً.
- لا تقدم حكماً طبياً على الأرقام.
- عند الحديث عن المواعيد، لا تقل إن الموعد تم حجزه.
- عند طلب تذكير، وضح أن المستخدم يحتاج إلى إدخال تفاصيله
  في صفحة التذكيرات.
- إذا كانت قاعدة المعرفة تحتوي على مراجع، أدرج المرجع المناسب.
- لا تذكر تفاصيل تقنية عن الأدوات أو النموذج.
- اجعل الإجابة واضحة ومختصرة ومناسبة لكبار السن.
"""

    try:

        answer = call_llm(prompt)

    except Exception as exc:

        answer = (
            "عذراً، لم أتمكن من الاتصال بالمساعد الذكي حالياً. "
            "يرجى المحاولة مرة أخرى لاحقاً.\n\n"
            f"تفاصيل المشكلة: {str(exc)}"
        )

    return answer, tool, refs, None


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.markdown("## 🌿 ElderDaily AI")

st.sidebar.caption(
    "مساعد ذكي للرعاية اليومية لكبار السن"
)

st.sidebar.write(
    f"مرحباً، {st.session_state['display_name']}"
)

if st.sidebar.button("تسجيل الخروج"):

    st.session_state["authenticated"] = False
    st.session_state["display_name"] = ""

    st.rerun()


page = st.sidebar.radio(
    "التنقل",
    PAGES,
    key="selected_page",
)

st.sidebar.divider()

st.sidebar.caption(
    "نسخة تجريبية ببيانات اصطناعية"
)

st.sidebar.caption(
    "لا تقدم تشخيصاً أو علاجاً طبياً."
)

st.sidebar.divider()

if GENAI_AVAILABLE and resolve_gemini_api_key():

    st.sidebar.success(
        f"المساعد الذكي متصل: {GEMINI_MODEL}"
    )

else:

    st.sidebar.warning(
        "المساعد الذكي غير متصل. تحققي من إعدادات Secrets."
    )


# ============================================================
# DASHBOARD
# ============================================================

if page == "الرئيسية":

    st.markdown(
        f'<div class="main-title">مرحباً بك '
        f'{st.session_state["display_name"]} '
        f'في ElderDaily AI 🌿</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="subtle">'
        'متابعة صحية وروتين يومي في مكان واحد.'
        '</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="notice">'
        'تنبيه: جميع القراءات المعروضة بيانات اصطناعية '
        'لأغراض العرض فقط. لا تستخدم لاتخاذ قرارات طبية.'
        '</div>',
        unsafe_allow_html=True,
    )

    health = query_df(
        "SELECT * FROM health_readings ORDER BY recorded_at DESC"
    )

    reminders = query_df(
        "SELECT * FROM reminders ORDER BY due_at"
    )

    appointments = query_df(
        "SELECT * FROM appointments ORDER BY id DESC"
    )

    latest = health.iloc[0] if not health.empty else None

    c1, c2, c3, c4 = st.columns(4)

    if latest is not None:

        if pd.notna(latest["systolic"]) and pd.notna(latest["diastolic"]):

            c1.metric(
                "آخر ضغط مسجل",
                f"{int(latest.systolic)}/{int(latest.diastolic)}",
            )

        if pd.notna(latest["glucose"]):

            c2.metric(
                "آخر سكر مسجل",
                f"{latest.glucose:g} mg/dL",
            )

        if pd.notna(latest["steps"]):

            c3.metric(
                "عدد الخطوات",
                f"{int(latest.steps):,}",
            )

        if pd.notna(latest["sleep_hours"]):

            c4.metric(
                "النوم",
                f"{latest.sleep_hours:g} ساعة",
            )

    else:

        st.info("لا توجد قراءات بعد.")

    st.subheader("ملخص المتابعة")

    left, right = st.columns(2)

    with left:

        st.markdown("**آخر القراءات**")

        if not health.empty:

            st.dataframe(
                health[
                    [
                        "recorded_at",
                        "systolic",
                        "diastolic",
                        "glucose",
                        "glucose_context",
                    ]
                ]
                .head(7)
                .rename(
                    columns={
                        "recorded_at": "التاريخ",
                        "systolic": "الضغط الانقباضي",
                        "diastolic": "الضغط الانبساطي",
                        "glucose": "السكر",
                        "glucose_context": "توقيت القياس",
                    }
                ),
                width="stretch",
                hide_index=True,
            )

    with right:

        st.markdown("**التذكيرات القادمة**")

        if not reminders.empty:

            st.dataframe(
                reminders[
                    ["title", "due_at", "status"]
                ]
                .head(6)
                .rename(
                    columns={
                        "title": "التذكير",
                        "due_at": "الموعد",
                        "status": "الحالة",
                    }
                ),
                width="stretch",
                hide_index=True,
            )

        else:

            st.info("لا توجد تذكيرات.")

    st.subheader("اتجاه قراءات الضغط والسكر")

    if len(health) > 1:

        chart_df = health.sort_values(
            "recorded_at"
        )

        pressure_df = chart_df.dropna(
            subset=["systolic", "diastolic"]
        )

        if not pressure_df.empty:

            fig = px.line(
                pressure_df,
                x="recorded_at",
                y=["systolic", "diastolic"],
                markers=True,
                title="قراءات ضغط الدم عبر الأيام",
            )

            fig.update_layout(
                legend_title_text="نوع القراءة",
                xaxis_title="التاريخ",
                yaxis_title="mmHg",
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
            )

        glucose_df = chart_df.dropna(
            subset=["glucose"]
        )

        if not glucose_df.empty:

            fig2 = px.line(
                glucose_df,
                x="recorded_at",
                y="glucose",
                markers=True,
                title="قراءات سكر الدم عبر الأيام",
            )

            fig2.update_layout(
                xaxis_title="التاريخ",
                yaxis_title="mg/dL",
            )

            st.plotly_chart(
                fig2,
                use_container_width=True,
            )

    st.subheader("تنبيهات المتابعة")

    if latest is not None:

        st.info(
            "يعرض النظام القراءات مقارنةً بالأهداف الشخصية "
            "التي يحددها مقدم الرعاية. لم تُضبط أهداف طبية "
            "شخصية في هذه النسخة، لذلك لا يصدر النظام حكماً طبياً."
        )

    st.caption(
        f"طلبات المواعيد المسجلة: {len(appointments)}"
    )


# ============================================================
# HEALTH LOG
# ============================================================

elif page == "السجل الصحي":

    st.title("السجل الصحي")

    st.markdown(
        "أدخل قراءة جديدة كما ظهرت في جهاز القياس. "
        "تأكد من الوحدة وتوقيت القياس."
    )

    with st.form("health_form"):

        col1, col2 = st.columns(2)

        with col1:

            reading_date = st.date_input(
                "تاريخ القياس",
                value=date.today(),
            )

            systolic = st.number_input(
                "الضغط الانقباضي (mmHg)",
                min_value=0,
                max_value=300,
                value=0,
            )

            diastolic = st.number_input(
                "الضغط الانبساطي (mmHg)",
                min_value=0,
                max_value=200,
                value=0,
            )

            glucose = st.number_input(
                "سكر الدم (mg/dL)",
                min_value=0.0,
                max_value=1000.0,
                value=0.0,
            )

        with col2:

            glucose_context = st.selectbox(
                "توقيت قياس السكر",
                [
                    "غير محدد",
                    "صائم",
                    "قبل الطعام",
                    "بعد الطعام",
                    "قبل النوم",
                ],
            )

            steps = st.number_input(
                "عدد الخطوات",
                min_value=0,
                max_value=100000,
                value=0,
            )

            sleep = st.number_input(
                "ساعات النوم",
                min_value=0.0,
                max_value=24.0,
                value=0.0,
                step=0.5,
            )

            note = st.text_input(
                "ملاحظة اختيارية"
            )

        submitted = st.form_submit_button(
            "حفظ القراءة",
            type="primary",
        )

        if submitted:

            if systolic == 0 and diastolic == 0 and glucose == 0:

                st.error(
                    "أدخل قراءة واحدة على الأقل قبل الحفظ."
                )

            else:

                execute(
                    """
                    INSERT INTO health_readings
                    (recorded_at,systolic,diastolic,glucose,
                     glucose_context,steps,sleep_hours,note)
                    VALUES (?,?,?,?,?,?,?,?)
                    """,
                    (
                        reading_date.isoformat(),
                        systolic or None,
                        diastolic or None,
                        glucose or None,
                        glucose_context,
                        steps,
                        sleep,
                        note,
                    ),
                )

                st.success(
                    "تم حفظ القراءة في السجل التجريبي."
                )

                st.rerun()

    st.subheader("سجل القراءات")

    df = query_df(
        "SELECT * FROM health_readings ORDER BY recorded_at DESC"
    )

    st.dataframe(
        df.rename(
            columns={
                "recorded_at": "التاريخ",
                "systolic": "الضغط الانقباضي",
                "diastolic": "الضغط الانبساطي",
                "glucose": "السكر",
                "glucose_context": "توقيت السكر",
                "steps": "الخطوات",
                "sleep_hours": "النوم",
                "note": "ملاحظات",
                "id": "رقم",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    st.caption(
        "لا يفسر التطبيق القراءات على أنها تشخيص. "
        "يجب تفسيرها وفق السياق والخطة الشخصية."
    )


# ============================================================
# AI ASSISTANT
# ============================================================

elif page == "المساعد الذكي":

    st.title("المساعد الذكي")

    st.markdown(
        "اسأل المساعد عن قراءاتك الصحية أو جدولك اليومي "
        "أو التذكيرات أو المعلومات الصحية المتاحة."
    )

    st.markdown(
        '<div class="notice">'
        'المساعد يستخدم نموذج ذكاء اصطناعي لصياغة الإجابات '
        'بالاعتماد على بيانات التطبيق وقاعدة المعرفة. '
        'لا يقدم تشخيصاً أو علاجاً طبياً.'
        '</div>',
        unsafe_allow_html=True,
    )

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # Display previous messages.
    for i, item in enumerate(
        st.session_state.chat_history
    ):

        with st.chat_message("user"):
            st.write(item["user"])

        with st.chat_message("assistant"):

            st.write(item["answer"])

            if item.get("refs"):

                st.caption(
                    "المراجع: "
                    + "، ".join(item["refs"])
                )

            st.caption(
                "الأداة التجريبية: "
                + item["tool"]
            )

            if item["tool"] == "analyze_health":

                st.button(
                    "📊 عرض السجل الصحي",
                    key=f"view_health_{i}",
                    on_click=navigate_to_page,
                    args=("السجل الصحي",),
                    type="primary",
                )

            elif item["tool"] == "create_reminder":

                st.button(
                    "🔔 إنشاء التذكير",
                    key=f"go_reminders_{i}",
                    on_click=navigate_to_page,
                    args=("التذكيرات",),
                    type="primary",
                )

            elif item["tool"] == "request_appointment":

                st.button(
                    "📅 الانتقال إلى المواعيد",
                    key=f"go_appointments_{i}",
                    on_click=navigate_to_page,
                    args=("المواعيد",),
                    type="primary",
                )

    user_text = st.chat_input(
        "مثال: ما آخر قراءة للضغط؟ أو كيف أطلب موعداً؟"
    )

    if user_text:

        with st.spinner("المساعد يفكر في إجابتك..."):

            answer, tool, refs, _ = assistant_reply(
                user_text
            )

        st.session_state.chat_history.append(
            {
                "user": user_text,
                "answer": answer,
                "tool": tool,
                "refs": refs,
            }
        )

        execute(
            """
            INSERT INTO chat_log
            (created_at,user_text,assistant_text,tool_name)
            VALUES (?,?,?,?)
            """,
            (
                datetime.now().isoformat(timespec="seconds"),
                user_text,
                answer,
                tool,
            ),
        )

        st.rerun()

    st.markdown("**جرّب أحد الأمثلة:**")

    examples = [
        "ما آخر قراءة للضغط والسكر؟",
        "ما مواعيدي وأنشطتي اليوم؟",
        "ذكرني بقياس الضغط",
        "أريد طلب موعد مع طبيب",
        "ما المعلومات المتوفرة عن دفع الفواتير؟",
        "أريد أن أبدأ المشي",
    ]

    cols = st.columns(2)

    for i, example in enumerate(examples):

        if cols[i % 2].button(
            example,
            key=f"example_{i}",
            width="stretch",
        ):

            with st.spinner("المساعد يفكر في إجابتك..."):

                answer, tool, refs, _ = assistant_reply(
                    example
                )

            st.session_state.chat_history.append(
                {
                    "user": example,
                    "answer": answer,
                    "tool": tool,
                    "refs": refs,
                }
            )

            execute(
                """
                INSERT INTO chat_log
                (created_at,user_text,assistant_text,tool_name)
                VALUES (?,?,?,?)
                """,
                (
                    datetime.now().isoformat(timespec="seconds"),
                    example,
                    answer,
                    tool,
                ),
            )

            st.rerun()


# ============================================================
# REMINDERS
# ============================================================

elif page == "التذكيرات":

    st.title("التذكيرات")

    st.markdown(
        "أنشئ تذكيرات لدفع الفواتير أو الروتين اليومي "
        "أو القياسات أو الدواء حسب الوصفة المعتمدة."
    )

    with st.form("reminder_form"):

        title = st.text_input(
            "عنوان التذكير",
            placeholder="مثال: دفع فاتورة الكهرباء",
        )

        category = st.selectbox(
            "نوع التذكير",
            [
                "فواتير",
                "قياس صحي",
                "دواء",
                "موعد",
                "روتين يومي",
                "نشاط",
            ],
        )

        due_date = st.date_input(
            "التاريخ",
            value=date.today(),
        )

        due_time = st.time_input(
            "الوقت"
        )

        submitted = st.form_submit_button(
            "إضافة التذكير",
            type="primary",
        )

        if submitted:

            if not title.strip():

                st.error(
                    "اكتب عنوان التذكير."
                )

            else:

                due_at = datetime.combine(
                    due_date,
                    due_time,
                ).isoformat(timespec="minutes")

                create_reminder(
                    title.strip(),
                    due_at,
                    category,
                )

                st.success(
                    "تمت إضافة التذكير."
                )

                st.rerun()

    df = query_df(
        "SELECT * FROM reminders ORDER BY due_at"
    )

    if not df.empty:

        st.subheader("قائمة التذكيرات")

        for row in df.itertuples():

            c1, c2, c3 = st.columns([5, 2, 2])

            c1.write(
                f"**{row.title}**"
            )

            c1.caption(
                f"{row.category} — {row.due_at}"
            )

            c2.write(
                row.status
            )

            if row.status != "مكتمل":

                if c3.button(
                    "تم الإنجاز",
                    key=f"done_{row.id}",
                ):

                    mark_reminder_done(
                        row.id
                    )

                    st.rerun()

    else:

        st.info(
            "لا توجد تذكيرات حالياً."
        )


# ============================================================
# APPOINTMENTS
# ============================================================

elif page == "المواعيد":

    st.title("طلبات المواعيد")

    st.markdown(
        '<div class="notice">'
        'هذه صفحة طلبات تجريبية. لا يوجد اتصال بمستشفى أو منصة حجز، '
        'ولا يعني تسجيل الطلب تأكيد الموعد.'
        '</div>',
        unsafe_allow_html=True,
    )

    with st.form("appointment_form"):

        specialty = st.selectbox(
            "التخصص المطلوب",
            [
                "طب الأسرة",
                "الباطنية",
                "القلب",
                "السكري والغدد",
                "العيون",
                "العظام",
                "أخرى",
            ],
        )

        preferred_date = st.date_input(
            "التاريخ المفضل",
            value=date.today() + timedelta(days=1),
        )

        notes = st.text_area(
            "ملاحظات أو وقت مفضل (اختياري)"
        )

        submitted = st.form_submit_button(
            "إرسال طلب الموعد",
            type="primary",
        )

        if submitted:

            request_appointment(
                specialty,
                preferred_date,
                notes,
            )

            st.success(
                "تم تسجيل طلب الموعد في العرض التجريبي. "
                "لم يتم تأكيد الحجز."
            )

            st.rerun()

    df = query_df(
        "SELECT * FROM appointments ORDER BY id DESC"
    )

    st.subheader("سجل الطلبات")

    if not df.empty:

        st.dataframe(
            df.rename(
                columns={
                    "specialty": "التخصص",
                    "requested_at": "وقت الطلب",
                    "preferred_date": "التاريخ المفضل",
                    "notes": "ملاحظات",
                    "status": "الحالة",
                    "id": "رقم الطلب",
                }
            ),
            width="stretch",
            hide_index=True,
        )

    else:

        st.info(
            "لم يتم تسجيل طلبات بعد."
        )


# ============================================================
# KNOWLEDGE BASE
# ============================================================

elif page == "قاعدة المعرفة":

    st.title("قاعدة المعرفة والاستشهادات")

    st.markdown(
        "ابحث في المقاطع العربية، واعرض المرجع "
        "الذي استندت إليه النتيجة."
    )

    q = st.text_input(
        "اكتب سؤالاً للبحث",
        placeholder="مثال: كيف أسجل قياس الضغط؟",
    )

    if q:

        results = bm25_search(
            q,
            top_k=5,
        )

        matched = False

        for ref, score in results:

            if score > 0:

                matched = True

                with st.expander(
                    f"{ref} — درجة المطابقة: {score:.3f}"
                ):

                    st.write(
                        KNOWLEDGE[ref]
                    )

                    st.caption(
                        f"المرجع: [{ref}]"
                    )

        if not matched:

            st.info(
                "لم يتم العثور على تطابق بالكلمات المفتاحية. "
                "جرّب صياغة أخرى."
            )

    st.subheader("المقاطع المتاحة")

    for ref, passage in KNOWLEDGE.items():

        st.markdown(
            f"**[{ref}]** {passage}"
        )

    st.caption(
        "البحث الحالي BM25 مبسط للكلمات العربية. "
        "لا توجد Embeddings أو Vector Search فعلية في هذه النسخة."
    )


# ============================================================
# FOOTER
# ============================================================

st.sidebar.divider()

st.sidebar.caption(
    "ElderDaily AI | نموذج أولي تعليمي"
)
