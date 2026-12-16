GEMINI_API_KEY = "AQ.Ab8RN6LDURK51fyCKgtiBs0SOlcoiB-Shf1SpLh_FRTM3Dmi3A"


import json
import math
import re
import sqlite3
from contextlib import closing
from datetime import date, datetime, time, timedelta
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

# Optional SDKs (handled gracefully if one isn't installed)
try:
    from google import genai
    from google.genai import types
    GENAI_AVAILABLE = True
except ImportError:
    GENAI_AVAILABLE = False

try:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False


st.set_page_config(
    page_title="ElderDaily AI",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# ElderDaily AI — Arabic-first Streamlit Live Demo
# Demo data only. Not a medical device or diagnostic system.
# ============================================================

APP_DIR = Path(__file__).parent
DB_PATH = APP_DIR / "elderdaily_demo.db"

PROJECT_NAME = "ElderDaily AI"
GEMINI_MODEL = "gemini-2.5-flash"
LOCAL_MODEL_NAME = "Qwen/Qwen3-0.6B"

st.markdown(
    """
    <style>
    html, body, [class*="css"] { direction: rtl; text-align: right; }
    [data-testid="stSidebar"] { direction: rtl; }
    [data-testid="stMetric"] { direction: rtl; }
    .main-title { font-size: 2rem; font-weight: 800; color: #176B5B; }
    .subtle { color: #64748b; font-size: .92rem; }
    .notice {
        background: #fff7e6; border-right: 5px solid #e0a12d;
        padding: 12px 16px; border-radius: 8px; margin: 8px 0 18px 0;
    }
    .success-note {
        background: #eaf7f1; border-right: 5px solid #24966d;
        padding: 12px 16px; border-radius: 8px; margin: 8px 0 18px 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ------------------------- Database -------------------------

def db():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def query_df(sql, params=()):
    with closing(db()) as con:
        return pd.read_sql_query(sql, con, params=params)


def execute(sql, params=()):
    with closing(db()) as con:
        with con:
            cur = con.execute(sql, params)
            return cur.lastrowid


def init_db():
    with closing(db()) as con:
        with con:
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
                    status TEXT NOT NULL DEFAULT 'مجدول',
                    details TEXT DEFAULT '',
                    repeat_daily INTEGER NOT NULL DEFAULT 0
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
                    tool_name TEXT,
                    token_count INTEGER
                );
                """
            )

            # Safe migrations for older demo DBs
            reminder_columns = {row[1] for row in con.execute("PRAGMA table_info(reminders)")}
            if "details" not in reminder_columns:
                con.execute("ALTER TABLE reminders ADD COLUMN details TEXT DEFAULT ''")
            if "repeat_daily" not in reminder_columns:
                con.execute("ALTER TABLE reminders ADD COLUMN repeat_daily INTEGER NOT NULL DEFAULT 0")

            chat_columns = {row[1] for row in con.execute("PRAGMA table_info(chat_log)")}
            if "token_count" not in chat_columns:
                con.execute("ALTER TABLE chat_log ADD COLUMN token_count INTEGER")

            # Seed health readings & initial reminders once
            count = con.execute("SELECT COUNT(*) FROM health_readings").fetchone()[0]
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
                    (recorded_at,systolic,diastolic,glucose,glucose_context,steps,sleep_hours)
                    VALUES (?,?,?,?,?,?,?)
                    """,
                    [
                        (str(d), s, dia, g, ctx, steps, sleep)
                        for d, s, dia, g, ctx, steps, sleep in sample
                    ],
                )

                now = datetime.now()
                reminders = [
                    ("قياس ضغط الدم", (now + timedelta(hours=2)).isoformat(timespec="minutes"), "قياس صحي", 1),
                    ("تناول الدواء حسب الوصفة", (now + timedelta(hours=4)).isoformat(timespec="minutes"), "دواء", 1),
                ]
                con.executemany(
                    "INSERT INTO reminders(title,due_at,category,repeat_daily) VALUES (?,?,?,?)",
                    reminders,
                )

            activity_count = con.execute("SELECT COUNT(*) FROM daily_activities").fetchone()[0]
            if activity_count == 0:
                today = date.today()
                activities = [
                    ("نشاط يومي خفيف", datetime.combine(today, time(9, 0)).isoformat(timespec="minutes"), "مجدول"),
                    ("وقت للراحة", datetime.combine(today, time(14, 0)).isoformat(timespec="minutes"), "مجدول"),
                ]
                con.executemany(
                    "INSERT INTO daily_activities(title,scheduled_at,status) VALUES (?,?,?)",
                    activities,
                )


init_db()


# ------------------------- Demo sign-in screen -------------------------

if "authenticated" not in st.session_state:
    st.session_state["authenticated"] = False
if "display_name" not in st.session_state:
    st.session_state["display_name"] = ""

if not st.session_state["authenticated"]:
    st.markdown(
        '<div class="main-title">مرحباً بك في ElderDaily AI 🌿</div>',
        unsafe_allow_html=True,
    )
    st.markdown("### تسجيل الدخول")
    st.write("أدخل اسمك وكلمة المرور للانتقال إلى لوحة الرعاية اليومية.")
    with st.form("demo_login_form"):
        login_name = st.text_input("الاسم", placeholder="اكتب اسمك")
        login_password = st.text_input(
            "كلمة المرور", type="password", placeholder="أدخل كلمة المرور"
        )
        login_submit = st.form_submit_button("دخول", type="primary")
    st.caption(
        "نسخة تجريبية: هذه الشاشة لا تنشئ حساباً حقيقياً ولا تتحقق من كلمة المرور. "
        "لا تستخدم كلمة مرورك الشخصية هنا. يلزم ربط نظام مصادقة آمن قبل الإطلاق الفعلي."
    )
    if login_submit:
        if not login_name.strip() or not login_password:
            st.error("يرجى إدخال الاسم وكلمة المرور.")
        else:
            st.session_state["display_name"] = login_name.strip()
            st.session_state["authenticated"] = True
            st.rerun()
    st.stop()


# ------------------------- Navigation helpers -------------------------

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


# ------------------------- Knowledge base / RAG -------------------------

KNOWLEDGE = {
    "H01.1": "ينبغي تسجيل قياسات ضغط الدم مع التاريخ والوقت ووضعية القياس، ومراجعة الاتجاهات مع مقدم الرعاية الصحية.",
    "H02.1": "تفسير قراءة سكر الدم يعتمد على توقيت القياس، مثل الصيام أو ما بعد الطعام، وعلى الخطة الشخصية التي وضعها مقدم الرعاية.",
    "H03.1": "يجب تناول الأدوية وفق الوصفة الطبية المعتمدة، ولا ينبغي للمساعد تغيير الجرعة أو توقيت الدواء من تلقاء نفسه.",
    "H04.1": "يمكن للمستخدم إنشاء تذكير بقياس الضغط أو السكر، أو بتناول الدواء وفق الوصفة الطبية المعتمدة.",
    "H05.1": "يمكن للمستخدم طلب موعد طبي وتحديد التخصص والتاريخ المفضل، لكن تأكيد الحجز يتطلب الاتصال بمزود المواعيد.",
    "H06.1": "يمكن اقتراح نشاط بدني عام مثل المشي الخفيف عندما يكون مناسباً لقدرة المستخدم وتوجيهات مقدم الرعاية الصحية.",
    "H07.1": "إذا ظهرت أعراض شديدة أو مفاجئة مثل ألم الصدر أو صعوبة التنفس أو فقدان الوعي، يجب طلب المساعدة الطبية الطارئة فوراً.",
    "H08.1": "يمكن عرض ملخص يومي للقياسات والتذكيرات والأنشطة التي سجلها المستخدم.",
}


def normalize_ar(text):
    text = re.sub(r"[\u064B-\u065F\u0670\u0640]", "", text)
    text = re.sub(r"[إأآا]", "ا", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip().lower()


def tokenize(text):
    text = normalize_ar(text)
    return re.findall(r"[\w]+", text, flags=re.UNICODE)


def bm25_search(question, top_k=3):
    docs = {ref: tokenize(txt) for ref, txt in KNOWLEDGE.items()}
    q = tokenize(question)
    n = len(docs)
    avgdl = sum(len(x) for x in docs.values()) / max(n, 1)
    k1, b = 1.5, 0.75
    scored = []

    for ref, words in docs.items():
        score = 0.0
        for term in q:
            tf = words.count(term)
            df = sum(term in d for d in docs.values())
            if tf:
                idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
                score += idf * (tf * (k1 + 1)) / (
                    tf + k1 * (1 - b + b * len(words) / max(avgdl, 0.01))
                )
        scored.append((ref, score))

    return sorted(scored, key=lambda x: x[1], reverse=True)[:top_k]


def citation_check(answer, refs):
    cited = re.findall(r"\[(.*?)\]", answer)
    checks = {
        "Cited": bool(cited),
        "Exists": bool(cited) and all(r in KNOWLEDGE for r in cited),
        "Given": bool(cited) and all(r in refs for r in cited),
    }
    checks["Supports"] = checks["Exists"] and all(
        any(
            token in normalize_ar(KNOWLEDGE[r])
            for token in tokenize(answer)
            if len(token) > 3
        )
        for r in cited
    )
    return checks


# ------------------------- Core Database Actions -------------------------

def create_reminder(title, due_at, category="روتين يومي", details="", repeat_daily=False):
    rid = execute(
        """
        INSERT INTO reminders(title,due_at,category,status,details,repeat_daily)
        VALUES (?,?,?,'مجدول',?,?)
        """,
        (title, due_at, category, details, int(repeat_daily)),
    )
    return {"status": "success", "reminder_id": rid}


def request_appointment(specialty, preferred_date, notes=""):
    aid = execute(
        """
        INSERT INTO appointments(specialty,requested_at,preferred_date,notes,status)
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
    return {"status": "request_created", "appointment_id": aid}


def mark_reminder_done(reminder_id):
    row = query_df("SELECT * FROM reminders WHERE id=?", (reminder_id,))
    if row.empty:
        return

    reminder = row.iloc[0]
    if int(reminder.get("repeat_daily", 0)) == 1:
        current_due = datetime.fromisoformat(str(reminder["due_at"]))
        next_due = current_due + timedelta(days=1)
        now = datetime.now()
        while next_due <= now:
            next_due += timedelta(days=1)
        execute(
            "UPDATE reminders SET due_at=?, status='مجدول' WHERE id=?",
            (next_due.isoformat(timespec="minutes"), reminder_id),
        )
    else:
        execute("UPDATE reminders SET status='مكتمل' WHERE id=?", (reminder_id,))


def mark_activity_done(activity_id):
    execute(
        "UPDATE daily_activities SET status='مكتمل' WHERE id=?",
        (activity_id,),
    )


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
        sections.append("**المواعيد الطبية:** لا توجد مواعيد مسجلة لهذا اليوم.")
    else:
        lines = [
            f"• {row.specialty} — {row.preferred_date} ({row.status})"
            for row in appointments.itertuples()
        ]
        sections.append("**المواعيد الطبية:**\n" + "\n".join(lines))

    if reminders.empty:
        sections.append("**التذكيرات:** لا توجد تذكيرات مسجلة لهذا اليوم.")
    else:
        lines = [
            f"• {row.title} — {row.due_at[11:16]} ({row.status})"
            for row in reminders.itertuples()
        ]
        sections.append("**التذكيرات:**\n" + "\n".join(lines))

    if activities.empty:
        sections.append("**الأنشطة اليومية:** لا توجد أنشطة مسجلة لهذا اليوم.")
    else:
        lines = [
            f"• {row.title} — {row.scheduled_at[11:16]} ({row.status})"
            for row in activities.itertuples()
        ]
        sections.append("**الأنشطة اليومية:**\n" + "\n".join(lines))

    return "\n\n".join(sections)


# ------------------------- LLM Backends -------------------------

SYSTEM_INSTRUCTION = """
أنت "ElderDaily AI"، مساعد ذكي للرعاية اليومية لكبار السن باللغة العربية.
قواعد صارمة يجب الالتزام بها دائماً:
1. لست طبيباً ولا تقدم تشخيصاً طبياً أو تغير جرعات الأدوية من تلقاء نفسك.
2. استخدم الأدوات المتاحة لجلب القراءات الصحية أو جدول اليوم أو إنشاء تذكير أو طلب موعد أو البحث في قاعدة المعرفة قبل الإجابة.
3. إذا طلب المستخدم إنشاء تذكير وحدد العنوان والوقت (أو وقتاً تقريبياً مثل "بعد ساعتين" أو "الساعة 6 مساءً")، نفّذ أداة إنشاء التذكير مباشرة باستخدام الوقت الحالي المرفق في الرسالة.
4. إذا طلب المستخدم حجز/طلب موعد طبي وحدد التخصص والتاريخ، نفّذ أداة طلب الموعد مباشرة وأوضح أن الطلب تجريبي وغير مؤكد.
5. عند الاعتماد على معلومة من قاعدة المعرفة، اذكر رمز المرجع بين معقوفين مثل [H01.1].
6. إذا ذكر المستخدم أعراضاً طارئة (ألم صدر، صعوبة تنفس، فقدان وعي)، انصحه فوراً بطلب الطوارئ [H07.1].
7. خاطب المستخدم بلطف ووضوح وبجمل قصيرة مناسبة لكبار السن.
"""


@st.cache_resource
def get_gemini_client():
    if not GENAI_AVAILABLE:
        return None
    api_key = st.secrets.get("GEMINI_API_KEY", "")
    if not api_key:
        return None
    return genai.Client(api_key=api_key)


@st.cache_resource(show_spinner="جاري تحميل نموذج Qwen المحلي لأول مرة...")
def load_local_qwen():
    if not TRANSFORMERS_AVAILABLE:
        return None, None, "مكتبة transformers غير مثبتة."
    try:
        tokenizer = AutoTokenizer.from_pretrained(LOCAL_MODEL_NAME)
        model = AutoModelForCausalLM.from_pretrained(
            LOCAL_MODEL_NAME,
            torch_dtype="auto",
            device_map="auto",
        )
        return tokenizer, model, None
    except Exception as exc:
        return None, None, str(exc)


def gemini_assistant_reply(user_text: str, history: list):
    client = get_gemini_client()
    called_tools = []
    cited_refs = []

    def get_latest_health() -> str:
        """جلب آخر 7 قراءات صحية (ضغط الدم، سكر الدم، الخطوات، النوم) من السجل الصحي."""
        called_tools.append("analyze_health")
        df = query_df("SELECT * FROM health_readings ORDER BY recorded_at DESC LIMIT 7")
        if df.empty:
            return json.dumps({"status": "empty", "message": "لا توجد قراءات مسجلة."}, ensure_ascii=False)
        return df.to_json(orient="records", force_ascii=False)

    def get_daily_schedule() -> str:
        """جلب ملخص المواعيد الطبية والتذكيرات والأنشطة اليومية لليوم الحالي."""
        called_tools.append("get_daily_schedule")
        return build_daily_schedule_answer()

    def add_reminder(title: str, due_at: str, category: str = "روتين يومي", repeat_daily: bool = False) -> str:
        """إنشاء تذكير جديد وحفظه في قاعدة البيانات.
        title: عنوان التذكير
        due_at: وقت التذكير بصيغة ISO مثل 2026-12-16T18:00
        category: تصنيف التذكير مثل دواء أو قياس صحي أو روتين يومي
        repeat_daily: True للتكرار اليومي و False لمرة واحدة
        """
        called_tools.append("create_reminder")
        res = create_reminder(title=title, due_at=due_at, category=category, repeat_daily=repeat_daily)
        return json.dumps(res, ensure_ascii=False)

    def add_appointment_request(specialty: str, preferred_date: str, notes: str = "") -> str:
        """تسجيل طلب موعد طبي تجريبي جديد (غير مؤكد).
        specialty: التخصص الطبي مثل باطنية أو قلب أو عيون
        preferred_date: التاريخ المفضل بصيغة YYYY-MM-DD
        notes: ملاحظات إضافية اختيارية
        """
        called_tools.append("request_appointment")
        res = request_appointment(specialty=specialty, preferred_date=preferred_date, notes=notes)
        return json.dumps(res, ensure_ascii=False)

    def search_knowledge(question: str) -> str:
        """البحث في قاعدة المعرفة الطبية الإرشادية المعتمدة للتطبيق."""
        called_tools.append("knowledge_search")
        results = bm25_search(question, top_k=3)
        hits = []
        for ref, score in results:
            if score > 0:
                cited_refs.append(ref)
                hits.append({"ref": ref, "score": round(score, 3), "text": KNOWLEDGE[ref]})
        return json.dumps(hits, ensure_ascii=False)

    # Build conversation contents from recent history
    contents = []
    for item in history[-6:]:
        contents.append(types.Content(role="user", parts=[types.Part.from_text(text=item["user"])]))
        contents.append(types.Content(role="model", parts=[types.Part.from_text(text=item["answer"])]))

    now_str = datetime.now().isoformat(timespec="minutes")
    user_prompt = f"[الوقت والتاريخ الحالي: {now_str} | اسم المستخدم: {st.session_state['display_name']}]\n{user_text}"
    contents.append(types.Content(role="user", parts=[types.Part.from_text(text=user_prompt)]))

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            tools=[
                get_latest_health,
                get_daily_schedule,
                add_reminder,
                add_appointment_request,
                search_knowledge,
            ],
            temperature=0.3,
        ),
    )

    answer = (response.text or "").strip() or "تم تنفيذ الطلب."
    token_total = getattr(response.usage_metadata, "total_token_count", None)
    primary_tool = called_tools[-1] if called_tools else "gemini_llm"
    return answer, primary_tool, list(dict.fromkeys(cited_refs)), token_total


def local_qwen_assistant_reply(user_text: str):
    tokenizer, model, err = load_local_qwen()
    if model is None:
        return (
            f"تعذر تشغيل النموذج المحلي ({err}). أضف GEMINI_API_KEY في ملف secrets.toml لاستخدام Gemini API.",
            "llm_unavailable",
            [],
            None,
        )

    # Context-stuffed RAG + live DB state (reliable for 0.6B local models)
    kb_hits = bm25_search(user_text, top_k=2)
    refs = [ref for ref, score in kb_hits if score > 0]
    kb_context = "\n".join(f"[{r}]: {KNOWLEDGE[r]}" for r in refs) or "لا يوجد"

    health_df = query_df("SELECT * FROM health_readings ORDER BY recorded_at DESC LIMIT 3")
    health_context = health_df.to_json(orient="records", force_ascii=False) if not health_df.empty else "لا توجد قراءات"
    schedule_context = build_daily_schedule_answer()

    messages = [
        {"role": "system", "content": SYSTEM_INSTRUCTION},
        {
            "role": "user",
            "content": (
                f"--- قاعدة المعرفة ---\n{kb_context}\n\n"
                f"--- آخر القراءات الصحية ---\n{health_context}\n\n"
                f"--- جدول اليوم ---\n{schedule_context}\n\n"
                f"سؤال المستخدم: {user_text}"
            ),
        },
    ]

    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    inputs = tokenizer([prompt_text], return_tensors="pt").to(model.device)
    token_count = int(inputs.input_ids.shape[1])

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=300,
            temperature=0.4,
            do_sample=True,
        )
    generated_ids = outputs[0][len(inputs.input_ids[0]):]
    answer = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
    return answer, "local_qwen_llm", refs, token_count


def assistant_reply(user_text: str, history: list):
    """Route to Gemini API with native tool calling if configured, else local Qwen."""
    if get_gemini_client() is not None:
        try:
            return gemini_assistant_reply(user_text, history)
        except Exception as exc:
            return f"حدث خطأ أثناء الاتصال بنموذج Gemini: {exc}", "llm_error", [], None
    return local_qwen_assistant_reply(user_text)


# ------------------------- Sidebar -------------------------

st.sidebar.markdown("## 🌿 ElderDaily AI")
st.sidebar.caption("مساعد ذكي للرعاية اليومية لكبار السن")
st.sidebar.write(f"مرحباً، {st.session_state['display_name']}")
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
active_backend = f"Gemini ({GEMINI_MODEL})" if get_gemini_client() else f"محلي ({LOCAL_MODEL_NAME})"
st.sidebar.caption(f"محرك الذكاء الاصطناعي: {active_backend}")
st.sidebar.caption("نسخة تجريبية ببيانات اصطناعية")
st.sidebar.caption("لا تقدم تشخيصاً أو علاجاً طبياً.")


# ------------------------- Dashboard -------------------------

if page == "الرئيسية":
    st.markdown(
        f'<div class="main-title">مرحباً بك {st.session_state["display_name"]} في ElderDaily AI 🌿</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="subtle">متابعة صحية وروتين يومي في مكان واحد.</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="notice">تنبيه: جميع القراءات المعروضة بيانات اصطناعية لأغراض العرض فقط. '
        'لا تستخدم لاتخاذ قرارات طبية.</div>',
        unsafe_allow_html=True,
    )

    health = query_df("SELECT * FROM health_readings ORDER BY recorded_at DESC")
    reminders = query_df("SELECT * FROM reminders ORDER BY due_at")
    appointments = query_df("SELECT * FROM appointments ORDER BY id DESC")

    latest = health.iloc[0] if not health.empty else None
    c1, c2, c3, c4 = st.columns(4)

    if latest is not None:
        if pd.notna(latest["systolic"]) and pd.notna(latest["diastolic"]):
            c1.metric("آخر ضغط مسجل", f"{int(latest.systolic)}/{int(latest.diastolic)}")
        if pd.notna(latest["glucose"]):
            c2.metric("آخر سكر مسجل", f"{latest.glucose:g} mg/dL")
        if pd.notna(latest["steps"]):
            c3.metric("عدد الخطوات", f"{int(latest.steps):,}")
        if pd.notna(latest["sleep_hours"]):
            c4.metric("النوم", f"{latest.sleep_hours:g} ساعة")
    else:
        st.info("لا توجد قراءات بعد.")

    st.subheader("ملخص المتابعة")
    left, right = st.columns(2)

    with left:
        st.markdown("**آخر القراءات**")
        if not health.empty:
            st.dataframe(
                health[["recorded_at", "systolic", "diastolic", "glucose", "glucose_context"]]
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
                use_container_width=True,
                hide_index=True,
            )

    with right:
        st.markdown("**التذكيرات القادمة**")
        if not reminders.empty:
            st.dataframe(
                reminders[["title", "due_at", "status"]]
                .head(6)
                .rename(
                    columns={
                        "title": "التذكير",
                        "due_at": "الموعد",
                        "status": "الحالة",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("لا توجد تذكيرات.")

    st.subheader("اتجاه قراءات الضغط والسكر")
    if len(health) > 1:
        chart_df = health.sort_values("recorded_at")

        pressure_df = chart_df.dropna(subset=["systolic", "diastolic"])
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
            st.plotly_chart(fig, use_container_width=True)

        glucose_df = chart_df.dropna(subset=["glucose"])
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
            st.plotly_chart(fig2, use_container_width=True)

    st.subheader("تنبيهات المتابعة")
    if latest is not None:
        st.info(
            "يعرض النظام القراءات مقارنةً بالأهداف الشخصية التي يحددها مقدم الرعاية. "
            "لم تُضبط أهداف طبية شخصية في هذه النسخة، لذلك لا يصدر النظام حكماً طبياً على الأرقام."
        )

    st.caption(f"طلبات المواعيد المسجلة: {len(appointments)}")


# ------------------------- Health log -------------------------

elif page == "السجل الصحي":
    st.title("السجل الصحي")
    st.markdown("أدخل قراءة جديدة كما ظهرت في جهاز القياس. تأكد من الوحدة وتوقيت القياس.")

    with st.form("health_form"):
        col1, col2 = st.columns(2)

        with col1:
            reading_date = st.date_input("تاريخ القياس", value=date.today())
            systolic = st.number_input("الضغط الانقباضي (mmHg)", min_value=0, max_value=300, value=0)
            diastolic = st.number_input("الضغط الانبساطي (mmHg)", min_value=0, max_value=200, value=0)
            glucose = st.number_input("سكر الدم (mg/dL)", min_value=0.0, max_value=1000.0, value=0.0)

        with col2:
            glucose_context = st.selectbox(
                "توقيت قياس السكر",
                ["غير محدد", "صائم", "قبل الطعام", "بعد الطعام", "قبل النوم"],
            )
            steps = st.number_input("عدد الخطوات", min_value=0, max_value=100000, value=0)
            sleep = st.number_input("ساعات النوم", min_value=0.0, max_value=24.0, value=0.0, step=0.5)
            note = st.text_input("ملاحظة اختيارية")

        submitted = st.form_submit_button("حفظ القراءة", type="primary")

        if submitted:
            if systolic == 0 and diastolic == 0 and glucose == 0 and steps == 0 and sleep == 0:
                st.error("أدخل قيمة واحدة على الأقل قبل الحفظ.")
            else:
                execute(
                    """
                    INSERT INTO health_readings
                    (recorded_at,systolic,diastolic,glucose,glucose_context,steps,sleep_hours,note)
                    VALUES (?,?,?,?,?,?,?,?)
                    """,
                    (
                        reading_date.isoformat(),
                        systolic or None,
                        diastolic or None,
                        glucose or None,
                        glucose_context,
                        steps or None,
                        sleep or None,
                        note,
                    ),
                )
                st.success("تم حفظ القراءة في السجل التجريبي.")
                st.rerun()

    st.subheader("سجل القراءات")
    df = query_df("SELECT * FROM health_readings ORDER BY recorded_at DESC")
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
        use_container_width=True,
        hide_index=True,
    )
    st.caption("لا يفسر التطبيق القراءات على أنها تشخيص. يجب تفسيرها وفق السياق والخطة الشخصية.")


# ------------------------- Assistant -------------------------

elif page == "المساعد الذكي":
    st.title("المساعد الذكي")
    st.markdown("اكتب سؤالك بالعربية. يقوم المساعد الذكي بفهم طلبك واستدعاء الأدوات المناسبة تلقائياً.")

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    col_clear, _ = st.columns([1, 4])
    with col_clear:
        if st.button("مسح المحادثة"):
            st.session_state.chat_history = []
            st.rerun()

    for i, item in enumerate(st.session_state.chat_history):
        with st.chat_message("user"):
            st.write(item["user"])

        with st.chat_message("assistant"):
            st.write(item["answer"])

            meta_parts = [f"الأداة: {item['tool']}"]
            if item.get("refs"):
                meta_parts.append("المراجع: " + "، ".join(item["refs"]))
            if item.get("tokens") is not None:
                meta_parts.append(f"التوكنز: {item['tokens']}")
            st.caption(" | ".join(meta_parts))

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
                    "🔔 عرض التذكيرات",
                    key=f"go_reminders_{i}",
                    on_click=navigate_to_page,
                    args=("التذكيرات",),
                    type="primary",
                )
            elif item["tool"] == "request_appointment":
                st.button(
                    "📅 عرض المواعيد",
                    key=f"go_appointments_{i}",
                    on_click=navigate_to_page,
                    args=("المواعيد",),
                    type="primary",
                )

    user_text = st.chat_input("مثال: ما آخر قراءة للضغط؟ أو ذكرني بالدواء الساعة 8 مساءً")

    if user_text:
        with st.spinner("جاري التفكير..."):
            answer, tool, refs, token_total = assistant_reply(
                user_text, st.session_state.chat_history
            )

        st.session_state.chat_history.append(
            {
                "user": user_text,
                "answer": answer,
                "tool": tool,
                "refs": refs,
                "tokens": token_total,
            }
        )

        execute(
            """
            INSERT INTO chat_log(created_at,user_text,assistant_text,tool_name,token_count)
            VALUES (?,?,?,?,?)
            """,
            (
                datetime.now().isoformat(timespec="seconds"),
                user_text,
                answer,
                tool,
                token_total,
            ),
        )
        st.rerun()

    st.divider()
    st.subheader("سجل المحادثات المحفوظ")
    logs = query_df("SELECT created_at, user_text, assistant_text, tool_name, token_count FROM chat_log ORDER BY id DESC LIMIT 10")
    if not logs.empty:
        st.dataframe(
            logs.rename(
                columns={
                    "created_at": "الوقت",
                    "user_text": "سؤال المستخدم",
                    "assistant_text": "رد المساعد",
                    "tool_name": "الأداة",
                    "token_count": "التوكنز",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )


# ------------------------- Reminders -------------------------

elif page == "التذكيرات":
    st.title("التذكيرات والأنشطة اليومية")

    with st.form("reminder_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            rem_title = st.text_input("عنوان التذكير", placeholder="مثال: قياس السكر بعد الغداء")
            rem_category = st.selectbox("التصنيف", ["دواء", "قياس صحي", "روتين يومي", "أخرى"])
        with c2:
            rem_date = st.date_input("التاريخ", value=date.today())
            rem_time = st.time_input("الوقت", value=(datetime.now() + timedelta(hours=1)).time().replace(second=0, microsecond=0))
        with c3:
            rem_details = st.text_input("ملاحظات إضافية", placeholder="اختياري")
            rem_repeat = st.checkbox("تكرار يومي")

        if st.form_submit_button("إضافة التذكير", type="primary"):
            if not rem_title.strip():
                st.error("يرجى إدخال عنوان التذكير.")
            else:
                due_dt = datetime.combine(rem_date, rem_time).isoformat(timespec="minutes")
                create_reminder(rem_title.strip(), due_dt, rem_category, rem_details.strip(), rem_repeat)
                st.success("تم حفظ التذكير.")
                st.rerun()

    st.subheader("قائمة التذكيرات")
    reminders = query_df("SELECT * FROM reminders ORDER BY due_at")
    if reminders.empty:
        st.info("لا توجد تذكيرات مسجلة.")
    else:
        for row in reminders.itertuples():
            col_info, col_action, col_del = st.columns([5, 1.5, 1])
            repeat_badge = " 🔁 يومي" if row.repeat_daily else ""
            with col_info:
                st.markdown(f"**{row.title}** ({row.category}{repeat_badge}) — `{row.due_at}` — **{row.status}**")
                if row.details:
                    st.caption(row.details)
            with col_action:
                if row.status != "مكتمل":
                    if st.button("تم ✅", key=f"done_rem_{row.id}"):
                        mark_reminder_done(row.id)
                        st.rerun()
            with col_del:
                if st.button("حذف 🗑️", key=f"del_rem_{row.id}"):
                    execute("DELETE FROM reminders WHERE id=?", (row.id,))
                    st.rerun()

    st.divider()
    st.subheader("الأنشطة اليومية")
    activities = query_df("SELECT * FROM daily_activities ORDER BY scheduled_at")
    if activities.empty:
        st.info("لا توجد أنشطة مسجلة.")
    else:
        for row in activities.itertuples():
            c_info, c_btn = st.columns([6, 1.5])
            with c_info:
                st.markdown(f"**{row.title}** — `{row.scheduled_at[11:16]}` — **{row.status}**")
            with c_btn:
                if row.status != "مكتمل":
                    if st.button("إنجاز ✅", key=f"done_act_{row.id}"):
                        mark_activity_done(row.id)
                        st.rerun()


# ------------------------- Appointments -------------------------

elif page == "المواعيد":
    st.title("طلبات المواعيد الطبية")
    st.markdown(
        '<div class="notice">تنبيه: هذه الخدمة تسجّل طلباً مبدئياً فقط. '
        'لا يُعد الموعد مؤكداً إلا بعد التواصل المباشر مع المستشفى أو العيادة.</div>',
        unsafe_allow_html=True,
    )

    with st.form("appointment_form"):
        c1, c2 = st.columns(2)
        with c1:
            specialty = st.selectbox(
                "التخصص المطلوب",
                ["طب الأسرة", "الباطنية", "القلب والأوعية الدموية", "الغدد الصماء والسكري", "العيون", "العظام"],
            )
            pref_date = st.date_input("التاريخ المفضل", value=date.today() + timedelta(days=2))
        with c2:
            notes = st.text_area("سبب الزيارة أو ملاحظات", placeholder="مثال: مراجعة دورية لنتائج الضغط والسكر")

        if st.form_submit_button("إرسال طلب الموعد", type="primary"):
            request_appointment(specialty, pref_date, notes.strip())
            st.success("تم تسجيل طلب الموعد التجريبي بنجاح.")
            st.rerun()

    st.subheader("سجل طلبات المواعيد")
    appts = query_df("SELECT * FROM appointments ORDER BY id DESC")
    if appts.empty:
        st.info("لا توجد طلبات مواعيد مسجلة.")
    else:
        st.dataframe(
            appts.rename(
                columns={
                    "id": "رقم الطلب",
                    "specialty": "التخصص",
                    "requested_at": "وقت الطلب",
                    "preferred_date": "التاريخ المفضل",
                    "notes": "ملاحظات",
                    "status": "الحالة",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )


# ------------------------- Knowledge Base -------------------------

elif page == "قاعدة المعرفة":
    st.title("قاعدة المعرفة والإرشادات المعتمدة")
    st.markdown("تُستخدم هذه القواعد كمرجع لاسترجاع الإجابات (RAG) والتحقق من الاستشهادات.")

    test_q = st.text_input("جرّب البحث في قاعدة المعرفة (BM25):", placeholder="مثال: متى أطلب الطوارئ أو كيف أفسر السكر؟")
    if test_q.strip():
        hits = bm25_search(test_q, top_k=3)
        for ref, score in hits:
            if score > 0:
                st.markdown(f"**[{ref}]** (درجة التطابق: `{score:.2f}`): {KNOWLEDGE[ref]}")

    st.divider()
    st.subheader("جميع بنود قاعدة المعرفة")
    kb_df = pd.DataFrame(
        [{"الرمز": ref, "النص الإرشادي": txt} for ref, txt in KNOWLEDGE.items()]
    )
    st.dataframe(kb_df, use_container_width=True, hide_index=True)
