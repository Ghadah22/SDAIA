import re
import sqlite3
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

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

# Local Qwen model: tokenizer + model weights (not an API).
PROJECT_NAME = "ElderDaily AI"
MODEL_NAME = "Qwen/Qwen3-0.6B"

@st.cache_resource(show_spinner="جاري تحميل نموذج Qwen لأول مرة... قد يستغرق ذلك عدة دقائق.")
def load_qwen():
    """Load and cache Qwen tokenizer and language model."""
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            torch_dtype="auto",
            device_map="auto",
        )
        model.eval()
        return tokenizer, model, None
    except Exception as exc:
        return None, None, str(exc)


def load_tokenizer():
    """Compatibility helper used by the token-count display."""
    tokenizer, model, error = load_qwen()
    return tokenizer, error


def count_tokens(text):
    tokenizer, model, error = load_qwen()
    if tokenizer is None:
        return None
    return len(tokenizer.encode(str(text), add_special_tokens=False))


def qwen_generate(messages, max_new_tokens=220):
    """Generate a response locally with Qwen3-0.6B. Returns None on failure."""
    tokenizer, model, error = load_qwen()
    if tokenizer is None or model is None:
        return None

    try:
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                repetition_penalty=1.05,
                pad_token_id=tokenizer.eos_token_id,
            )
        new_tokens = outputs[0][inputs["input_ids"].shape[-1]:]
        answer = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        return answer or None
    except Exception as exc:
        st.warning(f"تعذر توليد إجابة باستخدام Qwen: {exc}")
        return None


def qwen_answer(user_text, context, fallback):
    """Use Qwen to phrase an answer using only supplied application context."""
    system_prompt = (
        "أنت مساعد ElderDaily AI للرعاية اليومية. أجب بالعربية الواضحة وبأسلوب لطيف. "
        "استخدم السياق المقدم فقط عند الحديث عن بيانات المستخدم. لا تخترع قراءات أو مواعيد. "
        "لا تشخص الأمراض ولا تصف علاجاً ولا تغير جرعات أو مواعيد الأدوية. "
        "إذا كان السياق لا يحتوي على الإجابة فقل ذلك بوضوح. "
        "عند وجود ألم صدر أو صعوبة تنفس أو فقدان وعي أو أعراض شديدة مفاجئة، وجّه المستخدم "
        "لطلب المساعدة الطبية الطارئة فوراً. هذه نسخة تجريبية ببيانات قد تكون اصطناعية."
    )
    answer = qwen_generate(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"سؤال المستخدم: {user_text}\n\nسياق التطبيق المسموح استخدامه:\n{context}"},
        ],
        max_new_tokens=220,
    )
    return answer if answer else fallback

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

        # Safe migrations for databases created by earlier demo versions.
        reminder_columns = {row[1] for row in con.execute("PRAGMA table_info(reminders)")}
        if "details" not in reminder_columns:
            con.execute("ALTER TABLE reminders ADD COLUMN details TEXT DEFAULT ''")
        if "repeat_daily" not in reminder_columns:
            con.execute("ALTER TABLE reminders ADD COLUMN repeat_daily INTEGER NOT NULL DEFAULT 0")

        chat_columns = {row[1] for row in con.execute("PRAGMA table_info(chat_log)")}
        if "token_count" not in chat_columns:
            con.execute("ALTER TABLE chat_log ADD COLUMN token_count INTEGER")

        # Add synthetic health readings only when the table is empty.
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
                ("قياس ضغط الدم", (now + timedelta(hours=2)).isoformat(timespec="minutes"), "قياس صحي"),
                ("تناول الدواء حسب الوصفة", (now + timedelta(hours=4)).isoformat(timespec="minutes"), "دواء"),
            ]
            con.executemany(
                "INSERT INTO reminders(title,due_at,category) VALUES (?,?,?)",
                reminders,
            )

        # Synthetic daily activities are separate from reminders.
        activity_count = con.execute(
            "SELECT COUNT(*) FROM daily_activities"
        ).fetchone()[0]
        if activity_count == 0:
            today = date.today()
            activities = [
                ("نشاط يومي خفيف", datetime.combine(today, datetime.min.time()).replace(hour=9).isoformat(timespec="minutes"), "مجدول"),
                ("وقت للراحة", datetime.combine(today, datetime.min.time()).replace(hour=14).isoformat(timespec="minutes"), "مجدول"),
            ]
            con.executemany(
                "INSERT INTO daily_activities(title,scheduled_at,status) VALUES (?,?,?)",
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

# Replace the old synthetic water reminder with a medication reminder in this demo.
# This removes only the exact sample reminder, not other user-created reminders.
with db() as con:
    con.execute(
        "DELETE FROM reminders WHERE title='شرب الماء' AND category='روتين يومي'"
    )
    medication_exists = con.execute(
        "SELECT COUNT(*) FROM reminders WHERE category='دواء' AND title LIKE '%الدواء%'"
    ).fetchone()[0]
    if medication_exists == 0:
        con.execute(
            "INSERT INTO reminders(title,due_at,category,status) VALUES (?,?,?,'مجدول')",
            (
                "تناول الدواء حسب الوصفة",
                (datetime.now() + timedelta(hours=4)).isoformat(timespec="minutes"),
                "دواء",
            ),
        )

# ------------------------- Demo sign-in screen -------------------------
# This is a UI prototype only. It does NOT authenticate users securely.
# The password is never saved; sign-in state exists only for this browser session.
if "authenticated" not in st.session_state:
    st.session_state["authenticated"] = False
if "display_name" not in st.session_state:
    st.session_state["display_name"] = ""

if not st.session_state["authenticated"]:
    st.markdown(
        f'<div class="main-title">مرحباً بك {st.session_state["display_name"]} في ElderDaily AI 🌿</div>',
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
    """Streamlit callback: update the sidebar radio before the next rerun."""
    st.session_state["selected_page"] = target_page


if "selected_page" not in st.session_state:
    st.session_state["selected_page"] = "الرئيسية"


# ------------------------- Knowledge base / RAG demo -------------------------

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
    # Simple baseline tokenizer; not a full Arabic morphological analyzer.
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
                idf = __import__("math").log(1 + (n - df + 0.5) / (df + 0.5))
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


# ------------------------- Tool functions -------------------------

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
    """Complete a reminder; recurring daily reminders move to the next day."""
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


def route_user_request(text):
    """Ask Qwen to classify intent; use keyword rules if the model is unavailable."""
    allowed_tools = {
        "create_reminder",
        "get_daily_schedule",
        "analyze_health",
        "request_appointment",
        "activity_guidance",
        "knowledge_search",
    }

    classification_prompt = (
        "Classify the user's intent. Return exactly ONE tool name and nothing else.\n"
        "Available tools:\n"
        "create_reminder = user asks to create a reminder or be reminded.\n"
        "get_daily_schedule = asks what is scheduled today: appointments, reminders, activities.\n"
        "analyze_health = asks about their recorded blood pressure, glucose, weight, sleep, or steps.\n"
        "request_appointment = asks to request or book a medical appointment.\n"
        "activity_guidance = asks for general walking or activity guidance.\n"
        "knowledge_search = general health information or anything else.\n"
        "Important: asking to be reminded about an appointment is create_reminder; asking to book one is request_appointment.\n"
        "Do not answer the user. Output only the tool name."
    )

    result = qwen_generate(
        [
            {"role": "system", "content": classification_prompt},
            {"role": "user", "content": text},
        ],
        max_new_tokens=24,
    )
    if result:
        candidate = result.strip().split()[0].strip("`.,:;\"'()")
        if candidate in allowed_tools:
            return candidate

    # Safe fallback when model loading or generation fails.
    t = normalize_ar(text)
    if any(phrase in t for phrase in ["ما مواعيدي", "مواعيدي اليوم", "جدولي اليوم", "انشطتي اليوم", "تذكيراتي اليوم", "ما لدي اليوم", "مواعيدي وتذكيراتي"]):
        return "get_daily_schedule"
    if any(x in t for x in ["احجز موعد", "حجز موعد", "ابي موعد", "اريد موعد", "احجز", "حجز", "موعد طبيب"]):
        return "request_appointment"
    if any(x in t for x in ["ذكرني", "تذكير", "نبهني"]):
        return "create_reminder"
    if any(x in t for x in ["ضغط", "سكر", "قراءة", "صحتي", "القراءات", "وزن", "نومي"]):
        return "analyze_health"
    if any(x in t for x in ["مشي", "اتدرب", "اتمرن", "رياضة", "نشاط"]):
        return "activity_guidance"
    if "جدول" in t or "اليوم" in t:
        return "get_daily_schedule"
    return "knowledge_search"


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

    return "إليك ملخص مواعيدك وتذكيراتك وأنشطتك لهذا اليوم:\n\n" + "\n\n".join(sections)


def assistant_reply(user_text):
    """Route with Qwen, retrieve application data in Python, then answer safely."""
    tool = route_user_request(user_text)
    refs = []
    result = None

    if tool == "analyze_health":
        df = query_df("SELECT * FROM health_readings ORDER BY recorded_at DESC LIMIT 7")
        if df.empty:
            fallback = "لا توجد قراءات مسجلة حالياً. يمكنك إضافة قراءة من صفحة السجل الصحي."
            context = "لا توجد قراءات صحية مسجلة."
        else:
            latest = df.iloc[0]
            parts = [f"تاريخ آخر سجل: {latest['recorded_at']}"]
            if pd.notna(latest["systolic"]) and pd.notna(latest["diastolic"]):
                parts.append(f"ضغط الدم: {int(latest['systolic'])}/{int(latest['diastolic'])} mmHg")
            if pd.notna(latest["glucose"]):
                parts.append(f"سكر الدم: {latest['glucose']} mg/dL، التوقيت: {latest['glucose_context'] or 'غير محدد'}")
            if pd.notna(latest["steps"]):
                parts.append(f"الخطوات: {int(latest['steps'])}")
            if pd.notna(latest["sleep_hours"]):
                parts.append(f"النوم: {latest['sleep_hours']} ساعة")
            context = "\n".join(parts)
            fallback = (
                "آخر بيانات مسجلة: " + "، ".join(parts[1:]) + ". "
                "هذه بيانات مسجلة وليست تشخيصاً طبياً. ناقش الاتجاهات مع مقدم الرعاية الصحية."
            )
        answer = qwen_answer(user_text, context, fallback)
        return answer, tool, refs, result

    if tool == "get_daily_schedule":
        fallback = build_daily_schedule_answer()
        answer = qwen_answer(user_text, fallback, fallback)
        return answer, tool, refs, result

    if tool == "activity_guidance":
        fallback = (
            "يمكن التفكير في نشاط خفيف مثل المشي إذا كان مناسباً لقدرتك وتعليمات مقدم الرعاية الصحية. "
            "ابدأ فقط بالنشاط المسموح لك، وتوقف إذا شعرت بأعراض غير معتادة."
        )
        answer = qwen_answer(user_text, "لا توجد معلومات شخصية عن القدرة الحركية أو القيود الصحية.", fallback)
        return answer, tool, refs, result

    if tool == "create_reminder":
        answer = (
            "بالتأكيد، يمكنني مساعدتك في إنشاء تذكير. انتقل إلى صفحة «التذكيرات» "
            "وأدخل العنوان والتاريخ والوقت. بالنسبة للأدوية، أدخل التعليمات كما وردت في الوصفة فقط."
        )
        return answer, tool, refs, result

    if tool == "request_appointment":
        answer = (
            "يمكنك تقديم طلب موعد من صفحة «المواعيد» باختيار التخصص والتاريخ المفضل. "
            "هذا التطبيق تجريبي ولا يتصل بمزود مواعيد؛ لذلك الطلب ليس حجزاً مؤكداً."
        )
        return answer, tool, refs, result

    results = bm25_search(user_text, top_k=3)
    refs = [ref for ref, score in results if score > 0]
    if not refs:
        fallback = (
            "عذراً، لم أجد معلومات كافية في قاعدة المعرفة للإجابة بثقة. "
            "يمكنك إعادة صياغة السؤال أو التواصل مع مقدم الرعاية الصحية."
        )
        return fallback, "knowledge_search", [], None

    context = "\n".join(f"[{ref}] {KNOWLEDGE[ref]}" for ref in refs)
    fallback = "\n\n".join(f"{KNOWLEDGE[ref]} [{ref}]" for ref in refs[:2])
    answer = qwen_answer(user_text, context, fallback)
    # Attach the retrieved references so the answer can be traced to the local KB.
    answer += "\n\nالمراجع المعرفية: " + ", ".join(refs)
    return answer, "knowledge_search", refs, result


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

    health = query_df(
        "SELECT * FROM health_readings ORDER BY recorded_at DESC"
    )
    reminders = query_df("SELECT * FROM reminders ORDER BY due_at")
    appointments = query_df("SELECT * FROM appointments ORDER BY id DESC")

    latest = health.iloc[0] if not health.empty else None
    c1, c2, c3, c4 = st.columns(4)

    if latest is not None:
        if pd.notna(latest["systolic"]) and pd.notna(latest["diastolic"]):
            c1.metric(
                "آخر ضغط مسجل",
                f"{int(latest.systolic)}/{int(latest.diastolic)}",
            )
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
    st.markdown(
        "أدخل قراءة جديدة كما ظهرت في جهاز القياس. تأكد من الوحدة وتوقيت القياس."
    )

    with st.form("health_form"):
        col1, col2 = st.columns(2)

        with col1:
            reading_date = st.date_input("تاريخ القياس", value=date.today())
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
                ["غير محدد", "صائم", "قبل الطعام", "بعد الطعام", "قبل النوم"],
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
            note = st.text_input("ملاحظة اختيارية")

        submitted = st.form_submit_button(
            "حفظ القراءة",
            type="primary",
        )

        if submitted:
            if systolic == 0 and diastolic == 0 and glucose == 0:
                st.error("أدخل قراءة واحدة على الأقل قبل الحفظ.")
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
                        steps,
                        sleep,
                        note,
                    ),
                )
                st.success("تم حفظ القراءة في السجل التجريبي.")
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
        use_container_width=True,
        hide_index=True,
    )
    st.caption(
        "لا يفسر التطبيق القراءات على أنها تشخيص. يجب تفسيرها وفق السياق والخطة الشخصية."
    )


# ------------------------- Assistant -------------------------

elif page == "المساعد الذكي":
    st.title("المساعد الذكي")
    st.markdown(
        "اكتب سؤالك بالعربية أو الإنجليزية. يستخدم التطبيق نموذج Qwen3-0.6B محلياً لفهم النية وصياغة الإجابة، مع أدوات Python وقاعدة معرفة محلية."
    )
    st.markdown(
        '<div class="notice">المساعد في هذه النسخة يعتمد على قواعد وأمثلة محلية، '
        'وليس نموذجاً طبياً أو LLM متصلاً.</div>',
        unsafe_allow_html=True,
    )

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # Re-render conversation and action buttons after each Streamlit rerun.
    for i, item in enumerate(st.session_state.chat_history):
        with st.chat_message("user"):
            st.write(item["user"])
            if item.get("tokens") is not None:
                st.caption(f"عدد التوكنز: {item['tokens']} — {MODEL_NAME}")

        with st.chat_message("assistant"):
            st.write(item["answer"])

            if item.get("refs"):
                st.caption("المراجع: " + "، ".join(item["refs"]))

            st.caption("الأداة التجريبية: " + item["tool"])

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
        answer, tool, refs, _ = assistant_reply(user_text)
        token_total = count_tokens(user_text)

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

    st.subheader("Qwen3-0.6B: النموذج ومحلل التوكنز")
    st.caption(
        f"النموذج المستخدم: {MODEL_NAME}. يستخدم التطبيق النموذج لتصنيف الطلبات وتوليد بعض الإجابات، كما يستخدم Tokenizer لحساب التوكنز."
    )
    token_samples = {
        "العربية": "أريد معرفة آخر قراءة لضغط الدم والسكر.",
        "English": "I want to know my latest blood pressure and glucose reading.",
        "Arabizi": "Abi a3rif akher qira2a lil daght w alsukar.",
        "Mixed": "أريد check my blood pressure اليوم.",
    }
    token_rows = []
    for language, sample_text in token_samples.items():
        token_rows.append({
            "اللغة": language,
            "النص": sample_text,
            "عدد الأحرف": len(sample_text),
            "عدد التوكنز": count_tokens(sample_text),
        })
    token_df = pd.DataFrame(token_rows)
    st.dataframe(token_df, use_container_width=True, hide_index=True)
    tokenizer_obj, tokenizer_error = load_tokenizer()
    if tokenizer_obj is None:
        st.warning(
            "تعذر تحميل Qwen Tokenizer حالياً. سيستمر التطبيق، لكن عدّ التوكنز غير متاح. "
            "تحقق من اتصال الإنترنت وتثبيت transformers."
        )
    st.caption(
        "قد يختلف عدد التوكنز عن عدد الكلمات. يتم تحميل أوزان النموذج عند أول استخدام؛ وقد يحتاج إلى ذاكرة كبيرة واتصال إنترنت أول مرة."
    )

    st.markdown("**جرّب أحد الأمثلة:**")

    examples = [
        "ما آخر قراءة للضغط والسكر؟",
        "ما مواعيدي وأنشطتي اليوم؟",
        "ذكرني بقياس الضغط",
        "أريد طلب موعد مع طبيب",
        "ما المعلومات المتوفرة عن شرب الماء؟",
        "أريد أن أبدأ المشي",
    ]

    cols = st.columns(2)

    for i, example in enumerate(examples):
        if cols[i % 2].button(
            example,
            key=f"example_{i}",
            use_container_width=True,
        ):
            answer, tool, refs, _ = assistant_reply(example)
            token_total = count_tokens(example)

            st.session_state.chat_history.append(
                {
                    "user": example,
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
                    example,
                    answer,
                    tool,
                    token_total,
                ),
            )
            st.rerun()


# ------------------------- Reminders -------------------------

elif page == "التذكيرات":
    st.title("التذكيرات")
    st.markdown(
        "أنشئ تذكيرات للروتين اليومي أو القياسات أو الدواء حسب الوصفة المعتمدة."
    )

    with st.form("reminder_form"):
        title = st.text_input(
            "عنوان التذكير",
            placeholder="مثال: تناول الدواء حسب الوصفة",
        )
        category = st.selectbox(
            "نوع التذكير",
            ["قياس صحي", "دواء", "موعد", "روتين يومي", "نشاط"],
        )
        due_date = st.date_input("التاريخ", value=date.today())
        due_time = st.time_input("الوقت")
        medication_details = st.text_input(
            "اسم الدواء وتعليمات الوصفة (اختياري)",
            placeholder="أدخل التعليمات كما وردت في الوصفة دون تعديل",
        )
        repeat_daily = st.checkbox("تكرار التذكير يومياً", value=False)
        if category == "دواء":
            st.info(
                "أدخل اسم الدواء وتعليمات الوصفة كما هي. لا يقترح التطبيق جرعة أو وقتاً طبياً من تلقاء نفسه."
            )

        submitted = st.form_submit_button(
            "إضافة التذكير",
            type="primary",
        )

        if submitted:
            if not title.strip():
                st.error("اكتب عنوان التذكير.")
            elif category == "دواء" and not medication_details.strip():
                st.error("أدخل تعليمات الوصفة أو اكتب مرجعاً واضحاً لها قبل حفظ تذكير الدواء.")
            else:
                due_at = datetime.combine(
                    due_date,
                    due_time,
                ).isoformat(timespec="minutes")

                create_reminder(
                    title.strip(),
                    due_at,
                    category,
                    details=medication_details.strip(),
                    repeat_daily=repeat_daily,
                )
                st.success("تمت إضافة التذكير.")
                st.rerun()

    df = query_df("SELECT * FROM reminders ORDER BY due_at")

    if not df.empty:
        st.subheader("قائمة التذكيرات")

        for row in df.itertuples():
            c1, c2, c3 = st.columns([5, 2, 2])

            c1.write(f"**{row.title}**")
            c1.caption(f"{row.category} — {row.due_at}")
            if getattr(row, "details", ""):
                c1.caption(f"التعليمات: {row.details}")
            if int(getattr(row, "repeat_daily", 0)) == 1:
                c1.caption("يتكرر يومياً عند إكماله")
            try:
                due_datetime = datetime.fromisoformat(str(row.due_at))
                if row.category == "دواء" and row.status != "مكتمل" and due_datetime <= datetime.now():
                    st.warning(f"حان وقت التذكير: {row.title}. اتبع الوصفة الطبية المعتمدة.")
            except ValueError:
                pass
            c2.write(row.status)

            if row.status != "مكتمل":
                if c3.button(
                    "تم الإنجاز",
                    key=f"done_{row.id}",
                ):
                    mark_reminder_done(row.id)
                    st.rerun()
    else:
        st.info("لا توجد تذكيرات حالياً.")


# ------------------------- Appointments -------------------------

elif page == "المواعيد":
    st.title("طلبات المواعيد")
    st.markdown(
        '<div class="notice">هذه صفحة طلبات تجريبية. لا يوجد اتصال بمستشفى أو منصة حجز، '
        'ولا يعني تسجيل الطلب تأكيد الموعد.</div>',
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
        notes = st.text_area("ملاحظات أو وقت مفضل (اختياري)")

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
                "تم تسجيل طلب الموعد في العرض التجريبي. لم يتم تأكيد الحجز."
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
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("لم يتم تسجيل طلبات بعد.")


# ------------------------- Knowledge base -------------------------

elif page == "قاعدة المعرفة":
    st.title("قاعدة المعرفة والاستشهادات")
    st.markdown(
        "ابحث في المقاطع العربية، واعرض المرجع الذي استندت إليه النتيجة."
    )

    q = st.text_input(
        "اكتب سؤالاً للبحث",
        placeholder="مثال: كيف أسجل قياس الضغط؟",
    )

    if q:
        results = bm25_search(q, top_k=5)
        matched = False

        for ref, score in results:
            if score > 0:
                matched = True
                with st.expander(
                    f"{ref} — درجة المطابقة: {score:.3f}"
                ):
                    st.write(KNOWLEDGE[ref])
                    st.caption(f"المرجع: [{ref}]")

        if not matched:
            st.info(
                "لم يتم العثور على تطابق بالكلمات المفتاحية. جرّب صياغة أخرى."
            )

    st.subheader("المقاطع المتاحة")

    for ref, passage in KNOWLEDGE.items():
        st.markdown(f"**[{ref}]** {passage}")

    st.caption(
        "البحث الحالي BM25 مبسط للكلمات العربية. "
        "لا توجد Embeddings أو Vector Search فعلية في هذه النسخة."
    )


st.sidebar.divider()
st.sidebar.caption("ElderDaily AI | نموذج أولي تعليمي")
