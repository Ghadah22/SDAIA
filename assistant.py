
import os
import streamlit as st

from db import get_readings, get_reminders

SYSTEM_INSTRUCTION = """
أنت مساعد ElderDaily AI، مساعد عربي ودود لكبار السن.

قواعدك:
1. تحدث بالعربية الواضحة والبسيطة.
2. استخدم جملاً قصيرة ومفهومة.
3. ساعد المستخدم في تنظيم يومه وفهم المعلومات الصحية العامة.
4. يمكنك شرح القراءات المسجلة، لكن لا تشخّص الأمراض.
5. لا تصف أدوية ولا تقترح تغيير الجرعات أو إيقاف العلاج.
6. لا تخترع معلومات غير موجودة في سجل المستخدم.
7. إذا لم تكن المعلومات كافية، وضّح ذلك.
8. إذا ذكر المستخدم ألماً شديداً في الصدر أو صعوبة شديدة
   في التنفس أو فقدان الوعي، وجّهه فوراً إلى طلب الإسعاف.
9. لا تعتبر هذه الخدمة بديلاً عن الطبيب.
"""


def get_api_key():
    """Read Gemini API key from Streamlit Cloud Secrets or environment."""

    try:
        key = st.secrets.get("GEMINI_API_KEY", "")
        if key:
            return str(key).strip()
    except Exception:
        pass

    return os.environ.get("GEMINI_API_KEY", "").strip()


def gemini_status():
    """Check whether the key and library are available."""

    if not get_api_key():
        return False, "لم يتم إعداد GEMINI_API_KEY في Streamlit Secrets."

    try:
        from google import genai
    except ImportError:
        return False, "مكتبة google-genai غير مثبتة."

    return True, "تم العثور على مفتاح Gemini والمكتبة."


def build_context():
    """Collect recent app data to help answer the user's question."""

    readings_df = get_readings(limit=7)

    if readings_df.empty:
        readings_text = "لا توجد قراءات صحية مسجلة."
    else:
        readings_text = readings_df[
            ["recorded_at", "metric", "value", "unit"]
        ].to_string(index=False)

    reminders = get_reminders(today_only=True)

    if reminders:
        reminders_text = "\n".join(
            [
                f"- {item['title']} الساعة {item['reminder_time']}"
                for item in reminders
            ]
        )
    else:
        reminders_text = "لا توجد تذكيرات اليوم."

    return f"""
القراءات الصحية الأخيرة:
{readings_text}

تذكيرات اليوم:
{reminders_text}
"""


def get_assistant_reply(user_text):
    """Generate an Arabic response using Gemini."""

    api_key = get_api_key()

    if not api_key:
        return (
            "لم يتم إعداد مفتاح Gemini API. "
            "أضيفي GEMINI_API_KEY إلى إعدادات Secrets في Streamlit Cloud."
        )

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)

        model_name = os.environ.get(
            "GEMINI_MODEL",
            "gemini-2.5-flash"
        )

        prompt = f"""
{SYSTEM_INSTRUCTION}

معلومات التطبيق:
{build_context()}

سؤال المستخدم:
{user_text}
"""

        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.3,
                max_output_tokens=700
            )
        )

        answer = response.text

        if answer and answer.strip():
            return answer.strip()

        return "لم أتمكن من إنشاء إجابة. يرجى إعادة صياغة السؤال."

    except Exception as error:
        error_message = str(error)

        if (
            "401" in error_message
            or "UNAUTHENTICATED" in error_message
            or "API key not valid" in error_message
        ):
            return (
                "مفتاح Gemini API غير صالح. "
                "تحققي من إعدادات Secrets في Streamlit Cloud."
            )

        if "404" in error_message or "not found" in error_message.lower():
            return (
                "لم يتم العثور على نموذج Gemini المحدد. "
                "تحققي من اسم النموذج وإتاحته لحسابك."
            )

        return (
            "تعذر الاتصال بالمساعد الذكي حالياً. "
            "تحققي من إعدادات Gemini والاتصال بالإنترنت.\n\n"
            f"التفاصيل التقنية: {error_message[:300]}"
        )
