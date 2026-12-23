"""StudyPath in English. Run with python -m streamlit run app_en_updated_20261223_v3.py.

This file handles display, navigation and CSV formatting. The same engine.py
and model artifacts are shared with the original notebook and Vietnamese app.
"""
import json
import logging
from html import escape
from inspect import signature
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
LOG = logging.getLogger("studypath")
st.set_page_config(page_title="StudyPath | Student productivity", page_icon="🌿", layout="wide")

try:
    import engine
except ImportError as exc:
    if exc.name == "engine":
        st.error("Place app_en.py in the same folder as engine.py, then restart Streamlit.")
    else:
        st.error("Install the packages in requirements.txt in your active Python environment, then restart Streamlit.")
    st.stop()


def html(content):
    st.markdown(content, unsafe_allow_html=True)


def panel(content):
    html(f'<div class="sp">{content}</div>')


# Keep the navy sidebar, green landscape, and pastel cards of the original app.
html("""<style>
.stApp{background:#f5f7fb}
[data-testid=stHeader]{background:transparent}
[data-testid=stSidebar]{background:#122440;color:white}
[data-testid=stSidebar] [data-testid=stSidebarUserContent]{padding:2rem 1.15rem}
[data-testid=stSidebar] button[kind]{justify-content:flex-start!important;padding:.7rem .95rem;border:0;color:#d5dfef;background:transparent;border-radius:11px}
[data-testid=stSidebar] button[kind]:hover{background:#20385a;color:white}
[data-testid=stSidebar] button[kind=primary]{background:#315998;color:white}
[data-testid=stSidebar] button p{font-size:15px;font-weight:500}
[data-testid=stSidebar] [data-testid=stSidebarCollapseButton] button{color:#fff}
[data-testid=stMainBlockContainer]{max-width:1250px;padding:1.2rem clamp(1.25rem,4vw,3.5rem) 4rem}
[data-testid=stMainBlockContainer] [data-testid=stHorizontalBlock]:first-child{margin:0 0 1.2rem auto;max-width:760px}
[data-testid=stMainBlockContainer] [data-testid=stHorizontalBlock]:first-child button{border-radius:999px;font-weight:600;padding:.55rem 1.15rem;text-align:left;justify-content:flex-start;min-width:150px}
[data-testid=stMain] [data-testid=stForm]{border-radius:20px;background:white;border:1px solid #dee6ee;padding:24px;color:#182942}
[data-testid=stMain] button[kind=primary],[data-testid=stMain] button[kind=primaryFormSubmit]{background:#2958a1;border-color:#2958a1;color:white}
[data-testid=stMain] button{border-radius:10px}
[data-testid=stMain] [data-testid^="stBaseButton"]{white-space:nowrap}
[data-testid=stMain] [data-testid="stTextInput"] input{font-variant-numeric:tabular-nums}
[data-testid=stMain] button[kind="secondary"] p{font-size:17px;font-weight:700}
[data-testid=stMain] [data-testid="stHorizontalBlock"]:has([data-testid="stTextInput"]){
  align-items:end!important;flex-wrap:nowrap!important;gap:.35rem!important;
}
[data-testid=stMain] [data-testid="stHorizontalBlock"]:has([data-testid="stTextInput"])>[data-testid="stColumn"]{
  min-width:0!important;flex-shrink:1!important;
}
[data-testid=stMain] [data-testid="stHorizontalBlock"]:has([data-testid="stTextInput"]) [data-testid="stTextInput"]{
  width:100%!important;max-width:260px!important;
}
[data-testid=stMain] [data-testid="stHorizontalBlock"]:has([data-testid="stTextInput"]) [data-testid="stTextInput"] input{
  min-width:0!important;width:100%!important;height:42px!important;
}
[data-testid=stMain] [data-testid="stHorizontalBlock"]:has([data-testid="stTextInput"]) [data-testid="stWidgetLabel"]{
  width:100%!important;max-width:260px!important;display:flex!important;
  align-items:center!important;justify-content:space-between!important;gap:6px!important;
}
[data-testid=stMain] [data-testid="stHorizontalBlock"]:has([data-testid="stTextInput"]) [data-testid="stWidgetLabel"] [data-testid="stTooltipIcon"]{
  margin-left:auto!important;flex:0 0 auto!important;
}
[data-testid=stMain] [data-testid="stSelectbox"] [data-testid="stWidgetLabel"]{
  width:100%!important;display:flex!important;align-items:center!important;
  justify-content:space-between!important;gap:6px!important;
}
[data-testid=stMain] [data-testid="stSelectbox"] [data-testid="stWidgetLabel"] [data-testid="stTooltipIcon"]{
  margin-left:auto!important;flex:0 0 auto!important;
}
[data-testid=stMain] [data-testid="stSelectbox"] [data-baseweb="select"]{
  width:100%!important;
}
[data-testid=stMain] [data-testid="stSelectbox"] [data-testid="stWidgetLabel"] p{
  white-space:nowrap!important;line-height:1.25!important;
}
[data-testid=stMain] [data-testid="stHorizontalBlock"]:has([data-testid="stTextInput"]) [data-testid="stButton"] button{
  min-width:42px!important;width:100%!important;height:42px!important;padding:0!important;
  display:flex!important;align-items:center!important;justify-content:center!important;
}
[data-testid=stMain] [data-testid="stHorizontalBlock"]:has([data-testid="stTextInput"]) [data-testid="stButton"] p{
  margin:0!important;white-space:nowrap!important;font-size:19px!important;line-height:1!important;
}
[data-testid=stMain] [data-testid="stHorizontalBlock"] button p{white-space:nowrap;font-size:14px;text-align:left;width:100%}
[data-testid=stMain] [data-testid=stExpander]{background:white;border-radius:14px}
[data-testid=stMain] [data-testid=stWidgetLabel] p,[data-testid=stMain] summary p,[data-testid=stMain] h3{color:#172c49}
.sp{font:15px/1.55 'Segoe UI',Arial,sans-serif;color:#182d4a}
.sp *{box-sizing:border-box}
.sp .muted,.sp small{color:#587084;font-size:13px}
.brand{display:flex;gap:11px;font:700 24px 'Segoe UI',sans-serif;align-items:center;letter-spacing:-1px;color:white;margin-bottom:28px}
.brand i{display:grid;place-items:center;background:#a9dcc2;color:#153857;border-radius:13px;width:40px;height:40px;font-style:normal}
.sidehint{color:#afc1db;font-size:13px;line-height:1.65;border-top:1px solid #314563;margin-top:2em;padding-top:18px}
.sp .title{font-size:clamp(25px,3vw,34px);font-weight:720;letter-spacing:-1.2px;line-height:1.22;margin:6px 0}
.sp .over{font-size:11px;letter-spacing:1.6px;text-transform:uppercase;font-weight:700;color:#416596}
.sp .hero{border-radius:22px;position:relative;isolation:isolate;overflow:hidden;padding:26px 30px;background:linear-gradient(115deg,#e2f1e9,#d2e9dc);color:#173e36}
.hero .copy{width:68%;position:relative;z-index:2}
.hero .over{color:#366755}
.hero .title{font-size:clamp(23px,3.1vw,36px);margin:10px 0}
.art{position:absolute;right:0;top:0;width:34%;height:100%;overflow:hidden;mask-image:linear-gradient(90deg,transparent,#000 30%)}
.art i{position:absolute;display:block}
.art .sun{top:13%;right:22%;background:#ffdfa0;width:25%;aspect-ratio:1;border-radius:50%;box-shadow:0 0 0 12px #ffffff30}
.art .hill{background:#96c4a8;width:125%;height:90%;top:46%;left:10%;border-radius:55% 65% 0 0;transform:rotate(-18deg)}
.art .near{background:#528c77;top:65%;left:-22%;transform:rotate(16deg)}
.art .front{background:#245b52;top:76%;left:24%;transform:rotate(-10deg)}
.art .tree{background:#245b52;width:7%;height:33%;right:27%;bottom:28%;border-radius:80% 80% 50% 50%;box-shadow:0 14px 0 -7px #245b52}
.art .tree.b{right:16%;height:23%;bottom:29%}
.sp .grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px;margin:14px 0 2px}
.sp .box{min-width:0;overflow-wrap:break-word;border:1px solid #e0e6ef;border-radius:18px;background:white;padding:20px;box-shadow:0 3px 7px #30476604}
.sp .value{font-size:25px;font-weight:700;letter-spacing:-.7px;margin:7px 0 2px;line-height:1.25}
.sp .heading{font-size:18px;font-weight:700;letter-spacing:-.45px;margin:0 0 0;line-height:1.25}
[data-testid=stMain] [data-testid=stMarkdownContainer]{margin-bottom:0}
[data-testid=stMain] [data-testid=stHorizontalBlock]{gap:.45rem;margin-top:0;margin-bottom:.2rem}
[data-testid=stMain] [data-testid=stVerticalBlock]{gap:.3rem}
[data-testid=stMain] [data-testid=stWidgetLabel]{margin-bottom:.15rem}
.sp .between{display:flex;align-items:center;justify-content:space-between;gap:9px;flex-wrap:wrap}
.sp .chip{display:inline-block;background:#e8f2ed;color:#28644e;font-size:12px;padding:4px 10px;border-radius:20px;font-weight:600}
.sp .pair{display:grid;grid-template-columns:1.12fr 1fr;gap:14px;margin:14px 0 0}
.sp .row{display:flex;align-items:center;gap:11px;padding:12px 0;border-bottom:1px solid #edf0f5}
.sp .row:last-child{border-bottom:0}
.sp .num{background:#e9effa;border-radius:10px;color:#315995;min-width:33px;padding:6px;text-align:center;font-weight:700}
.sp .track{background:linear-gradient(90deg,#f0f3f7 49.8%,#96a7b9 49.8% 50.2%,#f0f3f7 50.2%);height:9px;position:relative;border-radius:8px;margin-top:4px}
.sp .track i{position:absolute;top:0;height:100%;border-radius:8px}
.sp .note{padding:16px 19px;border-radius:14px;background:#e6edf9;color:#244b80}
.sp .fill{display:flex;gap:4px;margin:11px 0 6px}
.sp .fill i{flex:1;height:5px;border-radius:6px}
.sp .box p{font-size:15px;line-height:1.5;color:inherit;margin:12px 0}
.sp .row span + div{min-width:0}
[data-testid=stMain] [data-testid=stMarkdownContainer]{padding:0;margin:0}
[data-testid=stMain] [data-testid=stMarkdownContainer] .sp{margin:0;padding:0}
[data-testid=stMain] [data-testid=stHorizontalBlock] [data-testid=stColumn]{min-width:0}
[data-testid=stMain] [data-testid=stWidgetLabel] p{white-space:normal;line-height:1.35}
[data-testid=stMain] [data-testid=stTextInput], [data-testid=stMain] [data-testid=stSelectbox]{width:100%}
.sp .no-top{margin-top:0}
.sp .over.steps{margin-bottom:4px;color:#365775}
.sp .time{white-space:nowrap;font-variant-numeric:tabular-nums}
.sp .mono{font-variant-numeric:tabular-nums}
[data-testid=stSidebar] button[kind]:disabled{color:#95a9c6}
[data-testid=stSidebar] button[kind]:focus-visible{outline:2px solid #a9dcc2}
[data-testid=stMain] [data-testid=stExpander] [data-testid=stMarkdownContainer] p{color:#182d4a}
[data-testid=stMain] [data-testid=stForm] [data-testid=stWidgetLabel] small{color:#50667c}
[data-testid=stMain] [data-testid=stButton] button[kind=secondary],
[data-testid=stMain] [data-testid=stDownloadButton] button{background:white;color:#214875;border:1px solid #c6d6e7}
[data-testid=stMain] [data-testid=stButton] button[kind=secondary]:hover,
[data-testid=stMain] [data-testid=stDownloadButton] button:hover{background:#e6edf9;border-color:#4478be}
@media(max-width:1060px){.sp .box{padding:16px}.sp .grid{gap:10px}.sp .value{font-size:22px}}
@media(max-width:760px){[data-testid=stMainBlockContainer]{padding:1rem 1rem 3rem}.sp .grid,.sp .pair{grid-template-columns:1fr;gap:9px}.sp .hero,.sp .box{padding:16px}.hero .copy{width:92%}.art{opacity:.19}.sp .value{font-size:22px}}

/* Keep profile field labels on one line; place help icons outside the text width. */
[data-testid="stMain"] [data-testid="stWidgetLabel"]{
  position:relative!important;
  width:100%!important;
  min-width:0!important;
  overflow:visible!important;
}
[data-testid="stMain"] [data-testid="stWidgetLabel"] p{
  display:block!important;
  width:max-content!important;
  max-width:none!important;
  white-space:nowrap!important;
  overflow:visible!important;
  font-size:11px!important;
  line-height:1.2!important;
  padding-right:0!important;
}
[data-testid="stMain"] [data-testid="stWidgetLabel"] [data-testid="stTooltipIcon"]{
  position:absolute!important;
  left:auto!important;
  right:-23px!important;
  top:50%!important;
  transform:translateY(-50%)!important;
  margin:0!important;
  flex:none!important;
}
[data-testid="stMain"] [data-testid="stSelectbox"] [data-testid="stWidgetLabel"]{
  justify-content:flex-start!important;
  padding-right:24px!important;
}
[data-testid="stMain"] [data-testid="stHorizontalBlock"]:has([data-testid="stTextInput"]) [data-testid="stWidgetLabel"]{
  justify-content:flex-start!important;
  padding-right:24px!important;
}
</style>""")

# The raw feature IDs and category values must stay exactly as trained.
GROUPS = {
    "Academic habits": [
        "study_hours_per_day", "assignments_completed", "attendance_percentage",
        "focus_score", "final_grade",
    ],
    "Daily routine": [
        "sleep_hours", "breaks_per_day", "coffee_intake_mg", "exercise_minutes", "stress_level",
    ],
    "Screen time": [
        "phone_usage_hours", "social_media_hours", "youtube_hours", "gaming_hours",
    ],
    "About you": ["age", "gender"],
}
NAMES = {
    "study_hours_per_day": "Study time",
    "assignments_completed": "Assignments completed",
    "attendance_percentage": "Class attendance",
    "focus_score": "Focus score",
    "final_grade": "Final grade",
    "sleep_hours": "Sleep",
    "breaks_per_day": "Study breaks",
    "coffee_intake_mg": "Caffeine intake",
    "exercise_minutes": "Exercise",
    "stress_level": "Stress level",
    "phone_usage_hours": "Phone use",
    "social_media_hours": "Social media",
    "youtube_hours": "YouTube",
    "gaming_hours": "Gaming",
    "age": "Age",
    "gender": "Gender",
}
UNITS = {
    "study_hours_per_day": "hours/day",
    "attendance_percentage": "%",
    "focus_score": "out of 100",
    "final_grade": "out of 100",
    "sleep_hours": "hours/day",
    "breaks_per_day": "per day",
    "coffee_intake_mg": "mg/day",
    "exercise_minutes": "minutes/day",
    "stress_level": "0–10",
    "phone_usage_hours": "hours/day",
    "social_media_hours": "hours/day",
    "youtube_hours": "hours/day",
    "gaming_hours": "hours/day",
    "age": "years",
}
LIMIT_LABELS = {
    "study_hours_per_day": "Extra study time (hours/day)",
    "sleep_hours": "Extra sleep (hours/day)",
    "phone_usage_hours": "Less phone use (hours/day)",
}
HINTS = {
    "study_hours_per_day": "Pick a regular study slot. Split longer sessions into shorter blocks with breaks.",
    "sleep_hours": "If you need more rest, try an earlier bedtime. The model cannot tell you how much sleep you need.",
    "phone_usage_hours": "Choose one distracting app and set a daily limit. Keep essential calls and messages available.",
    "focus_score": "Silence notifications during a short study session and note how often you lose focus.",
    "stress_level": "Break a large assignment into smaller tasks. Take breaks and reach out for support if you need it.",
    "attendance_percentage": "Add upcoming classes to your calendar and track which ones you attend.",
    "final_grade": "Use feedback from past work to set a goal for your next assessment.",
    "assignments_completed": "List your upcoming deadlines and choose one assignment to finish first.",
    "breaks_per_day": "Keep a record of how often you pause during study sessions.",
    "coffee_intake_mg": "Track your daily caffeine intake when you review your routine.",
    "exercise_minutes": "Keep track of how much time you spend being active each day.",
    "social_media_hours": "Check your weekly screen time report and note when you use social media most.",
    "youtube_hours": "Track how much of your viewing time is for study and how much is for leisure.",
    "gaming_hours": "Note when you play and how your gaming sessions fit around study time.",
}
DEFAULT_HINT = "Track this factor when you next review your routine."

# The engine keeps its explainability calculations internal; the UI does not expose SHAP.
CHECKS_EN = {
    "Only supported direct habits": "Only supported habits change",
    "Evidence-based direction": "Changes follow the direction supported by the data",
    "Directional training bounds": "Changes stay within the allowed range in that direction",
    "Change caps (SD + practical + user)": "Changes respect statistical, practical and personal limits",
    "Study + sleep <= 24h": "Study and sleep together take at most 24 hours a day",
    "Sleep cap if changed": "If sleep increases, the new value is at most 9 hours",
    "Model reaches target or higher": "The new prediction reaches or exceeds the target",
}
PAGES = ("Overview", "Study profile", "My pathway")
STATE = st.session_state
# Streamlit 1.40 uses the older width flag. Newer versions accept width="stretch".
FULL_WIDTH = ({"width": "stretch"} if "width" in signature(st.button).parameters
              else {"use_container_width": True})


def number(value):
    """Format general numeric values without insignificant trailing zeros."""
    return f"{float(value):.2f}".rstrip("0").rstrip(".")


def hour_number(value):
    """Show every hour-based value consistently in half-hour notation."""
    return f"{float(value):.1f}"


def signed(value):
    if 0 < abs(value) < 0.0005:
        return f"{value:+.1e}"
    return f"{value:+.3f}" if value else "0.000"


def hero(kicker, title, description):
    panel(
        '<div class="hero"><div class="copy">'
        f'<div class="over">{escape(kicker)}</div>'
        f'<div class="title" role="heading" aria-level="1">{escape(title)}</div>'
        f'{escape(description)}</div><div class="art" aria-hidden="true">'
        '<i class="sun"></i><i class="hill"></i><i class="hill near"></i>'
        '<i class="tree"></i><i class="tree b"></i><i class="hill front"></i></div></div>'
    )


def note(text):
    panel(f'<div class="note">{escape(text)}</div>')


def go(page):
    STATE.page = page


def link(page, label, key, primary=False, disabled=False):
    st.button(
        label, key=key, on_click=go, args=(page,), disabled=disabled,
        type="primary" if primary else "secondary", **FULL_WIDTH,
    )


@st.cache_resource(show_spinner=False)
def load_model(filename, modified):
    # The timestamp invalidates Streamlit's cache when a new model is exported.
    bundle = joblib.load(filename)
    if set(bundle["features"]) != set(NAMES):
        raise ValueError("Incompatible feature set")
    engine.configure(bundle)
    return bundle


def read_example():
    path = ROOT / "example_student.json"
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        engine.validate_input(data)
        return data
    except (OSError, TypeError, ValueError, KeyError, AttributeError):
        st.warning("The sample profile could not be read. Enter your own values to continue.")
        return {}


def clear_inputs():
    for key in list(STATE):
        if key.startswith(("input_", "cap_")):
            del STATE[key]
    STATE.pop("result", None)
    STATE.pop("pending", None)


def reset_profile(use_example):
    clear_inputs()
    STATE.update(
        profile=dict(example if use_example else bundle["defaults"]),
        limits=engine.DIRECT_CAP.copy(),
        sample=use_example,
        page=0 if use_example else 1,
        rev=STATE.get("rev", 0) + 1,
    )


def submit_profile():
    # Read manually editable numeric strings and convert score bands for the model.
    values = {}
    for field in bundle["features"]:
        key = "input_" + field
        selected = STATE.get(key, STATE.profile[field])
        if field in ("focus_score", "final_grade") and isinstance(selected, str) and "–" in selected:
            lower, upper = (int(part) for part in selected.split("–"))
            values[field] = (lower + upper) / 2
        elif field == "gender":
            values[field] = selected
        elif field == "stress_level":
            numeric = int(selected)
            if not 1 <= numeric <= 10:
                st.error("Stress level must be between 1 and 10.")
                return False
            values[field] = numeric
        else:
            try:
                numeric = float(str(selected).strip().replace(",", "."))
            except (TypeError, ValueError):
                st.error(f"Enter a valid number for {NAMES[field].lower()}.")
                return False
            low, high = bundle["input_bounds"][field]
            if not float(low) <= numeric <= float(high):
                st.error(f"Enter a value between {number(low)} and {number(high)} for {NAMES[field].lower()}.")
                return False
            if field == "attendance_percentage" or field in bundle["integer_features"]:
                if not numeric.is_integer():
                    st.error(f"{NAMES[field]} must be a whole number.")
                    return False
                numeric = int(numeric)
            elif field in ("study_hours_per_day", "sleep_hours", "phone_usage_hours",
                           "social_media_hours", "youtube_hours", "gaming_hours"):
                if abs(numeric * 2 - round(numeric * 2)) > 1e-8:
                    st.error(f"{NAMES[field]} must use 0.5-hour increments (for example, 1.0 or 1.5).")
                    return False
            values[field] = numeric
    STATE.submitted_profile = values
    STATE.pending = True
    return True


def input_error(error):
    # Never display a raw exception, a local file path or a profile on the site.
    message = str(error)
    field = message.split(":", 1)[0]
    if field in bundle["input_bounds"]:
        lo, hi = bundle["input_bounds"][field]
        kind = "a whole number" if field in bundle["integer_features"] else "a number"
        return f"Enter {kind} between {number(lo)} and {number(hi)} for {NAMES[field].lower()}."
    if "24" in message:
        return "Study time and sleep cannot add up to more than 24 hours a day."
    if "gender" in message.lower():
        return "Select a gender from the available options."
    return "Check all 16 fields and make sure each value is within the range shown."


def analyze(profile, limits, sample, show_pathway=False):
    try:
        with st.spinner("Analyzing your profile and checking possible changes…"):
            result = engine.analyze_student(profile, limits=limits, max_evals=300)
    except Exception as error:
        LOG.warning("StudyPath analysis failed (%s)", type(error).__name__)
        try:
            engine.validate_input(profile)
        except (ValueError, KeyError, TypeError) as validation_error:
            st.error(input_error(validation_error))
        else:
            st.error(
                "We could not analyze this profile. Try again. If the problem continues, "
                "check that the model and Python packages match the training environment."
            )
        STATE.page = 1
        return
    STATE.update(
        profile=profile.copy(), limits=limits.copy(), sample=sample,
        result=result, rev=STATE.rev + 1, page=2 if show_pathway else 0,
    )


def sidebar():
    with st.sidebar:
        html('<div class="brand"><i aria-hidden="true"><svg viewBox="0 0 24 24" width="25" height="25" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M19.5 4.5C11 4.5 5 7.5 5 14a5.5 5.5 0 0 0 5.5 5.5c6.5 0 9-6 9-15Z"/><path d="M4 21c3-5 6.5-8 12-11"/></svg></i>StudyPath</div>')
        if example:
            st.button("Load sample profile", key="sample_btn", **FULL_WIDTH,
                      on_click=reset_profile, args=(True,))
        st.button("Reset profile", key="reset_btn", **FULL_WIDTH,
                  on_click=reset_profile, args=(False,))


def top_navigation():
    labels = ((0, "Overview"), (1, "Study profile"), (2, "My pathway"))
    cols = st.columns(3, gap="small")
    for col, (page, label) in zip(cols, labels):
        with col:
            st.button(
                label,
                key=f"top_nav_{page}",
                on_click=go,
                args=(page,),
                type="primary" if STATE.page == page else "secondary",
                disabled=(page != 1 and "result" not in STATE),
                **FULL_WIDTH,
            )


def _numeric_step(field):
    if field in ("study_hours_per_day", "sleep_hours", "phone_usage_hours",
                 "social_media_hours", "youtube_hours", "gaming_hours"):
        return 0.5
    if field == "attendance_percentage" or field in bundle["integer_features"]:
        return 1
    return 0.1


def _format_input(field, value):
    if field in ("study_hours_per_day", "sleep_hours", "phone_usage_hours",
                 "social_media_hours", "youtube_hours", "gaming_hours"):
        return f"{float(value):.1f}"
    if field == "attendance_percentage" or field in bundle["integer_features"]:
        return str(int(round(float(value))))
    return f"{float(value):.2f}".rstrip("0").rstrip(".")


def _bump_input(field, direction):
    key = "input_" + field
    low, high = bundle["input_bounds"][field]
    step = _numeric_step(field)
    try:
        current = float(STATE.get(key, STATE.profile[field]))
    except (TypeError, ValueError):
        current = float(STATE.profile[field])
    updated = min(float(high), max(float(low), current + direction * step))
    if step == 1:
        updated = round(updated)
    else:
        updated = round(updated / step) * step
    STATE[key] = _format_input(field, updated)


def profile_field(field):
    value = STATE.profile[field]
    label = NAMES[field]
    if field == "stress_level":
        label = "Stress level (1–10)"
    elif field in ("focus_score", "final_grade"):
        label += " (out of 100)"
    elif field in UNITS:
        label += f" ({UNITS[field]})"
    key = "input_" + field
    if field == "gender":
        choices = list(bundle["gender_categories"])
        STATE.setdefault(key, value)
        st.selectbox(label, choices, index=choices.index(STATE[key]), key=key)
        return
    low, high = bundle["input_bounds"][field]
    help_text = f"The training data covers values from {number(low)} to {number(high)}."
    if field in ("focus_score", "final_grade"):
        bands = [f"{start}–{start + 10}" for start in range(0, 100, 10)]
        current = min(99, max(0, int(float(value))))
        STATE.setdefault(key, f"{(current // 10) * 10}–{(current // 10) * 10 + 10}")
        st.selectbox(
            label, bands, key=key,
            help="Select a 10-point range. Its midpoint is used in the prediction.",
        )
    elif field == "stress_level":
        STATE[key] = min(10, max(1, int(round(float(STATE.get(key, value))))))
        st.slider(
            label, min_value=1, max_value=10, step=1, key=key,
            help="Level 1: Very low stress; Level 10: Extremely severe stress",
        )
    else:
        STATE.setdefault(key, _format_input(field, value))
        step = _numeric_step(field)
        controls = st.columns([0.85, 4.3, 0.85], gap="small", vertical_alignment="bottom")
        with controls[0]:
            st.button("−", key=f"dec_{field}", on_click=_bump_input,
                      args=(field, -1), help=f"Decrease {NAMES[field]}", **FULL_WIDTH)
        with controls[1]:
            st.text_input(label, key=key, help=help_text, placeholder="Enter a value")
        with controls[2]:
            st.button("+", key=f"inc_{field}", on_click=_bump_input,
                      args=(field, 1), help=f"Increase {NAMES[field]}", **FULL_WIDTH)


def profile_page():
    hero("Study profile", "Your daily routine",
         "Fill in all 16 fields, then set the changes you would feel comfortable making.")
    if STATE.sample:
        intro = "The form shows a sample profile. Replace the values with your own."
    elif "result" in STATE:
        intro = "Review your last entries and update anything that has changed."
    else:
        intro = "The starting values come from the training data. Replace them with your own."
    note(intro + " If you do not know your final grade or focus score, treat this as a practice run.")
    for title, fields in GROUPS.items():
        panel(f'<div class="heading">{title}</div>')
        columns = st.columns(2, gap="small")
        for index, field in enumerate(fields):
            with columns[index % 2]:
                profile_field(field)
    panel(
        '<div class="heading">Your limits for the plan</div>'
        '<small>Each limit applies to the whole plan, measured from your current routine. '
        'Choose 0 to keep a habit unchanged. Each 0.5 hour equals 30 minutes.</small>'
    )
    for field, cap in engine.DIRECT_CAP.items():
        current_cap = round(float(STATE.limits[field]) * 2) / 2
        current_cap = min(float(cap), max(0.0, current_cap))
        st.slider(LIMIT_LABELS[field], 0.0, float(cap), current_cap,
                  step=0.5, format="%.1f", key="cap_" + field)
    if st.button("Analyze profile", type="primary", **FULL_WIDTH):
        if submit_profile():
            st.rerun()


def priorities(result):
    rows = []
    for rank, row in enumerate(result["priority"].itertuples(), 1):
        field = row.Factor
        if field in engine.DIRECT_CAP:
            detail = f"{row.Direction}: currently {hour_number(row.Current)} h/day"
            if STATE.limits[field] == 0:
                detail = "Locked in your study profile"
        else:
            detail = "Indirect goal to track"
        rows.append(
            f'<div class="row"><span class="num">{rank:02}</span><div>'
            f'<b>{NAMES[field]}</b><br><small>{escape(detail)}</small></div></div>'
        )
    if result["pathway"]["target_class"] is None:
        empty = "You are already in the highest group."
    else:
        empty = "No factors meet the priority criteria for this profile."
    return (
        '<div class="box"><div class="heading">Your priorities</div>'
        '<small>Ranked by estimated contribution and how much control you have over each factor.</small>'
        + ("".join(rows) or f"<p>{empty}</p>") + "</div>"
    )


def overview_page(result, source):
    route = result["pathway"]
    current = result["prediction"]
    hero(source, "Your study overview",
         "See which factors shape your predicted productivity level and explore changes that fit your day.")
    level = list(bundle["classes"]).index(current) + 1
    meter = "".join(
        '<i style="background:' + ("#426aa9" if i < level else "#e3e9f3") + '"></i>'
        for i in range(len(bundle["classes"]))
    )
    if route["feasible"]:
        future, description = route["new_class"], "With the suggested changes"
    elif route["target_class"] is None:
        future, description = "Maintain", "Already at the highest level"
    else:
        future, description = "No match", "Within your current limits"
    n = route["n_plan"]
    habit_count = "1 habit in your plan" if n == 1 else f"{n} habits in your plan"
    if n == 0:
        habit_count = "No direct changes proposed"
    panel(
        '<div class="grid"><div class="box"><small>Predicted productivity</small>'
        f'<div class="value">{escape(current)}</div><div class="fill">{meter}</div></div>'
        '<div class="box" style="background:#e6eefb"><small>Simulated outcome</small>'
        f'<div class="value" style="color:#2b5399">{escape(future)}</div><small>{description}</small></div>'
        '<div class="box" style="background:#fff5df"><small>Priority factors</small>'
        f'<div class="value">{len(result["priority"])}</div><small>{habit_count}</small></div></div>'
    )
    panel(priorities(result))
    edit, path = st.columns(2)
    with edit:
        link(1, "Edit study profile", "edit")
    with path:
        link(2, "View my pathway →", "see", True)
    cards = []
    for field, color in zip(engine.DIRECT_CAP, ("#e8f3ea", "#efedfa", "#fbefdf")):
        cards.append(
            f'<div class="box" style="background:{color}">{NAMES[field]}'
            f'<div class="value">{hour_number(STATE.profile[field])} <small>h/day</small></div></div>'
        )
    panel('<div class="heading">Current habits</div><div class="grid">' + "".join(cards) + "</div>")


def tips(title, fields):
    items = "".join(
        f'<div class="row"><div><b>{NAMES[field]}</b><br>{escape(HINTS.get(field, DEFAULT_HINT))}</div></div>'
        for field in fields
    )
    panel(f'<div class="box"><div class="heading">{title}</div>{items}</div>')


def audit_table(result):
    # The shared engine returns the constraint text followed by its result.
    checks = result["audit"].copy()
    checks.columns = ["Constraint", "Result"]
    checks["Constraint"] = checks["Constraint"].replace(CHECKS_EN)
    return checks


def stage_cards(route):
    stages = route["stages"]
    cards = []
    for k, (title, color) in enumerate((
        ("Get started", "#e6f2e8"), ("Build your routine", "#fff3de"), ("Target routine", "#e6edf9")
    ), 1):
        body = []
        for field in route["plan"]["Factor"]:
            before = float(stages.loc[field].iloc[k - 1])
            after = float(stages.loc[field].iloc[k])
            delta = round((after - before) * 60)
            reference = "today’s routine" if k == 1 else f"stage {k - 1}"
            change = f"{delta:+d} min from {reference}" if delta else "Keep this habit unchanged"
            body.append(
                f'<p><b>{NAMES[field]}</b><br><span class="time">{hour_number(before)} → {hour_number(after)} h/day</span>'
                f'<br><small>{change}</small></p>'
            )
        cards.append(
            f'<div class="box" style="background:{color}"><div class="over steps">Stage {k}</div>'
            f'<div class="heading">{title}</div>{"".join(body)}'
            f'<span class="chip">Predicted level: {escape(str(stages.iloc[-1, k]))}</span></div>'
        )
    panel('<div class="grid no-top">' + "".join(cards) + "</div>")


def overall_changes(route):
    """Show only the actual habit changes returned by the pathway calculation."""
    plan = route.get("plan")
    stages = route.get("stages")
    heading = '<div class="heading">Overall changes</div>'

    changes = []
    if plan is not None and stages is not None and not plan.empty:
        for field in plan["Factor"]:
            before = float(stages.loc[field].iloc[0])
            after = float(stages.loc[field].iloc[-1])
            delta = after - before
            if abs(delta) < 1e-8:
                continue
            if field in ("study_hours_per_day", "sleep_hours", "phone_usage_hours"):
                minutes = round(delta * 60)
                changes.append(
                    f'<li><b>{escape(NAMES[field])}:</b> '
                    f'{hour_number(before)} h/day → {hour_number(after)} h/day '
                    f'({minutes:+d} min/day)</li>'
                )
            else:
                changes.append(
                    f'<li><b>{escape(NAMES.get(field, field))}:</b> '
                    f'{number(before)} → {number(after)}</li>'
                )

    if changes:
        body = '<ul>' + ''.join(changes) + '</ul>'
    else:
        body = '<p>No habit changes are recommended within your current limits.</p>'

    panel('<div class="box">' + heading + body + '</div>')


def pathway_page(result, source):
    route = result["pathway"]
    current = result["prediction"]
    target = route["target_class"]
    if route["feasible"]:
        hero(source, "Your improvement pathway",
             f"The model predicts a shift from {current} to {route['new_class']} with the changes below.")
        overall_changes(route)
        stage_cards(route)
        panel('<small>The three stages show gradual changes to your routine. Each stage can take as long as you need.</small>')
        tips("How to put your plan into practice", route["plan"]["Factor"])
        with st.expander("How the plan was checked"):
            st.dataframe(audit_table(result), hide_index=True, **FULL_WIDTH)
    elif target:
        hero(source, "Your improvement pathway", f"Current level · {current}   →   Next level · {target}")
        panel(
            '<div class="box"><div class="heading">Overall changes</div>'
            '<p>No habit changes are recommended within your current limits.</p></div>'
        )
        if all(limit == 0 for limit in STATE.limits.values()):
            note("All three habits are locked. To explore a new scenario, allow a change to at least one habit in your study profile.")
        else:
            note("The model found no plan that reaches the next level within your limits. "
                 "You can keep your limits and check again when your routine changes.")
    else:
        hero(source, "Keep your routine going", f"Your current prediction is {current}, the highest level in the study dataset.")
        panel(
            '<div class="box"><div class="heading">Overall changes</div>'
            '<p>No habit changes are recommended within your current limits.</p></div>'
        )
        note("Keep the habits that work well for you. You can check in again whenever your routine changes.")
    if not route["indirect_goals"].empty:
        tips("Other goals to track", route["indirect_goals"]["Factor"])
    panel('<small>To check your progress, update your profile with what you actually did and run the analysis again.</small>')
    link(1, "Update study profile", "update", True)


# Prefer the group's exported model, with the bundled demo available as a fallback.
artifacts = ROOT / "artifacts"
model_path = next((artifacts / name for name in ("student_model.joblib", "student_model_demo.joblib")
                   if (artifacts / name).is_file()), None)
if model_path is None:
    st.warning(
        "No model was found. Put student_model.joblib or student_model_demo.joblib in the artifacts "
        "folder. You can export a model from the original notebook or run prepare_demo.py in the research project."
    )
    st.stop()

model_id = (str(model_path), model_path.stat().st_mtime_ns)
try:
    bundle = load_model(*model_id)
except Exception as error:
    LOG.warning("StudyPath could not load the model (%s)", type(error).__name__)
    st.error(
        "The model could not be loaded. Check the versions in requirements.txt or export the model "
        "again in the same Python environment. Restart Streamlit after replacing the file."
    )
    st.stop()

example = read_example()
if STATE.get("model_id") != model_id:
    STATE.model_id = model_id
    reset_profile(bool(example))

if STATE.pop("pending", False):
    values = STATE.pop("submitted_profile")
    limits = {f: STATE["cap_" + f] for f in engine.DIRECT_CAP}
    analyze(values, limits, values == example, show_pathway=True)
elif "result" not in STATE and STATE.page != 1:
    analyze(STATE.profile, STATE.limits, STATE.sample)

sidebar()
top_navigation()
if STATE.page == 1:
    profile_page()
else:
    source = "Sample profile" if STATE.sample else "Your profile"
    if STATE.page == 0:
        overview_page(STATE.result, source)
    else:
        pathway_page(STATE.result, source)
    panel(
        "<small>Productivity levels are relative to the study dataset. These simulations cannot "
        "establish cause and effect or guarantee real-world improvement.</small>"
    )
