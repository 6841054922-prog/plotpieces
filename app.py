import io
import json
import time
import pandas as pd
import streamlit as st
from google import genai
from google.genai import types

# ---------- ค่าคงที่ ----------
MAX_CHARS = 8000
MODEL_NAME = "gemini-3.5-flash-lite"
STAGE_ORDER = ["เปิดเรื่อง", "ปมขัดแย้ง", "จุดสูงสุด", "คลี่คลาย"]
SCENE_OPTIONS = {
    "กระชับ (~5 ฉาก)": 5,
    "ปานกลาง (~8 ฉาก)": 8,
    "ละเอียด (~12 ฉาก)": 12,
}
DETAIL_OPTIONS = {
    "กระชับ": "ทุกช่องข้อความให้สั้นมาก ไม่เกิน 1 ประโยค",
    "ปานกลาง": "ทุกช่องข้อความให้กระชับ ไม่เกิน 1-2 ประโยค",
    "ละเอียด": "ทุกช่องข้อความให้อธิบายละเอียด 2-3 ประโยค พร้อมยกรายละเอียดจากเรื่อง",
}

# ประเภทความสัมพันธ์ (ใช้ทั้งใน prompt และสีของเส้นในแผนผัง)
REL_COLORS = {
    "ครอบครัว": "#F4A261",
    "เพื่อน/พันธมิตร": "#2A9D8F",
    "ศัตรู/ปฏิปักษ์": "#E63946",
    "ความรัก": "#E75A9B",
    "ผู้ชี้แนะ/ผู้ช่วย": "#6C5CE7",
    "อื่น ๆ": "#8D99AE",
}
ROLE_COLORS = {
    "ตัวเอก": ("#1D4E89", "white"),
    "ตัวร้าย": ("#C0392B", "white"),
    "ตัวสมทบ": ("#BFD7EA", "#0B2545"),
}

EXAMPLES = {
    "⚡ แฮร์รี่ พอตเตอร์": (
        "แฮร์รี่ พอตเตอร์ เด็กชายกำพร้าอาศัยอยู่ในห้องใต้บันไดบ้านป้าเพทูเนียและลุงเวอร์นอน "
        "ซึ่งเกลียดชังเขาและไม่เคยบอกความจริงเรื่องพ่อแม่ วันเกิดอายุสิบเอ็ดปี "
        "ยักษ์ใจดีชื่อแฮกริดบุกมาถึงบ้านและบอกเขาว่าเขาเป็นพ่อมด\n\n"
        "แฮร์รี่ได้เข้าเรียนที่โรงเรียนฮอกวอตส์ เขาได้เพื่อนสนิทสองคนคือรอน วีสลีย์ "
        "เด็กชายจากครอบครัวยากจนแต่อบอุ่น และเฮอร์ไมโอนี เกรนเจอร์ นักเรียนหญิงฉลาดที่สุดในชั้น "
        "ส่วนเดรโก มัลฟอยคอยหาเรื่องแฮร์รี่อยู่เสมอ\n\n"
        "แฮร์รี่สงสัยว่าศาสตราจารย์สเนปกำลังจะขโมยศิลาอาถรรพ์ที่ซ่อนอยู่ในปราสาท "
        "เขากับรอนและเฮอร์ไมโอนีจึงลอบเข้าไปในห้องใต้ดินด้วยความหวาดกลัว "
        "ทั้งสามฝ่าด่านกับดักมากมายด้วยความร่วมมือกัน\n\n"
        "ในห้องสุดท้าย แฮร์รี่พบว่าคนที่ต้องการศิลาคือศาสตราจารย์ควีเรลล์ "
        "ผู้ถูกลอร์ดโวลเดอมอร์สิงอยู่ แฮร์รี่ต่อสู้อย่างกล้าหาญจนผู้ร้ายพ่ายแพ้ "
        "เมื่อจบปี เขารู้สึกว่าฮอกวอตส์คือบ้านที่แท้จริงของเขา"
    ),
    "🏹 เดอะ ฮังเกอร์ เกมส์": (
        "แคตนิส เอฟเวอร์ดีน เด็กสาวอายุสิบหกปีอาศัยอยู่ในเขต 12 ที่ยากจนที่สุดของประเทศพาเนม "
        "เธอล่าสัตว์ เลี้ยงดูแม่และน้องสาวชื่อพริมโรส หลังพ่อเสียชีวิตจากอุบัติเหตุเหมือง\n\n"
        "ในวันคัดเลือกบรรณาการ ชื่อของพริมถูกจับขึ้นมา แคตนิสตะโกนอาสาไปแทนน้องสาวทันที "
        "ผู้ที่ถูกเลือกอีกคนคือพีต้า เมลลาร์ก ลูกชายร้านขนมปังที่เคยช่วยเหลือเธอตอนอดอยาก "
        "ทั้งคู่ถูกส่งไปเมืองหลวงโดยมีเฮย์มิช อาเบอร์นาธี ผู้ชนะในอดีตที่ติดเหล้าเป็นพี่เลี้ยง\n\n"
        "ในลานประลองฮังเกอร์เกม แคตนิสเอาตัวรอดด้วยทักษะยิงธนูและเป็นพันธมิตรกับริวเด็กผู้หญิงตัวเล็ก "
        "เมื่อริวถูกฆ่า เธอร้องไห้และวางดอกไม้ไว้รอบร่างของเด็กสาว เป็นการต่อต้านระบบอย่างเงียบ ๆ\n\n"
        "เมื่อเหลือผู้รอดสองคน แคตนิสกับพีต้าชูเบอร์รี่พิษขึ้นมาพร้อมกัน เพื่อบังคับให้ผู้จัดเกม "
        "ยอมให้ทั้งคู่รอดชีวิต แต่การท้าทายครั้งนี้ทำให้ประธานาธิบดีสโนว์โกรธแค้นเธอ"
    ),
    "🚢 ไททานิค": (
        "โรส เดวิทท์ บูเคเตอร์ หญิงสาวชนชั้นสูงอายุสิบเจ็ดปี โดยสารเรือไททานิคไปกับแม่ชื่อรูธ "
        "และคู่หมั้นผู้ร่ำรวยชื่อคาล ฮ็อคลีย์ เธออึดอัดกับชีวิตที่ถูกกำหนดไว้ทุกอย่าง "
        "จนคิดสั้นและเกือบกระโดดจากท้ายเรือ\n\n"
        "แจ็ก ดอว์สัน ศิลปินหนุ่มยากจนที่ชนะตั๋วชั้นสามจากการเล่นไพ่ ช่วยดึงโรสไว้ได้ทัน "
        "ทั้งสองคุยกันและค่อย ๆ ผูกพัน แจ็กพาเธอไปงานเลี้ยงของคนชั้นล่างที่สนุกสนาน "
        "โรสรู้สึกเป็นอิสระเป็นครั้งแรก ส่วนคาลเริ่มระแวงและโกรธ\n\n"
        "คืนหนึ่งเรือชนภูเขาน้ำแข็ง น้ำทะลักเข้าท้องเรือ คาลแอบใส่ของมีค่าไว้ในเสื้อโค้ตของแจ็ก "
        "เพื่อใส่ร้ายว่าขโมย แจ็กถูกจับขัง โรสวิ่งไปช่วยเขาออกมาท่ามกลางน้ำที่ท่วมสูงขึ้น\n\n"
        "เรือจมลงกลางมหาสมุทรอันหนาวเหน็บ โรสลอยอยู่บนเศษไม้ชิ้นใหญ่ แจ็กเกาะอยู่ข้าง ๆ "
        "เขาให้เธอสัญญาว่าจะมีชีวิตอยู่ต่อไปและไม่ยอมแพ้ แล้วเขาก็จมหายไปกับน้ำเย็นจัด "
        "โรสรอดชีวิตและใช้ชีวิตอย่างอิสระตามที่เขาอยากให้เธอเป็นไปตลอดชีวิต"
    ),
}


# ---------- ฟังก์ชันเรียก Gemini ----------
def build_prompt(story: str, num_scenes: int, detail_text: str) -> str:
    rel_types = " | ".join(REL_COLORS.keys())
    return f"""คุณเป็นผู้เชี่ยวชาญด้านวรรณกรรมไทยและการวิเคราะห์โครงสร้างเรื่องเล่า
วิเคราะห์เรื่องสั้นภาษาไทยด้านล่าง แล้วตอบเป็น JSON เท่านั้น ตามโครงสร้างนี้:

{{
  "characters": [
    {{
      "name": "ชื่อหลักของตัวละคร",
      "aliases": ["ชื่อเรียกอื่นที่ปรากฏในเรื่องจริง ๆ"],
      "role": "ตัวเอก | ตัวร้าย | ตัวสมทบ",
      "traits": "ลักษณะนิสัย",
      "motivation": "แรงจูงใจ",
      "relationships": "ความสัมพันธ์กับตัวละครอื่น เช่น เป็นแม่ของ... / ขัดแย้งกับ..."
    }}
  ],
  "relations": [
    {{
      "source": "ชื่อหลักของตัวละครคนที่ 1 (ต้องตรงกับ name ใน characters)",
      "target": "ชื่อหลักของตัวละครคนที่ 2 (ต้องตรงกับ name ใน characters)",
      "type": "{rel_types}",
      "label": "คำสั้น ๆ บอกความสัมพันธ์ เช่น พี่สาว-น้องสาว / คู่ปรับ",
      "strength": 3,
      "description": "อธิบายความสัมพันธ์และการเปลี่ยนแปลงในเรื่อง"
    }}
  ],
  "plot": [
    {{
      "scene": 1,
      "event": "เหตุการณ์ในฉากนี้",
      "characters": "ตัวละครที่เกี่ยวข้อง",
      "location": "สถานที่",
      "stage": "เปิดเรื่อง | ปมขัดแย้ง | จุดสูงสุด | คลี่คลาย"
    }}
  ],
  "emotions": [
    {{
      "scene": 1,
      "emotion": "อารมณ์หลักของฉาก",
      "intensity": 3,
      "keywords": "คำหรือวลีจากเรื่องที่บ่งชี้อารมณ์",
      "reason": "เหตุผล"
    }}
  ]
}}

กฎ:
1. แบ่งเรื่องเป็นประมาณ {num_scenes} ฉาก เรียงตามลำดับเวลา
2. "plot" และ "emotions" ต้องใช้หมายเลข scene ชุดเดียวกัน
3. ถ้าตัวละครถูกเรียกหลายชื่อ ให้รวมเป็นตัวละครเดียว ใส่ชื่ออื่นใน aliases
4. aliases ต้องเป็นชื่อเรียกที่ปรากฏในเรื่องจริง ไม่ใช่คำบรรยายทั่วไป
    ห้ามสร้างตัวละครจากคำบรรยายทั่วไป เช่น "แม่ของ..." ถ้าเรื่องไม่ได้ระบุชื่อ ให้ไม่ใส่ในรายชื่อตัวละคร
5. "intensity" เป็นจำนวนเต็ม 1-5 (1 = เบาบาง, 5 = รุนแรงมาก)
6. "relations" คือแผนผังความสัมพันธ์ระหว่างตัวละคร: 1 คู่ต่อ 1 รายการ ห้ามซ้ำคู่เดิม
    ระบุความสัมพันธ์ระหว่างตัวละครทุกคู่ที่มีปฏิสัมพันธ์โดยตรงในเรื่อง ไม่ใช่เฉพาะคู่ที่เกี่ยวกับตัวเอก
    ใช้ชื่อใน source/target เหมือนช่อง name ของ characters ทุกตัวอักษร
   "strength" เป็นจำนวนเต็ม 1-5 (1 = รู้จักผิวเผิน, 5 = ผูกพันหรือขัดแย้งรุนแรงและมีผลต่อเรื่อง)
   ถ้าความสัมพันธ์เปลี่ยนไประหว่างเรื่อง ให้ใช้ type ที่เด่นที่สุด แล้วเล่าการเปลี่ยนแปลงใน description
   ตัวละครทุกคนควรมีความสัมพันธ์อย่างน้อย 1 รายการ ถ้าในเรื่องมีข้อมูลรองรับ
7. {detail_text}
8. ตอบเป็นภาษาไทย ห้ามมีข้อความอื่นนอกจาก JSON

เรื่อง:
{story}
"""


def analyze_story(story: str, num_scenes: int, detail_text: str,
                  model_name: str) -> dict:
    client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])
    response = None
    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=build_prompt(story, num_scenes, detail_text),
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                ),
            )
            break
        except Exception as e:
            busy = "503" in str(e) or "UNAVAILABLE" in str(e)
            if busy and attempt < 2:
                time.sleep(3 * (attempt + 1))
            else:
                raise

    data = json.loads(response.text)
    if isinstance(data, list):
        data = data[0] if data and isinstance(data[0], dict) else {}
    if not isinstance(data, dict) or "characters" not in data:
        raise ValueError("Gemini ตอบกลับมาโครงสร้างไม่ครบ ลองกดวิเคราะห์อีกครั้ง")
    return data


def count_mentions(story: str, name: str, aliases: list) -> int:
    names = {name, *aliases}
    names = {n.strip() for n in names if n and len(n.strip()) >= 2}
    return sum(story.count(n) for n in names)


def clean_relations(result: dict) -> list:
    """ตรวจความสัมพันธ์ด้วยโค้ด: map ชื่อ/ชื่อเรียกอื่นให้เป็นชื่อหลัก,
    ตัดคู่ที่ไม่มีตัวละครจริง / จับคู่ตัวเอง / ซ้ำคู่เดิม"""
    name_map = {}
    for c in result.get("characters", []):
        main = str(c.get("name", "")).strip()
        if not main:
            continue
        name_map[main] = main
        for a in c.get("aliases", []):
            a = str(a).strip()
            if a:
                name_map.setdefault(a, main)

    cleaned, seen = [], set()
    for r in result.get("relations", []):
        if not isinstance(r, dict):
            continue
        a = name_map.get(str(r.get("source", "")).strip())
        b = name_map.get(str(r.get("target", "")).strip())
        if not a or not b or a == b:
            continue
        key = frozenset((a, b))
        if key in seen:
            continue
        seen.add(key)

        rel_type = str(r.get("type", "")).strip()
        if rel_type not in REL_COLORS:
            rel_type = "อื่น ๆ"
        try:
            strength = int(float(r.get("strength", 3)))
        except (TypeError, ValueError):
            strength = 3
        strength = max(1, min(5, strength))

        cleaned.append({
            "ตัวละคร A": a,
            "ตัวละคร B": b,
            "ประเภท": rel_type,
            "ความสัมพันธ์": str(r.get("label", "")).strip(),
            "ความแรง (1-5)": strength,
            "คำอธิบาย": str(r.get("description", "")).strip(),
        })
    return cleaned


def to_dataframes(result: dict, story: str):
    rows = []
    for c in result.get("characters", []):
        aliases = c.get("aliases", [])
        rows.append({
            "ชื่อ": c.get("name", ""),
            "ชื่อเรียกอื่น": ", ".join(aliases),
            "บทบาท": c.get("role", ""),
            "ลักษณะนิสัย": c.get("traits", ""),
            "แรงจูงใจ": c.get("motivation", ""),
            "ความสัมพันธ์": c.get("relationships", ""),
            "จำนวนครั้งที่กล่าวถึง": count_mentions(story, c.get("name", ""), aliases),
        })
    df_chars = pd.DataFrame(rows)

    df_rel = pd.DataFrame(clean_relations(result))

    df_plot = pd.DataFrame(result.get("plot", [])).rename(columns={
        "scene": "ลำดับ", "event": "เหตุการณ์", "characters": "ตัวละครที่เกี่ยวข้อง",
        "location": "สถานที่", "stage": "ช่วงของโครงเรื่อง",
    })

    df_emo = pd.DataFrame(result.get("emotions", [])).rename(columns={
        "scene": "ลำดับฉาก", "emotion": "อารมณ์หลัก", "intensity": "ความเข้มข้น (1-5)",
        "keywords": "คำที่บ่งชี้", "reason": "เหตุผล",
    })
    return df_chars, df_plot, df_emo, df_rel


# ---------- แผนผังความสัมพันธ์ ----------
def dot_escape(text) -> str:
    return str(text).replace("\\", "").replace('"', "'").replace("\n", " ")


def build_dot(df_chars: pd.DataFrame, df_rel: pd.DataFrame, show_labels: bool = True) -> str:
    """สร้างกราฟ Graphviz (DOT) : วงรี = ตัวละคร, เส้น = ความสัมพันธ์
    ขนาดวงรีตามจำนวนครั้งที่ถูกกล่าวถึง, สีวงรีตามบทบาท,
    สีเส้นตามประเภทความสัมพันธ์, ความหนาเส้นตามความแรง"""
    lines = [
        "graph G {",
        '  layout=neato; overlap=false; splines=true; sep="+14"; bgcolor="transparent";',
        '  node [shape=ellipse, style=filled, penwidth=0, fontsize=14];',
        '  edge [fontsize=11, fontcolor="#44546A"];',
    ]

    for _, c in df_chars.iterrows():
        name = str(c.get("ชื่อ", "")).strip()
        if not name:
            continue
        fill, font = ROLE_COLORS.get(str(c.get("บทบาท", "")).strip(), ROLE_COLORS["ตัวสมทบ"])
        try:
            mentions = int(c.get("จำนวนครั้งที่กล่าวถึง", 0))
        except (TypeError, ValueError):
            mentions = 0
        size = 0.7 + min(mentions, 10) * 0.08
        lines.append(
            f'  "{dot_escape(name)}" [fillcolor="{fill}", fontcolor="{font}", '
            f'width={size:.2f}, height={size * 0.7:.2f}];'
        )

    for _, r in df_rel.iterrows():
        color = REL_COLORS.get(r["ประเภท"], REL_COLORS["อื่น ๆ"])
        width = 0.8 + float(r["ความแรง (1-5)"]) * 0.9
        label = f', label="{dot_escape(r["ความสัมพันธ์"])}"' if show_labels and r["ความสัมพันธ์"] else ""
        lines.append(
            f'  "{dot_escape(r["ตัวละคร A"])}" -- "{dot_escape(r["ตัวละคร B"])}" '
            f'[color="{color}", penwidth={width:.1f}{label}];'
        )

    lines.append("}")
    return "\n".join(lines)


def network_stats(df_rel: pd.DataFrame) -> pd.DataFrame:
    """คำนวณความสำคัญของตัวละครในแผนผังด้วยโค้ด
    - จำนวนความสัมพันธ์ (degree)
    - ผลรวมความแรง (weighted degree)"""
    both = pd.concat([
        df_rel[["ตัวละคร A", "ความแรง (1-5)"]].rename(columns={"ตัวละคร A": "ตัวละคร"}),
        df_rel[["ตัวละคร B", "ความแรง (1-5)"]].rename(columns={"ตัวละคร B": "ตัวละคร"}),
    ])
    stats = both.groupby("ตัวละคร")["ความแรง (1-5)"].agg(["count", "sum"]).reset_index()
    stats.columns = ["ตัวละคร", "จำนวนความสัมพันธ์", "ผลรวมความแรง"]
    return stats.sort_values(["จำนวนความสัมพันธ์", "ผลรวมความแรง"],
                             ascending=False).reset_index(drop=True)


def to_excel_bytes(df_chars, df_plot, df_emo, df_rel) -> bytes:
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        df_chars.to_excel(writer, sheet_name="ตัวละคร", index=False)
        df_rel.to_excel(writer, sheet_name="แผนผังความสัมพันธ์", index=False)
        df_plot.to_excel(writer, sheet_name="โครงเรื่อง", index=False)
        df_emo.to_excel(writer, sheet_name="อารมณ์", index=False)
    return buffer.getvalue()


def to_csv_bytes(df) -> bytes:
    return df.to_csv(index=False).encode("utf-8-sig")


def has_cols(df, cols) -> bool:
    return (not df.empty) and all(c in df.columns for c in cols)


def set_example(text: str):
    st.session_state["story_text"] = text


# ---------- ตั้งค่าหน้าเว็บ ----------
st.set_page_config(page_title="PlotPieces", page_icon="🧩", layout="wide")

st.markdown(
    """
    <div style="background: linear-gradient(120deg, #0B2545 0%, #1D4E89 45%, #17C3B2 100%);
                padding: 28px 32px; border-radius: 20px; color: white; margin-bottom: 20px;">
        <h1 style="margin:0; color:white;">🧩 PlotPieces</h1>
        <p style="margin:8px 0 4px 0; font-size:1.05rem;">
            วิเคราะห์เรื่องสั้นภาษาไทย แยกเป็นแต่ละองค์ประกอบ: ตัวละคร แผนผังความสัมพันธ์ โครงเรื่อง อารมณ์
        </p>
        <p style="margin:0; opacity:0.9;">จัดทำโดย: ชาลิสา ขจรทุกทิศ รหัสนิสิต 6841054922</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------- Sidebar: ตัวเลือก ----------
with st.sidebar:
    st.header("⚙️ ตั้งค่าการวิเคราะห์")
    scene_label = st.radio("ความละเอียดการแบ่งฉาก", list(SCENE_OPTIONS.keys()), index=1)
    detail_label = st.radio("ความยาวของคำอธิบาย", list(DETAIL_OPTIONS.keys()), index=1)
    show_chart = st.checkbox("แสดงกราฟอารมณ์", value=True)

num_scenes = SCENE_OPTIONS[scene_label]
detail_text = DETAIL_OPTIONS[detail_label]

# ---------- รับ input ----------
st.subheader("1️⃣ ใส่เรื่องสั้น")
st.write("ลองกดตัวอย่างด้านล่าง หรือวางเรื่องของคุณเอง")

cols = st.columns(len(EXAMPLES))
for col, (label, text) in zip(cols, EXAMPLES.items()):
    col.button(label, on_click=set_example, args=(text,), width="stretch")

tab_paste, tab_upload = st.tabs(["✍️ วางข้อความ", "📄 อัปโหลดไฟล์ .txt"])

story = ""

with tab_paste:
    story = st.text_area(
        "วางเรื่องสั้นภาษาไทยที่นี่",
        height=250,
        placeholder="กาลครั้งหนึ่งนานมาแล้ว...",
        key="story_text",
    )

with tab_upload:
    uploaded = st.file_uploader("เลือกไฟล์ .txt (UTF-8)", type=["txt"])
    if uploaded is not None:
        try:
            story = uploaded.read().decode("utf-8")
            st.success(f"อ่านไฟล์ {uploaded.name} สำเร็จ")
        except UnicodeDecodeError:
            st.error("อ่านไฟล์ไม่ได้ กรุณาบันทึกไฟล์เป็น UTF-8")

st.write(f"ความยาวเรื่อง: {len(story):,} / {MAX_CHARS:,} ตัวอักษร")

# ---------- ปุ่มวิเคราะห์ ----------
if st.button("🔍 วิเคราะห์เรื่อง", type="primary"):
    if not story.strip():
        st.warning("กรุณาวางข้อความ เลือกตัวอย่าง หรืออัปโหลดไฟล์ก่อน")
    elif len(story) > MAX_CHARS:
        st.error(f"เรื่องยาวเกินไป ({len(story):,} ตัวอักษร) กรุณาตัดให้ไม่เกิน {MAX_CHARS:,}")
    else:
        with st.spinner("Gemini กำลังอ่านและวิเคราะห์เรื่อง..."):
            try:
                result = analyze_story(story, num_scenes, detail_text, MODEL_NAME)
                st.session_state["dfs"] = to_dataframes(result, story)
            except json.JSONDecodeError:
                st.error("Gemini ตอบกลับมาในรูปแบบที่อ่านไม่ได้ ลองกดวิเคราะห์อีกครั้ง")
            except Exception as e:
                st.error(f"เกิดข้อผิดพลาด: {e}")

# ---------- แสดงผล ----------
if "dfs" in st.session_state:
    df_chars, df_plot, df_emo, df_rel = st.session_state["dfs"]

    st.success("วิเคราะห์เสร็จแล้ว!")

    st.download_button(
        "⬇️ ดาวน์โหลดผลทั้งหมด (Excel 4 sheet)",
        data=to_excel_bytes(df_chars, df_plot, df_emo, df_rel),
        file_name="plotpieces_result.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

    tab0, tab1, tab_net, tab2, tab3 = st.tabs(
        ["📊 ภาพรวม", "🎭 ตัวละคร", "🕸️ แผนผังความสัมพันธ์", "🧵 โครงเรื่อง", "💓 อารมณ์"])

    # ----- แท็บภาพรวม -----
    with tab0:
        emo_ok = has_cols(df_emo, ["ลำดับฉาก", "อารมณ์หลัก", "ความเข้มข้น (1-5)"])
        df_emo_num = df_emo.copy()
        if emo_ok:
            df_emo_num["ความเข้มข้น (1-5)"] = pd.to_numeric(
                df_emo_num["ความเข้มข้น (1-5)"], errors="coerce")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("จำนวนตัวละคร", len(df_chars))
        m2.metric("จำนวนฉาก", len(df_plot))
        if emo_ok and df_emo_num["ความเข้มข้น (1-5)"].notna().any():
            top_emo = df_emo_num["อารมณ์หลัก"].mode().iloc[0]
            peak = df_emo_num.loc[df_emo_num["ความเข้มข้น (1-5)"].idxmax()]
            m3.metric("อารมณ์เด่นที่สุด", str(top_emo))
            m4.metric("ฉากที่อารมณ์เข้มสุด", f"ฉาก {peak['ลำดับฉาก']}",
                      f"ระดับ {peak['ความเข้มข้น (1-5)']:g}")
        else:
            m3.metric("อารมณ์เด่นที่สุด", "-")
            m4.metric("ฉากที่อารมณ์เข้มสุด", "-")

        g1, g2, g3 = st.columns(3)
        with g1:
            st.markdown("**ตัวละครที่ถูกกล่าวถึงมากที่สุด**")
            if has_cols(df_chars, ["ชื่อ", "จำนวนครั้งที่กล่าวถึง"]):
                st.bar_chart(df_chars.set_index("ชื่อ")["จำนวนครั้งที่กล่าวถึง"],
                             color="#0E9AA7")
            else:
                st.info("ไม่มีข้อมูล")
        with g2:
            st.markdown("**จำนวนฉากในแต่ละช่วงโครงเรื่อง**")
            if has_cols(df_plot, ["ช่วงของโครงเรื่อง"]):
                counts = (df_plot["ช่วงของโครงเรื่อง"].value_counts()
                          .reindex(STAGE_ORDER, fill_value=0))
                st.bar_chart(counts, color="#1D4E89")
            else:
                st.info("ไม่มีข้อมูล")
        with g3:
            st.markdown("**ความถี่ของอารมณ์**")
            if emo_ok:
                st.bar_chart(df_emo_num["อารมณ์หลัก"].value_counts(), color="#17C3B2")
            else:
                st.info("ไม่มีข้อมูล")

    # ----- แท็บตัวละคร -----
    with tab1:
        st.dataframe(df_chars, width="stretch", hide_index=True)
        st.caption("จำนวนครั้งที่กล่าวถึง: นับด้วยโค้ด Python จากชื่อและชื่อเรียกอื่นที่ปรากฏในข้อความ ไม่รวมสรรพนาม")
        st.download_button("⬇️ ดาวน์โหลด CSV (ตัวละคร)", to_csv_bytes(df_chars),
                           "characters.csv", "text/csv", key="dl_chars")

    # ----- แท็บแผนผังความสัมพันธ์ -----
    with tab_net:
        if has_cols(df_rel, ["ตัวละคร A", "ตัวละคร B", "ประเภท", "ความแรง (1-5)"]) \
                and has_cols(df_chars, ["ชื่อ"]):
            stats = network_stats(df_rel)
            hub = stats.iloc[0]
            n1, n2, n3 = st.columns(3)
            n1.metric("จำนวนความสัมพันธ์", len(df_rel))
            n2.metric("ตัวละครที่เชื่อมโยงมากที่สุด", hub["ตัวละคร"],
                      f"{int(hub['จำนวนความสัมพันธ์'])} ความสัมพันธ์")
            strongest = df_rel.loc[df_rel["ความแรง (1-5)"].idxmax()]
            n3.metric("คู่ที่ความสัมพันธ์แรงที่สุด",
                      f"{strongest['ตัวละคร A']} – {strongest['ตัวละคร B']}")

            st.graphviz_chart(build_dot(df_chars, df_rel, True))

            legend_types = " &nbsp; ".join(
                f"<span style='color:{color}; font-size:1.2rem;'>●</span> {name}"
                for name, color in REL_COLORS.items()
                if name in set(df_rel["ประเภท"])
            )
            st.markdown(legend_types, unsafe_allow_html=True)
            st.caption(
                "สีแยกตามบทบาท (น้ำเงินเข้ม = ตัวเอก, แดง = ตัวร้าย, ฟ้าอ่อน = ตัวสมทบ)"
            )

            st.markdown("**ตารางความสัมพันธ์**")
            st.dataframe(df_rel, width="stretch", hide_index=True)

            with st.expander("📈 ความสำคัญของตัวละครในแผนผัง (คำนวณด้วยโค้ด)"):
                st.dataframe(stats, width="stretch", hide_index=True)

            st.download_button("⬇️ ดาวน์โหลด CSV (แผนผังความสัมพันธ์)", to_csv_bytes(df_rel),
                               "relations.csv", "text/csv", key="dl_rel")
        else:
            st.info("รอบนี้ Gemini ไม่ได้ส่งข้อมูลความสัมพันธ์ที่ใช้ได้ ลองกดวิเคราะห์อีกครั้ง")

    # ----- แท็บโครงเรื่อง -----
    with tab2:
        st.dataframe(df_plot, width="stretch", hide_index=True)
        st.download_button("⬇️ ดาวน์โหลด CSV (โครงเรื่อง)", to_csv_bytes(df_plot),
                           "plot.csv", "text/csv", key="dl_plot")

    # ----- แท็บอารมณ์ -----
    with tab3:
        st.dataframe(df_emo, width="stretch", hide_index=True)
        st.download_button("⬇️ ดาวน์โหลด CSV (อารมณ์)", to_csv_bytes(df_emo),
                           "emotions.csv", "text/csv", key="dl_emo")

        if show_chart and has_cols(df_emo, ["ลำดับฉาก", "ความเข้มข้น (1-5)"]):
            st.subheader("กราฟอารมณ์ตลอดเรื่อง")
            line_df = df_emo.copy()
            line_df["ความเข้มข้น (1-5)"] = pd.to_numeric(
                line_df["ความเข้มข้น (1-5)"], errors="coerce")
            st.line_chart(line_df.set_index("ลำดับฉาก")["ความเข้มข้น (1-5)"],
                          color="#0E9AA7")

            # กราฟจุดแยกสีตามช่วงโครงเรื่อง
            st.subheader("จุดอารมณ์แยกสีตามช่วงโครงเรื่อง")
            try:
                if not has_cols(df_plot, ["ลำดับ", "ช่วงของโครงเรื่อง"]):
                    raise ValueError("ไม่มีข้อมูลช่วงโครงเรื่อง")
                left = line_df[["ลำดับฉาก", "ความเข้มข้น (1-5)"]].copy()
                right = df_plot[["ลำดับ", "ช่วงของโครงเรื่อง"]].copy()
                left["ลำดับฉาก"] = pd.to_numeric(left["ลำดับฉาก"], errors="coerce")
                right["ลำดับ"] = pd.to_numeric(right["ลำดับ"], errors="coerce")
                merged = left.merge(right, left_on="ลำดับฉาก", right_on="ลำดับ", how="inner")
                merged = merged.dropna(subset=["ลำดับฉาก", "ความเข้มข้น (1-5)"])
                if merged.empty:
                    raise ValueError("เลขฉากของสองตารางไม่ตรงกัน")
                merged["ขนาด"] = 120
                st.scatter_chart(merged, x="ลำดับฉาก", y="ความเข้มข้น (1-5)",
                                 color="ช่วงของโครงเรื่อง", size="ขนาด")
            except Exception:
                st.info("ไม่สามารถแยกสีตามช่วงโครงเรื่องได้ในรอบนี้ (เลขฉากไม่ตรงกัน) ลองวิเคราะห์ใหม่อีกครั้ง")