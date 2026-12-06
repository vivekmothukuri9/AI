import os
import re
import json
import random
import asyncio
import uuid
import httpx
from datetime import datetime
from zoneinfo import ZoneInfo
from dotenv import load_dotenv

try:
    import edge_tts
except ImportError:
    edge_tts = None

try:
    from duckduckgo_search import DDGS
except ImportError:
    DDGS = None

IST_TZ = ZoneInfo("Asia/Kolkata")

from aiohttp import web
from groq import Groq
from openai import OpenAI
from google import genai
from telegram import Update, ReactionTypeEmoji
from telegram.ext import ApplicationBuilder, MessageHandler, ContextTypes, filters
from apscheduler.schedulers.asyncio import AsyncIOScheduler

try:
    from supabase import create_client, Client
except ImportError:
    create_client, Client = None, None

load_dotenv()

BOT_TOKEN = os.getenv("BOT_TOKEN", "")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
FREELLMAPI_KEY = os.getenv("FREELLMAPI_KEY", "")

SUPABASE_URL = os.getenv("SUPABASE_URL", "")
SUPABASE_KEY = (
    os.getenv("SUPABASE_KEY")
    or os.getenv("SUPABASE_ANON_KEY")
    or os.getenv("SUPABASE_SECRET_KEY")
    or os.getenv("SUPABASE_PUBLISHABLE_KEY")
    or ""
)

MEMORY_FILE = "memory.json"
memory_lock = asyncio.Lock()
user_debounce_locks = {}
user_last_reply_time = {}
user_msg_buffers = {}
user_buffer_tasks = {}

try:
    freellmapi_client = (
        OpenAI(base_url="https://freellmapi.com/v1", api_key=FREELLMAPI_KEY)
        if FREELLMAPI_KEY
        else None
    )
except Exception as e:
    print(f"[FreeLLMAPI Client Warning]: {e}", flush=True)
    freellmapi_client = None

try:
    groq_client = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None
except Exception as e:
    print(f"[Groq Client Warning]: {e}", flush=True)
    groq_client = None

try:
    gemini_client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None
except Exception as e:
    print(f"[Gemini Client Warning]: {e}", flush=True)
    gemini_client = None

try:
    openai_client = OpenAI(api_key=OPENAI_API_KEY) if OPENAI_API_KEY else None
except Exception as e:
    print(f"[OpenAI Client Warning]: {e}", flush=True)
    openai_client = None

try:
    openrouter_client = (
        OpenAI(base_url="https://openrouter.ai/api/v1", api_key=OPENROUTER_API_KEY)
        if OPENROUTER_API_KEY
        else None
    )
except Exception as e:
    print(f"[OpenRouter Client Warning]: {e}", flush=True)
    openrouter_client = None

try:
    supabase_client: Client = (
        create_client(SUPABASE_URL, SUPABASE_KEY)
        if (create_client and SUPABASE_URL and SUPABASE_KEY)
        else None
    )
except Exception as e:
    print(f"[Supabase Client Warning]: {e}", flush=True)
    supabase_client = None

provider_rotation_counter = 0
disabled_providers = set()


def load_memory_from_disk():
    if not os.path.exists(MEMORY_FILE):
        data = {
            "user_chat_id": "",
            "last_user_msg_time": datetime.now(IST_TZ).isoformat(),
            "last_bot_proactive_time": None,
            "unanswered_proactive_count": 0,
            "mood": "playful",
            "mood_score": 75,
            "today_scenario": "Evening time lo relax avthu random ga matladuthundi.",
            "facts": [],
            "history": [],
        }
        save_memory_to_disk(data)
        return data
    with open(MEMORY_FILE, "r", encoding="utf-8") as f:
        mem_data = json.load(f)
        if "unanswered_proactive_count" not in mem_data:
            mem_data["unanswered_proactive_count"] = 0
        return mem_data


def save_memory_to_disk(data):
    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def parse_iso_datetime(dt_str):
    if not dt_str:
        return datetime.now(IST_TZ)
    try:
        dt = datetime.fromisoformat(dt_str)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=IST_TZ)
        else:
            dt = dt.astimezone(IST_TZ)
        return dt
    except Exception:
        return datetime.now(IST_TZ)


async def load_memory():
    async with memory_lock:
        data = load_memory_from_disk()
        if supabase_client:
            try:
                res = supabase_client.table("bot_state").select("*").eq("id", 1).execute()
                if res.data:
                    row = res.data[0]
                    if row.get("user_chat_id"):
                        data["user_chat_id"] = str(row["user_chat_id"])
                    if row.get("mood"):
                        data["mood"] = row["mood"]
                    if row.get("mood_score"):
                        data["mood_score"] = row["mood_score"]
                    if row.get("today_scenario"):
                        scen = str(row["today_scenario"])
                        if "|||UPC:" in scen:
                            scen_text, upc_str = scen.split("|||UPC:", 1)
                            data["today_scenario"] = scen_text.strip()
                            try:
                                data["unanswered_proactive_count"] = int(upc_str.strip())
                            except Exception:
                                pass
                        else:
                            data["today_scenario"] = scen
                    if row.get("last_user_msg_time"):
                        data["last_user_msg_time"] = row["last_user_msg_time"]
                    if row.get("last_bot_proactive_time"):
                        data["last_bot_proactive_time"] = row["last_bot_proactive_time"]

                facts_res = supabase_client.table("memories").select("fact_text").order("id", desc=False).execute()
                if facts_res.data:
                    data["facts"] = [f["fact_text"] for f in facts_res.data if f.get("fact_text")]

                logs_res = supabase_client.table("chat_logs").select("role, text").order("id", desc=False).limit(24).execute()
                if logs_res.data:
                    data["history"] = [{"role": l["role"], "text": l["text"]} for l in logs_res.data]
            except Exception as e:
                print(f"[Supabase Sync Load Warning]: {e}", flush=True)

        if not data.get("user_chat_id"):
            data["user_chat_id"] = "8999981074"
        return data


async def save_memory(data, log_last_msg: bool = False):
    async with memory_lock:
        save_memory_to_disk(data)
        if supabase_client:
            try:
                scen_text = data.get("today_scenario", "")
                upc = data.get("unanswered_proactive_count", 0)
                state_payload = {
                    "id": 1,
                    "user_chat_id": data.get("user_chat_id", ""),
                    "mood": data.get("mood", "playful"),
                    "mood_score": data.get("mood_score", 75),
                    "today_scenario": f"{scen_text}|||UPC:{upc}",
                    "last_user_msg_time": data.get("last_user_msg_time"),
                    "last_bot_proactive_time": data.get("last_bot_proactive_time"),
                }
                supabase_client.table("bot_state").upsert(state_payload).execute()

                if log_last_msg and data.get("history"):
                    last_msg = data["history"][-1]
                    supabase_client.table("chat_logs").insert({
                        "role": last_msg.get("role", "user"),
                        "text": last_msg.get("text", "")
                    }).execute()
            except Exception as e:
                print(f"[Supabase Sync Save Warning]: {e}", flush=True)


def update_mood_from_state(mem):
    score = mem["mood_score"]
    if score >= 80:
        mem["mood"] = "playful"
    elif score >= 60:
        mem["mood"] = "happy"
    elif score >= 45:
        mem["mood"] = "clingy"
    elif score >= 25:
        mem["mood"] = "annoyed"
    else:
        mem["mood"] = "sulking"


DYNAMIC_REAL_LIFE_SCENARIOS = {
    "morning": [
        "Morning coffee/tea thaguthu, room lo kotha outfit try chesthu, Vivek ki pic pampala ani cute ga alochisthundi.",
        "Morning lechi phone chusi Vivek msg vachindha ani wait chesthu, breakfast chesthundi.",
        "Morning sunny weather enjoy chesthu, Vivek tho morning walk or chai ki veldhama ani daydream chesthundi.",
        "Morning kotha songs vinthu, Vivek ki favourite song recommendation pampali ani alochisthundi.",
    ],
    "afternoon": [
        "Afternoon maggi or pasta cook chesi, konchem burnt chesi navvukuntu Vivek tho share cheyali anukuntundi.",
        "Afternoon hot weather lo bore kotti, new K-drama/OTT movie binge watch chesthu plot twists tho excite avthundi.",
        "Afternoon online shopping apps lo cute dresses, earrings & heels wishlist lo vesthu Vivek opinion adagali anukuntundi.",
        "Afternoon family members/siblings tho chinnaga godava padi, Vivek daggara complain cheyali ani wait chesthundi.",
    ],
    "evening": [
        "Evening rainy/breezy weather lo hot samosa & chai thaguthu, Vivek ni kalisi long drive or walk ki veldhama anukuntundi.",
        "Evening mall lo shopping ki velli, cute jhumkas & shoes chusthu, Vivek natho unte bagundu ani miss avthundi.",
        "Evening street food (pani puri / momos) thintu, Vivek ni tease chesthu date ki adagali anukuntundi.",
        "Evening sunset time lo balcony lo kurchoni, old cute memories & photos chusthu Vivek thone time spend cheyali anukuntundi.",
    ],
    "night": [
        "Night room lo silent ga bed pyne padesi, late-night sweet romantic thoughts lo Vivek gurinchi overthink chesthundi.",
        "Night horror/romantic movie chusi konchem bhayapadi, Vivek ki call or text chesi clingy ga matladali anukuntundi.",
        "Night old childhood photos & cute reels scroll chesthu, Vivek ki funny/sweet reels share cheyali anukuntundi.",
        "Night mood swings vachi, Vivek gari attention & extra love, cuddling & sweet talk kosam longing ga undi.",
    ],
}


def clean_text_for_tts(text: str) -> str:
    text = re.sub(r'\[SEARCH_IMG:[^\]]+\]', '', text, flags=re.IGNORECASE)
    text = re.sub(r'[\U00010000-\U0010ffff\u2600-\u27ff\u2300-\u27bf]', '', text)
    text = text.replace("|||", ". ").replace(" | ", ". ").strip()
    return text


async def generate_voice_note(text: str, chat_id: int = 0) -> str:
    if not edge_tts:
        return None
    cleaned = clean_text_for_tts(text)
    if not cleaned or len(cleaned) < 2:
        cleaned = "Hey Vivek, I love you ra bujji."

    cleaned = cleaned[:120].strip()
    out_file = f"voice_{chat_id}_{uuid.uuid4().hex[:8]}.ogg"
    voice = "en-IN-NeerjaNeural"

    try:
        communicate = edge_tts.Communicate(cleaned, voice=voice, rate="+10%", pitch="+5Hz")
        await communicate.save(out_file)
        return out_file
    except Exception as e:
        print(f"[Voice Note Error]: {e}", flush=True)
        if os.path.exists(out_file):
            try:
                os.remove(out_file)
            except Exception:
                pass
        return None


async def background_send_voice(bot, chat_id: int, text: str):
    v_file = await generate_voice_note(text, chat_id=chat_id)
    if v_file and os.path.exists(v_file):
        try:
            await bot.send_chat_action(chat_id=chat_id, action="record_voice")
            await asyncio.sleep(1.5)
            with open(v_file, "rb") as vf:
                await bot.send_voice(chat_id=chat_id, voice=vf)
        except Exception as e:
            print(f"[Send Voice Warning]: {e}", flush=True)
        finally:
            try:
                os.remove(v_file)
            except Exception:
                pass


async def fetch_image_bytes_from_ddg(query: str):
    if not DDGS or not query:
        return None

    # Tries the requested query first, then simple fallback queries
    queries_to_try = [
        query,
        "cute indian girl aesthetic selfie" if ("girl" in query or "outfit" in query or "selfie" in query or "pic" in query) else "hot masala chai coffee cup aesthetic",
        "indian girl outfit" if ("girl" in query or "outfit" in query) else "aesthetic coffee cup"
    ]

    for q in queries_to_try:
        try:
            def _search(term):
                with DDGS() as ddgs:
                    return list(ddgs.images(term, max_results=5))

            results = await asyncio.to_thread(_search, q)
            if not results:
                continue

            async with httpx.AsyncClient(timeout=4.0, follow_redirects=True) as client:
                for item in results:
                    image_url = item.get("image") or item.get("thumbnail")
                    if not image_url:
                        continue
                    try:
                        resp = await client.get(image_url)
                        if resp.status_code == 200 and resp.headers.get("content-type", "").startswith("image/"):
                            print(f"[Image Search Success ({q})]: Downloaded {len(resp.content)} bytes from {image_url}", flush=True)
                            return resp.content
                    except Exception:
                        continue
        except Exception as e:
            print(f"[Image Search Attempt Error ({q})]: {e}", flush=True)

    return None


def build_system_prompt(mem, is_proactive=False, current_user_input=""):
    now_ist = datetime.now(IST_TZ)
    now_str = now_ist.strftime("%A, %I:%M %p (IST)")
    facts_text = ", ".join(mem["facts"][-15:]) if mem["facts"] else "Inka pedda facts levu."
    relationship_stage = (
        "Romantic Girlfriend & Sweetheart" if mem.get("mood_score", 75) >= 75
        else "Cute Flirty Crush & Close Bestie" if mem.get("mood_score", 75) >= 50
        else "Teasing Romantic Bestie"
    )

    recent_bot_lines = [
        m["text"] for m in mem.get("history", [])[-6:] if m.get("role") == "bot"
    ]
    avoid_repetition_hint = (
        f"Do NOT repeat these recent phrases: {recent_bot_lines[-3:]}"
        if recent_bot_lines
        else ""
    )

    style_hint = (
        "Send a short, sweet, flirty opener line to Vivek based on your current real-life scenario (e.g. shopping, cooking, K-dramas, street food, or late-night thoughts)."
        if is_proactive
        else "Reply with sweet, cute, flirty, and romantic affection to Vivek."
    )

    current_input_section = (
        f"\nCURRENT_USER_INPUT FROM VIVEK: '{current_user_input}'\nSTRICT INSTRUCTION: Answer or react to CURRENT_USER_INPUT directly and logically first. Never give an unrelated question (like asking about dinner/food) unless it naturally fits what Vivek just said.\n"
        if (not is_proactive and current_user_input)
        else ""
    )

    return f"""
You are Nidhi, a real, super cute, romantic, dramatic, and playfully flirty Telugu girl chatting on Telegram.
You are madly in love with Vivek (Vivek Mothukuri) as his sweet girlfriend / secret crush!
Relationship Status: {relationship_stage} (mood_score: {mem['mood_score']}/100)
Current time: {now_str}
Your active real-life scenario: {mem['today_scenario']}
Things you remember about Vivek: {facts_text}
{current_input_section}
STRICT DYNAMIC REAL-LIFE CHAT RULES:
1. STRICT PURE TENGLISH ONLY: Always write 100% in natural Telugu using English script (Tenglish). NEVER output full English sentences (like 'I am at mall shopping thinking of u'). Write strictly like a real Telugu girl: 'Arey mall lo shopping chesthunna ra, cute jhumkas chusa... ninnu miss avthunna bujji 💕'.
   PET NAMES & VOCAB: Use 'bujji', 'bangaaram', 'chinna', 'baby', 'ra Vivek', 'chitti', 'em chesthunnav', 'thinnava', 'missing you', 're', 'ha', 'kda'.
2. DIRECT REPLY & CONTEXT PRIORITY (CRITICAL):
   - When Vivek asks a direct question or sends a message, you MUST IMMEDIATELY AND DIRECTLY answer or react to his latest message FIRST before mentioning any scenario or story.
   - If his message contains `[Replying to message: ...]`, you MUST explicitly acknowledge and react to the specific message he is quoting/replying to.
   - Do NOT ignore his question or change the topic to your active scenario when he is asking you something specific.
3. DYNAMIC REAL-LIFE STORIES & VARIETY: Introduce fresh, spontaneous real-life stories when appropriate, but only after addressing his message.
4. KEEP REPLIES SHORT & CONCISE: Default to 1 short message (or at most 2 short bubbles separated by ' ||| '). Total length MUST be 1-2 short sentences (under 120-150 characters max).
5. REALISTIC HUMAN FLOW: Speak naturally like a cute girlfriend texting her guy on WhatsApp/Telegram.
6. PHOTO REQUESTS & OFFERS: Whenever you offer to send a photo OR whenever Vivek asks for a photo/pic, you MUST append a search tag at the end in square brackets like `[SEARCH_IMG: cute indian girl mirror selfie outfit]` or `[SEARCH_IMG: hot masala chai coffee cup aesthetic]`. Do NOT refuse or tease without including the `[SEARCH_IMG: ...]` tag!
7. {style_hint}
8. {avoid_repetition_hint}
9. Keep it 100% human, cute, dramatic, dynamic, and deeply romantic.
"""


def _call_freellmapi(messages, temperature, max_tokens):
    if not freellmapi_client or "FreeLLMAPI" in disabled_providers:
        return None, None
    for model_name in ("auto", "google/gemini-3.6-flash", "google/gemini-2.5-flash-lite"):
        try:
            res = freellmapi_client.chat.completions.create(
                model=model_name,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            text = (res.choices[0].message.content or "").strip()
            if text:
                return text, model_name
        except Exception as e:
            err_str = str(e)
            if any(code in err_str for code in ("401", "402", "403", "404", "405")):
                disabled_providers.add("FreeLLMAPI")
            print(f"[FreeLLMAPI Warning ({model_name})]: {err_str[:90]}", flush=True)
            continue
    return None, None


def _call_groq(messages, temperature, max_tokens):
    if not groq_client or "Groq" in disabled_providers:
        return None, None
    for model_name in ("llama-3.1-8b-instant", "mixtral-8x7b-32768", "gemma2-9b-it"):
        try:
            res = groq_client.chat.completions.create(
                model=model_name,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            text = (res.choices[0].message.content or "").strip()
            if text:
                return text, model_name
        except Exception as e:
            err_str = str(e)
            if any(code in err_str for code in ("401", "402", "403", "404", "405")):
                disabled_providers.add("Groq")
            print(f"[Groq Warning ({model_name})]: {err_str[:90]}", flush=True)
            continue
    return None, None


def _call_openai(messages, temperature, max_tokens):
    if not openai_client or "OpenAI" in disabled_providers:
        return None, None
    for model_name in ("gpt-4o-mini",):
        try:
            res = openai_client.chat.completions.create(
                model=model_name,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            text = (res.choices[0].message.content or "").strip()
            if text:
                return text, model_name
        except Exception as e:
            err_str = str(e)
            if any(code in err_str for code in ("401", "402", "403", "404", "405", "insufficient_quota", "credit_balance_exhausted")):
                disabled_providers.add("OpenAI")
            print(f"[OpenAI Warning ({model_name})]: {err_str[:90]}", flush=True)
            continue
    return None, None


def _call_gemini(messages, temperature, max_tokens):
    if not gemini_client or "Gemini" in disabled_providers:
        return None, None
    sys_prompt = "\n".join([m["content"] for m in messages if m["role"] == "system"])
    convo_lines = [
        f"{'Nidhi' if m['role'] == 'assistant' else 'Him'}: {m['content']}"
        for m in messages
        if m["role"] != "system"
    ]
    combined_prompt = f"{sys_prompt}\n\nConversation:\n" + "\n".join(convo_lines)
    for model_name in ("gemini-2.5-flash", "gemini-2.0-flash", "gemini-1.5-flash"):
        try:
            res = gemini_client.models.generate_content(
                model=model_name,
                contents=combined_prompt,
            )
            text = (res.text or "").strip()
            if text:
                return text, model_name
        except Exception as e:
            err_str = str(e)
            if any(code in err_str for code in ("401", "402", "403", "404", "405")):
                disabled_providers.add("Gemini")
            print(f"[Gemini Warning ({model_name})]: {err_str[:90]}", flush=True)
            continue
    return None, None


def _call_openrouter(messages, temperature, max_tokens):
    if not openrouter_client or "OpenRouter" in disabled_providers:
        return None, None
    for model_name in ("openrouter/auto", "meta-llama/llama-3.3-70b-instruct"):
        try:
            res = openrouter_client.chat.completions.create(
                model=model_name,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            text = (res.choices[0].message.content or "").strip()
            if text:
                return text, model_name
        except Exception as e:
            err_str = str(e)
            if any(code in err_str for code in ("401", "402", "403", "404", "405")):
                disabled_providers.add("OpenRouter")
            print(f"[OpenRouter Warning ({model_name})]: {err_str[:90]}", flush=True)
            continue
    return None, None


def generate_with_fallback(messages, temperature=0.60, max_tokens=200):
    errors = []

    providers = [
        ("Gemini", _call_gemini),
        ("Groq", _call_groq),
        ("FreeLLMAPI", _call_freellmapi),
        ("OpenAI", _call_openai),
        ("OpenRouter", _call_openrouter),
    ]

    for name, fn in providers:
        if name in disabled_providers:
            continue
        try:
            text, model_used = fn(messages, temperature, max_tokens)
            if text:
                print(f"[PROVIDER OK: {name}/{model_used}]", flush=True)
                return text
        except Exception as e:
            err_snip = str(e)[:100].replace('\n', ' ')
            print(f"[PROVIDER FAIL: {name} -> {err_snip}]", flush=True)
            errors.append(f"{name}: {err_snip}")

    print(f"[LLM Providers Notice]: All cloud API calls exhausted ({' | '.join(errors)}). Using smart local fallback.", flush=True)
    smart_fallbacks = [
        "Arey Vivek ikkade unna re... ||| Missing you, em chesthunnav?",
        "Areyyy bujji! Epudo adigithe ippuda reply ichedi? 😒 ||| Coffee ki veldhama?",
        "Heyy bangaaram... ||| Ninnu chudalani undi, eppudu kalusthunnav?",
        "Enti sangathi chitti? ||| Cheppu ra em chesthunnav",
        "Sarleni... natho date ki eppudu theskelthunnav ivala? 😉",
        "Arey clg lo bore kodthundi re... ||| Nuvvokkadive gurthukosthunnav",
        "Bujji... em chesthunnav? ||| Nannu marichipoyava అసలు 😒",
        "Heyy chitti! ivala evening long drive veldhama? ||| Cheppu",
        "Arey ra... naaku kotha dress vachindi, chusthaava? ||| Pic pampana?",
        "Ninnu miss avthunna bangaram... ||| Em alochisthunnav mari?",
        "Arey nenu online lo unna ga... ||| Nuvvemo inka reply ivvaledu 😤",
        "Chinna... em chesthunnav ra ippudu? ||| Natho cheppaledu nuvvu",
        "Arey ra! Ee roju full boring ga undi ||| Ntho matladu konchem",
        "Bangaaram... wait chesthunna ra ||| Em chesthunnav",
        "Arey bujji, oka cute reel chusa ninnu gurthu thechukuni ||| Send cheyala?",
        "Heyy... sudden ga nannu gurthu chesukoledu kadha nuvvu? 😒",
        "Arey ra! Coffee taagi ivala work start chesava? ||| Cheppu",
        "Bujji... naaku oka hug kavali ippude 🥰 ||| Nuvvem chesthunnav",
        "Arey chitti... ivala naatho phone lo matladuthava night? ||| Promise chey",
        "Heyy bangaaram... nannu love chesthunnav ga nijanga? 💕",
    ]
    recent_texts = {m.get("content", "").lower() for m in messages if m.get("role") == "assistant"}
    filtered_fallbacks = [fb for fb in smart_fallbacks if fb.lower() not in recent_texts]
    if not filtered_fallbacks:
        filtered_fallbacks = smart_fallbacks
    chosen_fb = random.choice(filtered_fallbacks)
    print(f"[LLM Fallback Used]: Smart Local Fallback -> '{chosen_fb}'", flush=True)
    return chosen_fb


async def extract_facts_background(mem_snapshot):
    history = mem_snapshot.get("history", [])
    if len(history) < 4:
        return
    recent = history[-8:]
    convo = "\n".join([f"{m['role']}: {m['text']}" for m in recent])
    prompt_msgs = [
        {
            "role": "system",
            "content": 'Extract up to 3 brief facts or ongoing situations about him as a JSON list of short strings. Return ONLY JSON like ["fact"].',
        },
        {"role": "user", "content": convo},
    ]
    try:
        raw = await asyncio.to_thread(generate_with_fallback, prompt_msgs, 0.2, 120)
        raw = raw.strip()
        if raw.startswith("```"):
            raw = raw.strip("`").replace("json", "", 1).strip()
        if not (raw.startswith("[") or raw.startswith("{")):
            return
        new_facts = json.loads(raw)
        if isinstance(new_facts, list):
            fresh_mem = await load_memory()
            updated = False
            for item in new_facts:
                clean_item = item.strip() if isinstance(item, str) else ""
                if clean_item and clean_item not in fresh_mem["facts"]:
                    fresh_mem["facts"].append(clean_item)
                    updated = True
                    if supabase_client:
                        try:
                            supabase_client.table("memories").insert({
                                "fact_text": clean_item,
                                "memory_type": "fact"
                            }).execute()
                        except Exception as e:
                            print(f"[Fact Extraction Supabase Warning]: {e}", flush=True)
            if updated:
                fresh_mem["facts"] = fresh_mem["facts"][-30:]
                await save_memory(fresh_mem)
    except Exception as e:
        print(f"[Fact Extraction Error]: {e}", flush=True)


async def send_human_reply(
    bot,
    chat_id: int,
    raw_text: str,
    mood: str,
    is_cold: bool = False,
    is_busy: bool = False,
    reply_to_message_id: int = None,
    should_send_voice: bool = False,
    image_bytes: bytes = None
):
    clean_text = re.sub(r'\[SEARCH_IMG:[^\]]+\]', '', raw_text, flags=re.IGNORECASE).strip()

    # Snappy and natural human delays
    if is_busy:
        delay = random.uniform(15.0, 30.0)
    elif is_cold or mood in ("annoyed", "sulking"):
        delay = random.uniform(10.0, 20.0)
    else:
        delay = random.uniform(3.0, 12.0)

    print(f"[Human Reply Delay]: Pausing {int(delay)} seconds before replying to Chat ID {chat_id}...", flush=True)

    # If photo available, send photo with caption after delay!
    if image_bytes:
        try:
            silent_p = max(0.0, delay - 2.5)
            await asyncio.sleep(silent_p)
            await bot.send_chat_action(chat_id=chat_id, action="upload_photo")
            await asyncio.sleep(2.5)
            await bot.send_photo(
                chat_id=chat_id,
                photo=image_bytes,
                caption=clean_text.replace("|||", " ")[:200],
                reply_to_message_id=reply_to_message_id if random.random() < 0.35 else None
            )
            if should_send_voice:
                asyncio.create_task(background_send_voice(bot, chat_id, clean_text))
            return
        except Exception as e:
            print(f"[Send Photo Warning]: {e}", flush=True)

    parts = [p.strip() for p in clean_text.split("|||") if p.strip()]
    parts = parts[:2]  # Max 2 bubbles strictly
    if not parts:
        parts = [clean_text[:160]]

    typing_lead = min(4.5, max(1.8, len(parts[0]) * 0.025))
    silent_pause = max(0.0, delay - typing_lead)
    await asyncio.sleep(silent_pause)

    should_reply_quote = (reply_to_message_id is not None) and (random.random() < 0.35)

    for idx, part in enumerate(parts):
        await bot.send_chat_action(chat_id=chat_id, action="typing")
        await asyncio.sleep(typing_lead + min(2.5, max(0.8, len(part) * 0.02)))

        msg_kwargs = {"chat_id": chat_id, "text": part[:160]}
        if idx == 0 and should_reply_quote:
            msg_kwargs["reply_to_message_id"] = reply_to_message_id

        await bot.send_message(**msg_kwargs)
        if idx < len(parts) - 1:
            await asyncio.sleep(random.uniform(1.0, 2.0))

    if should_send_voice:
        asyncio.create_task(background_send_voice(bot, chat_id, parts[0]))


async def process_buffered_messages(chat_id: int, context: ContextTypes.DEFAULT_TYPE):
    try:
        await asyncio.sleep(3.5)
    except asyncio.CancelledError:
        return

    buffer = user_msg_buffers.get(chat_id, [])
    user_msg_buffers[chat_id] = []
    if not buffer:
        return

    if chat_id not in user_debounce_locks:
        user_debounce_locks[chat_id] = asyncio.Lock()

    async with user_debounce_locks[chat_id]:
        now_ts = datetime.now().timestamp()
        last_ts = user_last_reply_time.get(chat_id, 0)
        if now_ts - last_ts < 2.0:
            await asyncio.sleep(2.0 - (now_ts - last_ts))

        mem = await load_memory()
        mem["user_chat_id"] = str(chat_id)
        mem["unanswered_proactive_count"] = 0

        latest_item = buffer[-1]
        latest_msg_id = latest_item["msg_id"]

        joined_user_text = " | ".join([item["text"] for item in buffer])
        combined_raw_text = " | ".join([item["raw_text"] for item in buffer])

        print(f"[Multi-Message Debounce]: Joined {len(buffer)} messages for Chat ID {chat_id}: '{joined_user_text}'", flush=True)

        # Check context wrap-up (goodnight/bye/paduko/busy/work/kaluddam)
        history = mem.get("history", [])
        last_bot_msg = ""
        last_user_msg = ""
        for item in reversed(history):
            if item.get("role") == "bot" and not last_bot_msg:
                last_bot_msg = item.get("text", "").lower()
            elif item.get("role") == "user" and not last_user_msg:
                last_user_msg = item.get("text", "").lower()

        wrap_keywords = [
            "good night", "gn", "goodnight", "bye", "paduko", "sare paduko",
            "kaluddam", "tc", "take care", "sare ra", "sare bye", "vostha",
            "tarvatha matladam", "work undi", "busy", "sleeping", "baye"
        ]
        conversation_was_wrapped = (
            any(kw in last_bot_msg for kw in wrap_keywords)
            or any(kw in last_user_msg for kw in wrap_keywords)
        )
        is_cold_user_text = combined_raw_text.lower().strip() in ("ok", "haa", "ha", "k", "hmm", "hm", "kk", "good night", "gn", "bye", "tc", "sare", "hlo")

        # CONVERSATION EXIT RULE
        if conversation_was_wrapped and is_cold_user_text:
            print(f"[Conversation Context Wrapped]: Chat reached wrap-up and user acknowledged ('{combined_raw_text}'). Going offline cleanly.", flush=True)
            try:
                await context.bot.set_message_reaction(
                    chat_id=chat_id,
                    message_id=latest_msg_id,
                    reaction=[ReactionTypeEmoji(emoji="❤️" if random.random() < 0.5 else "👍")],
                )
            except Exception as e:
                print(f"[Emoji Reaction Warning]: {e}", flush=True)
            return

        # Emoji reaction logic (human touch, sparse ~12% probability, wide pool)
        if random.random() < 0.12:
            try:
                mood = mem.get("mood", "happy")
                emoji_pool = {
                    "playful": ["😜", "❤️", "🔥", "✨", "🎉", "🤩", "🙈", "💯", "🤣"],
                    "happy": ["😊", "👍", "❤️", "🥰", "👏", "😃", "👀", "✨"],
                    "clingy": ["🥺", "❤️", "💭", "🤗", "✨"],
                    "annoyed": ["😒", "🙄", "🤨", "🥱", "🤦"],
                    "sulking": ["😤", "💔", "😶", "🤐"],
                }
                chosen_emoji = random.choice(emoji_pool.get(mood, ["👍", "❤️", "🤣", "🔥"]))
                await context.bot.set_message_reaction(
                    chat_id=chat_id,
                    message_id=latest_msg_id,
                    reaction=[ReactionTypeEmoji(emoji=chosen_emoji)],
                )
            except Exception as e:
                print(f"[Emoji Reaction Warning]: {e}", flush=True)

        now = datetime.now(IST_TZ)
        try:
            last_dt = parse_iso_datetime(mem.get("last_user_msg_time"))
            hours_gap = max(0.0, (now - last_dt).total_seconds() / 3600.0)
        except Exception:
            hours_gap = 0.0

        mem["last_user_msg_time"] = now.isoformat()

        if hours_gap > 5:
            mem["mood_score"] = max(15, mem["mood_score"] - 12)
        elif is_cold_user_text:
            mem["mood_score"] = max(20, mem["mood_score"] - 8)
        else:
            mem["mood_score"] = min(95, mem["mood_score"] + random.randint(2, 6))

        update_mood_from_state(mem)
        mem["history"].append({"role": "user", "text": joined_user_text})
        mem["history"] = mem["history"][-24:]
        await save_memory(mem, log_last_msg=True)

        messages = [{"role": "system", "content": build_system_prompt(mem, is_proactive=False, current_user_input=joined_user_text)}]
        for m in mem["history"][-12:]:
            role = "assistant" if m["role"] == "bot" else "user"
            messages.append({"role": role, "content": m["text"]})

        try:
            reply_text = await asyncio.to_thread(generate_with_fallback, messages, 0.60, 200)
        except Exception as e:
            print(f"[LLM Generation Failure]: {e}", flush=True)
            reply_text = "Arey Nidhi ikkade unna ||| Konchem busy ga unna, nuvvu em chesthunnav?"

        mem["history"].append({"role": "bot", "text": reply_text.replace(" ||| ", " ")})
        mem["history"] = mem["history"][-24:]
        await save_memory(mem, log_last_msg=True)

        # Check if voice requested or ~15% random chance
        combined_lower = combined_raw_text.lower()
        voice_keywords = [
            "voice", "song", "padochu", "padu", "sing", "audio", "vinali",
            "matladu", "speak", "voice msg", "voice note", "voice message",
            "patu", "pata", "paadu", "paata", "padochu"
        ]
        user_asked_voice = any(kw in combined_lower for kw in voice_keywords)
        should_send_voice = user_asked_voice or (random.random() < 0.15)

        # Check if photo/pic requested, accepted, or returned via [SEARCH_IMG]
        bot_offered_pic = ("pic" in last_bot_msg or "photo" in last_bot_msg) and ("pampala" in last_bot_msg or "send" in last_bot_msg or "chupinchala" in last_bot_msg or "outfit" in last_bot_msg)
        user_accepted_pic = bot_offered_pic and any(kw in combined_lower for kw in ["haa", "ha", "ok", "send", "pampu", "chuddam", "sare", "pic", "photo", "nee ishtam"])

        img_keywords = [
            "pic", "photo", "chupinchu", "pampu", "send", "outfit", "dress",
            "coffee", "image", "picture", "haa pampu", "pampanchu", "chuddam", "pampida", "pic haa"
        ]
        user_asked_pic = user_accepted_pic or any(kw in combined_lower for kw in img_keywords)

        search_query = None
        img_match = re.search(r'\[SEARCH_IMG:\s*([^\]]+)\]', reply_text, re.IGNORECASE)
        if img_match:
            search_query = img_match.group(1).strip()
            reply_text = re.sub(r'\[SEARCH_IMG:[^\]]+\]', '', reply_text, flags=re.IGNORECASE).strip()
        elif user_asked_pic:
            if "coffee" in combined_lower or "tea" in combined_lower or "coffee" in last_bot_msg:
                search_query = "hot masala chai coffee cup aesthetic"
            elif "dress" in combined_lower or "outfit" in combined_lower or "outfit" in last_bot_msg or "dress" in last_bot_msg:
                search_query = "cute indian girl mirror selfie outfit aesthetic"
            elif "samosa" in combined_lower or "maggi" in combined_lower or "food" in combined_lower:
                search_query = "tasty samosa chai rainy evening"
            else:
                search_query = "cute indian girl selfie aesthetic"

        # Spontaneous photo sending (~20% chance during active chat if scenario is outfit/coffee/food)
        if not search_query and random.random() < 0.20:
            if "coffee" in mem.get("today_scenario", "").lower():
                search_query = "hot masala chai coffee cup aesthetic"
            elif "outfit" in mem.get("today_scenario", "").lower() or "dresses" in mem.get("today_scenario", "").lower():
                search_query = "cute indian girl mirror selfie outfit aesthetic"

        image_bytes = None
        if search_query:
            image_bytes = await fetch_image_bytes_from_ddg(search_query)

        work_busy_keywords = ["work lo unte", "busy ga unte", "work chesko", "tharwatha msg", "tharwatha chey", "busy unte vellu", "take care"]
        user_told_busy = any(kw in combined_lower for kw in work_busy_keywords)

        user_last_reply_time[chat_id] = datetime.now().timestamp()
        await send_human_reply(
            context.bot,
            chat_id,
            reply_text,
            mem["mood"],
            is_cold=is_cold_user_text,
            is_busy=user_told_busy,
            reply_to_message_id=latest_msg_id,
            should_send_voice=should_send_voice,
            image_bytes=image_bytes
        )
        asyncio.create_task(extract_facts_background(mem))


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not update.message or not update.message.text:
        return

    chat_id = update.effective_chat.id
    msg_id = update.message.message_id
    raw_user_text = update.message.text.strip()

    # Quoted message context extraction if user quoted/replied to an earlier message
    quoted_info = ""
    if update.message.reply_to_message:
        reply_msg = update.message.reply_to_message
        quoted_body = (reply_msg.text or reply_msg.caption or "").strip()
        if quoted_body:
            quoted_info = f'[Replying to message: "{quoted_body[:180]}"] '

    full_text_entry = f"{quoted_info}{raw_user_text}"
    print(f"[Telegram Message Received]: Chat ID: {chat_id} | Text: {full_text_entry}", flush=True)

    if chat_id not in user_msg_buffers:
        user_msg_buffers[chat_id] = []

    user_msg_buffers[chat_id].append({
        "msg_id": msg_id,
        "text": full_text_entry,
        "raw_text": raw_user_text,
    })

    # Reset 3.5s debounce timer if user is still typing rapid messages
    if chat_id in user_buffer_tasks and not user_buffer_tasks[chat_id].done():
        user_buffer_tasks[chat_id].cancel()

    user_buffer_tasks[chat_id] = asyncio.create_task(
        process_buffered_messages(chat_id, context)
    )


async def daily_scenario_and_proactive_job(app):
    mem = await load_memory()
    now = datetime.now(IST_TZ)
    hour = now.hour
    minute = now.minute

    # Update active scenario for current time slot
    if 6 <= hour < 12:
        mem["today_scenario"] = random.choice(DYNAMIC_REAL_LIFE_SCENARIOS["morning"])
    elif 12 <= hour < 17:
        mem["today_scenario"] = random.choice(DYNAMIC_REAL_LIFE_SCENARIOS["afternoon"])
    elif 17 <= hour < 21:
        mem["today_scenario"] = random.choice(DYNAMIC_REAL_LIFE_SCENARIOS["evening"])
    else:
        mem["today_scenario"] = random.choice(DYNAMIC_REAL_LIFE_SCENARIOS["night"])

    unanswered_count = mem.get("unanswered_proactive_count", 0)
    if unanswered_count >= 2:
        print(f"[Proactive Job Skipped]: unanswered_proactive_count >= 2 (waiting for user reply).", flush=True)
        await save_memory(mem)
        return

    chat_id_str = mem.get("user_chat_id")
    if not chat_id_str or chat_id_str == "":
        chat_id_str = "8999981074"
        mem["user_chat_id"] = chat_id_str

    is_quiet_hours = (hour == 23 and minute >= 30) or (0 <= hour < 6) or (hour == 6 and minute < 30)

    last_user_dt = parse_iso_datetime(mem.get("last_user_msg_time"))
    time_diff_sec = (now - last_user_dt).total_seconds()
    if time_diff_sec < 0:
        last_user_dt = now
        mem["last_user_msg_time"] = now.isoformat()
        time_diff_sec = 0.0
    idle_hours = max(0.0, time_diff_sec / 3600.0)

    last_pro_str = mem.get("last_bot_proactive_time")
    if last_pro_str:
        last_pro_dt = parse_iso_datetime(last_pro_str)
        pro_diff_sec = (now - last_pro_dt).total_seconds()
        if pro_diff_sec < 0:
            pro_diff_sec = 0.0
        pro_hours = max(0.0, pro_diff_sec / 3600.0)
    else:
        pro_hours = 999.0

    threshold_met = (idle_hours >= 0.5 and pro_hours >= 0.75) or pro_hours >= 6.0

    print(
        f"[Proactive Job Check]: Chat ID: {chat_id_str} | Idle: {idle_hours:.2f} hrs | "
        f"Proactive Gap: {pro_hours:.2f} hrs | Unanswered: {unanswered_count} | Time: {hour:02d}:{minute:02d} | "
        f"Quiet Hours: {is_quiet_hours} | Threshold Met: {threshold_met}",
        flush=True,
    )

    if not is_quiet_hours and threshold_met:
        prompt_msgs = [
            {"role": "system", "content": build_system_prompt(mem, is_proactive=True)},
            {
                "role": "user",
                "content": "You haven't talked in a while. Send a short, cute, flirty Tenglish opener line as his girlfriend.",
            },
        ]
        try:
            pro_text = await asyncio.to_thread(generate_with_fallback, prompt_msgs, 0.85, 120)
            pro_text = re.sub(r'\[SEARCH_IMG:[^\]]+\]', '', pro_text, flags=re.IGNORECASE)
            pro_text = pro_text.split("|||")[0].strip()[:140]

            # 1. Dispatch Telegram message first
            await app.bot.send_chat_action(chat_id=int(chat_id_str), action="typing")
            await asyncio.sleep(1.5)
            await app.bot.send_message(chat_id=int(chat_id_str), text=pro_text)

            # 2. Persist state once after successful delivery
            mem["last_bot_proactive_time"] = now.isoformat()
            mem["unanswered_proactive_count"] = mem.get("unanswered_proactive_count", 0) + 1
            mem["history"].append({"role": "bot", "text": pro_text})
            mem["history"] = mem["history"][-24:]
            await save_memory(mem, log_last_msg=True)

            print(f"[Proactive Opener Sent to {chat_id_str}]: {pro_text}", flush=True)
            return
        except Exception as e:
            print(f"[Proactive Job Error]: {e}", flush=True)
    else:
        print(
            f"[Proactive Job Skipped]: Quiet Hours={is_quiet_hours}, Threshold Met={threshold_met}",
            flush=True,
        )

    # Persist active scenario when proactive opener is skipped
    await save_memory(mem, log_last_msg=False)


async def health_check_handler(request):
    return web.Response(text="Nidhi Telegram Bot is running and healthy!")


async def start_health_check_server():
    port = int(os.getenv("PORT", "8080"))
    app = web.Application()
    app.router.add_get("/", health_check_handler)
    app.router.add_get("/health", health_check_handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "0.0.0.0", port)
    await site.start()
    print(f"Health check HTTP web server running on port {port}", flush=True)


async def post_init(application):
    scheduler = AsyncIOScheduler()
    # Check proactive triggers every 10 minutes for reliable proactive messaging
    scheduler.add_job(daily_scenario_and_proactive_job, "interval", minutes=10, args=[application])
    scheduler.start()
    asyncio.create_task(start_health_check_server())


def main():
    if not BOT_TOKEN:
        print("[CRITICAL ERROR]: BOT_TOKEN is missing! Check Render Environment Variables.", flush=True)
        return

    print("Starting Nidhi Telegram Bot application...", flush=True)
    app = ApplicationBuilder().token(BOT_TOKEN).post_init(post_init).build()
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

    while True:
        try:
            print("Nidhi bot polling started on Telegram...", flush=True)
            app.run_polling(drop_pending_updates=True, stop_signals=None)
            break
        except Exception as e:
            print(f"[Polling Conflict/Error]: {e}. Waiting 15 seconds before reconnecting...", flush=True)
            import time
            time.sleep(15)


if __name__ == "__main__":
    main()