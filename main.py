import logging
import uuid
from enum import Enum
from dataclasses import dataclass, field
from typing import Optional, List, Any, Dict
import os
import yaml
import json
import random
import string
from datetime import datetime
import asyncio
import requests
from dotenv import load_dotenv

from livekit.agents import JobContext, WorkerOptions, cli, function_tool
from livekit.agents.voice import Agent, AgentSession, RunContext
from livekit.plugins import google, silero
from livekit.plugins.azure import STT as AzureSTT
from flask import Flask, jsonify, request, make_response
from flask_cors import CORS
from livekit import api
from datetime import date, timedelta

# ----------------- Load YAML Prompt -----------------
with open("ecomm_prompt.yaml", encoding="utf-8") as fh:
    SYSTEM_PROMPT_TMPL: str = yaml.safe_load(fh)["system"]

# ----------------- Logging & Environment -----------------
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("acmevoice-ecommerce")

load_dotenv()
os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = os.getenv("GOOGLE_APPLICATION_CREDENTIALS", "accounts_key.json")

LIVEKIT_API_KEY = os.getenv("LIVEKIT_API_KEY")
LIVEKIT_API_SECRET = os.getenv("LIVEKIT_API_SECRET")
if not LIVEKIT_API_KEY or not LIVEKIT_API_SECRET:
    raise RuntimeError("LIVEKIT_API_KEY and LIVEKIT_API_SECRET must be set.")

# Your backend API base
API_BASE = os.getenv("ECOM_API_BASE", "http://203.0.113.10:8008")
# API_BASE = os.getenv("ECOM_API_BASE", "http://localhost:8000")

# Mobile number to look up at call start (you can override via env)
DEFAULT_MOBILE = os.getenv("CUSTOMER_MOBILE", "+91 90000 00000")

# ---------------- Flask app for token generation ----------------
flask_app = Flask(__name__)
CORS(flask_app, resources={r"*": {"origins": "*"}})

@flask_app.route('/getToken', methods=['GET', 'OPTIONS'])
def get_token():
    if request.method == 'OPTIONS':
        response = make_response()
        response.headers['Access-Control-Allow-Origin'] = '*'
        response.headers['Access-Control-Allow-Methods'] = 'GET,OPTIONS'
        response.headers['Access-Control-Allow-Headers'] = 'Content-Type,Authorization'
        return response

    identity = request.args.get('identity', f"user-{uuid.uuid4()}")
    name = request.args.get('name', "User")
    room_name = request.args.get('room')
    if not room_name:
        room_name = f"room-{uuid.uuid4().hex[:8]}"

    token = api.AccessToken(LIVEKIT_API_KEY, LIVEKIT_API_SECRET) \
        .with_identity(identity) \
        .with_name(name) \
        .with_grants(api.VideoGrants(
            room_join=True,
            room=room_name,
            can_publish=True,
            can_subscribe=True,
            can_publish_data=True
        ))
    jwt = token.to_jwt()

    response = jsonify({"room": room_name, "token": jwt})
    response.headers['Access-Control-Allow-Origin'] = '*'
    return response

# ----------------- Data Models -----------------
class Language(Enum):
    ENGLISH = "english"
    ARABIC = "arabic"

@dataclass
class Note:
    id: str
    content: str
    timestamp: str

@dataclass
class UserData:
    ctx: Optional[JobContext] = None
    notes: List[Note] = field(default_factory=list)
    user_name: Optional[str] = None
    language_preference: Language = Language.ENGLISH
    customer: Optional[Dict[str, Any]] = None
    orders: List[Dict[str, Any]] = field(default_factory=list)

RunContext_T = RunContext[UserData]

# ----------------- STT Setup -----------------
stt = AzureSTT(
    speech_key="REDACTED",
    speech_region="eastus",
    language=["ar-SA", "en-US"],
)

# ----------------- HTTP helpers -----------------
def _join(base: str, path: str) -> str:
    if base.endswith("/") and path.startswith("/"):
        return base[:-1] + path
    if not base.endswith("/") and not path.startswith("/"):
        return base + "/" + path
    return base + path

async def post_json(path: str, payload: dict, timeout: float = 10.0) -> dict:
    url = _join(API_BASE, path)
    def _do():
        resp = requests.post(url, json=payload, timeout=timeout)
        resp.raise_for_status()
        return resp.json()
    try:
        return await asyncio.to_thread(_do)
    except Exception as e:
        logger.exception(f"POST {url} failed: {e}")
        return {}

def last3_digits(order_id: str) -> str:
    # Extract trailing 3 digits; fallback to last 3 chars
    digits = "".join([c for c in order_id if c.isdigit()])
    if len(digits) >= 3:
        return digits[-3:]
    return order_id[-3:]

def generate_complaint_id() -> str:
    today = datetime.utcnow().strftime("%Y%m%d")
    suffix = "".join(random.choices(string.ascii_uppercase + string.digits, k=4))
    return f"CMP-{today}-{suffix}"

def render_system_prompt_with_context(customer: dict, orders: list) -> str:
    ctx_json = json.dumps({"customer": customer, "orders": orders}, ensure_ascii=False)
    return SYSTEM_PROMPT_TMPL.replace("{{CUSTOMER_CONTEXT_JSON}}", ctx_json)

# ----------------- Acmevoice Agent -----------------
class AcmevoiceAgent(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions="Loading…",  # will be replaced after API fetch
            stt=stt,
            llm=google.LLM(model="gemini-1.5-pro"),
            tts=google.TTS(
                voice_name="ar-XA-Chirp3-HD-Erinome",
                language="ar-XA",
            ),
            vad=silero.VAD.load(activation_threshold=1.2, min_silence_duration=1.1),
        )

    async def _set_language_directive(self, lang_pref: Language):
        # Update system prompt with a silent language directive; do not speak it
        chat_ctx = self.chat_ctx.copy()
        chat_ctx.items = [
            i for i in chat_ctx.items
            if not (i.role == "system" and "LANGUAGE_DIRECTIVE" in i.content)
        ]
        if lang_pref == Language.ARABIC:
            chat_ctx.add_message(role="system", content="LANGUAGE_DIRECTIVE: Respond in Arabic.")
            self.tts.voice_name = "ar-XA-Chirp3-HD-Erinome"
            self.tts.language = "ar-XA"
        else:
            chat_ctx.add_message(role="system", content="LANGUAGE_DIRECTIVE: Respond in English.")
            self.tts.voice_name = "chirp3-en-US-Neural2-C"
            self.tts.language = "en-US"
        await self.update_chat_ctx(chat_ctx)

    async def _bootstrap_customer_context(self, mobile_number: str) -> tuple[dict, list]:
        customer = await post_json("/customer-lookup", {"mobile_number": mobile_number})
        if not customer or customer.get("message") != "Success":
            return {}, []
        customer_id = customer.get("name")
        orders_payload = {"customer_id": customer_id}
        orders_resp = await post_json("/orders-by-customer/", orders_payload)
        orders = orders_resp.get("orders", []) if orders_resp else []
        print(f"Found {len(orders)} orders for customer {customer_id}")
        print(f"Order data: {orders}")
        return customer, orders

    # @function_tool()
    # async def submit_complaint(
    #     self,
    #     context: RunContext_T,
    #     transcript: str,
    #     complaint_id: Optional[str] = None,
    # ) -> dict:
    #     """
    #     File a complaint for the current customer. 
    #     Args:
    #       transcript: one to two sentence summary to store with the complaint
    #       complaint_id: optional; if omitted the tool will generate CMP-YYYYMMDD-XXXX
    #     Returns:
    #       dict with {"status": "ok", "complaint_id": "..."} on success
    #     """
    #     ud = context.session.userdata
    #     if not ud.customer or not ud.customer.get("name"):
    #         return {"status": "error", "error": "missing_customer"}
    #     if not complaint_id:
    #         complaint_id = generate_complaint_id()

    #     payload = {
    #         "complaint_id": complaint_id,
    #         "customer_id": ud.customer["name"],  # e.g., CUS-08-2025-00039
    #         "transcript": transcript,
    #     }
    #     resp = await post_json("/submit-complaint/", payload)
    #     if resp:
    #         return {"status": "ok", "complaint_id": complaint_id}
    #     return {"status": "error", "error": "submit_failed"}


    @function_tool()
    async def submit_complaint(
        self,
        context: RunContext_T,
        transcript: str,
        complaint_type: str,
        order_name: str,
        complaint_id: Optional[str] = None,
    ) -> dict:
        """
        File a complaint for the current customer.

        Args:
        transcript: summary of the issue
        complaint_type: one of the predefined types
        order_name: full order ID, e.g. "ODR-08-2025-00058"
        complaint_id: optional; if omitted the tool will generate CMP‑YYYYMMDD‑XXXX

        Returns:
        dict with {"status": "ok", "complaint_id": "..."} on success
        """
        ud = context.session.userdata
        if not ud.customer or not ud.customer.get("name"):
            return {"status": "error", "error": "missing_customer"}

        if not complaint_id:
            complaint_id = generate_complaint_id()

        today = date.today()
        complaint_date = today.isoformat()
        resolution_date = (today + timedelta(days=4)).isoformat()

        payload = {
            "complaint_id": complaint_id,
            "customer_id": ud.customer["name"],
            "complaint_summary": transcript,
            "complaint_type": complaint_type,
            "assigned_to": "user@example.com",
            "complaint_date": complaint_date,
            "resolution_date": resolution_date,
            "order_details": order_name,
            "channel": "Call",
            "priority": "Low",
        }

        resp = await post_json("/submit-complaint/", payload)
        if resp:
            return {"status": "ok", "complaint_id": complaint_id}
        return {"status": "error", "error": "submit_failed"}

    async def on_enter(self) -> None:
        # 1) Fetch customer + orders by mobile
        ud = self.session.userdata
        customer, orders = await self._bootstrap_customer_context(DEFAULT_MOBILE)
        ud.customer = customer or {}
        ud.orders = orders or []

        # 2) Build SYSTEM prompt with fresh context
        sys_prompt = render_system_prompt_with_context(ud.customer, ud.orders)
        chat_ctx = self.chat_ctx.copy()
        # purge existing system messages, then set
        chat_ctx.items = [i for i in chat_ctx.items if i.role != "system"]
        chat_ctx.add_message(role="system", content=sys_prompt)
        await self.update_chat_ctx(chat_ctx)

        # 3) Greet by name if available
        name = ud.customer.get("customer_name") or "there"
        greet = f"Hello {name}! Welcome to Acmeai Customer Support. I'm Acmevoice. Would you like to continue in English or Arabic?"
        await self.session.say(greet)
        chat_ctx.add_message(role="assistant", content=greet)
        await self.update_chat_ctx(chat_ctx)

    async def on_transcript(self, segment) -> None:
        ud = self.session.userdata
        lang_code = (segment.language or "").lower()
        transcript_text = (segment.text or "").strip()

        logger.info(f"Transcript: '{transcript_text}'  (lang={lang_code})")

        # Silent language switching — do NOT speak the switch
        if lang_code.startswith("ar") and ud.language_preference != Language.ARABIC:
            ud.language_preference = Language.ARABIC
            await self._set_language_directive(Language.ARABIC)
        elif lang_code.startswith("en") and ud.language_preference != Language.ENGLISH:
            ud.language_preference = Language.ENGLISH
            await self._set_language_directive(Language.ENGLISH)

        await super().on_transcript(segment)

# ----------------- Entrypoint -----------------
async def entrypoint(ctx: JobContext):
    await ctx.connect()
    session = AgentSession[UserData](userdata=UserData(ctx=ctx))
    await session.start(agent=AcmevoiceAgent(), room=ctx.room)

if __name__ == "__main__":
    import threading

    # Run Flask server for token generation (parallel)
    def run_flask():
        try:
            from waitress import serve
            serve(flask_app, host="0.0.0.0", port=int(os.getenv("FLASK_PORT", 8090)))
        except ImportError:
            flask_app.run(host="0.0.0.0", port=int(os.getenv("FLASK_PORT", 8090)))

    threading.Thread(target=run_flask, daemon=True).start()

    # Launch the agent
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint))
