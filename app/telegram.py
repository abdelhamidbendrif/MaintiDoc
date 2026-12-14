"""Read-only, single-user Telegram client for the local MaintiDoc demo."""

import argparse
import asyncio
import base64
import logging
import os
import re
import textwrap
from getpass import getpass

import httpx
from dotenv import dotenv_values

from app.config import ROOT, ANSWER_MODELS
from app.answers import ERROR_MESSAGES, error_kind
from app import groq_budget
from app.session import sign_in


class TelegramReader:
    def __init__(self, session, user_id):
        self.session = session
        self.user_id = user_id
        self.awaiting_code = False
        self.remote_allowed = False

    async def answer(self, update, download=None):
        message = update.get("message", {})
        sender = message.get("from", {}).get("id")
        chat = message.get("chat", {})
        if sender != self.user_id or chat.get("type") != "private" or chat.get("id") != self.user_id:
            return None
        question = (message.get("text") or message.get("caption") or "").strip()
        photos = message.get("photo", [])
        remote = self.session.provider == "groq"
        if question in {"/start", "/help"}:
            notice = (" Avec Groq, des extraits et les images peuvent être transmis au fournisseur. "
                      "Envoyez /remote pour accepter." if remote else " Le modèle de réponse tourne en local.")
            return ("Posez une question sur le manuel SAN ou envoyez une photo avec une légende. "
                    "/new ouvre une discussion. Les PDF et la maintenance sont accessibles dans le web." + notice)
        if question == "/new":
            await self.session.reset()
            self.awaiting_code = False
            return "Nouvelle discussion ouverte."
        if question == "/remote" and remote:
            self.remote_allowed = True
            return "Traitement Groq activé pour cette exécution. Les extraits et images sélectionnés peuvent être envoyés à Groq."
        if question.startswith("/"):
            return "Commandes disponibles dans /help."
        if len(question) > 2000:
            return "La question doit contenir au maximum 2 000 caractères."
        if not photos and not question:
            return ("Joignez les PDF depuis la version web." if message.get("document") else
                    "Envoyez une question textuelle ou une photo.")
        if remote and not self.remote_allowed:
            return "Des extraits et images peuvent être transmis à Groq. Envoyez /remote pour accepter ou relancez le bot avec Ollama."
        try:
            if photos:
                if self.awaiting_code:
                    return "Répondez avec le code affiché ou envoyez /new avant la photo."
                sized = [photo for photo in photos if photo.get("file_size", 0) <= MAX_PHOTO]
                if not sized or download is None:
                    return "Photo indisponible ou supérieure à 2 Mio."
                choice = max(sized, key=lambda photo: photo["width"] * photo["height"])
                photo = await download(choice["file_id"])
                question = question or "Quelle figure du manuel correspond à cette image ?"
                result = await self.session.ask_photo({"question": question}, base64.b64encode(photo).decode("ascii"))
            elif self.awaiting_code:
                result = await self.session.resume(question)
            else:
                result = await self.session.request({"operation": "manual", "question": question})
        except ValueError:
            return "Le fichier est invalide ou la demande ne peut pas être traitée." if photos else "Utilisez /help pour voir les commandes."
        except (RuntimeError, OSError, httpx.HTTPError) as error:
            return ERROR_MESSAGES[error_kind(error)]
        self.awaiting_code = result["status"] == "needs_clarification"
        answer = result.get("answer", {})
        lines = [answer["message"]] if answer.get("message") else []
        lines.extend(f"{claim['text']}\n{claim['source_id']}" for claim in answer.get("claims", []))
        if answer.get("clarification_question"):
            lines.append(answer["clarification_question"])
        if result.get("diagram"):
            figure = result["diagram"]
            lines.append(f"{figure['figure_id']} · page {figure['page']}")
        return "\n\n".join(lines) if lines else "Aucune réponse documentée disponible."


MAX_PHOTO = 2 * 1024 * 1024


async def download_photo(client, files, file_id):
    response = await client.post("getFile", json={"file_id": file_id})
    info = response.raise_for_status().json()
    result = info.get("result", {})
    path = result.get("file_path", "")
    if (not info.get("ok") or result.get("file_size", 0) > MAX_PHOTO
            or not re.fullmatch(r"photos/[\w.-]+", path) or ".." in path):
        raise ValueError("Photo unavailable.")
    data = bytearray()
    async with files.stream("GET", path) as image:
        image.raise_for_status()
        async for chunk in image.aiter_bytes():
            if len(data) + len(chunk) > MAX_PHOTO:
                raise ValueError("Photo too large.")
            data.extend(chunk)
    return bytes(data)


async def poll(client, reader, files):
    offset = 0
    while True:
        try:
            response = await client.post("getUpdates", json={
                "offset": offset, "timeout": 20, "allowed_updates": ["message"],
            })
        except (httpx.TimeoutException, httpx.NetworkError):
            await asyncio.sleep(3)
            continue
        if response.status_code == 409:
            raise SystemExit("Another polling process or webhook is active. Stop it before starting this reader.")
        if response.status_code == 429:
            await asyncio.sleep(5)
            continue
        data = response.raise_for_status().json()
        if not data.get("ok"):
            raise RuntimeError("Telegram rejected the polling request.")
        for update in data["result"]:
            async def fetch(file_id):
                return await download_photo(client, files, file_id)

            with groq_budget.trace_question() as calls:
                reply = await reader.answer(update, fetch)
            if calls:
                logging.getLogger(__name__).info("provider_usage calls=%s", groq_budget.metrics(calls))
            offset = update["update_id"] + 1
            if reply:
                for part in textwrap.wrap(reply, 3500, replace_whitespace=False):
                    try:
                        sent = await client.post("sendMessage", json={"chat_id": reader.user_id, "text": part})
                        if not sent.raise_for_status().json().get("ok"):
                            print("Telegram could not deliver the response.")
                    except httpx.HTTPError:
                        print("Telegram could not deliver the response.")


async def run(provider):
    settings = dotenv_values(ROOT / ".env", encoding="utf-8-sig", interpolate=False)
    token = (os.environ.get("TELEGRAM_BOT_TOKEN") or settings.get("TELEGRAM_BOT_TOKEN") or "").strip()
    user = (os.environ.get("TELEGRAM_USER_ID") or settings.get("TELEGRAM_USER_ID") or "").strip()
    if not re.fullmatch(r"[0-9]+:[A-Za-z0-9_-]{20,100}", token) or not re.fullmatch(r"[0-9]{1,19}", user):
        raise SystemExit("Set TELEGRAM_BOT_TOKEN and TELEGRAM_USER_ID in the repository's .env file.")
    try:
        session = sign_in("observer", getpass("Local observer password: "), provider=provider)
        async with (httpx.AsyncClient(base_url=f"https://api.telegram.org/bot{token}/", timeout=30, trust_env=False) as client,
                    httpx.AsyncClient(base_url=f"https://api.telegram.org/file/bot{token}/", timeout=20, trust_env=False) as files):
            identity = await client.post("getMe")
            if not identity.raise_for_status().json().get("ok"):
                raise RuntimeError("Telegram rejected the bot.")
            print("Telegram reader ready for the configured private user.")
            await poll(client, TelegramReader(session, int(user)), files)
    except (httpx.HTTPError, RuntimeError, PermissionError):
        raise SystemExit("Telegram is unavailable or the local login failed.") from None


def main():
    logging.basicConfig(level=logging.INFO)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=ANSWER_MODELS, default="ollama")
    args = parser.parse_args()
    try:
        asyncio.run(run(args.provider))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
