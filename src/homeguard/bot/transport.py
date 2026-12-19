"""How the bot talks to Telegram, behind a small interface so everything else is testable offline.

- FakeTransport: records every message in a list (tests, and `--dry-run`, which also logs them).
- TelegramTransport: the real thing, via python-telegram-bot (async). It runs PTB in its own thread
  with its own event loop; our sync code hands it coroutines with run_coroutine_threadsafe.
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Protocol

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Button:
    text: str
    data: str  # callback data, <= 64 bytes in Telegram


class Transport(Protocol):
    def send(self, chat_id: int, text: str, photo: Path | None = None, video: Path | None = None,
             buttons: list[list[Button]] | None = None) -> int: ...

    def remove_buttons(self, chat_id: int, message_id: int) -> None: ...


@dataclass
class Sent:
    chat_id: int
    text: str
    photo: Path | None
    video: Path | None
    buttons: list[list[Button]] | None
    message_id: int


@dataclass
class FakeTransport:
    """Pretend Telegram: keeps what would have been sent. `echo` logs it (dry-run mode); `log_path` also
    appends one JSON line per message (time, text, photo/video paths, button labels), so a dry run can be
    checked or shown afterwards without a phone."""
    echo: bool = False
    sent: list[Sent] = field(default_factory=list)
    removed_buttons: list[int] = field(default_factory=list)
    log_path: Path | None = None

    def send(self, chat_id, text, photo=None, video=None, buttons=None) -> int:
        msg = Sent(chat_id, text, photo, video, buttons, len(self.sent) + 1)
        self.sent.append(msg)
        if self.log_path is not None:
            row = {"time": datetime.now().isoformat(timespec="seconds"), "message_id": msg.message_id,  # no chat id: it is personal
                   "text": text, "photo": str(photo) if photo else None, "video": str(video) if video else None,
                   "buttons": [[b.text for b in r] for r in buttons] if buttons else None}
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        if self.echo:
            extra = [f"photo={photo}" if photo else "", f"video={video}" if video else "",
                     "buttons=" + " | ".join(b.text for row in buttons for b in row) if buttons else ""]
            log.info("[dry-run -> chat %s] %s %s", chat_id, text.replace("\n", " / "), " ".join(e for e in extra if e))
        return msg.message_id

    def remove_buttons(self, chat_id, message_id) -> None:
        self.removed_buttons.append(message_id)


class TelegramTransport:
    """Real Telegram via python-telegram-bot. Starts polling for button presses and replies.

    on_callback(chat_id, data) and on_text(chat_id, text) are our sync handlers; they run in a worker
    thread (asyncio.to_thread) so they may call send() without blocking PTB's event loop."""

    def __init__(self, token: str, on_callback: Callable[[int, str], None], on_text: Callable[[int, str], None]) -> None:
        from telegram.ext import Application, CallbackQueryHandler, MessageHandler, filters

        self.app = Application.builder().token(token).build()

        async def callback(update, context):
            await update.callback_query.answer()  # stops the button's loading spinner
            await asyncio.to_thread(on_callback, update.effective_chat.id, update.callback_query.data)

        async def text(update, context):
            await asyncio.to_thread(on_text, update.effective_chat.id, update.message.text)

        self.app.add_handler(CallbackQueryHandler(callback))
        self.app.add_handler(MessageHandler(filters.TEXT, text))
        self.loop = asyncio.new_event_loop()
        self._ready = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True, name="telegram")
        self.thread.start()
        self._ready.wait(30)

    def _run(self) -> None:
        asyncio.set_event_loop(self.loop)

        async def start():
            await self.app.initialize()
            await self.app.start()
            await self.app.updater.start_polling()
            self._ready.set()

        self.loop.run_until_complete(start())
        self.loop.run_forever()

    def stop(self) -> None:
        async def shutdown():
            await self.app.updater.stop()
            await self.app.stop()
            await self.app.shutdown()

        asyncio.run_coroutine_threadsafe(shutdown(), self.loop).result(30)
        self.loop.call_soon_threadsafe(self.loop.stop)

    def _call(self, coro):
        return asyncio.run_coroutine_threadsafe(coro, self.loop).result(60)

    def send(self, chat_id, text, photo=None, video=None, buttons=None) -> int:
        from telegram import InlineKeyboardButton, InlineKeyboardMarkup

        markup = (InlineKeyboardMarkup([[InlineKeyboardButton(b.text, callback_data=b.data) for b in row]
                                        for row in buttons]) if buttons else None)
        bot = self.app.bot
        if photo is not None:
            with open(photo, "rb") as f:
                msg = self._call(bot.send_photo(chat_id, f, caption=text[:1024], reply_markup=markup))
        else:
            msg = self._call(bot.send_message(chat_id, text, reply_markup=markup))
        if video is not None and Path(video).is_file():
            with open(video, "rb") as f:
                self._call(bot.send_video(chat_id, f, caption="clip", supports_streaming=True))
        return msg.message_id

    def remove_buttons(self, chat_id, message_id) -> None:
        self._call(self.app.bot.edit_message_reply_markup(chat_id, message_id, reply_markup=None))
