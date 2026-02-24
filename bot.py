import asyncio
import logging
from typing import Dict, List

from aiogram import Bot, Dispatcher, F
from aiogram.enums import ParseMode
from aiogram.filters import CommandStart
from aiogram.types import Message

from config import TELEGRAM_BOT_TOKEN, CONTEXT_WINDOW_MESSAGES
from llm_client import call_llm
from prompts import SYSTEM_PROMPT


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


# Простое хранение истории диалога в памяти по user_id
# Структура: {user_id: [{"role": "user" | "assistant", "content": "..."}, ...]}
user_histories: Dict[int, List[Dict[str, str]]] = {}


async def on_startup() -> None:
    logger.info("Telegram-бот запускается...")


async def on_shutdown() -> None:
    logger.info("Telegram-бот останавливается...")


async def handle_start(message: Message) -> None:
    logger.info("Получена команда /start от user_id=%s", message.from_user.id if message.from_user else None)
    await message.answer(
        "Бот запущен ✅\n\n"
        "Напишите любое сообщение, и я отвечу с помощью LLM.",
        parse_mode=ParseMode.HTML,
    )


async def handle_text_message(message: Message) -> None:
    if not message.text:
        logger.info("Получено не-текстовое сообщение от user_id=%s — игнорируем", message.from_user.id if message.from_user else None)
        return

    user_id = message.from_user.id if message.from_user else message.chat.id
    logger.info("Новое сообщение от user_id=%s: %s", user_id, message.text)

    history = user_histories.get(user_id, [])

    # Добавляем текущее пользовательское сообщение в историю
    history.append({"role": "user", "content": message.text})

    # Ограничиваем историю последних N сообщений
    history = history[-CONTEXT_WINDOW_MESSAGES:]

    # Формирование messages для LLM: сначала system, затем вся история
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, *history]

    try:
        llm_response = await call_llm(messages)
    except RuntimeError as exc:
        logger.error("Ошибка при обращении к LLM для user_id=%s: %s", user_id, exc)
        await message.answer(
            "Произошла ошибка при обращении к модели. "
            "Попробуйте повторить запрос чуть позже."
        )
        return

    # Добавляем ответ ассистента в историю и снова ограничиваем по размеру
    history.append({"role": "assistant", "content": llm_response})
    user_histories[user_id] = history[-CONTEXT_WINDOW_MESSAGES:]

    logger.info("Ответ LLM для user_id=%s: %s", user_id, llm_response)
    await message.answer(llm_response)


def setup_router(dp: Dispatcher) -> None:
    dp.message.register(handle_start, CommandStart())
    dp.message.register(handle_text_message, F.text)


async def main() -> None:
    bot = Bot(token=TELEGRAM_BOT_TOKEN)
    dp = Dispatcher()

    setup_router(dp)

    await on_startup()
    try:
        await dp.start_polling(bot)
    finally:
        await on_shutdown()


if __name__ == "__main__":
    asyncio.run(main())


