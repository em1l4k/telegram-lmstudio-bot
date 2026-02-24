import os
from dotenv import load_dotenv


# Загружаем переменные из .env в окружение
load_dotenv()


# Токен Telegram-бота
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")

# Настройки LM Studio Server (OpenAI-совместимый API)
LM_STUDIO_BASE_URL = os.getenv("LM_STUDIO_BASE_URL")
# Модель по умолчанию (будет использована первая доступная модель, если не указана)
LM_STUDIO_MODEL = os.getenv("LM_STUDIO_MODEL", "")

# Количество последних сообщений диалога, которые отправляются в LLM
CONTEXT_WINDOW_MESSAGES = int(os.getenv("CONTEXT_WINDOW_MESSAGES", "10"))


def _ensure_required_settings() -> None:
    """
    Простая проверка обязательных настроек при старте.
    Помогает отлавливать ситуацию, когда .env не заполнен.
    """
    missing = []

    if not TELEGRAM_BOT_TOKEN:
        missing.append("TELEGRAM_BOT_TOKEN")
    if not LM_STUDIO_BASE_URL:
        missing.append("LM_STUDIO_BASE_URL")

    if missing:
        joined = ", ".join(missing)
        raise RuntimeError(
            f"Отсутствуют обязательные переменные окружения: {joined}. "
            f"Создайте файл .env рядом с bot.py и укажите значения.\n"
            f"Пример:\n"
            f"TELEGRAM_BOT_TOKEN=ваш_telegram_bot_token\n"
            f"LM_STUDIO_BASE_URL=http://ваш_ip:1234/v1\n"
            f"LM_STUDIO_MODEL=model_name (опционально)"
        )


_ensure_required_settings()

