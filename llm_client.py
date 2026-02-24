from __future__ import annotations

import logging
from typing import List, Dict, Any

import httpx

from config import LM_STUDIO_BASE_URL, LM_STUDIO_MODEL


logger = logging.getLogger(__name__)


async def _get_available_model() -> str:
    """
    Получает первую доступную модель из LM Studio, если модель не указана в конфиге.
    """
    if LM_STUDIO_MODEL:
        logger.info("Используется модель из конфига: %s", LM_STUDIO_MODEL)
        return LM_STUDIO_MODEL
    
    try:
        # Убеждаемся, что URL заканчивается на /v1
        base_url = LM_STUDIO_BASE_URL.rstrip('/')
        if not base_url.endswith('/v1'):
            base_url = f"{base_url}/v1"
        url = f"{base_url}/models"
        logger.info("Попытка получить список моделей: %s", url)
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.get(url)
            logger.info("Ответ от /models: статус %s", response.status_code)
            if response.status_code == 200:
                data = response.json()
                logger.info("Данные моделей: %s", data)
                if isinstance(data, dict) and "data" in data and len(data["data"]) > 0:
                    model_id = data["data"][0].get("id", "")
                    if model_id:
                        logger.info("Используется модель: %s", model_id)
                        return model_id
    except Exception as exc:
        logger.warning("Не удалось получить список моделей, будет использована модель по умолчанию: %s", exc)
        logger.exception("Детали ошибки:")
    
    # Возвращаем пустую строку, LM Studio может использовать модель по умолчанию
    logger.info("Модель не указана, будет использована модель по умолчанию LM Studio")
    return ""


async def call_llm(messages: List[Dict[str, str]]) -> str:
    """
    Делает HTTP-запрос к LM Studio Server (OpenAI-совместимый API) и возвращает текст ответа.

    :param messages: список сообщений формата:
        [{"role": "system" | "user" | "assistant", "content": "..."}, ...]
    :return: текст ответа модели
    """
    logger.info("LM_STUDIO_BASE_URL из конфига: %s", LM_STUDIO_BASE_URL)
    # Убеждаемся, что URL заканчивается на /v1
    base_url = LM_STUDIO_BASE_URL.rstrip('/')
    if not base_url.endswith('/v1'):
        base_url = f"{base_url}/v1"
    url = f"{base_url}/chat/completions"
    logger.info("Формируемый URL: %s", url)

    headers = {
        "Content-Type": "application/json",
    }

    model = await _get_available_model()
    
    payload: Dict[str, Any] = {
        "messages": messages,
        "temperature": 0.3,  # Более низкая температура для более точных и детерминированных ответов
        "top_p": 0.9,  # Ограничиваем выборку для более предсказуемых ответов
        "max_tokens": 1000,  # Ограничиваем длину ответа
    }
    
    if model:
        payload["model"] = model

    logger.info("Отправка запроса к LLM: %s", url)
    logger.info("Payload: %s", payload)
    logger.info("Headers: %s", headers)

    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            logger.info("Выполнение POST запроса...")
            response = await client.post(url, headers=headers, json=payload)
            logger.info("Получен ответ со статусом: %s", response.status_code)
    except httpx.RequestError as exc:
        logger.error("Ошибка сети при запросе к LLM: %s", exc)
        logger.error("URL: %s", url)
        logger.error("Тип ошибки: %s", type(exc).__name__)
        raise RuntimeError("Ошибка сети при обращении к LLM. Попробуйте позже.") from exc
    except Exception as exc:
        logger.error("Неожиданная ошибка при запросе к LLM: %s", exc)
        logger.error("URL: %s", url)
        logger.exception("Полный traceback:")
        raise RuntimeError("Ошибка при обращении к LLM.") from exc

    if response.status_code != 200:
        # Явная обработка типичных ошибок API
        status = response.status_code
        text = response.text
        logger.error("LLM вернула ошибку %s: %s", status, text)

        if status == 429:
            # Слишком много запросов / лимиты
            raise RuntimeError(
                "LLM временно перегружена или превышен лимит запросов (429). "
                "Подождите немного и попробуйте снова."
            )
        if 500 <= status < 600:
            # Ошибки на стороне сервера модели
            raise RuntimeError(
                "На стороне LLM произошла внутренняя ошибка (5xx). "
                "Попробуйте повторить запрос позже."
            )

        # Прочие HTTP-ошибки
        raise RuntimeError(
            f"Не удалось получить корректный ответ от LLM (HTTP {status}): {text}"
        )

    try:
        data = response.json()
    except ValueError as exc:
        logger.exception("Не удалось распарсить JSON-ответ LLM: %s", exc)
        raise RuntimeError("Ошибка при разборе ответа LLM.") from exc

    # Проверяем, есть ли ошибка в ответе (даже при статусе 200)
    if "error" in data:
        error_msg = data.get("error", "Неизвестная ошибка")
        logger.error("LLM вернула ошибку в ответе: %s", error_msg)
        raise RuntimeError(f"Ошибка от LLM: {error_msg}")

    try:
        # OpenAI-совместимый формат: choices[0].message.content
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError) as exc:
        logger.exception("Неожиданная структура ответа LLM: %s", data)
        raise RuntimeError("LLM вернула ответ в неожиданном формате.") from exc

    logger.debug("Ответ LLM успешно получен.")
    return content


