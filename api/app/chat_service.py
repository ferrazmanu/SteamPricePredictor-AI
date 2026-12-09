from dataclasses import dataclass
import os
from typing import Callable
from google import genai
from google.genai import types
from google.genai.errors import APIError, ClientError

from app.predictor import run_direct_model_fallback
from app.schemas import ChatResponse, GameParametersUsed

CANDIDATE_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-2.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-4-hydrogen",
    "gemini-3-flash",
    "gemini-2.5-flash",
]


class MissingApiKeyError(Exception):
    """Lançada quando GEMINI_API_KEY não está definida no ambiente."""


class GeminiUpstreamError(Exception):
    """Erro retornado pela API do Gemini que não deve acionar o fallback."""

    def __init__(self, status_code: int, message: str, model_name: str) -> None:
        self.status_code = status_code
        self.message = message
        self.model_name = model_name
        super().__init__(message)


@dataclass
class PredictionMetadata:
    estimated_price_usd: float | None = None
    parameters_used: GameParametersUsed | None = None


def _is_quota_or_not_found(status_code: int | None, message: str) -> bool:
    msg_lower = message.lower()
    is_quota = (
        status_code == 429 or "resource_exhausted" in msg_lower or "quota" in msg_lower
    )
    is_not_found = status_code == 404 or "not_found" in msg_lower
    return is_quota or is_not_found


def _build_fallback_response(user_message: str) -> ChatResponse:
    price_usd, params = run_direct_model_fallback(user_message)
    reply_text = (
        "A cota dos modelos Gemini configurados atingiu o limite no momento, então "
        "executei o modelo de Regressão Linear (`scikit-learn`) diretamente com os "
        "parâmetros extraídos da sua mensagem (e valores padrão para o restante).\n\n"
        f"Estimativa direta do modelo: **US$ {price_usd:.2f}**."
    )
    return ChatResponse(
        reply=reply_text,
        estimated_price_usd=price_usd,
        parameters_used=params,
        used_fallback=True,
    )


def process_chat_message(
    user_message: str,
    system_instruction: str,
    tool_fn: Callable[..., object],
    prediction_meta: PredictionMetadata,
) -> ChatResponse:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise MissingApiKeyError("GEMINI_API_KEY não configurada")

    prediction_meta.estimated_price_usd = None
    prediction_meta.parameters_used = None

    client = genai.Client(api_key=api_key)
    response = None
    exhausted_by_quota_or_404 = False

    for model_name in CANDIDATE_MODELS:
        try:
            chat = client.chats.create(
                model=model_name,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    tools=[tool_fn],
                    temperature=0.2,
                ),
            )
            response = chat.send_message(user_message)
            break
        except (ClientError, APIError) as api_err:
            raw_code = getattr(api_err, "code", None) or getattr(
                api_err, "status_code", None
            )
            err_msg = str(getattr(api_err, "message", None) or api_err)
            status = raw_code if isinstance(raw_code, int) else 502

            if _is_quota_or_not_found(
                raw_code if isinstance(raw_code, int) else None, err_msg
            ):
                exhausted_by_quota_or_404 = True
                continue

            raise GeminiUpstreamError(
                status_code=status,
                message=err_msg,
                model_name=model_name,
            ) from api_err

    if response is None:
        if exhausted_by_quota_or_404:
            return _build_fallback_response(user_message)
        raise GeminiUpstreamError(
            status_code=502,
            message="Nenhum modelo disponível respondeu à requisição.",
            model_name="none",
        )

    price_val = prediction_meta.estimated_price_usd
    params_val = prediction_meta.parameters_used

    return ChatResponse(
        reply=response.text or "Não foi possível gerar uma resposta.",
        estimated_price_usd=price_val if isinstance(price_val, float) else None,
        parameters_used=(
            params_val if isinstance(params_val, GameParametersUsed) else None
        ),
        used_fallback=False,
    )
