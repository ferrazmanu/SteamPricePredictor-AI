# aqui a gente cria o servidor FastAPI a rota GET /health e a rota de POST /chat que vai receber o pedido do usuário e devolver a resposta do gemini com o preço estimado do jogo passando o predict_steam_price em tools

import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from google import genai
from google.genai import types
from app.predictor import predict_steam_price, last_prediction_meta
from app.schemas import ChatRequest, ChatResponse, GameParametersUsed
from google.genai.errors import APIError, ClientError

app = FastAPI(title="Steam Price Estimator API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

SYSTEM_INSTRUCTION = (
    "Você é um assistente especialista em precificação de jogos na Steam. "
    "Quando o usuário pedir uma estimativa de preço ou descrever um jogo, chame a ferramenta "
    "`predict_steam_price` convertendo horas em minutos quando necessário e preenchendo valores "
    "razoáveis para atributos não mencionados. Depois, explique o preço estimado de forma clara "
    "em português."
)

CANDIDATE_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-2.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-4-hydrogen",
    "gemini-3-flash",
]


@app.get("/health")
def health_check() -> dict[str, str]:
    """Rota de verificação de saúde da API"""
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat_with_predictor(payload: ChatRequest) -> ChatResponse:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(status_code=500, detail="GEMINI_API_KEY não configurada")

    last_prediction_meta["estimated_price_usd"] = None
    last_prediction_meta["parameters_used"] = None

    client = genai.Client(api_key=api_key)
    response = None
    last_api_error: tuple[int, str] | None = None

    for model_name in CANDIDATE_MODELS:
        try:
            chat = client.chats.create(
                model=model_name,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION,
                    tools=[predict_steam_price],
                    temperature=0.2,
                ),
            )
            response = chat.send_message(payload.message)
            break
        except (ClientError, APIError) as api_err:
            status_code = getattr(api_err, "code", None) or getattr(
                api_err, "status_code", None
            )
            err_msg = str(getattr(api_err, "message", None) or api_err)
            msg_lower = err_msg.lower()
            status = status_code if isinstance(status_code, int) else 502
            last_api_error = (status, err_msg)

            is_quota = (
                status_code == 429
                or "resource_exhausted" in msg_lower
                or "quota" in msg_lower
            )
            is_not_found = status_code == 404 or "not_found" in msg_lower

            if is_quota or is_not_found:
                continue

            raise HTTPException(
                status_code=status,
                detail=f"Erro da API Gemini ({status}) no modelo {model_name}: {err_msg}",
            ) from api_err
        except Exception as exc:
            raise HTTPException(
                status_code=500, detail=f"Erro interno na API {str(exc)}"
            ) from exc

    if response is None:
        if last_api_error is not None:
            price_usd, params = run_direct_model_fallback(payload.message)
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

        raise HTTPException(
            status_code=502, detail="Nenhum modelo disponível respondeu à requisição."
        )

    price_val = last_prediction_meta["estimated_price_usd"]
    params_val = last_prediction_meta["parameters_used"]

    return ChatResponse(
        reply=response.text or "Não foi possível gerar uma resposta.",
        estimated_price_usd=price_val if isinstance(price_val, float) else None,
        parameters_used=(
            params_val if isinstance(params_val, GameParametersUsed) else None
        ),
        used_fallback=False,
    )
