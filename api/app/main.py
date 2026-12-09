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
    try:
        return process_chat_message(
            user_message=payload.message,
            system_instruction=SYSTEM_INSTRUCTION,
            tool_fn=predict_steam_price,
            prediction_meta=prediction_meta,
        )
    except MissingApiKeyError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except GeminiUpstreamError as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail=f"Erro da API Gemini ({exc.status_code}) no modelo {exc.model_name}: {exc.message}",
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Erro interno na API: {str(exc)}",
        ) from exc
