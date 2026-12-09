# aqui a gente cria o servidor FastAPI a rota GET /health e a rota de POST /chat que vai receber o pedido do usuário e devolver a resposta do gemini com o preço estimado do jogo passando o predict_steam_price em tools

import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from google import genai
from google.genai import types
from app.predictor import predict_steam_price, last_prediction_meta
from app.schemas import ChatRequest, ChatResponse, GameParametersUsed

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
    chat = client.chats.create(
        model="gemini-3.5-flash",
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            tools=[predict_steam_price],
            temperature=0.2,
        ),
    )

    response = chat.send_message(payload.message)

    price_val = last_prediction_meta["estimated_price_usd"]
    params_val = last_prediction_meta["parameters_used"]

    return ChatResponse(
        reply=response.text or "Não foi possível gerar uma resposta.",
        estimated_price_usd=price_val if isinstance(price_val, float) else None,
        parameters_used=(
            params_val if isinstance(params_val, GameParametersUsed) else None
        ),
    )
