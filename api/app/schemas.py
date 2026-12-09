from pydantic import BaseModel, Field

# pydantic defini o modelo do contrato de dados da API pra validar o que chega do pedido (o ChatRequest) e garante o formato exato do que vai na resposta (o ChatResponse)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, maxlength=2000)


class GameParametersUsed(BaseModel):
    required_age: int
    dlc_count: int
    positive_reviews: int
    negative_reviews: int
    achievements: int
    average_playtime_minutes: int
    metacritic_score: int
    recommendations: int


class ChatResponse(BaseModel):
    reply: str
    estimated_price_usd: float | None = None
    parameters_used: GameParametersUsed | None = None
