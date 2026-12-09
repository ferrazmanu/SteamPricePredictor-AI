export interface GameParametersUsed {
  required_age: number;
  dlc_count: number;
  positive_reviews: number;
  negative_reviews: number;
  achievements: number;
  average_playtime_minutes: number;
  metacritic_score: number;
  recommendations: number;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  estimatedPriceUsd?: number | null;
  parametersUsed?: GameParametersUsed | null;
}

export interface ChatApiResponse {
  reply: string;
  estimated_price_usd: number | null;
  parameters_used: GameParametersUsed | null;
}
