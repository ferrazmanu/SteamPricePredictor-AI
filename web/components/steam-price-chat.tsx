"use client";

import { FormEvent, useEffect, useRef, useState } from "react";
import { ChatApiResponse, ChatMessage } from "@/types/chat";

const API_BASE_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export function SteamPriceChat() {
  const [messages, setMessages] = useState<ChatMessage[]>([
    {
      id: "welcome-message",
      role: "assistant",
      content:
        "Descreva um jogo da Steam (ex: horas de duração, DLCs, conquistas, nota no Metacritic e avaliações) que eu calculo uma estimativa de preço.",
    },
  ]);
  const [input, setInput] = useState<string>("");
  const [isLoading, setIsLoading] = useState<boolean>(false);
  const messagesEndRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, isLoading]);

  async function handleSubmit(
    event: FormEvent<HTMLFormElement>,
  ): Promise<void> {
    event.preventDefault();
    const trimmedMessage = input.trim();
    if (!trimmedMessage || isLoading) return;

    const userMessage: ChatMessage = {
      id: crypto.randomUUID(),
      role: "user",
      content: trimmedMessage,
    };

    setMessages((prev) => [...prev, userMessage]);
    setInput("");
    setIsLoading(true);

    try {
      const response = await fetch(`${API_BASE_URL}/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: trimmedMessage }),
      });

      if (!response.ok) {
        const errorData: { detail?: string } = await response
          .json()
          .catch(() => ({}));
        throw new Error(errorData.detail ?? `Erro HTTP ${response.status}`);
      }

      const data: ChatApiResponse = await response.json();

      const assistantMessage: ChatMessage = {
        id: crypto.randomUUID(),
        role: "assistant",
        content: data.reply,
        estimatedPriceUsd: data.estimated_price_usd,
        parametersUsed: data.parameters_used,
      };

      setMessages((prev) => [...prev, assistantMessage]);
    } catch (error) {
      const errorMessage =
        error instanceof Error
          ? error.message
          : "Erro desconhecido ao consultar a API.";

      setMessages((prev) => [
        ...prev,
        {
          id: crypto.randomUUID(),
          role: "assistant",
          content: `⚠️ ${errorMessage}`,
        },
      ]);
    } finally {
      setIsLoading(false);
    }
  }

  return (
    <section className="flex flex-1 w-full flex-col bg-black text-zinc-100">
      <header className="border-b border-emerald-950/80 bg-zinc-950/90 px-6 py-4 backdrop-blur">
        <div className="mx-auto flex w-full max-w-4xl items-center justify-between">
          <div>
            <div className="flex items-center gap-2.5">
              <span className="h-2.5 w-2.5 rounded-full bg-emerald-500 shadow-[0_0_10px_#10b981]" />
              <h1 className="text-lg font-semibold tracking-tight text-white">
                Steam Price Predictor
              </h1>
            </div>
            <p className="mt-0.5 text-xs text-zinc-400">
              Regressão Linear (scikit-learn) + Tool Calling via FastAPI
            </p>
          </div>

          <span className="hidden rounded-full border border-emerald-500/30 bg-emerald-500/10 px-3 py-1 text-xs font-medium text-emerald-400 sm:inline-block">
            Online
          </span>
        </div>
      </header>

      <div className="flex-1 overflow-y-auto px-4 py-6 sm:px-6">
        <div className="mx-auto flex w-full max-w-4xl flex-col space-y-4">
          {messages.map((message) => (
            <div
              key={message.id}
              className={`rounded-2xl p-4 text-sm leading-relaxed ${
                message.role === "user"
                  ? "ml-auto max-w-[82%] bg-emerald-600 font-medium text-black shadow-md shadow-emerald-950/40"
                  : "max-w-[88%] border border-emerald-950/70 bg-zinc-950 text-zinc-200"
              }`}
            >
              <p className="whitespace-pre-line">{message.content}</p>

              {typeof message.estimatedPriceUsd === "number" && (
                <div className="mt-3 rounded-xl border border-emerald-500/30 bg-black/80 p-3 text-xs text-zinc-300">
                  <p className="font-semibold text-emerald-400">
                    Preço estimado pelo modelo: US${" "}
                    {message.estimatedPriceUsd.toFixed(2)}
                  </p>

                  {message.parametersUsed && (
                    <p className="mt-1 text-zinc-400">
                      Metacritic: {message.parametersUsed.metacritic_score} ·
                      DLCs: {message.parametersUsed.dlc_count} · Conquistas:{" "}
                      {message.parametersUsed.achievements} · Tempo médio:{" "}
                      {Math.round(
                        message.parametersUsed.average_playtime_minutes / 60,
                      )}
                      h
                    </p>
                  )}
                </div>
              )}
            </div>
          ))}

          {isLoading && (
            <p className="animate-pulse text-xs text-emerald-400">
              Extraindo parâmetros e consultando o modelo...
            </p>
          )}

          <div ref={messagesEndRef} />
        </div>
      </div>

      <footer className="border-t border-emerald-950/80 bg-zinc-950/90 px-4 py-4 sm:px-6">
        <form
          onSubmit={handleSubmit}
          className="mx-auto flex w-full max-w-4xl gap-2.5"
        >
          <input
            type="text"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="Ex: Jogo com 20h de campanha, 2 DLCs, 45 conquistas e nota 84..."
            className="flex-1 rounded-xl border border-zinc-800 bg-black px-4 py-3 text-sm text-zinc-100 placeholder:text-zinc-500 focus:border-emerald-500 focus:outline-none focus:ring-1 focus:ring-emerald-500/40"
          />
          <button
            type="submit"
            disabled={isLoading}
            className="cursor-pointer rounded-xl bg-emerald-500 px-5 py-3 text-sm font-semibold text-black transition-colors hover:bg-emerald-400 disabled:cursor-not-allowed disabled:opacity-50"
          >
            Enviar
          </button>
        </form>
      </footer>
    </section>
  );
}
