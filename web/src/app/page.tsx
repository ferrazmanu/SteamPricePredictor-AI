import { SteamPriceChat } from "../../components/steam-price-chat";

export default function HomePage() {
  return (
    <main className="min-h-screen flex flex-col bg-zinc-900 px-4 py-10">
      <SteamPriceChat />
    </main>
  );
}
