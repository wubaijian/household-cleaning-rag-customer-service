import type { ChatResponse } from "../types";

type ErrorPayload = {
  user_message?: string;
};

export async function askCustomerService(question: string): Promise<ChatResponse> {
  const controller = new AbortController();
  const timeout = window.setTimeout(() => controller.abort(), 90_000);

  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
      signal: controller.signal,
    });
    const body = (await response.json()) as ChatResponse | ErrorPayload;
    if (!response.ok) {
      throw new Error(
        "user_message" in body && body.user_message
          ? body.user_message
          : "本次回答未能完成，请稍后重新尝试。",
      );
    }
    return body as ChatResponse;
  } catch (error: unknown) {
    if (error instanceof DOMException && error.name === "AbortError") {
      throw new Error("等待回答超时，请重新尝试。");
    }
    if (error instanceof Error) throw error;
    throw new Error("网络连接失败，请重新尝试。");
  } finally {
    window.clearTimeout(timeout);
  }
}
