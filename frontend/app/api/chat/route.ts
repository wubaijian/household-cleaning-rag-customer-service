const BACKEND_URL = process.env.BACKEND_URL ?? "http://127.0.0.1:8001";

export async function POST(request: Request) {
  try {
    const response = await fetch(`${BACKEND_URL}/api/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: await request.text(),
    });
    return new Response(await response.text(), {
      status: response.status,
      headers: {
        "Content-Type": response.headers.get("Content-Type") ?? "application/json",
        "X-Request-Id": response.headers.get("X-Request-Id") ?? "",
      },
    });
  } catch {
    return Response.json(
      {
        code: "BACKEND_UNAVAILABLE",
        message: "The customer-service backend is unavailable.",
        user_message: "客服服务暂时无法连接，请稍后重新尝试。",
        retryable: true,
      },
      { status: 503 },
    );
  }
}
