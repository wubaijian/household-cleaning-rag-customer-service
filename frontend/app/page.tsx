"use client";

import { FormEvent, KeyboardEvent, useEffect, useRef, useState } from "react";
import { askCustomerService } from "../features/customer-service/api/chat-client";
import type { ChatMessage } from "../features/customer-service/types";

const quickQuestions = [
  "7天无理由退货有什么条件？",
  "拖把使用后还能退吗？",
  "退货运费由谁承担？",
  "退款多久能到账？",
  "抹布少发了一块怎么办？",
  "电动垃圾桶无法开盖怎么办？",
];

const welcomeMessage: ChatMessage = {
  id: "welcome",
  role: "assistant",
  content:
    "你好，我可以根据店铺知识库，帮你查询家庭清洁商品的售后政策和使用问题。\n请尽量告诉我商品名称、是否已使用，以及具体遇到了什么情况。",
};

function newId() {
  return `${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

export default function Home() {
  const [question, setQuestion] = useState("");
  const [messages, setMessages] = useState<ChatMessage[]>([welcomeMessage]);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const messagesEndRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages, isSubmitting]);

  async function sendQuestion(rawQuestion: string) {
    const cleanQuestion = rawQuestion.trim();
    if (!cleanQuestion || isSubmitting) return;

    setIsSubmitting(true);
    setQuestion("");
    setMessages((current) => [
      ...current.filter((message) => !message.failed),
      { id: newId(), role: "user", content: cleanQuestion },
    ]);

    try {
      const result = await askCustomerService(cleanQuestion);
      setMessages((current) => [
        ...current,
        {
          id: newId(),
          role: "assistant",
          content: result.answer,
          citations: result.citations,
          handoffRequired: result.handoff_required,
          noAnswer: result.citations.length === 0,
        },
      ]);
    } catch (error: unknown) {
      const content = error instanceof Error ? error.message : "本次回答未能完成，请重新尝试。";
      setMessages((current) => [
        ...current,
        { id: newId(), role: "assistant", content, failed: true, retryQuestion: cleanQuestion },
      ]);
    } finally {
      setIsSubmitting(false);
    }
  }

  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    void sendQuestion(question);
  }

  function handleKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      void sendQuestion(question);
    }
  }

  return (
    <main className="app-shell">
      <header className="topbar">
        <a className="brand" href="#main-chat" aria-label="清居客服首页">
          <span className="brand-mark" aria-hidden="true">QJ</span>
          <span><strong>清居客服</strong><small>家庭清洁售后助手</small></span>
        </a>
        <div className="service-status" role="status"><span aria-hidden="true" />知识库客服在线</div>
      </header>

      <section className="workspace" id="main-chat">
        <aside className="side-panel" aria-labelledby="quick-title">
          <div className="side-intro">
            <p className="eyebrow">快速咨询</p><h2 id="quick-title">你可能想问</h2>
            <p>选择一个常见问题，或在右侧直接描述你遇到的情况。</p>
          </div>
          <div className="question-list">
            {quickQuestions.map((item) => (
              <button type="button" className="quick-question" key={item} disabled={isSubmitting} onClick={() => setQuestion(item)}>
                <span>{item}</span><span className="question-arrow" aria-hidden="true">→</span>
              </button>
            ))}
          </div>
          <div className="boundary-note"><strong>可以帮你处理</strong><p>退换货、发货、发票、缺件、商品故障与安全问题。</p></div>
        </aside>

        <section className="chat-panel" aria-labelledby="chat-title">
          <div className="chat-heading">
            <div><p className="eyebrow">智能售后</p><h1 id="chat-title">今天需要帮你解决什么？</h1></div>
            <button className="text-button" type="button" disabled={isSubmitting} onClick={() => setMessages([welcomeMessage])}>清空对话</button>
          </div>

          <div className="messages" aria-live="polite" aria-busy={isSubmitting}>
            {messages.map((message) => (
              <article className={`message ${message.role}-message`} key={message.id}>
                <div className="avatar" aria-hidden="true">{message.role === "assistant" ? "AI" : "你"}</div>
                <div className="message-content">
                  <div className="message-meta"><strong>{message.role === "assistant" ? "清居客服" : "我"}</strong><span>刚刚</span></div>
                  <div className={`message-bubble${message.handoffRequired ? " risk-bubble" : ""}${message.failed ? " error-bubble" : ""}`}>
                    {message.handoffRequired && <strong className="message-label">高风险安全提示 · 建议转人工</strong>}
                    {message.noAnswer && <strong className="message-label">当前知识库未找到可靠答案</strong>}
                    {message.content.split("\n").filter(Boolean).map((line, index) => (
                      <p key={`${message.id}-${index}`}>{line.replaceAll("**", "")}</p>
                    ))}
                    {message.failed && message.retryQuestion && (
                      <button className="retry-button" type="button" onClick={() => void sendQuestion(message.retryQuestion!)}>重新尝试</button>
                    )}
                  </div>
                  {!!message.citations?.length && (
                    <details className="citations"><summary>查看知识来源（{message.citations.length}）</summary>
                      <ul>{message.citations.map((citation) => <li key={`${message.id}-${citation.section_id}`}><strong>{citation.document_title}</strong><span>{citation.section_title || "相关条款"} · {citation.section_id}</span></li>)}</ul>
                    </details>
                  )}
                </div>
              </article>
            ))}
            {isSubmitting && (
              <article className="message assistant-message loading-message"><div className="avatar" aria-hidden="true">AI</div><div className="message-content"><div className="message-meta"><strong>清居客服</strong></div><div className="message-bubble"><span className="typing-dots" aria-hidden="true"><i /><i /><i /></span>正在查找相关政策…</div></div></article>
            )}
            {messages.length === 1 && !isSubmitting && <div className="trust-row" aria-label="服务说明"><span>基于知识库回答</span><span>支持条款来源</span><span>高风险问题建议转人工</span></div>}
            <div ref={messagesEndRef} />
          </div>

          <form className="composer" onSubmit={handleSubmit}>
            <label htmlFor="question">请输入你的问题</label>
            <div className="composer-box">
              <textarea id="question" name="question" rows={3} maxLength={2000} value={question} disabled={isSubmitting} onChange={(event) => setQuestion(event.target.value)} onKeyDown={handleKeyDown} placeholder="例如：垃圾袋用了一张就破了，可以退吗？" />
              <div className="composer-actions"><span>{question.length}/2000 · Enter 发送 · Shift + Enter 换行</span><button type="submit" disabled={!question.trim() || isSubmitting}>{isSubmitting ? "查询中…" : "发送问题"}</button></div>
            </div>
            <p className="disclaimer">AI 回答仅供售后咨询参考；涉及人身安全时，请优先联系专业机构和人工客服。</p>
          </form>
        </section>
      </section>
    </main>
  );
}
