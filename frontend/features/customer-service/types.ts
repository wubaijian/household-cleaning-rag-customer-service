export type Citation = {
  section_id: string;
  document_title: string;
  section_title: string | null;
};

export type ChatResponse = {
  answer: string;
  model: string;
  handoff_required: boolean;
  citations: Citation[];
};

export type ChatMessage = {
  id: string;
  role: "user" | "assistant";
  content: string;
  citations?: Citation[];
  handoffRequired?: boolean;
  noAnswer?: boolean;
  failed?: boolean;
  retryQuestion?: string;
};
