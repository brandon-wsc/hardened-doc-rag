import { Container, getContainer } from "@cloudflare/containers";

const CONTAINER_ENV_KEYS = [
  "DATABASE_URL",
  "OPENAI_API_KEY",
  "MAGIC_TOKEN",
  "ACCESS_PASSWORD",
  "SESSION_SECRET",
  "CHAINLIT_AUTH_SECRET",
  "OPENAI_BASE_URL",
  "LLM_MODEL",
  "FALLBACK_LLM_MODELS",
  "EMBEDDING_MODEL",
  "EMBEDDING_DIMENSIONS",
  "EMBEDDING_API_KEY",
  "EMBEDDING_BASE_URL",
  "RERANK_MODEL",
  "RERANK_API_KEY",
  "RERANK_BASE_URL",
  "SECURE_COOKIES",
  "PER_SESSION_LIMIT",
  "PER_SESSION_WINDOW_SECONDS",
  "DAILY_GLOBAL_BUDGET",
  "LOGIN_MAX_FAILURES",
  "LOGIN_FAILURE_WINDOW_SECONDS",
] as const;

type ContainerEnvKey = (typeof CONTAINER_ENV_KEYS)[number];

export interface Env {
  RAG_CONTAINER: DurableObjectNamespace<RagContainer>;
  DATABASE_URL: string;
  OPENAI_API_KEY: string;
  MAGIC_TOKEN: string;
  ACCESS_PASSWORD?: string;
  SESSION_SECRET: string;
  CHAINLIT_AUTH_SECRET: string;
  OPENAI_BASE_URL?: string;
  LLM_MODEL?: string;
  FALLBACK_LLM_MODELS?: string;
  EMBEDDING_MODEL?: string;
  EMBEDDING_DIMENSIONS?: string;
  EMBEDDING_API_KEY?: string;
  EMBEDDING_BASE_URL?: string;
  RERANK_MODEL?: string;
  RERANK_API_KEY?: string;
  RERANK_BASE_URL?: string;
  SECURE_COOKIES?: string;
  PER_SESSION_LIMIT?: string;
  PER_SESSION_WINDOW_SECONDS?: string;
  DAILY_GLOBAL_BUDGET?: string;
  LOGIN_MAX_FAILURES?: string;
  LOGIN_FAILURE_WINDOW_SECONDS?: string;
}

export class RagContainer extends Container<Env> {
  defaultPort = 8000;
  sleepAfter = "15m";
  enableInternet = true;

  constructor(ctx: ConstructorParameters<typeof Container<Env>>[0], env: Env) {
    super(ctx, env);
    const forwarded: Record<string, string> = {};
    for (const key of CONTAINER_ENV_KEYS) {
      const value = env[key as ContainerEnvKey];
      if (typeof value === "string" && value.length > 0) {
        forwarded[key] = value;
      }
    }
    this.envVars = forwarded;
  }
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    // Route all HTTP, SSE, and WebSocket traffic to a single named instance so
    // in-memory AccessGate quota and login throttle state stays consistent.
    const container = getContainer(env.RAG_CONTAINER, "primary");
    return container.fetch(request);
  },
};
