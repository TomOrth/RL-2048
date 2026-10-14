import type {
  CreateGameResponse,
  Direction,
  GameHistory,
  GameState,
  LLMCheckResponse,
  LLMSettings,
  LLMSettingsResponse,
  LLMStatus,
  MoveResult,
} from "./types";

/** Sends a JSON API request and translates backend error envelopes into Error messages. */
async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`/api${path}`, {
    ...init,
    headers: {
      ...(init?.body ? { "Content-Type": "application/json" } : {}),
      ...init?.headers,
    },
  });

  if (!response.ok) {
    let message = `Request failed (${response.status})`;

    try {
      const body = await response.json();
      message = body?.error?.message ?? body?.detail ?? message;
    } catch {
      /* Keep the HTTP status message. */
    }

    throw new Error(message);
  }

  return (await response.json()) as T;
}

/** Creates the shared POST JSON request shape used by action endpoints. */
const json = (body: unknown): RequestInit => ({
  method: "POST",
  body: JSON.stringify(body),
});

/** Adds cancellation only when the caller provides a signal. */
const withSignal = (signal?: AbortSignal): RequestInit =>
  signal ? { signal } : {};

/** Typed endpoints for game sessions and the built-in model connection.
 *
 * @remarks Each endpoint accepts an optional `AbortSignal` as its final argument.
 */
export const api = {
  /** Creates a session, optionally with a reproducible starting seed. */
  create: (seed?: number, signal?: AbortSignal) =>
    request<CreateGameResponse>("/games", {
      ...json(seed === undefined ? {} : { seed }),
      ...withSignal(signal),
    }),
  /** Reads the latest server-authoritative board and control state. */
  state: (id: string, signal?: AbortSignal) =>
    request<GameState>(`/games/${encodeURIComponent(id)}`, withSignal(signal)),
  /** Applies a human move against the revision the caller last observed. */
  move: (
    id: string,
    direction: Direction,
    revision: number,
    signal?: AbortSignal,
  ) =>
    request<MoveResult>(`/games/${encodeURIComponent(id)}/moves`, {
      ...json({ direction, expected_revision: revision, source: "human" }),
      ...withSignal(signal),
    }),
  /** Changes the session owner or pause state using optimistic revision checking. */
  control: (
    id: string,
    mode: "human" | "external" | "builtin",
    paused: boolean,
    revision: number,
    signal?: AbortSignal,
  ) =>
    request<GameState>(`/games/${encodeURIComponent(id)}/control`, {
      method: "PUT",
      body: JSON.stringify({ mode, paused, expected_revision: revision }),
      ...withSignal(signal),
    }),
  /** Reads the full move history for a session. */
  history: (id: string, signal?: AbortSignal) =>
    request<GameHistory>(
      `/games/${encodeURIComponent(id)}/history`,
      withSignal(signal),
    ),

  /** Reads settings; the API reports key presence but never returns its value. */
  settings: (id: string, signal?: AbortSignal) =>
    request<LLMSettingsResponse>(
      `/games/${encodeURIComponent(id)}/llm/settings`,
      withSignal(signal),
    ),
  /** Saves settings; null preserves a saved key and an empty string clears it. */
  saveSettings: (id: string, settings: LLMSettings, signal?: AbortSignal) =>
    request<LLMSettingsResponse>(
      `/games/${encodeURIComponent(id)}/llm/settings`,
      { method: "PUT", body: JSON.stringify(settings), ...withSignal(signal) },
    ),
  /** Reads the built-in model's current run state and last action. */
  llmStatus: (id: string, signal?: AbortSignal) =>
    request<LLMStatus>(
      `/games/${encodeURIComponent(id)}/llm/status`,
      withSignal(signal),
    ),
  /** Tests inference and action-response validation without moving the board. */
  check: (id: string, signal?: AbortSignal) =>
    request<LLMCheckResponse>(`/games/${encodeURIComponent(id)}/llm/check`, {
      ...json({}),
      ...withSignal(signal),
    }),
  /** Requests one built-in model move. */
  step: (id: string, signal?: AbortSignal) =>
    request<MoveResult>(`/games/${encodeURIComponent(id)}/llm/step`, {
      ...json({}),
      ...withSignal(signal),
    }),
  /** Starts automatic model play for the session. */
  run: (id: string, signal?: AbortSignal) =>
    request<LLMStatus>(`/games/${encodeURIComponent(id)}/llm/run`, {
      ...json({}),
      ...withSignal(signal),
    }),
  /** Stops automatic model play for the session. */
  pause: (id: string, signal?: AbortSignal) =>
    request<LLMStatus>(`/games/${encodeURIComponent(id)}/llm/pause`, {
      ...json({}),
      ...withSignal(signal),
    }),
};
