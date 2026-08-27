// ============================================================================
// InferaGate — escenario k6 de carga sobre /v1/chat/completions
//   BASE_URL: URL del gateway (por defecto http://localhost:8000)
//   IG_KEY:   API key del gateway
// Ejecutar: docker run --rm -i -e BASE_URL=... -e IG_KEY=... \
//              -v $PWD/load:/scripts grafana/k6 run /scripts/k6_chat.js
// ============================================================================
import http from "k6/http";
import { check, sleep } from "k6";
import { Trend } from "k6/metrics";

const latenciaChat = new Trend("inferagate_chat_latency", true);

export const options = {
  scenarios: {
    rampa: {
      executor: "ramping-vus",
      startVUs: 1,
      stages: [
        { duration: "30s", target: 5 },
        { duration: "1m", target: 10 },
        { duration: "30s", target: 0 },
      ],
    },
  },
  thresholds: {
    http_req_failed: ["rate<0.05"],
    inferagate_chat_latency: ["p(95)<15000"],
  },
};

const BASE_URL = __ENV.BASE_URL || "http://localhost:8000";
const IG_KEY = __ENV.IG_KEY || "";

const PROMPTS = [
  "Resume en dos frases qué es un circuit breaker.",
  "Traduce al inglés: el presupuesto mensual se ha agotado.",
  "Dame tres nombres de bases de datos vectoriales.",
  "¿Qué significa TTFT en inferencia de LLMs?",
];

export default function () {
  const payload = JSON.stringify({
    model: "cheap",
    messages: [
      { role: "user", content: PROMPTS[Math.floor(Math.random() * PROMPTS.length)] },
    ],
    max_tokens: 120,
    temperature: 0.7, // evita la caché: mide el camino completo
  });

  const res = http.post(`${BASE_URL}/v1/chat/completions`, payload, {
    headers: {
      "Content-Type": "application/json",
      Authorization: `Bearer ${IG_KEY}`,
    },
    timeout: "60s",
  });

  latenciaChat.add(res.timings.duration);
  check(res, {
    "status 200": (r) => r.status === 200,
    "tiene choices": (r) => {
      try {
        return JSON.parse(r.body).choices.length > 0;
      } catch (_) {
        return false;
      }
    },
  });
  sleep(1);
}
