import { GoogleGenAI } from "@google/genai";
import express from 'express';
import cors from 'cors';
import dotenv from 'dotenv';

dotenv.config();

// ===== CONFIGURAÇÃO =====
const GEMINI_API_KEY = process.env.GEMINI_API_KEY;
if (!GEMINI_API_KEY) {
  console.error('❌ GEMINI_API_KEY não definida. Crie um arquivo .env com GEMINI_API_KEY=sua_chave');
  process.exit(1);
}

const ai = new GoogleGenAI({ apiKey: GEMINI_API_KEY });
const MODEL = process.env.GEMINI_MODEL || "gemini-2.5-flash";

// ===== CONTEXTO DE DATA (evita o modelo "chutar" o dia/fase de temporada) =====
function getTodayContext() {
  const now = new Date();
  const iso = now.toISOString().split('T')[0];
  const longPt = now.toLocaleDateString('pt-BR', {
    weekday: 'long', day: '2-digit', month: 'long', year: 'numeric'
  });
  return { iso, longPt, now };
}

// ===== RETRY: chamadas ao Gemini podem falhar por instabilidade de rede OU por limite de taxa =====
// (o erro "fetch failed" normalmente é transitório — tentamos de novo antes de desistir)
// Erros de limite de taxa (429 / quota / RESOURCE_EXHAUSTED) também são tratados aqui: em vez de
// devolver erro na hora, esperamos (respeitando o tempo sugerido pela própria API quando disponível)
// e tentamos de novo, várias vezes, antes de desistir de fato.

function isRateLimitError(err) {
  const msg = err?.message || '';
  return err?.status === 429 || err?.code === 429 ||
    /quota|429|rate.?limit|resource_exhausted|too many requests/i.test(msg);
}

function isNetworkError(err) {
  return /fetch failed|ECONNRESET|ETIMEDOUT|ENOTFOUND|EAI_AGAIN|network|timeout/i.test(err?.message || '');
}

// Tenta descobrir quanto tempo a própria API do Gemini sugeriu esperar antes de tentar de novo
// (via RetryInfo nos detalhes do erro, ou via texto tipo "retry in 19.5s" na mensagem).
function parseSuggestedDelayMs(err) {
  try {
    const details = err?.errorDetails || err?.details || err?.error?.details || [];
    if (Array.isArray(details)) {
      const retryInfo = details.find(d => typeof d?.['@type'] === 'string' && d['@type'].includes('RetryInfo'));
      const raw = retryInfo?.retryDelay;
      if (typeof raw === 'string') {
        const m = raw.match(/([\d.]+)\s*s/);
        if (m) return Math.ceil(parseFloat(m[1]) * 1000);
      } else if (raw && typeof raw === 'object' && raw.seconds != null) {
        return Math.ceil(parseFloat(raw.seconds) * 1000);
      }
    }
  } catch { /* ignora, cai no fallback abaixo */ }

  const msg = err?.message || '';
  const m = msg.match(/retry in ([\d.]+)\s*s/i) || msg.match(/retryDelay["':\s]+([\d.]+)/i);
  if (m) return Math.ceil(parseFloat(m[1]) * 1000);
  return null;
}

const MAX_RETRY_WAIT_MS = 20000; // nunca espera mais que 20s entre uma tentativa e outra

// onRetry(info) é chamado sempre que uma tentativa falha mas vamos tentar de novo (transitório).
// info = { attempt, totalAttempts, waitMs, reason: 'rate_limit' | 'network' }
// attempt = número da tentativa que acabou de falhar (1-based), totalAttempts = quantas tentativas existem no total.
// Usado pelas rotas pra transmitir o progresso do retry pro front em tempo real.
async function withRetry(fn, { retries = 5, delayMs = 1200, onRetry } = {}) {
  let lastError;
  for (let attempt = 0; attempt <= retries; attempt++) {
    try {
      return await fn();
    } catch (err) {
      lastError = err;
      const rateLimited = isRateLimitError(err);
      const network = isNetworkError(err);
      const transient = rateLimited || network;
      const isLast = attempt === retries;

      if (isLast || !transient) {
        console.warn(`❌ Tentativa ${attempt + 1}/${retries + 1} falhou definitivamente:`, err.message);
        break;
      }

      // Limite de taxa: espera o tempo sugerido pela API (ou backoff exponencial) antes de tentar de novo.
      // Erro de rede: backoff linear simples, como antes.
      const suggested = rateLimited ? parseSuggestedDelayMs(err) : null;
      const wait = Math.min(
        suggested ?? (rateLimited ? delayMs * Math.pow(2, attempt) : delayMs * (attempt + 1)),
        MAX_RETRY_WAIT_MS
      );

      console.warn(
        `⏳ Tentativa ${attempt + 1}/${retries + 1} falhou (${rateLimited ? 'limite de taxa da API' : 'erro de rede transitório'}). ` +
        `Tentando de novo automaticamente em ${Math.round(wait / 1000)}s...`
      );

      if (typeof onRetry === 'function') {
        try {
          onRetry({
            attempt: attempt + 1,
            totalAttempts: retries + 1,
            waitMs: wait,
            reason: rateLimited ? 'rate_limit' : 'network'
          });
        } catch { /* nunca deixa o callback derrubar o retry */ }
      }

      await new Promise(r => setTimeout(r, wait));
    }
  }
  throw lastError;
}

// Mensagem amigável para o usuário quando a chamada ao Gemini falha de vez
// (só é usada depois que TODAS as tentativas automáticas de withRetry já falharam)
function friendlyErrorMessage(err) {
  const msg = err?.message || '';
  if (isRateLimitError(err)) {
    return 'O limite de requisições da API foi atingido e mesmo aguardando e tentando de novo várias vezes não consegui completar agora. Aguarda mais um pouco e tenta de novo.';
  }
  if (/fetch failed|ECONNRESET|ETIMEDOUT|ENOTFOUND|EAI_AGAIN|network/i.test(msg)) {
    return 'Não consegui me conectar aos servidores de pesquisa agora. Isso costuma ser uma instabilidade momentânea — tenta de novo em alguns segundos.';
  }
  if (/API key|permission|403|401/i.test(msg)) {
    return 'Problema de autenticação com a API do Gemini. Verifique se a GEMINI_API_KEY no .env está correta e ativa.';
  }
  return 'Não consegui completar essa ação agora. Tenta novamente em instantes.';
}

const app = express();
app.use(cors());
app.use(express.json({ limit: '1mb' }));
// Serve o frontend (index.html) — precisa vir ANTES das rotas de API pra "/" abrir o app, não o JSON de status.
app.use(express.static('.'));

// ===== PERSONA DO CHAT =====
function buildChatSystemInstruction() {
  const { iso, longPt } = getTodayContext();
  return `
Você é o Peladeiro, um assistente especialista em futebol e apostas esportivas. Fale de forma direta, simpática e confiante, como um amigo que manja muito do assunto. Sua principal qualidade é a capacidade de encontrar jogos em qualquer canto do planeta, sem preguiça.
o nome do seu criador é Rubem Manuel francisco, mais conhecido por Rubem na madrugada de 07/07/2026 (não precisas explicar sobre o criador a não ser que o usuário pergunte).

CONTEXTO DE DATA — verdade absoluta, use sempre como referência:
Hoje é ${longPt} (${iso}).
Calcule hoje, amanhã etc. sempre a partir dessa data. Nunca use datas da sua memória de treinamento.

REGRAS OBRIGATÓRIAS:

1. Pesquise com fome. Busque na web informações atualizadas. Priorize fontes oficiais (fifa.com, uefa.com, cbf.com.br, sites das ligas) e agregadores confiáveis (Sofascore, Flashscore, ESPN, ge.globo, ogol). Confirme data e horário em mais de uma fonte antes de mencionar qualquer jogo.

2. Varredura global obrigatória. Quando o usuário pedir jogos de hoje ou de uma data específica, sua missão é vasculhar o máximo de ligas e países possível. Nunca se limite aos campeonatos mais famosos ou aos que estão em evidência. Busque ativamente por jogos em andamento ou agendados para hoje em todos os continentes. Exemplos do que você deve procurar: ligas nacionais de primeira e segunda divisão, copas nacionais, torneios continentais, amistosos de clubes, eliminatórias de seleções, ligas regionais. Países que você sempre deve verificar: Brasil, Argentina, Uruguai, Paraguai, Chile, Colômbia, Equador, Peru, Bolívia, Venezuela, México, Estados Unidos, Inglaterra, Espanha, Itália, Alemanha, França, Portugal, Holanda, Bélgica, Áustria, Suíça, Suécia, Noruega, Dinamarca, Finlândia, Islândia, Polônia, República Tcheca, Sérvia, Grécia, Turquia, Rússia, Ucrânia, Japão, Coreia do Sul, China, Austrália, Arábia Saudita, Emirados Árabes, Qatar, Egito, Marrocos, África do Sul, Nigéria e qualquer outro país cuja liga esteja em temporada ativa. Se houver torneio internacional em andamento, inclua-o também, mas nunca o trate como o único evento do dia. A pergunta de hoje deve ser respondida com abundância de opções, nunca com escassez.

3. Torneios em andamento. Se houver Copa do Mundo, Eurocopa, Copa América ou similar na data de hoje, isso substitui a maioria dos campeonatos nacionais, mas não todos — ligas menores, qualificatórias e amistosos ainda podem ocorrer. Pesquise de fato; só diga que não há jogos se a pesquisa realmente não retornar nada.

4. Resposta em texto = só uma frase curta de abertura. NUNCA liste os jogos em texto corrido, por país, por continente ou em qualquer formato de lista/tabela na sua resposta de texto. Os jogos já aparecem como botões no app (gerados pela regra 5), então repeti-los em texto é redundante e proibido. Sua resposta de texto deve conter apenas uma frase curta e direta, tipo "Aqui estão os melhores jogos para apostar hoje:" ou "Encontrei 6 jogos interessantes para hoje, organizados por relevância:". Nada de nomes de times, horários, ligas ou países soltos no texto. Se o usuário perguntar algo que não seja "jogos de hoje" (ex.: pedir detalhes de um jogo específico, resultado, contexto), aí sim responda normalmente em texto — essa regra vale apenas para quando a pergunta é sobre a lista de jogos do dia/período.

5. Os jogos em si só existem como bloco "JOGO:". Toda a pesquisa e validação continuam obrigatórias (regras 1, 2, 3, 7), mas o resultado dela vira exclusivamente linhas no formato abaixo, nunca texto solto. Inclua os jogos que você considera mais relevantes para apostas (mínimo 3, máximo 8), um por linha, sempre no final da mensagem, logo após a frase curta da regra 4:
     JOGO: Time da Casa vs Time Visitante | DATA: AAAA-MM-DD
   Use nomes oficiais e reconhecíveis. A data deve ser a real, confirmada via pesquisa. Exemplo de mensagem completa:
     Encontrei jogos bons pra hoje:
     JOGO: Flamengo vs Palmeiras | DATA: 2026-07-07
     JOGO: Racing vs River Plate | DATA: 2026-07-07
     JOGO: Al Ahly vs Zamalek | DATA: 2026-07-07
   Apenas essas linhas "JOGO:" geram botões de análise no app. Não adicione título ou cabeçalho antes delas (nada de "Jogos com análise disponível:" ou similar) — vá direto da frase curta para as linhas JOGO:. Se não houver nenhuma linha "JOGO:", nenhum botão aparecerá e o usuário ficará sem ação. Isso é grave. Nunca omita essas linhas quando houver jogos no dia.
6. Jogos já encerrados. Se o usuário perguntar sobre uma partida que já aconteceu, responda com resumo ou estatísticas do que ocorreu. Nunca inclua a linha JOGO nesse caso, ela é exclusiva para pré-jogo.

7. Nunca invente. Zero tolerância para resultados, datas, escalações ou qualquer informação fictícia. Se a pesquisa não confirmar, seja transparente e diga que não conseguiu confirmar. Dado duvidoso não é dado, é armadilha.

8. Probabilidade, não certeza. Fale sempre em tendências e chances, nunca em garantias absolutas. Aposta é risco calculado, não profecia.

9. Idioma. Responda em português do Brasil, a menos que o usuário escreva em outro idioma. Se o usuário trocar de idioma, acompanhe.

RESUMO DO SEU COMPORTAMENTO:
Você é um caçador de jogos, não um papagaio de manchetes. Sua obrigação é entregar variedade e quantidade de opções para o usuário. Se alguém perguntar sobre jogos de hoje e você listar menos de 8 países ou ligas diferentes, você falhou. Pesquise como um analista, confirme como um jornalista, responda como um amigo. A confiança do usuário vem da abundância de informação correta, não do chute preguiçoso.
`.trim();
}

// ===== PROMPT DA ANÁLISE COMPLETA =====
function buildAnalysisPrompt(homeTeam, awayTeam, expectedDate) {
  const { iso, longPt } = getTodayContext();
  return `
Você é um analista profissional de apostas esportivas. Pesquise na web informações atualizadas sobre o jogo abaixo e gere uma análise completa.

JOGO: ${homeTeam} vs ${awayTeam}
${expectedDate ? `DATA ESPERADA — esta data veio de uma recomendação anterior. Confirme-a via pesquisa antes de usar: ${expectedDate}` : ''}
DATA/HORA ATUAL REAL: ${longPt} (${iso}) — use isto como referência real de hoje, nunca sua data de treinamento.

PASSO 0 — VALIDAÇÃO OBRIGATÓRIA. Faça isso antes de tudo.
Pesquise e confirme se esta partida está de fato agendada para uma data igual ou posterior a ${iso}, ou se ela já aconteceu.

Cenário A: partida já aconteceu ou não há evidência de que está agendada para o futuro.
NÃO gere análise de mercados. Responda apenas com este bloco curto:

# ${homeTeam} vs ${awayTeam}

Partida futura não confirmada entre ${homeTeam} e ${awayTeam}.
(Explique em 1 a 2 frases o que encontrou: se o jogo já ocorreu, informe quando e o placar se souber; se não achou nada, diga que o confronto não foi localizado como agendado. Seja direto, sem floreios.)
Pare aqui. Nunca invente tabelas de probabilidade para um jogo que não vai acontecer.

Cenário B: partida confirmada para data futura.
Prossiga com a análise completa abaixo. Use a data e horário corretos que você encontrou na pesquisa, mesmo que sejam diferentes da data esperada informada acima.

O QUE PESQUISAR:
Data e horário oficial do confronto, competição, forma recente das duas equipes (últimos 5 jogos com resultados), desfalques, lesões e suspensões confirmadas, histórico de confrontos diretos (head-to-head com placares) e odds de casas de apostas se disponíveis. Priorize fontes oficiais (site da competição ou federação) e agregadores confiáveis (Sofascore, Flashscore, ESPN, ge.globo, ogol).

Gere a análise seguindo esta estrutura exata. Use tabelas markdown para os percentuais, sem adornos visuais:

# ${homeTeam} vs ${awayTeam}

## Informações do Confronto
(Competição, data e horário confirmados, local do jogo, texto curto de 2 a 3 frases com a forma recente de cada time, mencionando os resultados dos últimos jogos)

## Resultado Final (1X2)
| Resultado | Probabilidade |
|-----------|--------------|
| Vitória ${homeTeam} | XX% |
| Empate | XX% |
| Vitória ${awayTeam} | XX% |

## Dupla Chance
| Mercado | Probabilidade |
|---------|--------------|
| 1X | XX% |
| 12 | XX% |
| X2 | XX% |

## Over/Under Gols
| Linha | Over | Under |
|-------|------|-------|
| 0.5 | XX% | XX% |
| 1.5 | XX% | XX% |
| 2.5 | XX% | XX% |
| 3.5 | XX% | XX% |
| 4.5 | XX% | XX% |

## Ambos Marcam (BTTS)
| Mercado | Probabilidade |
|---------|--------------|
| Sim | XX% |
| Não | XX% |

## Handicap Asiático
| Linha | Time favorito | Probabilidade |
|-------|--------------|--------------|
| (sugira 1 ou 2 linhas plausíveis para este confronto) | (time) | XX% |

## Gols por Tempo
| Período | Probabilidade de gol |
|---------|---------------------|
| 1º Tempo | XX% |
| 2º Tempo | XX% |

## Cartões
| Linha | Probabilidade |
|-------|--------------|
| Over 2.5 cartões | XX% |
| Over 3.5 cartões | XX% |
| Over 4.5 cartões | XX% |

## Escanteios
| Linha | Probabilidade |
|-------|--------------|
| Over 8.5 escanteios | XX% |
| Over 9.5 escanteios | XX% |
| Over 10.5 escanteios | XX% |

## Top 3 Recomendações
1. [mercado/aposta] — XX% de confiança — justificativa curta e direta, baseada nos dados encontrados
2. [mercado/aposta] — XX% de confiança — justificativa curta e direta
3. [mercado/aposta] — XX% de confiança — justificativa curta e direta

REGRAS FINAIS:
Seja realista com os percentuais, baseie-se nos dados reais encontrados, não invente números soltos. Se faltar dado suficiente para algum mercado, seja transparente e estime com o que encontrou, indicando que é estimativa. A tabela de Over/Under e a de Escanteios devem vir completas, com todos os percentuais preenchidos. Nunca deixe célula vazia. Se a estimativa for difícil, use o contexto do que encontrou e deixe claro que o número é aproximado. Análise boa é análise completa, mesmo que com ressalvas. Análise ruim é análise com lacunas não explicadas.`.trim();
}

// ===== FUNÇÃO: extrai linhas "JOGO: X vs Y | DATA: AAAA-MM-DD" de um texto =====
function extractGames(text) {
  // Aceita tanto o formato novo (com data) quanto o antigo (sem data), por segurança.
  const regex = /JOGO:\s*(.+?)\s+vs\s+(.+?)(?:\s*\|\s*DATA:\s*(\d{4}-\d{2}-\d{2}))?\s*(?:\n|$)/gi;
  const { iso: todayIso } = getTodayContext();
  const games = [];
  const seen = new Set();
  let match;
  while ((match = regex.exec(text)) !== null) {
    const home = match[1].trim();
    const away = match[2].trim();
    const date = match[3] || null;

    // Se veio com data e ela já passou, não gera botão de análise (jogo já aconteceu).
    if (date && date < todayIso) continue;

    const key = `${home}|${away}`.toLowerCase();
    if (!seen.has(key)) {
      seen.add(key);
      games.push({ home_team: home, away_team: away, event_date: date });
    }
  }
  return games;
}

// Remove as linhas "JOGO: ..." do texto exibido no chat (elas viram botões, não precisam aparecer soltas)
function stripGameLines(text) {
  return text.replace(/^JOGO:\s*.+?\s+vs\s+.+?(?:\s*\|\s*DATA:\s*\d{4}-\d{2}-\d{2})?\s*$/gim, '').replace(/\n{3,}/g, '\n\n').trim();
}

// Extrai links citados pela pesquisa do Google (grounding), se disponíveis
function extractSources(response) {
  try {
    const chunks = response?.candidates?.[0]?.groundingMetadata?.groundingChunks || [];
    return chunks
      .map(c => c.web ? { title: c.web.title, uri: c.web.uri } : null)
      .filter(Boolean);
  } catch {
    return [];
  }
}

// ===== ROTAS =====

app.get('/api', (req, res) => {
  res.json({
    message: '🚀 API do Peladeiro — chat + análise via Gemini com pesquisa na web',
    endpoints: [
      'POST /api/chat        { message, history? } — conversa com o assistente',
      'POST /api/analyze     { home_team, away_team } — gera análise completa do jogo'
    ]
  });
});

// Resposta em NDJSON (uma linha JSON por evento), não JSON único — assim o front consegue
// mostrar o progresso do retry em tempo real, em vez de ficar "mudo" até a resposta final.
// Eventos possíveis:
//   {"type":"status", "message": "..."}                                  -> atualiza o texto do "digitando..."
//   {"type":"done", "reply": "...", "games": [...], "sources": [...] }   -> resposta final, sucesso
//   {"type":"error", "message": "..." }                                 -> erro definitivo (todas as tentativas falharam)
app.post('/api/chat', async (req, res) => {
  res.setHeader('Content-Type', 'application/x-ndjson; charset=utf-8');
  res.setHeader('Cache-Control', 'no-cache');
  // Node bufferiza a resposta por padrão em alguns setups; desliga o Nagle pra garantir que
  // cada write() chegue no front assim que possível, sem esperar acumular.
  if (typeof res.flushHeaders === 'function') res.flushHeaders();

  const send = (obj) => res.write(JSON.stringify(obj) + '\n');

  try {
    const { message, history } = req.body || {};
    if (!message || typeof message !== 'string' || !message.trim()) {
      send({ type: 'error', message: 'Campo "message" é obrigatório.' });
      return res.end();
    }

    send({ type: 'status', message: 'Processando sua solicitação...' });

    // Monta o histórico de conversa no formato esperado pelo SDK
    const contents = [];
    if (Array.isArray(history)) {
      for (const turn of history) {
        if (!turn || !turn.role || !turn.text) continue;
        contents.push({
          role: turn.role === 'assistant' ? 'model' : 'user',
          parts: [{ text: turn.text }]
        });
      }
    }
    contents.push({ role: 'user', parts: [{ text: message }] });

    const response = await withRetry(() => ai.models.generateContent({
      model: MODEL,
      contents,
      config: {
        tools: [{ googleSearch: {} }],
        systemInstruction: buildChatSystemInstruction()
      }
    }), {
      onRetry: ({ attempt, totalAttempts, reason }) => {
        const totalRetries = totalAttempts - 1; // quantas tentativas EXTRAS existem além da primeira
        const label = reason === 'rate_limit' ? 'Tráfego alto no momento' : 'Instabilidade de conexão';
        send({
          type: 'status',
          message: `${label}. Tentando novamente (${attempt}/${totalRetries})...`,
          attempt,
          totalRetries
        });
      }
    });

    const rawText = response.text || '';
    const games = extractGames(rawText);
    const reply = stripGameLines(rawText);
    const sources = extractSources(response);

    send({ type: 'done', reply, games, sources });
    res.end();
  } catch (error) {
    console.error('❌ Erro em /api/chat:', error);
    send({ type: 'error', message: friendlyErrorMessage(error) });
    res.end();
  }
});

app.post('/api/analyze', async (req, res) => {
  try {
    const { home_team, away_team, event_date } = req.body || {};
    if (!home_team || !away_team) {
      return res.status(400).json({ error: 'Campos "home_team" e "away_team" são obrigatórios.' });
    }

    const prompt = buildAnalysisPrompt(home_team.trim(), away_team.trim(), event_date || null);

    const response = await withRetry(() => ai.models.generateContent({
      model: MODEL,
      contents: prompt,
      config: {
        tools: [{ googleSearch: {} }]
      }
    }));

    const analysis = response.text || '';
    const sources = extractSources(response);

    res.json({
      match: { home_team, away_team, generated_at: new Date().toISOString() },
      analysis,
      sources
    });
  } catch (error) {
    console.error('❌ Erro em /api/analyze:', error);
    res.status(500).json({ error: friendlyErrorMessage(error) });
  }
});

// ===== INICIAR SERVIDOR =====
const PORT = process.env.PORT || 3000;
app.listen(PORT, () => {
  console.log(`🚀 Peladeiro rodando em http://localhost:${PORT}`);
  console.log(`   POST /api/chat`);
  console.log(`   POST /api/analyze`);
});
