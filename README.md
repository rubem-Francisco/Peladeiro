# Peladeiro

Assistente de apostas esportivas em formato de chat. Conversa com o usuário, pesquisa
na web em tempo real (Google Gemini + Grounding) e gera análises completas de jogos
específicos, com todos os principais mercados de apostas.

**Nenhuma API externa de futebol é usada.** A única fonte de dados é o Gemini com
pesquisa na web (Google Search grounding) — sem Bzzoiro, FootballData, API-Football
ou qualquer outra API de calendário/estatísticas.

## Como funciona

1. O usuário conversa livremente no chat ("Quais os melhores jogos hoje?", "Palpite
   pro jogo do Brasil?", etc).
2. O backend envia a pergunta pro Gemini com a ferramenta de pesquisa na web ativada.
3. Quando o Gemini recomenda um jogo específico, ele inclui uma linha `JOGO: Time A vs
   Time B` na resposta. O backend extrai essas linhas e devolve uma lista de jogos.
4. O frontend transforma cada jogo em um botão clicável embaixo da mensagem.
5. Ao clicar, o usuário vai para a tela de análise, que chama `/api/analyze` e o
   Gemini pesquisa na web e gera uma análise completa em Markdown (1X2, dupla chance,
   over/under, BTTS, handicap, gols por tempo, cartões, escanteios e top 3
   recomendações), renderizada com tabelas.

## Rodando localmente

```bash
npm install
cp .env.example .env
# edite o .env e coloque sua GEMINI_API_KEY (https://aistudio.google.com/apikey)
npm start
```

Abra `http://localhost:3000` no navegador (o próprio Express serve o `index.html`).

## Endpoints

### `POST /api/chat`
```json
{
  "message": "Quais os melhores jogos para apostar hoje?",
  "history": [
    { "role": "user", "text": "oi" },
    { "role": "assistant", "text": "E aí! ..." }
  ]
}
```
Resposta:
```json
{
  "reply": "texto da resposta, já sem as linhas JOGO:",
  "games": [ { "home_team": "Flamengo", "away_team": "Palmeiras" } ],
  "sources": [ { "title": "...", "uri": "..." } ]
}
```

### `POST /api/analyze`
```json
{ "home_team": "Flamengo", "away_team": "Palmeiras" }
```
Resposta:
```json
{
  "match": { "home_team": "Flamengo", "away_team": "Palmeiras", "generated_at": "..." },
  "analysis": "# Flamengo vs Palmeiras\n\n## ⚽ Resultado Final (1X2)\n...",
  "sources": [ { "title": "...", "uri": "..." } ]
}
```

## Estrutura

```
Peladeiro/
├── index.html      → frontend (chat + tela de análise), tema escuro, mobile-first
├── index.js        → backend Express com /api/chat e /api/analyze
├── package.json
├── .env.example
└── README.md
```

## Próximos passos sugeridos

- Persistir o histórico de conversa por usuário (hoje ele vive só na sessão do navegador).
- Adicionar autenticação/contas de usuário se o produto virar multi-usuário.
- Cachear análises geradas recentemente (mesmo confronto + mesmo dia) para economizar
  chamadas ao Gemini.
- Adicionar rate limiting no backend antes de ir para produção.
