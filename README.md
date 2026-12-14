# ML Ops · ДЗ 3 · LLM-агент поддержки NimbusDesk

Условие: [ASSIGNMENT.md](ASSIGNMENT.md). Отчёт: [reports/REPORT.md](reports/REPORT.md). Сценарий демонстрации: [docs/DEMO.md](docs/DEMO.md).

Агент отвечает по базе знаний с учётом версий и прав доступа, получает текущие данные через HTTP-сервис предметной области, хранит диалоги и долговременную память, готовит обращения в поддержку и создаёт их только после отдельного подтверждения. Ответ выдаётся потоком (SSE).

## Компоненты

| Сервис | Образ | Назначение |
|---|---|---|
| `app` | `nimbus-hw3-app:local` (Python 3.12) | API агента: SSE, оркестрация, RAG, память, инструменты, подтверждения |
| `domain` | тот же образ | Учебный HTTP-сервис поверх `data/service_state.json`: учётные записи, статусы, обращения, идемпотентная запись, управляемые сбои |
| `postgres` | `postgres:16.16-alpine` | БД `nimbus_app` (диалоги, сообщения, запросы, предложения, подтверждения, память — источник истины, реестр документов и фрагментов, журналы инструментов, LLM-вызовов и поиска), БД `nimbus_domain` (состояние сервиса предметной области), БД `phoenix` (трассы), тестовые `nimbus_test`, `nimbus_domain_test` |
| `qdrant` | `qdrant/qdrant:v1.20.3` | Коллекции `kb_chunks` (фрагменты базы знаний) и `user_memory` (векторы фактов памяти); только индекс, восстанавливается из Postgres |
| `phoenix` | `arizephoenix/phoenix:version-23.0.0` | Просмотр трасс OpenTelemetry/OpenInference, http://localhost:6006 (проект `nimbus-support`; аутентификация отключена, порт открыт только на 127.0.0.1) |
| `ollama` | `ollama/ollama:0.40.22`, профиль `llm` | Собственный сервер модели, OpenAI-совместимый API |
| `tools` | образ приложения, профиль `tools` | Тесты, оценка, нагрузка, экспорт трасс |

Эмбеддинги: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (fastembed, ONNX, CPU), модель скачивается при сборке образа. Зависимости зафиксированы в `uv.lock`, образы — по точным тегам.

## Модель и требования к оборудованию

Модель по умолчанию — `qwen2.5:7b-instruct` (Q4_K_M, ~4,7 ГБ) через Ollama. Необходимые возможности: потоковый ответ, вызов инструментов в формате OpenAI `tools`, контекст не меньше 8k токенов (`OLLAMA_CONTEXT_LENGTH=8192`). Если модель печатает вызов инструмента текстом (`<tool_call>{...}</tool_call>`), он разбирается резервным протоколом и проходит ту же валидацию схем.

- Профиль `gpu` (рекомендуется для оценки и нагрузки): NVIDIA с ≥ 8 ГБ видеопамяти, драйвер и `nvidia-container-toolkit`; `make up PROFILE=gpu`.
- Профиль `cpu`: ≥ 16 ГБ ОЗУ, 8+ ядер; работает, но один запрос занимает десятки секунд. Для проверки конвейера можно указать меньшую модель: `LLM_MODEL=qwen2.5:1.5b-instruct` в `.env`.
- Внешний OpenAI-совместимый API: задать `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` в `.env` и запускать с `LLM=none` (Ollama не поднимается). Цены указываются в `llm.pricing` конфигурации.

Для демонстрации без модели весь стек можно запустить на имитаторе: `LLM_PROVIDER=fake` в `.env`, `make up LLM=none`.

Секретов в репозитории нет: `.env` не коммитится, в `.env.example` только тестовые токены учебных пользователей.

## Запуск из чистого клона

```bash
git clone <repo> && cd <repo>
python3 tools/validate_data.py      # целостность выданных данных
make up PROFILE=gpu                 # или make up (CPU); создаёт .env из .env.example, собирает и запускает
make llm-pull                       # скачать модель в volume ollama (один раз)
make seed                           # загрузить service_state и базу знаний
make health                         # приложение, зависимости и отдельной строкой LLM
make chat USER_ID=alice             # CLI-клиент
```

Нужны Docker с Compose v2 и GNU make (`sudo apt-get install -y make`).

## Команды

| Команда | Что делает |
|---|---|
| `make up` | Собрать образ и запустить окружение; volumes сохраняются. `PROFILE=gpu` — Ollama на GPU, `LLM=none` — без Ollama |
| `make health` | Проверка app, Postgres, Qdrant, domain, Phoenix; доступность LLM и наличие модели отдельно |
| `make seed` | Идемпотентная загрузка: справочники upsert, исходные обращения `ON CONFLICT DO NOTHING`, документы — по `(document_id, version)` и хэшу содержимого; созданные через API обращения не трогаются |
| `make test` | pytest в контейнере `tools`: юнит-тесты и интеграционные тесты на имитаторе LLM (отдельные БД `nimbus_test*` и коллекции Qdrant с префиксом), без обращений к модели |
| `make eval CONFIG=baseline` | Переключает приложение на конфигурацию, прогоняет `cases_eval.jsonl` + `cases_custom.jsonl` по 2 раза с настоящей моделью и LLM-судьёй, сохраняет в `results/eval/<config>/<run>/` |
| `make load CONFIG=baseline CONCURRENCY=4` | Нагрузочный прогон: 3 запроса прогрева + 30 измеряемых, `results/load/<config>/<run>/` |
| `make down` | Остановить сервисы, данные сохраняются |
| `make clean` | Удалить контейнеры и volumes только проекта `nimbus-hw3` |

Дополнительно: `make switch CONFIG=candidate` (переключение версии с контролируемым перезапуском app), `make faults-demo` (управляемые сбои на живом стеке), `make export-traces RUN=... FAULTS=...`, `make summary RUNS="..." LOADS="..."`, `make release-check`, `make release-check-live CONFIG=candidate BASELINE_RUN=...`, `make demo-update`, `make reindex-memory`, `make reindex-kb`, `make logs`.

### Последствия `make clean`

Удаляются volumes `nimbus-hw3_pgdata`, `nimbus-hw3_qdrant`, `nimbus-hw3_ollama`: все диалоги, память, созданные обращения, трассы Phoenix, векторный индекс и скачанная модель (её придётся скачать заново, `make llm-pull`), а также сырые спаны `results/traces/raw`. Сохранённые результаты оценки и нагрузки в `results/` и другие проекты Docker не затрагиваются. После `make clean` нужен `make up && make llm-pull && make seed`.

## Конфигурация и версии

- `configs/baseline.yaml`, `configs/candidate.yaml` (наследует baseline и меняет только `retrieval.mode`): модель и параметры генерации, поиск, чанкинг, эмбеддинги, память, история, бюджеты, таймауты, цены.
- `prompts/agent_system.v1.md`, `prompts/judge.v1.md`; версия подсказки = имя + хэш текста.
- `config_version` = имя + хэш нормализованной конфигурации и версии подсказки (адрес сервера модели и ключ в хэш не входят).
- Схема инструментов: `tools-v1` (`src/nimbus/agent/tools/schemas.py`, `GET /v1/tools`).
- `index_version` = хэш параметров индекса и реестра документов (версии, хэши, статусы).
- Каждый запрос в таблице `requests` хранит `config_version`, `prompt_version`, `tool_schema_version`, `index_version`, модель и git commit; манифест каждого прогона оценки дополнительно хранит digest модели Ollama.

## API

Аутентификация — `Authorization: Bearer <токен из NIMBUS_USER_TOKENS>`. Пользователь и организация определяются сервером.

| Метод | Путь | Назначение |
|---|---|---|
| POST | `/v1/conversations/{id}/messages` | `{"text", "idempotency_key"?}` → SSE |
| POST | `/v1/requests/{id}/cancel` | Отмена выполняющегося запроса |
| GET | `/v1/requests/{id}` | Состояние, метрики, вызовы инструментов и LLM, поиск, чтение памяти, обезличенный снимок контекста |
| GET | `/v1/conversations`, `/v1/conversations/{id}/messages` | Свои диалоги и сообщения |
| GET | `/v1/conversations/{id}/proposals`, `/v1/proposals/{id}` | Предложения обращений |
| POST | `/v1/proposals/{id}/confirm` | `{"content_hash", "idempotency_key"}` — создание обращения |
| GET/POST/PUT/DELETE | `/v1/memory`, `/v1/memory/{key}`, `/v1/memory/search?q=` | Память |
| GET | `/health`, `/health/deps`, `/v1/version`, `/v1/tools` | Служебное |

События SSE: `request` (id запроса, trace id, версия конфигурации), `status` (служебные этапы: поиск, инструменты, повтор LLM), `delta` (текст ответа), `proposal` (черновик обращения), `notice` (остановка по лимиту), `error`, `done` (итоговое состояние, источники, метрики). Время до первого текста считается только по первому непустому `delta`.

Тестовые эндпоинты (`/test/*`) включаются переменной `TEST_MODE=1` и требуют `X-Test-Admin-Token`; изоляция сценариев — заголовок `X-Test-Namespace`.

## Структура

```
src/nimbus/domain/      HTTP-сервис предметной области
src/nimbus/agent/       приложение: api, orchestrator, context, llm/, tools/, rag/, memory, proposals, telemetry
src/nimbus/cli.py       CLI-клиент
evalkit/                прогон сценариев, проверки, судья, нагрузка, сбои, сводки, экспорт трасс, решение о выпуске
data/cases_custom.jsonl собственные сценарии
tests/                  юнит- и интеграционные тесты
experiments/            гипотеза и критерии эксперимента
results/                результаты прогонов
```

## Проверка выданных данных

```bash
python3 tools/validate_data.py
```

Все организации, пользователи, документы, ограничения и тарифы вымышлены.
