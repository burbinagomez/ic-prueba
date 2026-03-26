# IC - Financial Data Analysis Crew

Sistema multi-agente para extracción, transformación y análisis de datos financieros utilizando [CrewAI](https://crewai.com).

## Arquitectura del Sistema

```
┌─────────────────────────────────────────────────────────────────────────┐
│                           IC Crew Pipeline                               │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  ┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐     │
│  │ Data Extractor │───▶│ Data Transformer│───▶│ Metrics Analyst │     │
│  │    Agent       │    │     Agent       │    │     Agent       │     │
│  └────────┬────────┘    └────────┬────────┘    └────────┬────────┘     │
│           │                      │                      │               │
│           ▼                      ▼                      ▼               │
│  ┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐     │
│  │ yfinance_extraction│  │ data_transform  │    │metrics_calculator│    │
│  │     Tool        │    │     Tool        │    │    Tool         │     │
│  └────────┬────────┘    └────────┬────────┘    └────────┬────────┘     │
│           │                      │                      │               │
│           ▼                      ▼                      ▼               │
│  ┌──────────────────────────────────────────────────────────────────┐   │
│  │                        Skills Layer                              │   │
│  │  ┌──────────────┐ ┌──────────────┐ ┌──────────────┐ ┌─────────┐  │   │
│  │  │data_extractor│ │data_transformer│ │metrics_analyst│ │reporting│  │   │
│  │  │  _SKILL.md  │ │  _SKILL.md   │ │  _SKILL.md   │ │ _SKILL │  │   │
│  │  └──────────────┘ └──────────────┘ └──────────────┘ └─────────┘  │   │
│  └──────────────────────────────────────────────────────────────────┘   │
│                              │                                          │
│                              ▼                                          │
│                    ┌─────────────────────┐                             │
│                    │  data/reports/      │                             │
│                    │  AAPL_summarize_    │                             │
│                    │     report.md       │                             │
│                    └─────────────────────┘                             │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

## Estructura del Proyecto

```
ic/
├── src/ic/
│   ├── config/
│   │   ├── agents.yaml        # Definición de agentes
│   │   └── tasks.yaml         # Definición de tareas
│   ├── skills/
│   │   ├── data_extractor/SKILL.md
│   │   ├── data_transformer/SKILL.md
│   │   ├── metrics_analyst/SKILL.md
│   │   └── reporting_analyst/SKILL.md
│   ├── tools/
│   │   ├── extraction_tool.py    # yfinance_extraction
│   │   ├── transform_tool.py     # data_transform
│   │   ├── metrics_tool.py       # metrics_calculator
│   │   ├── output_tool.py        # output_generator
│   │   ├── storage.py             # Capa de datos con auditoría
│   │   └── validation.py         # Validación de entradas
│   ├── crew.py               # Definición del crew
│   └── main.py               # Punto de entrada
├── data/                     # Directorio de datos (generado en ejecución)
│   ├── raw/                  # Datos crudos de yfinance
│   ├── transformed/          # Datos transformados
│   ├── metrics/              # Métricas calculadas
│   └── reports/              # Reportes finales
├── pyproject.toml
└── README.md
```

## Dependencias

```toml
# pyproject.toml
dependencies = [
    "crewai[tools]==1.11.1",
    "litellm>=1.82.6",
    "yfinance>=1.2.0",
    "pandas>=2.0.0",
    "numpy>=1.24.0",
]
```

### Instalación

```bash
# Instalar UV si no lo tienes
pip install uv

# Instalar dependencias
cd ic
uv sync

# o usar el comando de crewAI
crewai install
```

## Configuración

Crea un archivo `.env` con tu API key:

```bash
OPENAI_API_KEY=sk-tu-api-key-aqui
```

## Ejecución

### Ejecución básica

```bash
crewai run
```

### Con argumentos personalizados

```bash
ic ticker=AAPL start_date=2025-01-01 end_date=2025-03-26 interval=1d
```

### Usando trigger JSON

```bash
run_with_trigger '{"ticker": "MSFT", "start_date": "2025-01-01", "end_date": "2025-03-26"}'
```

### Otros comandos

```bash
# Entrenar el crew
train 5 training.json

# Replay desde una tarea específica
replay task_id

# Testear el crew
test 2 gpt-4o
```

## Salida de Ejemplo

```
═══════════════════════════════════════════════════════════════════════════════
                                Crew Execution Started
═══════════════════════════════════════════════════════════════════════════════

[01/05] extract_market_data ..............: ████████████████████████ 100%
[02/05] transform_data ....................: ████████████████████████ 100%
[03/05] calculate_metrics .................: ████████████████████████ 100%
[04/05] generate_outputs ..................: ████████████████████████ 100%
[05/05] reporting_task ....................: ████████████████████████ 100%

═══════════════════════════════════════════════════════════════════════════════
                           FINAL REPORT
═══════════════════════════════════════════════════════════════════════════════

OUTPUT GENERATION COMPLETE for AAPL

Generated files:
  - data/metrics/AAPL_metrics.csv
  - data/metrics/AAPL_summary.json
  - data/reports/AAPL_summarize_report.md

═══════════════════════════════════════════════════════════════════════════════
```

### Ejemplo de Reporte Generado

```markdown
# Financial Analysis Report: AAPL

**Generated:** 2025-03-26 15:30:00

## Executive Summary

### Price Overview
- **Current Price:** $235.50
- **Period High:** $245.00
- **Period Low:** $185.00

### Performance Metrics
- **Total Return:** +27.3%
- **Annualized Return:** +109.2%
- **Volatility:** 18.5%

### Technical Indicators
- **RSI (14):** 65 (Overbought)
- **MACD:** Bullish crossover detected
- **SMA 50/200:** Golden cross pattern
```

## Nota Técnica

### Decisiones de Arquitectura

1. **Sequential Process**: El crew usa `Process.sequential` para garantizar que cada tarea зависит de la anterior (extracción → transformación → métricas → reporte).

2. **Skills como Conocimiento**: Cada agente tiene skills específicos en formato Markdown que guían el comportamiento y uso correcto de herramientas.

3. **Capa de Datos con Trazabilidad**: 
   - `storage.py` implementa auditoría completa de extracciones
   - Cada dato guardado incluye metadata (timestamp, ticker, status)
   - Los archivos se nombran con timestamps para trazabilidad

4. **Tool Validation**:
   - Los inputs de herramientas usan Pydantic para validación
   - Field validators manejan conversiones string→list para evitar errores del LLM

5. **Límites de Iteración**: `max_iter=3` en cada agente para evitar bucles infinitos cuando el LLM no produce el output esperado.

### Uso de OpenCode

Este proyecto fue diseñado y refactorizado con **OpenCode** para:
- Identificar patrones problemáticos (LLM pasando strings en lugar de listas)
- Agregar manejo de errores robusto
- Implementar validaciones en la capa de herramientas
- Documentar decisiones de arquitectura

### Libertad de Proveedores LLM

Una de las ventajas principales de este proyecto es la **libertad de elección de proveedores LLM**. CrewAI, a través de LiteLLM, soporta múltiples proveedores:

```python
# OpenAI
agent = Agent(llm="openai/gpt-4o")

# Anthropic  
agent = Agent(llm="anthropic/claude-sonnet-4-20250514")

# Google Gemini
agent = Agent(llm="google/gemini-2.0-flash")

# Ollama (local)
agent = Agent(llm="ollama/llama3")

# Groq
agent = Agent(llm="groq/llama-3.3-70b-versatile")

# AWS Bedrock
agent = Agent(llm="bedrock/anthropic.claude-3-sonnet")
```

Para cambiar el proveedor, solo necesitas:
1. Modificar el parámetro `llm` en la definición del agente
2. Añadir la API key correspondiente en `.env`

Esta flexibilidad permite optimizar costos, latencia o calidad según tus necesidades.

### Modelo de Razonamiento

- **Agentic-first**: Los agentes tienen autonomía para llamar herramientas
- **Tool-first**: Cada herramienta es autocontenida con lógica de negocio
- **Skill-guided**: Los skills guían al LLM sobre cómo usar las herramientas correctamente

### Pipeline de Datos

```
yfinance API
    ↓
data/raw/{ticker}_{timestamp}.json (extracción)
    ↓
data/transformed/{transform_id}.json (transformación)  
    ↓
data/metrics/{ticker}_{metrics,summary}.{csv,json} (métricas)
    ↓
data/reports/{ticker}_summarize_report.md (reporte final)
```
