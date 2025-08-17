# AI-Laboration: OpenAI API & Avancerade Språkmodeller
Detta projekt är en samling av skript som utforskar och implementerar olika funktioner i OpenAI:s API-svit. Projektet täcker allt från grundläggande text- och bildgenerering till avancerade tekniker som fine-tuning och Retrieval-Augmented Generation (RAG).

## Funktioner
- Textgenerering: Genererar text i olika stilar (kreativ, koncis, faktabaserad) med gpt-4o-mini.

- Bildgenerering & Analys: Skapar bilder med DALL·E 3 och tolkar bildinnehåll med GPT-4 Vision.

- Text-till-Tal: Konverterar textsträngar till talade ljudfiler (.wav) med OpenAI:s TTS-API.

- Fine-Tuning: Finjusterar gpt-3.5-turbo på ett anpassat dataset för domänspecifika svar.

- RAG-Pipeline: Bygger en pipeline som använder ett lokalt dokumentbibliotek (corpus) för att ge kontextmedvetna och källbaserade svar.

### Projektstruktur
```bash 
project_root/
 ├── src/                  # All källkod
 ├── tests/                # Enhetstester (100% täckning)
 ├── data/                 # Data för RAG och fine-tuning
 │   ├── corpus/
 │   └── fine_tune.jsonl
 ├── .env.example          # Mall för miljövariabler
 ├── requirements.txt      # Python-beroenden
 └── README.md             # Denna fil

```

### Installation
Följ dessa steg för att sätta upp och köra projektet lokalt.

#### 1. Klona projektet
```bash
git clone https://github.com/gulcoder/ai-system-labs.git
```

#### 2. Skapa och aktivera en virtuell miljö
```bash
python -m venv venv
source venv/bin/activate  # På Windows: venv\Scripts\activate
```

#### 3.Installera beroenden
```bash
pip install -r requirements.txt
```

#### 4. Konfigurera din API-nyckel
Skapa en .env-fil från mallen och lägg till din OpenAI API-nyckel.
```bash
cp .env.example .env
# Öppna .env och klistra in din nyckel:
# OPENAI_API_KEY="sk-..."
```

### Användning
Alla moduler kan köras interaktivt i en Python-tolk. Starta den med kommandot python i terminalen.

#### 1. Textgenerering
```bash 
from src.text_generation import generate_text

# Kreativ stil
print(generate_text("Artificiell intelligens och dess framtid.", "creative"))

# Koncis stil
print(generate_text("Artificiell intelligens och dess framtid.", "concise"))

# Faktabaserad stil
print(generate_text("Artificiell intelligens och dess framtid.", "factual"))
```

#### 2. Bildgenerering och Analys
```bash 
from src.image_generation import generate_image
from src.image_analysis import analyze_image

# 1. Generera en bild och få tillbaka URL och en beskrivande prompt
image_data = generate_image("En futuristisk stad med flygande bilar i solnedgången, fotorealistisk stil.")
print(f"Bild-URL: {image_data['url']}")

# 2. Analysera den genererade bilden
analysis = analyze_image(image_data['url'])
print(f"Bildanalys: {analysis}")
```

#### 3. Text-till-Tal (TTS)
```bash
from pathlib import Path
from src.tts import text_to_speech

output_file = Path("output.wav")
text_to_speech(
    text="Hej världen! Detta är ett test av OpenAI:s text-till-tal-funktion.",
    voice="alloy",
    path=output_file
)
print(f"Ljudfil sparad på: {output_file.resolve()}")
```

#### 4. Fine-Tuning
```bash
Processen sker i två steg: först tränar du modellen, sedan använder du den.

1. Starta träningsjobbet
Detta skript startar jobbet hos OpenAI och pollar tills det är klart. Detta kan ta tid.

python src/fine_tuning.py

När skriptet är klart skriver det ut namnet på din nya, finjusterade modell (t.ex. ft:gpt-3.5-turbo:...).

2. Använd den finjusterade modellen
Starta en Python-tolk och använd din nya modell.

import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Byt ut mot ditt modellnamn från steget ovan!
model_name = "ft:gpt-3.5-turbo-..."

response = client.chat.completions.create(
    model=model_name,
    messages=[
        {"role": "user", "content": "Fråga: Vad är en variabel?"}
    ]
)
print(response.choices[0].message.content)

```

#### 5. RAG-Pipeline
```bash 
Se till att du har placerat minst 10 .txt- eller .pdf-filer i mappen data/corpus/.

from src.rag_pipeline import RAGPipeline

# 1. Initiera pipelinen och bygg ett index från dina dokument
rag = RAGPipeline()
rag.build_index()
print("Index har byggts klart.")

# 2. Ställ en fråga mot dina dokument
query = "Vad handlar dokumenten om?"
answer = rag.answer(query, k=3) # Använd de 3 mest relevanta textstyckena

print("\nFråga:", query)
print("\nSvar:", answer)
```
### Kodstandard & Stil
Projektet strävar efter att följa moderna kodstandarder för att säkerställa hög kvalitet, läsbarhet och underhållbarhet. Följande verktyg och standarder utgör målet för projektet:

- Formatering: black med en radlängd på 88 tecken.

- Statisk Typkontroll: mypy --strict för att fånga typfel innan körning.

- Linting: ruff för att säkerställa efterlevnad av PEP 8 och identifiera potentiella säkerhetsproblem.

- Komplexitetsanalys: radon cc med ett mål på en cyklomatisk komplexitet under 10 för varje funktion.

- Docstrings: Google-stil används för all dokumentation i koden, komplett med typhinvisningar.

##### Notera: I den nuvarande versionen har kodbasen formaterats med black. Implementeringen av övriga verktyg (mypy, ruff, radon) är planerad men ännu inte genomförd.

### Testning
Projektet har 100 % testtäckning. Kör hela testsviten och generera en täckningsrapport med följande kommando:
```bash
python -m pytest --cov=src --cov-fail-under=100
```

Detta säkerställer att all kod i src-mappen är testad och att testerna misslyckas om täckningen sjunker under 100 %.

### Modulbeskrivningar
- src/text_generation.py: Genererar text baserat på olika fördefinierade stilmallar.

- src/image_generation.py: Skapar en bild med DALL·E 3 från en textprompt.

- src/image_analysis.py: Tolkar innehållet i en bild via en URL med GPT-4 Vision.

- src/tts.py: Konverterar en textsträng till en ljudfil.

- src/fine_tuning.py: Hanterar uppladdning av dataset, start av finjusteringsjobb och hämtning av den färdiga modellen.

- src/rag_pipeline.py: Implementerar en komplett RAG-process: laddar dokument, skapar embeddings, indexerar med FAISS och genererar svar baserat på relevant kontext.

### Användning av AI i Projektet
AI-verktyg har använts som ett produktivt stöd under utvecklingen av detta projekt.

- ChatGPT & Gemini: Använts för att bolla idéer, generera kodexempel, felsöka och få förklaringar till komplexa koncept och API-anrop. Gemini har även fungerat som ett guidande verktyg för att förstå kodens struktur och funktion.

Min egen insats har varit att specificera kraven, sätta ihop de olika koddelarna till en fungerande helhet, skriva och anpassa tester för att nå full täckning, samt säkerställa att den slutgiltiga lösningen uppfyller alla krav i uppgiftsbeskrivningen. All AI-genererad kod har granskats, anpassats och integrerats i projektet av mig.
