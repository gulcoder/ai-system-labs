kör på: python -m pytest --cov=src --cov-fail-under=100

för att köra .py filerna i src: python i terminalen.
A: 
- python
- from src.text_generation import generate_text
- print(generate_text("Skriv om artificiell intelligens och dess framtid.", "creative"))
-print(generate_text("Skriv om artificiell intelligens och dess framtid.", "concise"))
print(generate_text("Skriv om artificiell intelligens och dess framtid.", "factual"))

B: 
-python
-from src.image_generation import generate_image

result = generate_image("En futuristisk stad med flygande bilar vid solnedgången")
print(result)

C:
- python 

from pathlib import Path
from src.tts import text_to_speech

out_file = Path("test_output.wav")
text_to_speech("Hej världen!", voice="alloy", path=out_file)
print(f"Ljudfil sparad på: {out_file.resolve()}")

D: 
- python3 src/fine_tuning.py.. detta kommer ta tid att träna modellen. När modellen är tränad får du: Processen är klar. din nya modell är: ... 
 Sedan:
 python
 >>> import os
>>> from openai import OpenAI
>>> from dotenv import load_dotenv
>>> load_dotenv()
>>> api_key = os.getenv("OPENAI_API_KEY")
>>> client = OpenAI(api_key=api_key)
>>> model_name = "DITT_NYA_MODELLNAMN_HÄR"
>>> user_question = "Fråga: Vad är en variabel?"
>>> response = client.chat.completions.create(
...     model=model_name,
...     messages=[
...         {"role": "user", "content": user_question}
...     ]
... )
>>> answer = response.choices[0].message.content
>>> print(answer)

E:
python
from src.rag_pipeline import RAGPipeline

# Skapa pipelinen
rag = RAGPipeline()
rag.build_index()
query = "Vad handlar dokumenten om?"
answer = rag.answer(query, k=3)
print("Fråga:", query)
print("Svar:", answer)

## AI-användning i projektet

I detta projekt har AI-verktyg använts som stöd under arbetet.

- **ChatGPT**: Har använts för att generera kodsnuttar och ge exempel på lösningar. 
- **Gemini**: Har använts för att generera kodsnuttar och ge exempel på lösningen men även för guidande verktyg för att förstå kod, felsöka och få förklaringar till hur olika delar fungerar.

All kod i projektet som kommer från AI är markerad som AI-genererad i denna redovisning.  
Min egen insats har varit att sätta ihop koden, testa, felsöka, samt se till att lösningen fungerar i det sammanhang som uppgiften kräver.  
Jag har också använt Gemini för att fördjupa min förståelse av koden och koncepten bakom.
