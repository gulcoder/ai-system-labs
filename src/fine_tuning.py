import os
import time

from dotenv import load_dotenv
from openai import OpenAI


def fine_tune_model(api_key, file_path):
    """
    Laddar upp en fil, startar ett finjusteringsjobb på OpenAI och
    returnerar namnet på den finjusterade modellen när jobbet är klart.

    Args:
        api_key (str): Din OpenAI API-nyckel.
        file_path (str): Sökvägen till träningsdata (.jsonl).

    Returns:
        str: Namnet på den finjusterade modellen, eller None vid fel.
    """
    client = OpenAI(api_key=api_key)

    # 1. Ladda upp filen
    print(f"Laddar upp fil: {file_path}")
    training_file = client.files.create(file=open(file_path, "rb"), purpose="fine-tune")
    print(f"Fil uppladdad med ID: {training_file.id}")

    # 2. Starta finjusteringsjobb
    print("Startar finjusteringsjobb...")
    job = client.fine_tuning.jobs.create(
        training_file=training_file.id, model="gpt-3.5-turbo"
    )
    print(f"Jobb startat med ID: {job.id}")

    # 3. Vänta på att jobbet ska slutföras
    while True:
        job_status = client.fine_tuning.jobs.retrieve(job.id)
        print(f"Jobbstatus: {job_status.status}...")
        if job_status.status == "succeeded":
            fine_tuned_model_name = job_status.fine_tuned_model
            print(f"Finjustering klar! Modellnamn: {fine_tuned_model_name}")
            return fine_tuned_model_name
        elif job_status.status in ["failed", "cancelled"]:
            print(f"Finjustering misslyckades med status: {job_status.status}")
            if job_status.error:
                print(f"  Felkod: {job_status.error.code}")
                print(f"  Felmeddelande: {job_status.error.message}")
            return None

        time.sleep(30)  # Vänta 30 sekunder innan nästa koll


def main():
    """
    Huvudfunktion för att köra skriptet.
    """
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY hittades inte i .env-filen.")

    model_name = fine_tune_model(api_key, "data/fine_tune.jsonl")
    if model_name:
        print(f"\nProcessen är klar. Din nya modell är: {model_name}")


if __name__ == "__main__":  # pragma: no cover
    main()
